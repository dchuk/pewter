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
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
};
use rayon::prelude::*;
use serde_json::{Value as JsonValue, json};
use tokio::sync::mpsc;

use crate::dflash::{ThinkGearProfile, ThinkGearTracker, resolve_shortlist_base_tiles};
use crate::gguf::{
    DEFAULT_GLIMMER_BOS_ID, DEFAULT_GLIMMER_EOM_ID, DEFAULT_GLIMMER_EOS_ID,
    DEFAULT_GLIMMER_EOT_ID, DEFAULT_GLIMMER_MASK_ID, GgmlType, GgufFile, GgufSsdReader,
    GgufTensorInfo, GlimmerTokenizer, MappedMetalSlice, build_iq_tables_gpu_bytes,
    dequant_row_f32,
};
use crate::metal::{MetalContext, MtlBuffer};
use crate::model::LogitsMode;
use crate::muse_selector::{
    MUSE_TREE_DEPTHS, MUSE_TREE_MAX_NODES, MuseNeuralTreeSelector, PrunedDraftVocab,
    resolve_draft_vocab_default_on, resolve_muse_env_asset,
};
use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
use crate::prompt_lookup::{
    ContextCopyWindow, GlobalSamCache, MAX_PROMPT_LOOKUP_DRAFT, SuffixAutomatonDrafter,
    propose_prompt_lookup,
};
use crate::sampling::{
    Rng64, SamplingParams, compute_probs_top_p, sample_categorical, sample_from_logits,
};
use crate::server::{GenChunk, GenRequest, InferenceBackend, TokenLogprob, compute_token_logprob};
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
const GLIMMER_MAX_ATTN_SPLITS: usize = 28;
const GLIMMER_DFLASH_MAX_SPLITS: usize = 4;
const GLIMMER_DFLASH_DEFAULT_MAX_CHUNK: usize = 128;
const GLIMMER_DEFAULT_POST_NORM_EPS: f32 = 1e-8;
const GLIMMER_DEFAULT_RMS_EPS: f32 = 1e-5;
const GLIMMER_DEFAULT_ROPE_THETA: f64 = 500_000.0;
const GLIMMER_DEFAULT_SLIDING_WINDOW: usize = 2048;
const GLIMMER_DEFAULT_SOFTCAP: f32 = 20.0;
/// Default temperature calibration (`GLIMMER_TREE_TEMP`) for DFlash-2 draft-tree selector logits
/// (`1.0` preserves sharp deep chains on math/code; set `1.5` to explore wider prose branches).
pub const GLIMMER_DEFAULT_TREE_TEMP: f32 = 1.0;
/// Default depth-7 reach probability threshold (`GLIMMER_TREE_REST_CHANCE`) to lazily score depths `7..15`
/// (`0.0` evaluates all 15 depths up front for maximum deep-chain acceptance; set `0.25` for lazy gating).
pub const GLIMMER_DEFAULT_TREE_REST_CHANCE: f32 = 0.0;
/// Stage-1 lazy scoring depth boundary (depths `0..7` scored first, `7..15` lazily scored if needed).
const GLIMMER_TREE_STAGE1_DEPTH: usize = 7;
/// Early top-1 vs top-2 margin threshold (`orochi` #2) above which (with `unary[0] == sel[0]`)
/// the 16-node draft tree collapses to a pure depth-15 linear chain with zero fork overhead.
pub const GLIMMER_HIGH_CONF_MARGIN: f32 = 4.0;
/// Initial global-layer KV capacity when dynamic KV growth (`GLIMMER_DYNAMIC_KV`) is active.
pub const GLIMMER_DYNAMIC_KV_INITIAL_CTX: usize = 4096;
/// Default number of transformer layers per Metal command buffer during long prefills (`t_len >= 128`).
pub const GLIMMER_DEFAULT_PREFILL_CB_LAYERS: usize = 8;
/// Default percentage of MLP output rows offloaded to ANE when `PEWTER_ANE_PREFILL=1` (`PEWTER_ANE_SPLIT_PCT`).
/// Tuned on Apple M1 Pro (`Muse-Glimmer-1.5-30B-Ora-2.5bpw`): 42% (`5 × 3328` `up_proj` + `1 × 2816` `down_proj`).
pub const GLIMMER_DEFAULT_ANE_SPLIT_PCT: usize = 42;
/// Greedy argmax-match inverse-temperature multiplier relative to `target.hp.logit_scale`.
/// Under greedy decoding, `P(argmax(target) == argmax(draft))` is sharper than temperature-1.0
/// softmax (`logit_scale / sigma_noise` with `sigma_noise ~= 0.36` -> `~2.8x logit_scale ~= 0.55`).
const GLIMMER_GREEDY_PROB_SHARPNESS: f32 = 2.8;

const EMBED_CACHE_SETS: usize = 256; // 2-way -> 512 rows (~6.8 MiB for H=6656 bf16)
const EMBED_CACHE_WAYS: usize = 2;
const SELECTOR_CACHE_SETS: usize = 4096; // 2-way -> 8,192 INT8 rows (~2.07 MiB/table for R=256, 2x BF16 capacity)
const SELECTOR_CACHE_WAYS: usize = 2;
const SELECTOR_MAX_RANK: usize = 256;
const EMPTY_CACHE_TAG: u32 = u32::MAX;

const GLIMMER_SHADER_SOURCES: &[(&str, &str)] = &[
    ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
    ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
    ("glimmer", include_str!("../shaders/glimmer.metal")),
    ("nvfp_dual", include_str!("../shaders/nvfp_dual.metal")),
    ("s3_gemv", crate::s3_pack::S3_SHADER_SOURCE),
    ("ane_bridge", crate::ane::ANE_BRIDGE_SHADER_SOURCE),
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

fn find_glimmer_in_repo_snapshots(
    root: &Path,
    repo_dir: &str,
    preferred_names: &[&str],
) -> Option<PathBuf> {
    let snapshots = root.join(repo_dir).join("snapshots");
    let rd = fs::read_dir(&snapshots).ok()?;
    let mut snap_dirs: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    snap_dirs.sort();
    snap_dirs.reverse();
    for &name in preferred_names {
        for dir in &snap_dirs {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for dir in snap_dirs {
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
    None
}

fn find_dflash_in_dir(dir: &Path) -> Option<PathBuf> {
    const PREFERRED: &[&str] = &[
        "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    ];
    for &name in PREFERRED {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    let rd = fs::read_dir(dir).ok()?;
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

/// Auto-discover a Muse Glimmer 1.5-30B GGUF inside `$GLIMMER_GGUF` or the local HuggingFace hub
/// cache, preferring `models--oracomputing--Muse-Glimmer-1.5-30B-Ora-GGUF` (`Ora-2.5bpw` ->
/// `Ora-3.1bpw`) and falling back to `models--unsloth--Muse-Glimmer-1.5-30B-GGUF` (`UD-Q4_K_XL`).
pub fn default_glimmer_gguf_path() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("GLIMMER_GGUF") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let roots = hf_hub_roots();
    for root in &roots {
        if let Some(found) = find_glimmer_in_repo_snapshots(
            root,
            "models--oracomputing--Muse-Glimmer-1.5-30B-Ora-GGUF",
            &[
                "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf",
                "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf",
            ],
        ) {
            return Some(found);
        }
    }
    for root in &roots {
        if let Some(found) = find_glimmer_in_repo_snapshots(
            root,
            "models--unsloth--Muse-Glimmer-1.5-30B-GGUF",
            &["Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"],
        ) {
            return Some(found);
        }
    }
    None
}

/// Auto-discover the DFlash-2 drafter GGUF (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` or
/// `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`) via `$GLIMMER_DFLASH_GGUF`, in the same directory
/// as `model_path`, or in the HuggingFace hub cache snapshots for Ora / Unsloth Muse Glimmer repos.
pub fn discover_glimmer_dflash_gguf(model_path: &Path) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("GLIMMER_DFLASH_GGUF") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(parent) = model_path.parent()
        && let Some(found) = find_dflash_in_dir(parent)
    {
        return Some(found);
    }
    for root in hf_hub_roots() {
        for repo in [
            "models--oracomputing--Muse-Glimmer-1.5-30B-Ora-GGUF",
            "models--unsloth--Muse-Glimmer-1.5-30B-GGUF",
        ] {
            let snapshots = root.join(repo).join("snapshots");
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
                if let Some(found) = find_dflash_in_dir(&dir) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn parse_env_bool(key: &str) -> Option<bool> {
    let raw = std::env::var(key).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_env_f32(key: &str) -> Option<f32> {
    let raw = std::env::var(key).ok()?;
    raw.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

/// KV cache quantization format for Muse Glimmer 1.5-30B (`GLIMMER_KV_QUANT` / `PEWTER_KV_QUANT`:
/// `q8|k8v4|tq4`, default `q8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerKvQuant {
    /// Default 4-group Q8_0 KV (`128 B` codes + `8 B` scales per head/token -> `272 B/head/tok`, `79.4 MB` @ 4K).
    Q8,
    /// Mixed `K8V4` KV: `Q8_0` Keys (`136 B/head/tok`) + group-32 symmetric signed 4-bit Values
    /// (`64 B` nibbles + `8 B` scales = `72 B/head/tok`) -> `208 B/head/tok` (`2.46x` smaller than BF16,
    /// `23.5%` smaller than `Q8` while keeping full 8-bit attention dot-product precision).
    K8V4,
    /// Opt-in Block-H64 4-bit FWHT-TurboQuant KV (`64 B` codes + `4 B` scales -> `136 B/head/tok`, `39.7 MB` @ 4K).
    Tq4,
}

impl GlimmerKvQuant {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::K8V4 => "k8v4",
            Self::Tq4 => "tq4",
        }
    }

    /// Parse a CLI or environment KV quantization string (`"q8"`, `"k8v4"`, `"k8_v4"`, `"tq4"`).
    pub fn from_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "q8" | "q8_0" | "8" => Some(Self::Q8),
            "k8v4" | "k8_v4" => Some(Self::K8V4),
            "tq4" | "4" | "turboquant" => Some(Self::Tq4),
            _ => None,
        }
    }
}

/// Resolve KV quantization from optional `GLIMMER_KV_QUANT` and `PEWTER_KV_QUANT` env values
/// (`GLIMMER_KV_QUANT` takes precedence over `PEWTER_KV_QUANT`, defaulting to `Q8`).
pub fn parse_glimmer_kv_quant_env(
    glimmer_env: Option<&str>,
    pewter_env: Option<&str>,
) -> GlimmerKvQuant {
    if let Some(raw) = glimmer_env
        && let Some(q) = GlimmerKvQuant::from_str(raw)
    {
        return q;
    }
    if let Some(raw) = pewter_env
        && let Some(q) = GlimmerKvQuant::from_str(raw)
    {
        return q;
    }
    GlimmerKvQuant::Q8
}

/// Parse `GLIMMER_KV_QUANT` / `PEWTER_KV_QUANT` (`q8|k8v4|tq4`, default `q8` so existing
/// 0-ULP behavior is 100% preserved).
pub fn glimmer_kv_quant() -> GlimmerKvQuant {
    let g = std::env::var("GLIMMER_KV_QUANT").ok();
    let p = std::env::var("PEWTER_KV_QUANT").ok();
    parse_glimmer_kv_quant_env(g.as_deref(), p.as_deref())
}

/// Parse `PEWTER_BULK_COPY` / `GLIMMER_BULK_COPY` env values (opt-in, default `false`).
pub fn parse_glimmer_bulk_copy_env(
    glimmer_env: Option<&str>,
    pewter_env: Option<&str>,
) -> bool {
    let parse_one = |raw: &str| -> Option<bool> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        }
    };
    if let Some(v) = glimmer_env.and_then(parse_one) {
        return v;
    }
    if let Some(v) = pewter_env.and_then(parse_one) {
        return v;
    }
    false
}

/// Returns `true` when opt-in `--bulk-copy` 64–128-row prefill verification is enabled via
/// `GLIMMER_BULK_COPY=1` or `PEWTER_BULK_COPY=1` (default `false`).
pub fn glimmer_bulk_copy_enabled() -> bool {
    let g = std::env::var("GLIMMER_BULK_COPY").ok();
    let p = std::env::var("PEWTER_BULK_COPY").ok();
    parse_glimmer_bulk_copy_env(g.as_deref(), p.as_deref())
}

/// Resolve draft-tree temperature calibration (`GLIMMER_TREE_TEMP`, default `1.5`).
pub fn glimmer_tree_temp() -> f32 {
    parse_env_f32("GLIMMER_TREE_TEMP")
        .filter(|&v| v > 0.0)
        .unwrap_or(GLIMMER_DEFAULT_TREE_TEMP)
        .max(1e-3)
}

/// Resolve 2-stage lazy depth-7+8 reach probability threshold (`GLIMMER_TREE_REST_CHANCE`,
/// default `0.25`; values `<= 0.0` always score all 15 proposal depths).
pub fn glimmer_tree_rest_chance() -> f32 {
    parse_env_f32("GLIMMER_TREE_REST_CHANCE").unwrap_or(GLIMMER_DEFAULT_TREE_REST_CHANCE)
}

/// Resolve FuseSpec Appendix D.1 online latency-calibrated DP verify-width selector
/// (`GLIMMER_DP_BUDGET=1|0`, default `1`).
pub fn glimmer_dp_budget_enabled() -> bool {
    parse_env_bool("GLIMMER_DP_BUDGET").unwrap_or(true)
}

/// Resolve dynamic growing global KV cache (`GLIMMER_DYNAMIC_KV=1|0`, default `1`).
/// When enabled and `max_seq > 4096`, global layers start at `alloc_ctx = 4096` and double
/// smoothly on demand (`4096 -> 8192 -> 16384 -> 32768 -> max_seq`).
pub fn glimmer_dynamic_kv_enabled() -> bool {
    parse_env_bool("GLIMMER_DYNAMIC_KV").unwrap_or(true)
}

/// Resolve `GLIMMER_CONTEXT_COPY_ONLY` environment override (`Some(true)` forces zero-RAM
/// `ContextCopyOnly` mode without loading DFlash-2; `Some(false)` disables automatic fallback
/// when no DFlash-2 drafter is loaded; `None` uses `GlimmerConfig` / auto-fallback).
pub fn glimmer_context_copy_only_env() -> Option<bool> {
    parse_env_bool("GLIMMER_CONTEXT_COPY_ONLY")
}

/// Returns `true` when `GLIMMER_CONTEXT_COPY_ONLY=1` is set in the process environment.
pub fn glimmer_context_copy_only_enabled() -> bool {
    glimmer_context_copy_only_env().unwrap_or(false)
}

/// Resolve prefill command-buffer slicing cadence (`GLIMMER_PREFILL_CB_LAYERS`, default `8`,
/// `0` disables slicing) for long Muse Glimmer prefills (`n_tokens >= 128`).
pub fn glimmer_prefill_cb_layers() -> usize {
    std::env::var("GLIMMER_PREFILL_CB_LAYERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(GLIMMER_DEFAULT_PREFILL_CB_LAYERS)
}

/// Parse a `GLIMMER_SKIP_DRAFT_LAYER` value string against `total_layers` (`5`):
/// - `""`, `"0"`, `"false"`, `"no"`, `"off"`, `"none"` => `None` (default 5-layer drafter)
/// - `"1"`, `"true"`, `"yes"`, `"on"`, `"d1"` => `Some(1)` (drop quiet `D1` -> 4-layer drafter)
/// - Explicit layer index `"2".."4"` or `"d0".."d4"` => `Some(idx)` when `< total_layers`
pub fn parse_glimmer_skip_draft_layer_str(raw: &str, total_layers: usize) -> Option<usize> {
    if total_layers <= 1 {
        return None;
    }
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "0" | "false" | "no" | "off" | "none" => None,
        "1" | "true" | "yes" | "on" => (1 < total_layers).then_some(1),
        other => {
            let trimmed = other
                .strip_prefix("blk.")
                .or_else(|| other.strip_prefix('d'))
                .unwrap_or(other);
            trimmed.parse::<usize>().ok().filter(|&idx| idx < total_layers)
        }
    }
}

/// Resolve opt-in DFlash-2 draft layer skip (`GLIMMER_SKIP_DRAFT_LAYER`, default `None`).
/// Set `GLIMMER_SKIP_DRAFT_LAYER=1` to drop quiet `D1` (`active_layers = [0, 2, 3, 4]`),
/// saving ~170–250 MiB Metal RAM (weights + 20% smaller KV ring) and -20% draft body compute
/// with 100% lossless target verification parity.
pub fn glimmer_skip_draft_layer() -> Option<usize> {
    let raw = std::env::var("GLIMMER_SKIP_DRAFT_LAYER").ok()?;
    parse_glimmer_skip_draft_layer_str(&raw, GLIMMER_DFLASH_LAYERS)
}

/// Map `total_layers` (5) and optional `skip_layer` into the ordered list of active draft layer
/// indices (`[0, 1, 2, 3, 4]` when `None`, `[0, 2, 3, 4]` when `Some(1)`).
pub fn resolve_dflash_active_layers(total_layers: usize, skip_layer: Option<usize>) -> Vec<usize> {
    let skip = skip_layer.filter(|&s| s < total_layers && total_layers > 1);
    (0..total_layers).filter(|&l| Some(l) != skip).collect()
}

/// Resolve opt-in AtomicBot Muse neural tree selector (`GLIMMER_NEURAL_SELECTOR`, default `None`).
/// Set `GLIMMER_NEURAL_SELECTOR=1` to auto-discover `selector.bin` in the HF Hub cache, or pass
/// an explicit file/directory path (`GLIMMER_NEURAL_SELECTOR=/path/to/selector.bin`).
pub fn glimmer_neural_selector_path_from_env() -> Option<PathBuf> {
    resolve_muse_env_asset("GLIMMER_NEURAL_SELECTOR", "selector.bin")
}

/// Resolve AtomicBot Muse pruned draft vocabulary (`GLIMMER_DRAFT_VOCAB`, **auto-enabled by default**).
/// Auto-discovers (and best-effort caches into shared `~/.cache/huggingface/hub/`) the 282 KB
/// `vocab.bin` for +5.2% lossless DFlash-2 decode speed. Set `GLIMMER_DRAFT_VOCAB=0` to disable,
/// or pass an explicit file/directory path (`GLIMMER_DRAFT_VOCAB=/path/to/vocab.bin`).
pub fn glimmer_draft_vocab_path_from_env() -> Option<PathBuf> {
    resolve_draft_vocab_default_on("GLIMMER_DRAFT_VOCAB")
}

/// Number of per-row L2 norm segments for ZeroLattice Cauchy-Schwarz `lm_head` pruning.
pub const GLIMMER_CAUCHY_SEGS: usize = 8;

/// Default Phase-1 seed rows evaluated unconditionally before Phase-2 Cauchy-Schwarz screening.
pub const GLIMMER_CAUCHY_SEED_ROWS: usize = 4096;

/// Upward FP rounding safety multiplier on `||x_s||_2` so true argmax is provably never pruned.
pub const GLIMMER_CAUCHY_SAFETY_MULT: f32 = 1.001;

/// Upward additive slack on raw dot upper bounds for zero-ULP tie and subnormal safety.
pub const GLIMMER_CAUCHY_SAFETY_ADD: f32 = 1e-4;

/// Resolve multi-row (`R=2`) KV-sharing GQA=16 Split-K attention (`GLIMMER_R2_KVSHARE=1|0`,
/// default `true` ON for `T >= 2`; set `=0` to disable for clean paired A/B).
pub fn glimmer_r2_kvshare_enabled() -> bool {
    parse_env_bool("GLIMMER_R2_KVSHARE").unwrap_or(true)
}

/// Resolve adaptive roofline DFlash-2 tree pruning + live 5-sample median-winsorized round cost
/// table (`GLIMMER_ROOFLINE_TREE=1|0`, default `true` ON; set `=0` to disable for A/B).
pub fn glimmer_roofline_tree_enabled() -> bool {
    parse_env_bool("GLIMMER_ROOFLINE_TREE").unwrap_or(true)
}

/// Resolve specialized `B=2..4` & dedicated `B=5..8` verify dispatches (`GLIMMER_VERIFY_B24=1|0`,
/// default `true` ON; set `=0` to disable for paired A/B).
pub fn glimmer_verify_b24_enabled() -> bool {
    parse_env_bool("GLIMMER_VERIFY_B24").unwrap_or(true)
}

/// Resolve final partial SIMD-group prefill tile trimming (`GLIMMER_PARTIAL_TILE_TRIM=1|0`,
/// default `true` ON; set `=0` to disable for paired A/B).
pub fn glimmer_partial_tile_trim_enabled() -> bool {
    parse_env_bool("GLIMMER_PARTIAL_TILE_TRIM").unwrap_or(true)
}

/// Resolve Two-Phase exact `0-ULP` ZeroLattice Cauchy-Schwarz target `lm_head` pruning
/// (`GLIMMER_CAUCHY_LM_HEAD=1|0`, default `false` opt-in).
pub fn glimmer_cauchy_lm_head_enabled() -> bool {
    parse_env_bool("GLIMMER_CAUCHY_LM_HEAD").unwrap_or(false)
}

/// Resolve ORA 3-op `0x6400` FP16-magic IQ unpack + register-only `IQ4_XS` LUT + UZU branchless
/// `0x5400` high-nibble unpack (`GLIMMER_ORA_IQ_OPT=1|0`, default `false` opt-in on Apple7 M1 Pro
/// after `-2.03%` decode / `-1.18%` prefill A/B).
pub fn glimmer_ora_iq_opt_enabled() -> bool {
    parse_env_bool("GLIMMER_ORA_IQ_OPT").unwrap_or(false)
}

/// Resolve Q4_K superblock header + quant-word lo/hi nibble register reuse in MMA/prefill loops
/// (`GLIMMER_Q4K_REG_REUSE=1|0`, default `false` opt-in on Apple7 M1 Pro after `-2.55%` decode /
/// `-0.64%` prefill A/B).
pub fn glimmer_q4k_reg_reuse_enabled() -> bool {
    parse_env_bool("GLIMMER_Q4K_REG_REUSE").unwrap_or(false)
}

/// Resolve SWA half Split-K partitioning across Glimmer's 39 local SWA layers + per-group `s_qs`
/// TG SRAM scale offload in Q8/K8V4 attention (`GLIMMER_SWA_HALF_SPLITK=1|0`, default `false`
/// opt-in on Apple7 M1 Pro after `-2.76%` decode / `-0.97%` prefill at `pp512`).
pub fn glimmer_swa_half_splitk_enabled() -> bool {
    parse_env_bool("GLIMMER_SWA_HALF_SPLITK").unwrap_or(false)
}

/// Resolve opt-in startup GPU-quantized Gaussian Lloyd-Max draft `lm_head` bit-width
/// (`GLIMMER_DRAFT_LMQ_BITS=0|2`, default `0` = off / keep default `vocab.bin`; `=2` quantizes
/// `output.weight` at startup in ~0.15s to 2-bit `{-107, -32, +32, +107}` centroids across all
/// 202K vocab rows with 0 disk bytes and 0 OOV).
pub fn glimmer_draft_lmq_bits() -> u32 {
    std::env::var("GLIMMER_DRAFT_LMQ_BITS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

/// Block size (tokens per block) for training-free GPU-resident Block-Sparse Attention
/// (`cglab-public/warpgrid` `48c1a5fe05`, PR #492).
pub const BSA_BLOCK_SIZE: usize = 64;

/// Top-K scored middle blocks retained per KV head by Block-Sparse Attention.
pub const BSA_TOP_K_BLOCKS: usize = 32;

/// Number of initial sink blocks retained unconditionally (`2 * 64 = 128` sink tokens).
pub const BSA_SINK_BLOCKS: usize = 2;

/// Number of trailing local blocks retained unconditionally (`16 * 64 = 1,024` local tokens).
pub const BSA_LOCAL_BLOCKS: usize = 16;

/// Minimum sequence position at which Block-Sparse Attention activates on global NoPE layers
/// (`(2 + 32 + 16) * 64 = 3,200` tokens).
pub const BSA_MIN_POS: usize = 3200;

/// Resolve opt-in training-free GPU-resident Block-Sparse Deep-Context Attention
/// (`GLIMMER_BLOCK_SPARSE=1|0`, default `false` opt-in).
pub fn glimmer_block_sparse_enabled() -> bool {
    parse_env_bool("GLIMMER_BLOCK_SPARSE").unwrap_or(false)
}

/// Decide whether Block-Sparse Attention activates for this global NoPE layer (`window == 0`)
/// at sequence position `pos` and decode/verify batch size `t_len <= 16`.
#[inline]
pub fn use_glimmer_block_sparse(enabled: bool, window: u32, pos: usize, t_len: usize) -> bool {
    enabled && window == 0 && t_len > 0 && t_len <= GLIMMER_MAX_VERIFY_T && pos > BSA_MIN_POS
}

/// Resolve opt-in Field-Denormal T=1 GEMV + Zero-LUT Quartic `IQ4_XS`
/// (`GLIMMER_FD_GEMV=1|0`, default `false` opt-in for clean paired A/B).
pub fn glimmer_fd_gemv_enabled() -> bool {
    parse_env_bool("GLIMMER_FD_GEMV").unwrap_or(false)
}

/// Resolve opt-in Decode Attention strided V-load unroll factor
/// (`GLIMMER_V_UNROLL=0|8|16`, default `0` opt-in for Apple7 A/B).
pub fn glimmer_v_unroll() -> u32 {
    match std::env::var("GLIMMER_V_UNROLL")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
    {
        Some(8) => 8,
        Some(16) => 16,
        _ => 0,
    }
}

/// Resolve opt-in fused decode `down_proj` SwiGLU input-staging epilogue
/// (`GLIMMER_FUSED_EPILOGUE=1|0`, default `false` opt-in for A/B).
pub fn glimmer_fused_epilogue_enabled() -> bool {
    parse_env_bool("GLIMMER_FUSED_EPILOGUE").unwrap_or(false)
}

/// Exact 16-entry `IQ4_NL` non-linear codebook verified bit-for-bit by `iq_fd_probe`.
const GLIMMER_IQ4NL_KVALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Run the 1,040-element startup hardware probe `iq_fd_probe` verifying that:
/// 1. Elements `0..1024`: `float(as_type<half>(ushort(code))) * 2^24 == float(code)` bit-exactly
///    (confirming the GPU preserves FP16 subnormal precision without FTZ), and
/// 2. Elements `1024..1040`: `fd_iq4(0..15)` matches `iq_kvalues_iq4nl_h[0..15]` at **0-ULP bit-exact**.
pub fn probe_iq_field_denormal(ctx: &MetalContext) -> bool {
    const N_ELEMS: usize = 1040;
    let Ok(pso) = ctx.pipeline("iq_fd_probe") else {
        return false;
    };
    let Ok(out_buf) = MtlBuffer::alloc(&ctx.device, N_ELEMS * 4) else {
        return false;
    };
    let cb = ctx.new_command_buffer();
    let enc = MetalContext::new_serial_encoder(&cb);
    MetalContext::dispatch_1d(
        &enc,
        pso,
        &[(out_buf.raw(), 0)],
        &[],
        (N_ELEMS.div_ceil(256), 1, 1),
        (256, 1, 1),
    );
    enc.endEncoding();
    cb.commit();
    crate::metal::wait_command_buffer(&cb);
    if cb.error().is_some() {
        return false;
    }
    let got = out_buf.as_slice::<f32>(N_ELEMS);
    for i in 0..1024 {
        if got[i].to_bits() != (i as f32).to_bits() {
            return false;
        }
    }
    for (q, &expected) in GLIMMER_IQ4NL_KVALUES.iter().enumerate() {
        if got[1024 + q].to_bits() != expected.to_bits() {
            return false;
        }
    }
    true
}

/// Pick the active Q4_K MMA kernel variant `[base, _ora, _regreuse, _ora_regreuse]` from
/// `(GLIMMER_ORA_IQ_OPT, GLIMMER_Q4K_REG_REUSE)` with zero heap allocation on the hot path.
#[inline]
fn select_q4k_mma_kernel(variants: [&'static str; 4]) -> &'static str {
    let idx = usize::from(glimmer_ora_iq_opt_enabled())
        | (usize::from(glimmer_q4k_reg_reuse_enabled()) << 1);
    variants[idx]
}

/// Return `"_ora"` when `GLIMMER_ORA_IQ_OPT=1` and the given `(dtype, is_mma_or_prefill)` kernel
/// has an ORA/UZU `_ora` variant in `shaders/iq_gemv.metal`.
#[inline]
fn iq_ora_suffix(dtype: GgmlType, is_mma_or_prefill: bool) -> &'static str {
    if !glimmer_ora_iq_opt_enabled() {
        return "";
    }
    if dtype == GgmlType::IQ4_XS {
        return "_ora";
    }
    if is_mma_or_prefill
        && matches!(
            dtype,
            GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
        )
    {
        "_ora"
    } else {
        ""
    }
}

/// Map GGML IQ / Q5_K / Q6_K dtype to `GLIMMER_IDX_FMT_*` enum ID in `shaders/glimmer.metal`.
#[inline]
fn glimmer_idx_fmt_for_dtype(dtype: GgmlType) -> Result<u32> {
    match dtype {
        GgmlType::Q5_K => Ok(0),
        GgmlType::IQ4_XS => Ok(1),
        GgmlType::IQ3_S => Ok(2),
        GgmlType::IQ3_XXS => Ok(3),
        GgmlType::IQ2_S => Ok(4),
        GgmlType::IQ2_XS => Ok(5),
        GgmlType::IQ2_XXS => Ok(6),
        GgmlType::IQ1_M => Ok(7),
        GgmlType::Q6_K => Ok(8),
        other => bail!("Unsupported IQ/K-quant format for GlimmerDraftLmq2: {other:?}"),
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
    /// Force zero-RAM `ContextCopyOnly` speculation (`GLIMMER_CONTEXT_COPY_ONLY=1` / `--context-copy-only`):
    /// skips loading DFlash-2 (`0 MB` extra GPU RAM) and uses widening `7 -> 15` SAM bursts.
    pub context_copy_only: bool,
    /// Opt-in `--bulk-copy` 64–128-row prefill verification for long repeated spans
    /// (`PEWTER_BULK_COPY=1` / `GLIMMER_BULK_COPY=1`, default `false`).
    pub bulk_copy: bool,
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
    /// Opt-in AtomicBot Muse neural tree selector (`MUSETR01`, `selector.bin`, 1,634 params).
    /// Off (`None`) by default unless `GLIMMER_NEURAL_SELECTOR=1|<path>` is set.
    pub neural_selector_path: Option<PathBuf>,
    /// Opt-in AtomicBot Muse pruned draft vocabulary (`vocab.bin`, 70,659 base IDs + dynamic history).
    /// Off (`None`) by default unless `GLIMMER_DRAFT_VOCAB=1|<path>` is set.
    pub draft_vocab_path: Option<PathBuf>,
    pub quiet: bool,
}

impl GlimmerConfig {
    /// Create a sensible default configuration targeting `model_path` with auto-discovered DFlash-2
    /// (unless `GLIMMER_CONTEXT_COPY_ONLY=1` is set, which skips DFlash-2 for `0 MB` extra GPU RAM).
    pub fn for_model(model_path: PathBuf) -> Self {
        let context_copy_only = glimmer_context_copy_only_enabled();
        let dflash_path = if context_copy_only {
            None
        } else {
            discover_glimmer_dflash_gguf(&model_path)
        };
        let enable_dflash = !context_copy_only && dflash_path.is_some();
        Self {
            model_path,
            dflash_path,
            tokenizer_json: None,
            max_seq: GLIMMER_DEFAULT_MAX_SEQ,
            enable_dflash,
            context_copy_only,
            bulk_copy: glimmer_bulk_copy_enabled(),
            dflash_k: GLIMMER_DFLASH_NUM_PROPOSALS,
            dflash_p_min: None,
            layer_cache_mib: None,
            prefill_chunk: None,
            reasoning_effort: String::new(),
            neural_selector_path: glimmer_neural_selector_path_from_env(),
            draft_vocab_path: glimmer_draft_vocab_path_from_env(),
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
struct GlimmerIndexedLmHeadParams {
    b: u32,
    n: u32,
    n_active: u32,
    valid_vocab: u32,
    logit_scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NvfpDualParams {
    m: u32,
    k: u32,
    b: u32,
    pad0: u32,
    gscale: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NvfpDualSwigluParams {
    m: u32,
    k: u32,
    b: u32,
    pad0: u32,
    gscale_gate: f32,
    gscale_up: f32,
    pad1: u32,
    pad2: u32,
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
struct GlimmerPostNormAddPreNormParams {
    t: u32,
    d: u32,
    eps_post: f32,
    eps_next: f32,
    next_norm_mode: u32,
    write_tap: u32,
    tap_row_stride: u32,
    tap_slot_offset: u32,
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
struct GlimmerDFlashConvRmsNormParams {
    l: u32,
    h: u32,
    g: u32,
    gs: u32,
    taps: u32,
    side: u32,
    has_residual: u32,
    has_weight: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerCauchyLmHeadParams {
    m: u32,
    n: u32,
    seed_rows: u32,
    n_segs: u32,
    logit_scale: f32,
    softcap: f32,
    safety_mult: f32,
    safety_add: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerLmq2Params {
    m: u32,
    n: u32,
    b: u32,
    fmt: u32,
    logit_scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerBsaSummaryParams {
    blk_start: u32,
    n_blocks: u32,
    k_cap: u32,
    num_kv_heads: u32,
    kv_fmt: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerBsaSelectParams {
    t: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    n_blocks: u32,
    sink_blocks: u32,
    top_k_blocks: u32,
    local_start_block: u32,
    score_stride: u32,
    sel_stride: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerBsaAttnParams {
    t: u32,
    pos0: u32,
    k_cap: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    splits: u32,
    has_gate: u32,
    total_sel: u32,
    kv_fmt: u32,
    is_tree: u32,
    scale: f32,
    use_sqs: u32,
    tree_depths: [u32; 4],
    tree_anc_mask: [u32; 8],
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

/// Maximum active KV length (`eff_keys`) eligible for single-pass GQA decode/verify
/// (`glimmer_gqa_attn_gated_1pass`), covering all 39 SWA `w=2048` layers and all 13 global
/// layers up to 4K context (`#11819`).
pub const GLIMMER_ATTN_1PASS_MAX_KV: usize = 4096;

/// Returns `true` when decode/verify (`1 <= t_len <= 16`) should dispatch the dedicated 1-pass
/// `glimmer_gqa_attn_gated_1pass` kernel instead of Split-K `p1 + p2`.
/// Respects `GLIMMER_ATTN_1PASS=0|1` for clean A/B benchmarking.
#[inline]
pub fn use_glimmer_attn_1pass(t_len: usize, eff_keys: usize) -> bool {
    if t_len == 0 || t_len > GLIMMER_MAX_VERIFY_T || eff_keys > GLIMMER_ATTN_1PASS_MAX_KV {
        return false;
    }
    static ENV_1PASS: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let enabled = ENV_1PASS
        .get_or_init(|| parse_env_bool("GLIMMER_ATTN_1PASS"))
        .unwrap_or(true);
    enabled
}

/// Minimum batch/prompt length `T` to dispatch the `BM=64, BN=32` quantized prefill MMA
/// tiling (`q4k_gemm_prefill_bm64` / `iq_*_gemm_prefill_bm64`), halving dequant ALU vs
/// `BM=32, BN=64` with 0 extra SRAM (`ml-explore/mlx` PR #5249).
pub const GLIMMER_QUANT_PREFILL_BM64_MIN_T: usize = 48;

#[inline]
pub fn use_quant_prefill_bm64(b: usize) -> bool {
    b >= GLIMMER_QUANT_PREFILL_BM64_MIN_T
}

/// Explicit `GLIMMER_SWA_RING4=0|1` override (takes highest priority over runtime probe).
pub fn glimmer_swa_ring4_env_override() -> Option<bool> {
    parse_env_bool("GLIMMER_SWA_RING4")
}

/// Process-cached outcome of the runtime parity + 4-pair alternating GPU-timing probe
/// comparing `glimmer_gqa_swa_ring4_direct_l1` vs `glimmer_gqa_attn_gated_1pass`
/// (`AtomicBot-ai/atomic-engine` PR #34).
#[derive(Debug, Clone, Copy)]
pub struct SwaRing4ProbeResult {
    pub selected: bool,
    pub parity_passed: bool,
    pub rel_l2: f32,
    pub max_diff: f32,
    pub ring4_median_us: f64,
    pub onepass_median_us: f64,
    pub wins: usize,
    pub total_pairs: usize,
    pub failed_reason: Option<&'static str>,
}

/// Pure selection rule for the 4-pair alternating SWA ring4 probe:
/// selects `ring4_direct_l1` ONLY if `parity_passed` is `true` AND `ring4` is at least 5% faster
/// than `1pass` (`ring4_us <= onepass_us * 0.95`) in at least 3 of 4 alternating pairs.
/// Returns `(selected, wins, onepass_median_us, ring4_median_us)`.
pub fn should_select_swa_ring4_from_pairs(
    parity_passed: bool,
    pairs_us: &[(f64, f64)],
) -> (bool, usize, f64, f64) {
    if pairs_us.is_empty() {
        return (false, 0, 0.0, 0.0);
    }
    let mut a_vals: Vec<f64> = Vec::with_capacity(pairs_us.len());
    let mut b_vals: Vec<f64> = Vec::with_capacity(pairs_us.len());
    let mut wins = 0usize;
    for &(onepass_us, ring4_us) in pairs_us {
        if onepass_us.is_finite() && onepass_us > 0.0 {
            a_vals.push(onepass_us);
        }
        if ring4_us.is_finite() && ring4_us > 0.0 {
            b_vals.push(ring4_us);
        }
        if onepass_us.is_finite()
            && ring4_us.is_finite()
            && onepass_us > 0.0
            && ring4_us > 0.0
            && ring4_us <= onepass_us * 0.95
        {
            wins += 1;
        }
    }
    let median = |vals: &mut Vec<f64>| -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        vals.sort_by(|x, y| x.total_cmp(y));
        let mid = vals.len() / 2;
        if vals.len().is_multiple_of(2) {
            0.5 * (vals[mid - 1] + vals[mid])
        } else {
            vals[mid]
        }
    };
    let onepass_med = median(&mut a_vals);
    let ring4_med = median(&mut b_vals);
    let required_wins = (pairs_us.len() * 3).div_ceil(4).max(3).min(pairs_us.len());
    let selected = parity_passed && pairs_us.len() >= 4 && wins >= required_wins;
    (selected, wins, onepass_med, ring4_med)
}

/// Execute the runtime numerical parity + 4-pair alternating GPU-timing probe for wrapped
/// Muse SWA ring attention (`glimmer_gqa_swa_ring4_direct_l1` vs `glimmer_gqa_attn_gated_1pass`).
pub fn probe_glimmer_swa_ring4_direct_l1(ctx: &MetalContext) -> SwaRing4ProbeResult {
    let fail = |reason: &'static str, rel_l2: f32, max_diff: f32| SwaRing4ProbeResult {
        selected: false,
        parity_passed: false,
        rel_l2,
        max_diff,
        ring4_median_us: 0.0,
        onepass_median_us: 0.0,
        wins: 0,
        total_pairs: 4,
        failed_reason: Some(reason),
    };

    let Ok(pso_1pass) = ctx.pipeline("glimmer_gqa_attn_gated_1pass") else {
        return fail("missing_1pass_pipeline", f32::NAN, f32::NAN);
    };
    let Ok(pso_ring4) = ctx.pipeline("glimmer_gqa_swa_ring4_direct_l1") else {
        return fail("missing_ring4_pipeline", f32::NAN, f32::NAN);
    };

    // Both kernels dispatch threadgroup `(32, 4, 1) = 128` threads.
    let tg_threads = 128usize;
    if pso_1pass.maxTotalThreadsPerThreadgroup() < tg_threads
        || pso_ring4.maxTotalThreadsPerThreadgroup() < tg_threads
    {
        return fail("threadgroup_limit", f32::NAN, f32::NAN);
    }

    // Small synthetic wrapped SWA workload (~1.4 MiB total << 6.4 MiB):
    // `slots = 2048 + 7 = 2055`, `T = 8`, `heads = 32`, `kv = 2`, `dim = 128`,
    // `window = 2048`, `pos0 = slots + 4` so all 8 query positions wrap across `2054 -> 0`.
    let slots = 2048usize + 7;
    let t_len = 8usize;
    let n_q = 32usize;
    let n_kv = 2usize;
    let d = 128usize;
    let window = 2048u32;
    let pos0 = slots + 4;
    let scale = 1.0f32 / (d as f32).sqrt();

    let mut rng = Rng64::new(0x50A4_0034_D1EC_7101);
    // Unit-RMS Q/K (matching post-QK-RMSNorm Muse Glimmer attention) + per-channel structured V
    // so softmax exercises realistic peaked + tail weights without 1/sqrt(2048) zero-mean cancellation.
    let q_bf16: Vec<u16> = (0..t_len * n_q * d)
        .map(|i| {
            let dim = i % d;
            let trend = ((dim as f32) * 0.17).sin() * 0.65;
            f32_to_bf16_rne(trend + (rng.next_f32() * 2.0 - 1.0) * 0.9)
        })
        .collect();
    let g_bf16: Vec<u16> = (0..t_len * n_q * d)
        .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.4))
        .collect();
    let k_q: Vec<i8> = (0..n_kv * slots * d)
        .map(|i| {
            let dim = i % d;
            let trend = ((dim as f32) * 0.17).sin() * 42.0;
            let raw = (trend + (rng.next_f32() * 2.0 - 1.0) * 75.0).round();
            raw.clamp(-125.0, 125.0) as i8
        })
        .collect();
    let v_q: Vec<i8> = (0..n_kv * slots * d)
        .map(|i| {
            let dim = i % d;
            let trend = ((dim as f32) * 0.13).cos() * 55.0;
            let raw = (trend + (rng.next_f32() * 2.0 - 1.0) * 65.0).round();
            raw.clamp(-125.0, 125.0) as i8
        })
        .collect();
    let k_s: Vec<u16> = (0..n_kv * slots * 4)
        .map(|_| f16::from_f32(0.010 + rng.next_f32() * 0.010).to_bits())
        .collect();
    let v_s: Vec<u16> = (0..n_kv * slots * 4)
        .map(|_| f16::from_f32(0.004 + rng.next_f32() * 0.006).to_bits())
        .collect();

    let Ok(q_buf) = MtlBuffer::from_slice(&ctx.device, &q_bf16) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(g_buf) = MtlBuffer::from_slice(&ctx.device, &g_bf16) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(kq_buf) = MtlBuffer::from_slice(&ctx.device, &k_q) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(ks_buf) = MtlBuffer::from_slice(&ctx.device, &k_s) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(vq_buf) = MtlBuffer::from_slice(&ctx.device, &v_q) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(vs_buf) = MtlBuffer::from_slice(&ctx.device, &v_s) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(out_1pass) = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };
    let Ok(out_ring4) = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2) else {
        return fail("alloc_failed", f32::NAN, f32::NAN);
    };

    let params = GlimmerGqaAttnParams {
        t: t_len as u32,
        pos0: pos0 as u32,
        k_cap: slots as u32,
        window,
        num_q_heads: n_q as u32,
        num_kv_heads: n_kv as u32,
        splits: 1,
        has_gate: 1,
        scale,
        is_tree: 0,
        pad1: 0,
        pad2: 0,
        tree_depths: [0; 4],
        tree_anc_mask: [0; 8],
    };
    let param_bytes = bytemuck::bytes_of(&params);

    let run_leg = |use_ring4: bool, reps: usize| -> Result<f64, &'static str> {
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        let (pso, out_buf, grid_x) = if use_ring4 {
            (pso_ring4, &out_ring4, 4usize)
        } else {
            (pso_1pass, &out_1pass, 1usize)
        };
        for _ in 0..reps {
            MetalContext::dispatch_3d(
                &enc,
                pso,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_buf.raw(), 0),
                ],
                &[(7, param_bytes)],
                (grid_x, n_kv, t_len),
                (32, 4, 1),
            );
        }
        enc.endEncoding();
        let host_t0 = Instant::now();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
        let host_us = host_t0.elapsed().as_secs_f64() * 1e6;
        if cb.error().is_some() {
            return Err("metal_cb_error");
        }
        let gpu_start = cb.GPUStartTime();
        let gpu_end = cb.GPUEndTime();
        let total_us = if gpu_start > 0.0 && gpu_end > gpu_start {
            (gpu_end - gpu_start) * 1e6
        } else {
            host_us
        };
        Ok(total_us / (reps as f64))
    };

    // 1. Warmup + strict numerical parity check (`rel_l2 < 1e-3`, `max_diff < 5e-3`, all finite, non-zero).
    if let Err(reason) = run_leg(false, 1) {
        return fail(reason, f32::NAN, f32::NAN);
    }
    if let Err(reason) = run_leg(true, 1) {
        return fail(reason, f32::NAN, f32::NAN);
    }
    let n_elem = t_len * n_q * d;
    let ref_slice = out_1pass.as_slice::<u16>(n_elem);
    let cand_slice = out_ring4.as_slice::<u16>(n_elem);
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    let mut max_diff = 0.0f32;
    let mut max_abs_cand = 0.0f32;
    for i in 0..n_elem {
        let a = bf16_to_f32(ref_slice[i]);
        let b = bf16_to_f32(cand_slice[i]);
        if !a.is_finite() || !b.is_finite() {
            return fail("non_finite_output", f32::INFINITY, f32::INFINITY);
        }
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if b.abs() > max_abs_cand {
            max_abs_cand = b.abs();
        }
        sum_sq_err += (diff as f64) * (diff as f64);
        sum_sq_ref += (a as f64) * (a as f64);
    }
    if sum_sq_ref <= 1e-12 || max_abs_cand <= 1e-6 {
        return fail("zero_output", f32::INFINITY, max_diff);
    }
    let rel_l2 = (sum_sq_err / sum_sq_ref).sqrt() as f32;
    let parity_passed = rel_l2 < 1e-3 && max_diff < 5e-3;
    if !parity_passed {
        return fail("parity_mismatch", rel_l2, max_diff);
    }

    // 2. 4 alternating pairs: (A,B), (B,A), (A,B), (B,A) with 4 back-to-back dispatches/leg
    //    to damp single-dispatch clock jitter while keeping total probe time < 5 ms.
    let mut pairs_us = [(0.0f64, 0.0f64); 4];
    for (pair_idx, pair) in pairs_us.iter_mut().enumerate() {
        let res = if pair_idx.is_multiple_of(2) {
            let a = run_leg(false, 4);
            let b = run_leg(true, 4);
            a.and_then(|va| b.map(|vb| (va, vb)))
        } else {
            let b = run_leg(true, 4);
            let a = run_leg(false, 4);
            a.and_then(|va| b.map(|vb| (va, vb)))
        };
        match res {
            Ok((a_us, b_us)) => *pair = (a_us, b_us),
            Err(reason) => return fail(reason, rel_l2, max_diff),
        }
    }

    let (selected, wins, onepass_median_us, ring4_median_us) =
        should_select_swa_ring4_from_pairs(parity_passed, &pairs_us);
    SwaRing4ProbeResult {
        selected,
        parity_passed,
        rel_l2,
        max_diff,
        ring4_median_us,
        onepass_median_us,
        wins,
        total_pairs: pairs_us.len(),
        failed_reason: None,
    }
}

/// Process-cached SWA ring4 probe (`OnceLock`). Logs a crisp 1-line summary once on first probe.
pub fn cached_glimmer_swa_ring4_probe(ctx: &MetalContext) -> SwaRing4ProbeResult {
    static PROBE: OnceLock<SwaRing4ProbeResult> = OnceLock::new();
    *PROBE.get_or_init(|| {
        let res = probe_glimmer_swa_ring4_direct_l1(ctx);
        if let Some(reason) = res.failed_reason {
            eprintln!(
                "[glimmer] SWA ring4 probe: selected=false (reason={}, rel_l2={:.2e}, max_diff={:.2e})",
                reason, res.rel_l2, res.max_diff
            );
        } else {
            eprintln!(
                "[glimmer] SWA ring4 probe: selected={} (ring4={:.1}us vs 1pass={:.1}us, wins={}/{}, rel_l2={:.2e}, max_diff={:.2e})",
                res.selected,
                res.ring4_median_us,
                res.onepass_median_us,
                res.wins,
                res.total_pairs,
                res.rel_l2,
                res.max_diff
            );
        }
        res
    })
}

/// Pure unit-testable decision helper for `glimmer_gqa_swa_ring4_direct_l1` dispatch:
/// `env_override` (`GLIMMER_SWA_RING4=0/1`) takes highest priority over `probe_selected`.
#[inline]
pub fn use_glimmer_swa_ring4_direct_l1_with(
    env_override: Option<bool>,
    probe_selected: bool,
    kv_quant: GlimmerKvQuant,
    window: u32,
    num_q_heads: usize,
    num_kv_heads: usize,
    t_len: usize,
    eff_keys: usize,
) -> bool {
    env_override.unwrap_or(probe_selected)
        && kv_quant == GlimmerKvQuant::Q8
        && window > 0
        && num_kv_heads > 0
        && num_q_heads == num_kv_heads * 16
        && use_glimmer_attn_1pass(t_len, eff_keys)
}

/// Returns `true` when Q8_0 SWA decode/verify should dispatch `glimmer_gqa_swa_ring4_direct_l1`
/// instead of TG-staged `BK=32` MMA (`glimmer_gqa_attn_gated_1pass`) (`AtomicBot-ai/atomic-engine`
/// PR #27 & PR #34). Respects explicit `GLIMMER_SWA_RING4=0/1` overrides first, otherwise runs a
/// one-time process-cached parity + 4-pair alternating GPU-timing probe.
#[inline]
pub fn use_glimmer_swa_ring4_direct_l1(
    ctx: &MetalContext,
    kv_quant: GlimmerKvQuant,
    window: u32,
    num_q_heads: usize,
    num_kv_heads: usize,
    t_len: usize,
    eff_keys: usize,
) -> bool {
    if kv_quant != GlimmerKvQuant::Q8
        || window == 0
        || num_kv_heads == 0
        || num_q_heads != num_kv_heads * 16
        || !use_glimmer_attn_1pass(t_len, eff_keys)
    {
        return false;
    }
    let env_override = glimmer_swa_ring4_env_override();
    let probe_selected = match env_override {
        Some(v) => v,
        None => cached_glimmer_swa_ring4_probe(ctx).selected,
    };
    use_glimmer_swa_ring4_direct_l1_with(
        env_override,
        probe_selected,
        kv_quant,
        window,
        num_q_heads,
        num_kv_heads,
        t_len,
        eff_keys,
    )
}

/// Consecutive full copy blocks required before `--bulk-copy` upgrades to 64–128-row prefill verify.
pub const GLIMMER_BULK_COPY_TRIGGER_BLOCKS: usize = 3;

/// Default minimum sequence position before `--bulk-copy` triggers (`2051`, safely past first SWA window).
pub const GLIMMER_BULK_COPY_MIN_POS: usize = 2051;

/// Minimum copied continuation length for `--bulk-copy` multi-row verify.
pub const GLIMMER_BULK_COPY_MIN_SPAN: usize = 16;

/// Maximum copied continuation length for `--bulk-copy` multi-row verify.
pub const GLIMMER_BULK_COPY_MAX_SPAN: usize = 128;

/// Choose the `--bulk-copy` verification chunk size (`64` / `128` / 8-aligned `16..=56`),
/// or `None` if `--bulk-copy` is disabled or trigger criteria are not met.
#[inline]
pub fn choose_glimmer_bulk_copy_chunk(
    enabled: bool,
    consecutive_full_copy_blocks: usize,
    seq_pos: usize,
    min_pos: usize,
    available_span: usize,
    remaining_budget: usize,
) -> Option<usize> {
    if !enabled
        || consecutive_full_copy_blocks < GLIMMER_BULK_COPY_TRIGGER_BLOCKS
        || seq_pos < min_pos
    {
        return None;
    }
    let avail = available_span
        .min(remaining_budget)
        .min(GLIMMER_BULK_COPY_MAX_SPAN);
    if avail < GLIMMER_BULK_COPY_MIN_SPAN {
        return None;
    }
    if avail >= 128 {
        Some(128)
    } else if avail >= 64 {
        Some(64)
    } else {
        Some((avail / 8) * 8)
    }
}

/// Clamp the `--bulk-copy` chunk budget when a reasoning-budget / think-leash limit is active
/// (`gufo-org/gufo` `32bb4fd`), ensuring `--bulk-copy` never overshoots a forced-`</think>`
/// transition mid-block and cleanly falls back to regular single-block verify once exhausted.
///
/// Because a bulk-copy chunk of length `k_bulk` can emit up to `k_bulk + 1` tokens (including the
/// bonus token), headroom is clamped so `remaining - (k_bulk + 1) >= thinking_answer_room` and
/// `k_bulk + 1 <= active_think_cap` whenever `in_thinking` is true.
#[inline]
pub fn clamp_glimmer_bulk_copy_budget_for_think_guard(
    raw_budget: usize,
    remaining: usize,
    in_thinking: bool,
    thinking_answer_room: usize,
    active_think_cap: Option<usize>,
) -> usize {
    if !in_thinking {
        return raw_budget;
    }
    let mut budget = raw_budget;
    if thinking_answer_room > 0 {
        let think_headroom = remaining.saturating_sub(thinking_answer_room.saturating_add(1));
        budget = budget.min(think_headroom);
    }
    if let Some(cap_rem) = active_think_cap {
        budget = budget.min(cap_rem.saturating_sub(1));
    }
    budget
}

/// Result of verifying one 8-row LM-head batch during `--bulk-copy` multi-row verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BulkCopyBatchVerdict {
    /// All rows in this batch matched their draft tokens; continue with the next batch.
    Continue,
    /// Verification terminated (either first mismatch or bonus token after all drafts matched).
    Done { n_accepted: usize, next_tok: u32 },
}

/// Verify one contiguous LM-head batch starting at `row_start` against `drafts` (`len = k_bulk`)
/// in greedy mode using precomputed GPU `argmax_batch`.
pub fn verify_bulk_copy_batch_greedy(
    drafts: &[u32],
    row_start: usize,
    argmax_batch: &[u32],
) -> BulkCopyBatchVerdict {
    for (r, &pred) in argmax_batch.iter().enumerate() {
        let global_row = row_start + r;
        if global_row < drafts.len() {
            if pred != drafts[global_row] {
                return BulkCopyBatchVerdict::Done {
                    n_accepted: global_row,
                    next_tok: pred,
                };
            }
        } else {
            return BulkCopyBatchVerdict::Done {
                n_accepted: drafts.len(),
                next_tok: pred,
            };
        }
    }
    BulkCopyBatchVerdict::Continue
}

/// Verify one contiguous LM-head batch starting at `row_start` against `drafts` (`len = k_bulk`)
/// using exact sampling (`params.is_greedy()` or lossless Leviathan-Chen rejection for one-hot copy).
pub fn verify_bulk_copy_batch_exact(
    drafts: &[u32],
    row_start: usize,
    batch_rows: usize,
    logits_batch: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> BulkCopyBatchVerdict {
    for r in 0..batch_rows {
        let global_row = row_start + r;
        let row = &logits_batch[r * vocab_stride..r * vocab_stride + valid_vocab];
        let pred = sample_from_logits(row, params, rng);
        if global_row < drafts.len() {
            if pred != drafts[global_row] {
                return BulkCopyBatchVerdict::Done {
                    n_accepted: global_row,
                    next_tok: pred,
                };
            }
        } else {
            return BulkCopyBatchVerdict::Done {
                n_accepted: drafts.len(),
                next_tok: pred,
            };
        }
    }
    BulkCopyBatchVerdict::Continue
}

/// Returns `true` when the final transformer layer (`layer_idx == num_layers - 1`) on a
/// non-final prefill chunk (`logits_mode == LogitsMode::None`) only needs to populate its
/// KV cache, allowing us to skip Q/Gate projections, Attention, `O_proj`, post-norms, and
/// the entire dense SwiGLU MLP with exact 0-ULP parity (provided no DFlash-2 tap reads its
/// output) (`#11820`).
#[inline]
pub fn can_skip_final_layer_post_kv(
    layer_idx: usize,
    num_layers: usize,
    logits_mode: LogitsMode,
    has_tap_out: bool,
    tap_layers: &[usize],
    tap_after: bool,
) -> bool {
    if layer_idx + 1 != num_layers || logits_mode != LogitsMode::None {
        return false;
    }
    if has_tap_out {
        let match_layer = if tap_after { layer_idx } else { layer_idx + 1 };
        if tap_layers.contains(&match_layer) {
            return false;
        }
    }
    true
}

/// Wave-aligned Split-K count for GQA 32Q/2KV attention, scaled strictly to active `eff_keys`
/// (never `max_seq`) and lifted up to `GLIMMER_MAX_ATTN_SPLITS` (`28`) at long context (`4K–32K`).
#[inline]
pub fn choose_glimmer_attn_splits(t_len: usize, eff_keys: usize) -> u32 {
    if t_len == 0 || t_len > GLIMMER_MAX_VERIFY_T || eff_keys < 512 {
        return 1;
    }
    let desired: usize = if t_len == 1 {
        if eff_keys >= 16_384 {
            28
        } else if eff_keys >= 8_192 {
            24
        } else if eff_keys >= 4_096 {
            16
        } else if eff_keys >= 2_048 {
            12
        } else {
            8
        }
    } else if t_len <= 4 {
        if eff_keys >= 8_192 {
            16
        } else if eff_keys >= 4_096 {
            8
        } else {
            4
        }
    } else if eff_keys >= 16_384 {
        16
    } else if eff_keys >= 4_096 {
        8
    } else {
        4
    };
    let n_tiles = eff_keys.div_ceil(16).max(1);
    desired.min(n_tiles).min(GLIMMER_MAX_ATTN_SPLITS).max(1) as u32
}

/// Wave-aligned `BK=8` Split-K count for multi-row (`R=2`) KV-sharing GQA=16 attention
/// (`glimmer_gqa_attn_gated_r2_p1`): pairs 2 query rows over one shared 4 KiB KV tile while
/// keeping M1 Pro+ cores saturated across `T = 2..16` (and using `splits = 1` for prefill `T > 16`).
#[inline]
pub fn choose_glimmer_r2_splits(t_len: usize, eff_keys: usize) -> u32 {
    if t_len < 2 || t_len > GLIMMER_MAX_VERIFY_T || eff_keys < 256 {
        return 1;
    }
    let desired: usize = if t_len <= 4 {
        if eff_keys >= 8_192 {
            16
        } else if eff_keys >= 2_048 {
            8
        } else if eff_keys >= 512 {
            4
        } else {
            2
        }
    } else if t_len <= 8 {
        if eff_keys >= 8_192 {
            12
        } else if eff_keys >= 2_048 {
            6
        } else if eff_keys >= 512 {
            4
        } else {
            2
        }
    } else if eff_keys >= 8_192 {
        8
    } else if eff_keys >= 2_048 {
        4
    } else if eff_keys >= 512 {
        2
    } else {
        1
    };
    let n_tiles = eff_keys.div_ceil(8).max(1);
    desired.min(n_tiles).min(GLIMMER_MAX_ATTN_SPLITS).max(1) as u32
}

/// Layer-aware Split-K count (`ember-engine` `71b71f27`): halves Split-K partitions (capped `<= 16`)
/// on Glimmer's 39 local SWA layers (`window > 0`) when `swa_half_splitk` is enabled, cutting
/// `part_o`/`part_m`/`part_l` DRAM traffic in half while leaving the 13 global layers untouched.
#[inline]
pub fn choose_glimmer_attn_splits_for_layer(
    t_len: usize,
    eff_keys: usize,
    is_swa: bool,
    swa_half_splitk: bool,
) -> u32 {
    let base = choose_glimmer_attn_splits(t_len, eff_keys);
    if is_swa && swa_half_splitk && base > 1 {
        (base / 2).min(16).max(1)
    } else {
        base
    }
}

/// Layer-aware `R=2` KV-sharing Split-K count (`ember-engine` `71b71f27`): halves Split-K partitions
/// (capped `<= 16`) on Glimmer's 39 local SWA layers (`window > 0`) when `swa_half_splitk` is enabled.
#[inline]
pub fn choose_glimmer_r2_splits_for_layer(
    t_len: usize,
    eff_keys: usize,
    is_swa: bool,
    swa_half_splitk: bool,
) -> u32 {
    let base = choose_glimmer_r2_splits(t_len, eff_keys);
    if is_swa && swa_half_splitk && base > 1 {
        (base / 2).min(16).max(1)
    } else {
        base
    }
}

/// Pure decision helper for `glimmer_gqa_attn_gated_r2_p1` dispatch (`GLIMMER_R2_KVSHARE`).
#[inline]
pub fn use_glimmer_r2_kvshare_with(
    enabled: bool,
    kv_quant: GlimmerKvQuant,
    num_q_heads: usize,
    num_kv_heads: usize,
    t_len: usize,
) -> bool {
    enabled
        && kv_quant == GlimmerKvQuant::Q8
        && t_len >= 2
        && num_kv_heads > 0
        && num_q_heads == num_kv_heads * 16
}

/// Returns `true` when multi-row (`R=2`) KV-sharing GQA=16 attention should be dispatched.
#[inline]
pub fn use_glimmer_r2_kvshare(
    kv_quant: GlimmerKvQuant,
    num_q_heads: usize,
    num_kv_heads: usize,
    t_len: usize,
) -> bool {
    use_glimmer_r2_kvshare_with(
        glimmer_r2_kvshare_enabled(),
        kv_quant,
        num_q_heads,
        num_kv_heads,
        t_len,
    )
}

/// Exact `BK=16`-aligned balanced Split-K range partition matching `glimmer_gqa_attn_gated_p1`:
/// distributes `n_tiles = ceil(n_keys / 16)` across `splits` as `base_tiles + (sp < extra_tiles)`.
pub fn partition_kv_splits_bk16(
    j_start: usize,
    n_keys: usize,
    splits: usize,
) -> Vec<(usize, usize)> {
    const BK: usize = 16;
    let splits = splits.max(1);
    let n_tiles = n_keys.div_ceil(BK);
    let base_tiles = n_tiles / splits;
    let extra_tiles = n_tiles % splits;
    let mut out = Vec::with_capacity(splits);
    for sp in 0..splits {
        let t_lo = sp * base_tiles + sp.min(extra_tiles);
        let t_hi = t_lo + base_tiles + usize::from(sp < extra_tiles);
        let k_lo = j_start + (t_lo * BK).min(n_keys);
        let k_hi = j_start + (t_hi * BK).min(n_keys);
        out.push((k_lo, k_hi));
    }
    out
}

/// Symmetric row-wise INT8 quantization (`1 B/elem` + `f32` absmax/127 scale) from an `f32`
/// `CandidateSelector` row (`orochi` v0.3.3). Returns `scale` (`0.0` for all-zero rows).
#[inline]
pub fn quantize_selector_row_f32_to_int8(src: &[f32], dst_q: &mut [i8]) -> f32 {
    let rank = src.len().min(dst_q.len());
    let mut absmax = 0.0f32;
    for &v in &src[..rank] {
        let a = v.abs();
        if a.is_finite() && a > absmax {
            absmax = a;
        }
    }
    if absmax <= 0.0 || !absmax.is_finite() {
        dst_q[..rank].fill(0);
        return 0.0;
    }
    let scale = absmax / 127.0;
    let inv_scale = 127.0 / absmax;
    for r in 0..rank {
        let v = src[r];
        dst_q[r] = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
    }
    scale
}

/// Symmetric row-wise INT8 quantization (`1 B/elem` + `f32` absmax/127 scale) directly from a
/// BF16 `CandidateSelector` row (`2 B/elem` -> `1 B/elem + f32 scale`, ~2x smaller cache footprint).
#[inline]
pub fn quantize_selector_row_bf16_to_int8(src_bf16: &[u16], dst_q: &mut [i8]) -> f32 {
    let rank = src_bf16.len().min(dst_q.len());
    let mut tmp = [0.0f32; SELECTOR_MAX_RANK];
    let mut absmax = 0.0f32;
    for r in 0..rank {
        let v = bf16_to_f32(src_bf16[r]);
        tmp[r] = v;
        let a = v.abs();
        if a.is_finite() && a > absmax {
            absmax = a;
        }
    }
    if absmax <= 0.0 || !absmax.is_finite() {
        dst_q[..rank].fill(0);
        return 0.0;
    }
    let scale = absmax / 127.0;
    let inv_scale = 127.0 / absmax;
    for r in 0..rank {
        let v = tmp[r];
        dst_q[r] = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
    }
    scale
}

/// 4-way unrolled FMA dot product between a pre-scaled FP32 query vector and a row-wise symmetric
/// INT8 cached `CandidateSelector` successor vector (`scale * sum_r scaled[r] * q[r]`).
#[inline]
pub fn selector_int8_dot_f32(scaled: &[f32], q: &[i8], scale: f32) -> f32 {
    let rank = scaled.len().min(q.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut r = 0usize;
    while r + 4 <= rank {
        acc0 = scaled[r].mul_add(q[r] as f32, acc0);
        acc1 = scaled[r + 1].mul_add(q[r + 1] as f32, acc1);
        acc2 = scaled[r + 2].mul_add(q[r + 2] as f32, acc2);
        acc3 = scaled[r + 3].mul_add(q[r + 3] as f32, acc3);
        r += 4;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    while r < rank {
        sum = scaled[r].mul_add(q[r] as f32, sum);
        r += 1;
    }
    sum * scale
}

fn lattice_walk_with_scores_core<FP, FS>(
    s_slots: usize,
    k_cands: usize,
    rank: usize,
    anchor_id: u32,
    cand_ids: &[u32],
    cand_logits: &[f32],
    h_proj_bf16: &[u16],
    mut load_pred_scaled: FP,
    mut dot_succ: FS,
) -> Result<(Vec<u32>, Vec<f32>)>
where
    FP: FnMut(u32, &[u16], &mut [f32]) -> Result<()>,
    FS: FnMut(u32, &[f32]) -> Result<f32>,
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
    let mut scaled = [0.0f32; SELECTOR_MAX_RANK];

    for s in 0..s_slots {
        let hp = &h_proj_bf16[s * rank..(s + 1) * rank];
        load_pred_scaled(pred_id, hp, &mut scaled[..rank])?;

        let slot_off = s * k_cands;
        let mut best_c = 0usize;
        let mut best_sc = f32::NEG_INFINITY;

        for c in 0..k_cands {
            let cid = cand_ids[slot_off + c];
            let bi = dot_succ(cid, &scaled[..rank])?;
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
    let mut pred_bf16 = [0u16; SELECTOR_MAX_RANK];
    let mut succ_bf16 = [0u16; SELECTOR_MAX_RANK];
    lattice_walk_with_scores_core(
        s_slots,
        k_cands,
        rank,
        anchor_id,
        cand_ids,
        cand_logits,
        h_proj_bf16,
        |pred_id, hp, scaled| {
            load_pred_bf16(pred_id, &mut pred_bf16[..rank])?;
            for r in 0..rank {
                let prod = bf16_to_f32(pred_bf16[r]) * bf16_to_f32(hp[r]);
                scaled[r] = bf16_to_f32(f32_to_bf16_rne(prod));
            }
            Ok(())
        },
        |cid, scaled| {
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
            Ok(bi)
        },
    )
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

    /// Length `L` of the primary highest-probability spine starting at root `0` in rows `0..L`.
    pub fn spine_len(&self) -> usize {
        if self.tokens.is_empty() {
            return 0;
        }
        let mut len = 1usize;
        while len < self.parents.len() && self.parents[len] == (len as i32) - 1 {
            len += 1;
        }
        len
    }

    /// Reorder tree nodes **likeliest-first**:
    /// - Rows `0..L` hold the primary highest-probability spine (`0 -> v1 -> ... -> v_{L-1}`,
    ///   with `parents[d] == d - 1`) so its K/V lands directly in place with zero compaction move
    ///   when the primary spine commits!
    /// - Rows `L..M` hold remaining off-spine nodes in topological order (`parents[i] < i`)
    ///   prioritized by descending cumulative reach probability `cum_probs`.
    pub fn reorder_likeliest_first(&mut self) {
        let m = self.tokens.len();
        if m <= 2 {
            return;
        }

        // 1. Trace primary highest-probability spine from root 0.
        let mut new_order = Vec::with_capacity(m);
        let mut placed = vec![false; m];
        new_order.push(0usize);
        placed[0] = true;
        let mut cur = 0usize;
        loop {
            let mut best_child: Option<usize> = None;
            for c in 0..m {
                if !placed[c] && self.parents[c] == (cur as i32) {
                    let better = match best_child {
                        None => true,
                        Some(bc) => {
                            self.cum_probs[c] > self.cum_probs[bc]
                                || (self.cum_probs[c] == self.cum_probs[bc] && c < bc)
                        }
                    };
                    if better {
                        best_child = Some(c);
                    }
                }
            }
            if let Some(child) = best_child {
                new_order.push(child);
                placed[child] = true;
                cur = child;
            } else {
                break;
            }
        }

        // 2. Append remaining off-spine nodes in priority-topological order (highest cum_p first).
        while new_order.len() < m {
            let mut best_rem: Option<usize> = None;
            for u in 1..m {
                if placed[u] {
                    continue;
                }
                let par = self.parents[u];
                if par >= 0 && (par as usize) < m && placed[par as usize] {
                    let better = match best_rem {
                        None => true,
                        Some(bu) => {
                            self.cum_probs[u] > self.cum_probs[bu]
                                || (self.cum_probs[u] == self.cum_probs[bu]
                                    && (self.depths[u] < self.depths[bu]
                                        || (self.depths[u] == self.depths[bu] && u < bu)))
                        }
                    };
                    if better {
                        best_rem = Some(u);
                    }
                }
            }
            let Some(next_u) = best_rem else {
                break;
            };
            new_order.push(next_u);
            placed[next_u] = true;
        }

        let mut old_to_new = vec![0usize; m];
        for (new_idx, &old_idx) in new_order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }

        let mut tokens = Vec::with_capacity(m);
        let mut parents = Vec::with_capacity(m);
        let mut depths = Vec::with_capacity(m);
        let mut cum_probs = Vec::with_capacity(m);
        let mut step_probs = Vec::with_capacity(m);
        for &old_idx in &new_order {
            tokens.push(self.tokens[old_idx]);
            let old_p = self.parents[old_idx];
            parents.push(if old_p < 0 {
                -1
            } else {
                old_to_new[old_p as usize] as i32
            });
            depths.push(self.depths[old_idx]);
            cum_probs.push(self.cum_probs[old_idx]);
            step_probs.push(self.step_probs[old_idx]);
        }
        self.tokens = tokens;
        self.parents = parents;
        self.depths = depths;
        self.cum_probs = cum_probs;
        self.step_probs = step_probs;
    }

    /// Keep the top-`m` highest-reach nodes (guaranteed connected subtree since `cum_p[child] <= cum_p[parent]`)
    /// and reorder the resulting `m`-node tree likeliest-first (primary spine in `0..L`).
    pub fn truncate_by_reach(&mut self, m: usize) {
        let cur_len = self.tokens.len();
        if m >= cur_len || m == 0 {
            if m == 0 {
                self.truncate(0);
            }
            return;
        }
        let mut order: Vec<usize> = (0..cur_len).collect();
        order[1..].sort_by(|&a, &b| {
            self.cum_probs[b]
                .total_cmp(&self.cum_probs[a])
                .then_with(|| self.depths[a].cmp(&self.depths[b]))
                .then_with(|| a.cmp(&b))
        });
        order.truncate(m);
        // Ensure valid topological order (parent before child) before remapping.
        order.sort_by(|&a, &b| self.depths[a].cmp(&self.depths[b]).then_with(|| a.cmp(&b)));

        let mut old_to_new = vec![usize::MAX; cur_len];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }

        let mut tokens = Vec::with_capacity(m);
        let mut parents = Vec::with_capacity(m);
        let mut depths = Vec::with_capacity(m);
        let mut cum_probs = Vec::with_capacity(m);
        let mut step_probs = Vec::with_capacity(m);
        for &old_idx in &order {
            tokens.push(self.tokens[old_idx]);
            let old_p = self.parents[old_idx];
            parents.push(if old_p < 0 {
                -1
            } else {
                old_to_new[old_p as usize] as i32
            });
            depths.push(self.depths[old_idx]);
            cum_probs.push(self.cum_probs[old_idx]);
            step_probs.push(self.step_probs[old_idx]);
        }
        self.tokens = tokens;
        self.parents = parents;
        self.depths = depths;
        self.cum_probs = cum_probs;
        self.step_probs = step_probs;
        self.reorder_likeliest_first();
    }

    pub fn spec(&self) -> GlimmerTreeSpec {
        GlimmerTreeSpec::from_parents_and_depths(&self.parents, &self.depths)
    }

    /// Find an existing child of `parent` carrying `tok`, if any.
    #[inline]
    pub fn has_child(&self, parent: usize, tok: u32) -> Option<usize> {
        let p = parent as i32;
        ((parent + 1)..self.tokens.len()).find(|&c| self.parents[c] == p && self.tokens[c] == tok)
    }

    /// Validate all structural invariants of a topologically-ordered draft tree:
    /// - Root `0` has `parent == -1`, `depth == 0`
    /// - Every node `i > 0` has `0 <= parents[i] < i` and `depths[i] == depths[parents[i]] + 1`
    /// - No duplicate sibling tokens under the same parent
    /// - `len <= GLIMMER_MAX_VERIFY_T` (16)
    pub fn validate_invariants(&self) -> Result<()> {
        let m = self.tokens.len();
        if m == 0 || m > GLIMMER_MAX_VERIFY_T {
            bail!("Invalid draft tree size {m} (expected 1..={GLIMMER_MAX_VERIFY_T})");
        }
        if self.parents.len() != m
            || self.depths.len() != m
            || self.cum_probs.len() != m
            || self.step_probs.len() != m
        {
            bail!("Draft tree parallel vector length mismatch");
        }
        if self.parents[0] != -1 || self.depths[0] != 0 {
            bail!(
                "Invalid draft tree root: parent={}, depth={}",
                self.parents[0],
                self.depths[0]
            );
        }
        for i in 1..m {
            let p = self.parents[i];
            if p < 0 || (p as usize) >= i {
                bail!("Topological violation at node {i}: parent={p}");
            }
            let expected_depth = self.depths[p as usize].saturating_add(1);
            if self.depths[i] != expected_depth {
                bail!(
                    "Depth mismatch at node {i}: got {}, expected {}",
                    self.depths[i],
                    expected_depth
                );
            }
            for j in 1..i {
                if self.parents[j] == p && self.tokens[j] == self.tokens[i] {
                    bail!(
                        "Duplicate sibling token {} under parent {p} at nodes {j} and {i}",
                        self.tokens[i]
                    );
                }
            }
        }
        Ok(())
    }

    /// Remove a single leaf node `rm_idx` (`> 0`) from the tree, remapping parent indices
    /// and returning the updated index of a tracked node `tracked`.
    fn remove_leaf(&mut self, rm_idx: usize, tracked: usize) -> usize {
        let m = self.tokens.len();
        debug_assert!(rm_idx > 0 && rm_idx < m);
        self.tokens.remove(rm_idx);
        self.parents.remove(rm_idx);
        self.depths.remove(rm_idx);
        self.cum_probs.remove(rm_idx);
        self.step_probs.remove(rm_idx);
        for p in &mut self.parents {
            if *p > (rm_idx as i32) {
                *p -= 1;
            }
        }
        if tracked > rm_idx {
            tracked - 1
        } else {
            tracked
        }
    }

    /// Prefix-merge a deterministic suffix proposal (e.g. from the SAM prompt-lookup drafter)
    /// into this draft tree within `max_nodes` (`<= 16`) and `max_depth`, deduplicating all
    /// shared prefix nodes for free and evicting at most `max_evict` lowest-reach off-path leaf
    /// nodes when the tree is already at capacity.
    ///
    /// Returns `(prefix_matched, nodes_added)`.
    pub fn merge_suffix_branch(
        &mut self,
        suffix: &[u32],
        max_nodes: usize,
        max_depth: usize,
        max_evict: usize,
        step_prob: f32,
    ) -> (usize, usize) {
        let max_nodes = max_nodes.clamp(1, GLIMMER_MAX_VERIFY_T);
        if self.tokens.is_empty() || suffix.is_empty() || max_nodes <= 1 || max_depth == 0 {
            return (0, 0);
        }

        // 1. Walk existing tree from root `0` to deduplicate any shared prefix for free.
        let mut attach = 0usize;
        let mut matched = 0usize;
        while matched < suffix.len() {
            let tok = suffix[matched];
            if let Some(child) = self.has_child(attach, tok) {
                attach = child;
                matched += 1;
            } else {
                break;
            }
        }

        let attach_depth = self.depths[attach] as usize;
        let rem_depth_room = max_depth.saturating_sub(attach_depth);
        let rem = &suffix[matched..suffix.len().min(matched + rem_depth_room)];
        if rem.is_empty() {
            return (matched, 0);
        }

        let free = max_nodes.saturating_sub(self.len());
        let target_add = rem.len().min(free + max_evict).min(max_nodes - 1);
        if target_add == 0 {
            return (matched, 0);
        }

        // 2. If `self.len() + target_add > max_nodes`, evict lowest-reach unprotected leaf nodes.
        let need_evict = (self.len() + target_add).saturating_sub(max_nodes);
        for _ in 0..need_evict {
            let m = self.len();
            let mut protected = vec![false; m];
            // Protect root, all depth-1 anchors (CandidateSelector primary + Unary rescue),
            // each depth-1 anchor's primary depth-2 continuation, and the ancestor chain of `attach`.
            protected[0] = true;
            for i in 1..m {
                if self.depths[i] <= 1 {
                    protected[i] = true;
                }
            }
            for anchor_idx in 1..m {
                if self.depths[anchor_idx] == 1 {
                    if let Some(best_c) = ((anchor_idx + 1)..m)
                        .filter(|&c| self.parents[c] == anchor_idx as i32)
                        .max_by(|&a, &b| self.cum_probs[a].total_cmp(&self.cum_probs[b]))
                    {
                        protected[best_c] = true;
                    }
                }
            }
            let mut anc = attach as i32;
            while anc >= 0 {
                protected[anc as usize] = true;
                anc = self.parents[anc as usize];
            }

            let mut has_children = vec![false; m];
            for i in 1..m {
                let p = self.parents[i];
                if p >= 0 && (p as usize) < m {
                    has_children[p as usize] = true;
                }
            }

            let mut victim: Option<usize> = None;
            for i in 1..m {
                if protected[i] || has_children[i] {
                    continue;
                }
                let worse = match victim {
                    None => true,
                    Some(v) => {
                        self.cum_probs[i] < self.cum_probs[v]
                            || (self.cum_probs[i] == self.cum_probs[v]
                                && (self.depths[i] > self.depths[v]
                                    || (self.depths[i] == self.depths[v] && i > v)))
                    }
                };
                if worse {
                    victim = Some(i);
                }
            }

            let Some(rm) = victim else {
                break;
            };
            attach = self.remove_leaf(rm, attach);
        }

        // 3. Append the diverging suffix chain under `attach` within remaining capacity.
        let avail = max_nodes.saturating_sub(self.len()).min(rem.len());
        let sp = step_prob.clamp(0.05, 0.95);
        let mut cur = attach;
        let mut added = 0usize;
        for &tok in &rem[..avail] {
            if let Some(existing) = self.has_child(cur, tok) {
                cur = existing;
                continue;
            }
            let next_depth = self.depths[cur].saturating_add(1);
            if (next_depth as usize) > max_depth {
                break;
            }
            let cum_p = self.cum_probs[cur] * sp;
            let new_idx = self.tokens.len();
            self.tokens.push(tok);
            self.parents.push(cur as i32);
            self.depths.push(next_depth);
            self.cum_probs.push(cum_p);
            self.step_probs.push(sp);
            cur = new_idx;
            added += 1;
        }

        if added > 0 {
            self.reorder_likeliest_first();
        }
        (matched, added)
    }
}

/// Pure CPU calibrated greedy-reach DFlash-2 draft-tree builder with likeliest-first spine
/// ordering, optional 2-stage lazy depth-7+8 evaluation (`rest_chance`), high-confidence linear
/// fast-path (`orochi` #2), CandidateSelector divergence unary-rescue branch, and optional SAM
/// suffix prefix-merging into the same `<= 16`-node verification tree.
#[allow(clippy::too_many_arguments)]
pub fn build_draft_tree_from_rows<FP, FS, FStage2>(
    cand_ids: &mut [u32],
    cand_logits: &mut [f32],
    h_proj_bf16: &mut [u16],
    rank: usize,
    anchor_id: u32,
    tree_temp: f32,
    max_depth: usize,
    max_nodes: usize,
    lazy_stage1_depth: usize,
    rest_chance: f32,
    load_pred_bf16: FP,
    load_succ_bf16: FS,
    score_stage2: FStage2,
) -> Result<(GlimmerDraftTree, bool)>
where
    FP: FnMut(u32, &mut [u16]) -> Result<()>,
    FS: FnMut(u32, &mut [u16]) -> Result<()>,
    FStage2: FnMut(&mut [u32], &mut [f32], &mut [u16]) -> Result<()>,
{
    build_unified_draft_tree_from_rows(
        cand_ids,
        cand_logits,
        h_proj_bf16,
        rank,
        anchor_id,
        tree_temp,
        max_depth,
        max_nodes,
        lazy_stage1_depth,
        rest_chance,
        None,
        load_pred_bf16,
        load_succ_bf16,
        score_stage2,
    )
}

/// Unified adaptive 16-node DFlash-2 + Unary Rescue + SAM Merged Verification Tree builder
/// (`orochi` #2):
/// - **High confidence** (early top-1 vs top-2 margins `> 4.0` AND `unary[0] == sel[0]`):
///   pure depth-15 linear chain with zero fork overhead.
/// - **CandidateSelector divergence** (`unary[0] != sel[0]`):
///   immediately injects a DFlash-2 unary argmax rescue branch (`unary[0]` + continuation)
///   under root `0` alongside the CandidateSelector chain.
/// - **SAM suffix merge** (`sam_suffix: Some(tokens)`):
///   prefix-merges the SAM suffix proposal into the same `<= 16`-node tree (deduplicating shared
///   prefix nodes) so DFlash-2 + unary rescue + SAM suffix verify in ONE target forward pass!
/// - Reorders likeliest-first so primary spine occupies rows `0..L` with zero KV compaction move.
#[allow(clippy::too_many_arguments)]
pub fn build_unified_draft_tree_from_rows<FP, FS, FStage2>(
    cand_ids: &mut [u32],
    cand_logits: &mut [f32],
    h_proj_bf16: &mut [u16],
    rank: usize,
    anchor_id: u32,
    tree_temp: f32,
    max_depth: usize,
    max_nodes: usize,
    lazy_stage1_depth: usize,
    rest_chance: f32,
    sam_suffix: Option<&[u32]>,
    mut load_pred_bf16: FP,
    mut load_succ_bf16: FS,
    score_stage2: FStage2,
) -> Result<(GlimmerDraftTree, bool)>
where
    FP: FnMut(u32, &mut [u16]) -> Result<()>,
    FS: FnMut(u32, &mut [u16]) -> Result<()>,
    FStage2: FnMut(&mut [u32], &mut [f32], &mut [u16]) -> Result<()>,
{
    let mut pred_row = [0u16; SELECTOR_MAX_RANK];
    let mut succ_row = [0u16; SELECTOR_MAX_RANK];
    build_unified_draft_tree_core(
        cand_ids,
        cand_logits,
        h_proj_bf16,
        rank,
        anchor_id,
        tree_temp,
        max_depth,
        max_nodes,
        lazy_stage1_depth,
        rest_chance,
        sam_suffix,
        |node_tok, hp, scaled| {
            load_pred_bf16(node_tok, &mut pred_row[..rank])?;
            for r in 0..rank {
                let prod = bf16_to_f32(pred_row[r]) * bf16_to_f32(hp[r]);
                scaled[r] = bf16_to_f32(f32_to_bf16_rne(prod));
            }
            Ok(())
        },
        |cid, scaled| {
            load_succ_bf16(cid, &mut succ_row[..rank])?;
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut r = 0usize;
            while r + 4 <= rank {
                acc0 = scaled[r].mul_add(bf16_to_f32(succ_row[r]), acc0);
                acc1 = scaled[r + 1].mul_add(bf16_to_f32(succ_row[r + 1]), acc1);
                acc2 = scaled[r + 2].mul_add(bf16_to_f32(succ_row[r + 2]), acc2);
                acc3 = scaled[r + 3].mul_add(bf16_to_f32(succ_row[r + 3]), acc3);
                r += 4;
            }
            let mut dot = (acc0 + acc1) + (acc2 + acc3);
            while r < rank {
                dot = scaled[r].mul_add(bf16_to_f32(succ_row[r]), dot);
                r += 1;
            }
            Ok(dot)
        },
        score_stage2,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_unified_draft_tree_core<FP, FS, FStage2>(
    cand_ids: &mut [u32],
    cand_logits: &mut [f32],
    h_proj_bf16: &mut [u16],
    rank: usize,
    anchor_id: u32,
    tree_temp: f32,
    max_depth: usize,
    max_nodes: usize,
    lazy_stage1_depth: usize,
    rest_chance: f32,
    sam_suffix: Option<&[u32]>,
    mut load_pred_scaled: FP,
    mut dot_succ: FS,
    mut score_stage2: FStage2,
) -> Result<(GlimmerDraftTree, bool)>
where
    FP: FnMut(u32, &[u16], &mut [f32]) -> Result<()>,
    FS: FnMut(u32, &[f32]) -> Result<f32>,
    FStage2: FnMut(&mut [u32], &mut [f32], &mut [u16]) -> Result<()>,
{
    if rank == 0 || rank > SELECTOR_MAX_RANK {
        bail!("Unsupported selector rank {rank}");
    }
    let max_nodes = max_nodes.clamp(1, GLIMMER_MAX_VERIFY_T);
    let max_depth = max_depth.min(GLIMMER_DFLASH_NUM_PROPOSALS);
    let inv_temp = 1.0f32
        / if tree_temp.is_finite() && tree_temp > 0.0 {
            tree_temp.max(1e-3)
        } else {
            GLIMMER_DEFAULT_TREE_TEMP
        };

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
        return Ok((tree, false));
    }

    let mut scaled = [0.0f32; SELECTOR_MAX_RANK];

    #[derive(Clone, Copy)]
    struct FrontierItem {
        cum_p: f32,
        step_p: f32,
        parent: u8,
        depth: u8,
        tok: u32,
        cand_rank: u8,
    }
    struct ExpandSummary {
        top1_tok: Option<u32>,
        top1_step_p: f32,
        top1_margin: f32,
        unary_tok: Option<u32>,
        unary_p: f32,
    }

    let mut frontier: Vec<FrontierItem> = Vec::with_capacity(max_nodes * GLIMMER_DFLASH_TOPK);

    let mut stage2_scored = lazy_stage1_depth >= max_depth;
    let mut stage2_declined = false;

    let mut expand_node = |node_idx: usize,
                           node_tok: u32,
                           node_depth: usize,
                           node_cum_p: f32,
                           cand_ids_s: &[u32],
                           cand_logits_s: &[f32],
                           h_proj_s: &[u16],
                           frontier: &mut Vec<FrontierItem>|
     -> Result<ExpandSummary> {
        let empty = ExpandSummary {
            top1_tok: None,
            top1_step_p: 0.0,
            top1_margin: 0.0,
            unary_tok: None,
            unary_p: 0.0,
        };
        if node_depth >= max_depth {
            return Ok(empty);
        }
        let s = node_depth;
        if (s + 1) * GLIMMER_DFLASH_TOPK > cand_ids_s.len()
            || (s + 1) * GLIMMER_DFLASH_TOPK > cand_logits_s.len()
            || (s + 1) * rank > h_proj_s.len()
        {
            return Ok(empty);
        }

        let hp = &h_proj_s[s * rank..(s + 1) * rank];
        load_pred_scaled(node_tok, hp, &mut scaled[..rank])?;

        let c_base = s * GLIMMER_DFLASH_TOPK;
        let mut raw_scores = [f32::NEG_INFINITY; GLIMMER_DFLASH_TOPK];
        let mut cal_scores = [f32::NEG_INFINITY; GLIMMER_DFLASH_TOPK];
        let mut max_sc = f32::NEG_INFINITY;
        let mut max_unary_l = f32::NEG_INFINITY;
        let mut unary_best_c = None;
        for c in 0..GLIMMER_DFLASH_TOPK {
            let ul = cand_logits_s[c_base + c];
            if ul.is_finite() && ul > max_unary_l {
                max_unary_l = ul;
                unary_best_c = Some(c);
            }
            let cid = cand_ids_s[c_base + c];
            let dot = dot_succ(cid, &scaled[..rank])?;
            let raw = ul + dot;
            raw_scores[c] = raw;
            let cal = if raw.is_finite() {
                raw * inv_temp
            } else {
                f32::NEG_INFINITY
            };
            cal_scores[c] = cal;
            if cal > max_sc {
                max_sc = cal;
            }
        }
        if !max_sc.is_finite() {
            return Ok(empty);
        }

        // Compute unary argmax token & its softmax probability for CandidateSelector divergence rescue.
        let (unary_tok, unary_p) = if let Some(uc) = unary_best_c {
            let mut u_sum = 0.0f64;
            for c in 0..GLIMMER_DFLASH_TOPK {
                let ul = cand_logits_s[c_base + c];
                if ul.is_finite() {
                    u_sum += (((ul - max_unary_l) * inv_temp) as f64).exp();
                }
            }
            let p_u = if u_sum > 0.0 && u_sum.is_finite() {
                (1.0 / u_sum).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            (Some(cand_ids_s[c_base + uc]), p_u)
        } else {
            (None, 0.0)
        };

        let mut probs = [0.0f32; GLIMMER_DFLASH_TOPK];
        let mut sum = 0.0f64;
        for c in 0..GLIMMER_DFLASH_TOPK {
            if cal_scores[c].is_finite() {
                let e = ((cal_scores[c] - max_sc) as f64).exp();
                probs[c] = e as f32;
                sum += e;
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Ok(empty);
        }
        let inv = (1.0 / sum) as f32;
        for p in &mut probs {
            *p *= inv;
        }

        let mut order: [usize; GLIMMER_DFLASH_TOPK] = core::array::from_fn(|i| i);
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
        let mut seen_toks = [u32::MAX; GLIMMER_DFLASH_TOPK];
        let mut n_seen = 0usize;
        let mut top1_tok = None;
        let mut top1_step_p = 0.0f32;
        let mut top1_raw = f32::NEG_INFINITY;
        let mut top2_raw = f32::NEG_INFINITY;
        for (rank_i, &c) in order.iter().enumerate() {
            let p = probs[c];
            if p <= 0.0 || !p.is_finite() {
                break;
            }
            let tok = cand_ids_s[c_base + c];
            if seen_toks[..n_seen].contains(&tok) {
                continue;
            }
            seen_toks[n_seen] = tok;
            if n_seen == 0 {
                top1_tok = Some(tok);
                top1_step_p = p;
                top1_raw = raw_scores[c];
            } else if n_seen == 1 {
                top2_raw = raw_scores[c];
            }
            n_seen += 1;
            frontier.push(FrontierItem {
                cum_p: node_cum_p * p,
                step_p: p,
                parent: node_idx as u8,
                depth: (node_depth + 1) as u8,
                tok,
                cand_rank: rank_i as u8,
            });
            if n_seen >= max_nodes {
                break;
            }
        }
        let top1_margin = if top1_raw.is_finite() {
            if top2_raw.is_finite() {
                top1_raw - top2_raw
            } else {
                f32::INFINITY
            }
        } else {
            0.0
        };
        Ok(ExpandSummary {
            top1_tok,
            top1_step_p,
            top1_margin,
            unary_tok,
            unary_p,
        })
    };

    let root_summary = expand_node(
        0,
        anchor_id,
        0,
        1.0,
        cand_ids,
        cand_logits,
        h_proj_bf16,
        &mut frontier,
    )?;

    let mut ran_stage2 = false;

    // Regime 1 (High Confidence, `orochi` #2):
    // When `unary[0] == sel[0]` AND early top-1 vs top-2 margins all exceed `4.0`,
    // collapse directly to a pure depth-15 linear chain with zero fork overhead!
    let mut linear_fast_path_done = false;
    if let (Some(sel0), Some(unary0)) = (root_summary.top1_tok, root_summary.unary_tok)
        && unary0 == sel0
        && root_summary.top1_margin > GLIMMER_HIGH_CONF_MARGIN
    {
        let early_check = max_depth.min(3).min(max_nodes - 1);
        let mut all_early_high = true;
        let mut cur_node = 0usize;
        for step in 0..early_check {
            if tree.len() >= max_nodes {
                break;
            }
            let Some(pos) = frontier
                .iter()
                .enumerate()
                .filter(|(_, f)| f.parent == (cur_node as u8))
                .max_by(|(_, a), (_, b)| {
                    a.cum_p
                        .total_cmp(&b.cum_p)
                        .then_with(|| b.cand_rank.cmp(&a.cand_rank))
                })
                .map(|(idx, _)| idx)
            else {
                all_early_high = false;
                break;
            };
            let item = frontier.swap_remove(pos);
            let new_idx = tree.len();
            tree.tokens.push(item.tok);
            tree.parents.push(item.parent as i32);
            tree.depths.push(item.depth);
            tree.cum_probs.push(item.cum_p);
            tree.step_probs.push(item.step_p);
            cur_node = new_idx;

            let depth = item.depth as usize;
            if tree.len() < max_nodes && depth < max_depth {
                if depth >= lazy_stage1_depth && !stage2_scored {
                    if !stage2_declined && (rest_chance <= 0.0 || item.cum_p >= rest_chance) {
                        score_stage2(cand_ids, cand_logits, h_proj_bf16)?;
                        stage2_scored = true;
                        ran_stage2 = true;
                    } else {
                        stage2_declined = true;
                        continue;
                    }
                }
                let next_sum = expand_node(
                    new_idx,
                    item.tok,
                    depth,
                    item.cum_p,
                    cand_ids,
                    cand_logits,
                    h_proj_bf16,
                    &mut frontier,
                )?;
                if step + 1 < early_check && next_sum.top1_margin <= GLIMMER_HIGH_CONF_MARGIN {
                    all_early_high = false;
                    break;
                }
            }
        }

        if all_early_high {
            // Continue pure linear chain along top-1 child of `cur_node` (zero forks!).
            while tree.len() < max_nodes && (tree.depths[cur_node] as usize) < max_depth {
                let Some(pos) = frontier
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.parent == (cur_node as u8))
                    .max_by(|(_, a), (_, b)| {
                        a.cum_p
                            .total_cmp(&b.cum_p)
                            .then_with(|| b.cand_rank.cmp(&a.cand_rank))
                    })
                    .map(|(idx, _)| idx)
                else {
                    break;
                };
                let item = frontier.swap_remove(pos);
                let new_idx = tree.len();
                tree.tokens.push(item.tok);
                tree.parents.push(item.parent as i32);
                tree.depths.push(item.depth);
                tree.cum_probs.push(item.cum_p);
                tree.step_probs.push(item.step_p);
                cur_node = new_idx;

                let depth = item.depth as usize;
                if tree.len() < max_nodes && depth < max_depth {
                    if depth >= lazy_stage1_depth && !stage2_scored {
                        if !stage2_declined && (rest_chance <= 0.0 || item.cum_p >= rest_chance) {
                            score_stage2(cand_ids, cand_logits, h_proj_bf16)?;
                            stage2_scored = true;
                            ran_stage2 = true;
                        } else {
                            stage2_declined = true;
                            break;
                        }
                    }
                    let _ = expand_node(
                        new_idx,
                        item.tok,
                        depth,
                        item.cum_p,
                        cand_ids,
                        cand_logits,
                        h_proj_bf16,
                        &mut frontier,
                    )?;
                }
            }
            linear_fast_path_done = true;
        }
    }

    // Regime 2 (CandidateSelector Divergence -> Unary Argmax Rescue Branch, `orochi` #2):
    // When `unary[0] != sel[0]`, immediately place `sel[0]` and inject a guaranteed DFlash-2
    // unary argmax rescue branch (`unary[0]` + depth-2 continuation) under root `0`!
    if !linear_fast_path_done
        && max_nodes >= 3
        && let (Some(sel0), Some(unary0)) = (root_summary.top1_tok, root_summary.unary_tok)
        && unary0 != sel0
    {
        // 2a. Commit CandidateSelector top-1 (`sel0`) under root `0`.
        if let Some(sel_pos) = frontier
            .iter()
            .position(|f| f.parent == 0 && f.tok == sel0)
        {
            let sel_item = frontier.swap_remove(sel_pos);
            let sel_idx = tree.len();
            tree.tokens.push(sel_item.tok);
            tree.parents.push(0);
            tree.depths.push(1);
            tree.cum_probs.push(sel_item.cum_p);
            tree.step_probs.push(sel_item.step_p);
            if tree.len() < max_nodes && 1 < max_depth {
                let _ = expand_node(
                    sel_idx,
                    sel_item.tok,
                    1,
                    sel_item.cum_p,
                    cand_ids,
                    cand_logits,
                    h_proj_bf16,
                    &mut frontier,
                )?;
            }
        }

        // 2b. Immediately inject `unary0` under root `0` (deduplicating from frontier).
        if tree.len() < max_nodes && tree.has_child(0, unary0).is_none() {
            let mut existing_sel_p = 0.0f32;
            if let Some(u_pos) = frontier
                .iter()
                .position(|f| f.parent == 0 && f.tok == unary0)
            {
                existing_sel_p = frontier.swap_remove(u_pos).step_p;
            }
            // Keep primary spine (`sel0`) ranked first while giving `unary0` realistic rescue reach.
            let upper = (root_summary.top1_step_p * 0.99).clamp(0.10, 0.85);
            let rescue_step_p = existing_sel_p
                .max(root_summary.unary_p * 0.5)
                .clamp(0.10, upper);
            let rescue_idx = tree.len();
            tree.tokens.push(unary0);
            tree.parents.push(0);
            tree.depths.push(1);
            tree.cum_probs.push(rescue_step_p);
            tree.step_probs.push(rescue_step_p);

            if tree.len() < max_nodes && 1 < max_depth {
                let _ = expand_node(
                    rescue_idx,
                    unary0,
                    1,
                    rescue_step_p,
                    cand_ids,
                    cand_logits,
                    h_proj_bf16,
                    &mut frontier,
                )?;
                // 2c. Guarantee at least one continuation token under the unary rescue branch
                // when budget allows (`max_nodes >= 4`), so rescue covers `unary[0] -> cont[1]`.
                if tree.len() < max_nodes
                    && max_nodes >= 4
                    && let Some(cont_pos) = frontier
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| f.parent == (rescue_idx as u8))
                        .max_by(|(_, a), (_, b)| {
                            a.cum_p
                                .total_cmp(&b.cum_p)
                                .then_with(|| b.cand_rank.cmp(&a.cand_rank))
                        })
                        .map(|(idx, _)| idx)
                {
                    let cont = frontier.swap_remove(cont_pos);
                    if tree.has_child(rescue_idx, cont.tok).is_none() {
                        let cont_idx = tree.len();
                        tree.tokens.push(cont.tok);
                        tree.parents.push(rescue_idx as i32);
                        tree.depths.push(cont.depth);
                        tree.cum_probs.push(cont.cum_p);
                        tree.step_probs.push(cont.step_p);
                        let depth = cont.depth as usize;
                        if tree.len() < max_nodes && depth < max_depth {
                            let _ = expand_node(
                                cont_idx,
                                cont.tok,
                                depth,
                                cont.cum_p,
                                cand_ids,
                                cand_logits,
                                h_proj_bf16,
                                &mut frontier,
                            )?;
                        }
                    }
                }
            }
        }
    }

    // Standard calibrated greedy-reach best-first expansion for remaining node budget.
    if !linear_fast_path_done {
        while tree.len() < max_nodes && !frontier.is_empty() {
            let mut best_idx = 0usize;
            for i in 1..frontier.len() {
                let a = &frontier[i];
                let b = &frontier[best_idx];
                let better = a.cum_p > b.cum_p
                    || (a.cum_p == b.cum_p
                        && (a.depth < b.depth
                            || (a.depth == b.depth
                                && (a.parent < b.parent
                                    || (a.parent == b.parent && a.cand_rank < b.cand_rank)))));
                if better {
                    best_idx = i;
                }
            }
            let item = frontier.swap_remove(best_idx);
            if tree.has_child(item.parent as usize, item.tok).is_some() {
                continue;
            }
            let new_idx = tree.len();
            tree.tokens.push(item.tok);
            tree.parents.push(item.parent as i32);
            tree.depths.push(item.depth);
            tree.cum_probs.push(item.cum_p);
            tree.step_probs.push(item.step_p);

            let depth = item.depth as usize;
            if tree.len() < max_nodes && depth < max_depth {
                if depth >= lazy_stage1_depth && !stage2_scored {
                    if !stage2_declined && (rest_chance <= 0.0 || item.cum_p >= rest_chance) {
                        score_stage2(cand_ids, cand_logits, h_proj_bf16)?;
                        stage2_scored = true;
                        ran_stage2 = true;
                    } else {
                        stage2_declined = true;
                        continue;
                    }
                }
                let _ = expand_node(
                    new_idx,
                    item.tok,
                    depth,
                    item.cum_p,
                    cand_ids,
                    cand_logits,
                    h_proj_bf16,
                    &mut frontier,
                )?;
            }
        }
    }

    tree.reorder_likeliest_first();

    // Regime 3 (SAM Suffix Merge, `orochi` #2):
    // Prefix-merge valid SAM suffix proposals into the same `<= 16`-node tree (deduplicating
    // shared prefix nodes) so DFlash-2 + Unary Rescue + SAM verify in ONE target forward pass!
    if let Some(sam) = sam_suffix
        && !sam.is_empty()
        && max_nodes >= 3
    {
        let max_evict = (max_nodes / 3).clamp(2, 5);
        let _ = tree.merge_suffix_branch(sam, max_nodes, max_depth, max_evict, 0.72);
    }

    Ok((tree, ran_stage2))
}

/// Build an 8-node (`1` anchor + up to `7` drafted nodes) speculative verification tree using
/// AtomicBot's `MUSETR01` neural tree selector on DFlash-2 unary logits alone (when no pairwise
/// `CandidateSelector` is present), reordered likeliest-first for zero-copy KV compaction.
pub fn build_neural_draft_tree_unary(
    neural: &MuseNeuralTreeSelector,
    cand_ids: &[u32],
    cand_logits: &[f32],
    anchor_id: u32,
    history: &[u32],
    max_depth: usize,
    max_nodes: usize,
) -> Result<GlimmerDraftTree> {
    let selected = neural.select_tree(
        anchor_id,
        cand_ids,
        cand_logits,
        history,
        max_depth,
        max_nodes,
        |_depth, _parent_tok, _cids, edge_out| {
            edge_out.fill(0.0);
            Ok(())
        },
    )?;
    let mut tree = GlimmerDraftTree {
        tokens: selected.tokens,
        parents: selected.parents,
        depths: selected.depths,
        cum_probs: selected.cum_probs,
        step_probs: selected.step_probs,
    };
    tree.reorder_likeliest_first();
    Ok(tree)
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

/// Exact lossless sampled (`temperature > 0`) verification over an arbitrary topologically-ordered
/// deterministic draft tree (`parents[i] < i`, distinct sibling tokens per parent).
///
/// Proof of 100% exactness: the draft tree topology depends solely on drafter logits (independent
/// of the verification RNG stream). At each visited node `u` starting from root `0`, we draw
/// `tok ~ p(. | u)` directly from the exact target distribution `target_logits_all[u]` via
/// [`sample_from_logits`]. If `tok` equals `tree_tokens[c]` for any child `c` of `u`, we accept
/// `c`, append `c` to `win_path`, and advance to `c`; otherwise we emit `tok` as the exact
/// bonus/correction token and stop. Every emitted token follows the exact target distribution
/// (`0.000` KLD, zero rejection-ratio rounding), with `P(accept child c | u) = p(c.token | u)`.
///
/// Returns `(emitted_tokens, win_path_nodes)` where `win_path_nodes` starts at root `0` (strictly
/// ascending, length `keep = n_acc + 1`) and `emitted_tokens` has length `keep`.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_verify_tree_speculative_exact(
    tree_tokens: &[u32],
    tree_parents: &[i32],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (Vec<u32>, Vec<u8>) {
    let m = tree_tokens.len().min(tree_parents.len());
    if m == 0 || vocab_stride == 0 || valid_vocab == 0 || target_logits_all.len() < valid_vocab {
        return (Vec::new(), Vec::new());
    }
    let mut emitted = Vec::with_capacity(m);
    let mut win_path = Vec::with_capacity(m);
    let mut cur = 0usize;
    win_path.push(0u8);
    loop {
        let row_start = cur * vocab_stride;
        if row_start + valid_vocab > target_logits_all.len() {
            break;
        }
        let row = &target_logits_all[row_start..row_start + valid_vocab];
        let tok = sample_from_logits(row, params, rng);
        emitted.push(tok);

        let mut next_child = None;
        for c in (cur + 1)..m {
            if tree_parents[c] == (cur as i32) && tree_tokens[c] == tok {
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
    let total = tree.len();
    let mut cal_cum = vec![1.0f64; total];
    for i in 1..total {
        let par = tree.parents[i].max(0) as usize;
        let p_edge = (tree.step_probs[i] as f64 * cal).clamp(0.01, 0.99);
        cal_cum[i] = cal_cum[par] * p_edge;
    }

    // Evaluate prefixes in descending calibrated reach order so likeliest-first spine layout
    // never hides high-reach shallow branches when choosing the optimal budget `m* <= cap`.
    let mut reach_order: Vec<usize> = (0..total).collect();
    reach_order[1..].sort_by(|&a, &b| {
        cal_cum[b]
            .total_cmp(&cal_cum[a])
            .then_with(|| tree.depths[a].cmp(&tree.depths[b]))
            .then_with(|| a.cmp(&b))
    });

    let mut best_m = 2usize;
    let mut best_tps = f64::NEG_INFINITY;
    let mut best_emit = 1.0f64;
    let mut exp_emit = 1.0f64;

    for m in 2..=cap {
        let idx = reach_order[m - 1];
        exp_emit += cal_cum[idx];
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
        for &idx in &reach_order[1..best_m] {
            if tree.depths[idx] == 1 {
                depth1_sum += cal_cum[idx];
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

    /// Upper-bound no-win probe suppression guard (`oxinfer` `ebcf727c`):
    /// returns `false` when even 100% speculative acceptance (`m` emitted tokens) cannot beat
    /// standalone `T=1` throughput for any `m in 2..=(1 + max_k).min(16)` given current measured
    /// `(t1_ms, t_prop_ms, t_ver_ms, t_app_ms)` — preventing wasted draft probes (e.g. near end of
    /// generation when `max_k == 1` or when proposal latency spikes).
    #[inline]
    pub fn can_dflash_possibly_win(&self, max_k: usize) -> bool {
        if max_k == 0 {
            return false;
        }
        if self.is_streamed {
            return true;
        }
        let max_m = (1 + max_k).min(GLIMMER_MAX_VERIFY_T);
        let standalone_per_ms = 1.0 / self.t1_ms.max(1e-6);
        for m in 2..=max_m {
            let cyc_ms = (self.t_prop_ms + self.t_ver_ms(m) + self.t_app_ms).max(1e-6);
            if (m as f64) / cyc_ms > standalone_per_ms * 1.02 {
                return true;
            }
        }
        false
    }

    /// Returns `true` if a DFlash-2 draft probe should be skipped in favor of direct standalone `T=1`.
    #[inline]
    pub fn should_suppress_probe(&self, max_k: usize) -> bool {
        !self.is_streamed && (self.skip_draft_remaining > 0 || !self.can_dflash_possibly_win(max_k))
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
            // Skip drafting for 4 -> 8 -> 12 -> 16 standalone T=1 steps (capturing taps in batch)
            // before re-probing DFlash so hard prose stays near full T=1 speed!
            self.skip_draft_remaining = (self.low_acc_streak * 4).min(16);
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

/// FuseSpec Appendix D.1 online latency-calibrated Dynamic Programming verify-width selector
/// (`GLIMMER_DP_BUDGET=1`).
///
/// Maintains an EWMA of measured target verify latency `T(w)` bucketed across Muse Glimmer's
/// 4 real Apple Silicon Metal kernel tiers:
/// - Tier 0 (`w = 1`): standalone `t1`
/// - Tier 1 (`w = 2..4`): register-unrolled `t24`
/// - Tier 2 (`w = 5..8`): `smallb_b8`
/// - Tier 3 (`w = 9..16`): 16-row `smallb` MMA
///
/// Given per-position acceptance confidences `d_1..d_k`, computes
/// `E[accept(1..w)] = 1 + sum_{j=1}^{w-1} prod_{i=1}^{j} d_i` (and its exact tree reach
/// generalization for branching trees) and chooses `w* = argmax_w (E[accept(1..w)] / T(w))`.
#[derive(Debug, Clone)]
pub struct GlimmerDpBudgetSelector {
    pub is_streamed: bool,
    /// EWMA verify latency (ms) per tier: `[w=1, w=2..4, w=5..8, w=9..16]`.
    pub tier_ms: [f64; 4],
    /// Whether each tier has observed at least one live hardware measurement.
    pub tier_seen: [bool; 4],
    /// EWMA draft proposal latency (ms) amortized across the verified round (`T_total(w) = t_draft_ms + T_ver(w)`).
    pub t_draft_ms: f64,
    pub draft_seen: bool,
    /// EWMA smoothing factor in `(0, 1]` (default `0.25`).
    pub alpha: f64,
    init_ratios: [f64; 4],
}

impl GlimmerDpBudgetSelector {
    pub fn new(is_streamed: bool) -> Self {
        let (base_ms, init_ratios, init_draft_ms) = if is_streamed {
            (1200.0, [1.0, 1.01, 1.02, 1.05], 75.0)
        } else {
            // Realistic Apple Silicon resident tier ratios (`T=1`, `T=2..4`, `T=5..8`, `T=9..16`)
            (120.0, [1.0, 2.15, 2.90, 3.65], 60.0)
        };
        Self {
            is_streamed,
            tier_ms: [
                base_ms * init_ratios[0],
                base_ms * init_ratios[1],
                base_ms * init_ratios[2],
                base_ms * init_ratios[3],
            ],
            tier_seen: [false; 4],
            t_draft_ms: init_draft_ms,
            draft_seen: false,
            alpha: 0.25,
            init_ratios,
        }
    }

    /// Update live draft proposal latency EWMA (`t_draft_ms`), ignoring non-finite or outlier values.
    pub fn observe_draft_latency(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 || ms > 5_000.0 {
            return;
        }
        let a = self.alpha.clamp(0.01, 1.0);
        if !self.draft_seen {
            self.t_draft_ms = ms;
            self.draft_seen = true;
        } else {
            self.t_draft_ms = (1.0 - a) * self.t_draft_ms + a * ms;
        }
    }

    /// Total round latency `T_draft + T_ver(w)` (ms) for verify width `w`.
    #[inline]
    pub fn round_latency_ms(&self, width: usize) -> f64 {
        let draft = if self.t_draft_ms.is_finite() && self.t_draft_ms >= 0.0 {
            self.t_draft_ms
        } else {
            0.0
        };
        draft + self.latency_ms(width)
    }

    /// Map verify width `w in 1..=16` to its Apple Silicon Metal latency tier bucket `0..=3`.
    #[inline]
    pub fn tier_index(width: usize) -> usize {
        match width {
            0 | 1 => 0,
            2..=4 => 1,
            5..=8 => 2,
            _ => 3,
        }
    }

    /// Predicted verify latency `T(w)` in milliseconds (strictly positive, finite, and
    /// monotonically non-decreasing across tiers `1 <= w1 <= w2 <= 16`).
    #[inline]
    pub fn latency_ms(&self, width: usize) -> f64 {
        let t0 = if self.tier_ms[0].is_finite() && self.tier_ms[0] > 0.0 {
            self.tier_ms[0].max(1e-3)
        } else {
            1.0
        };
        let t1 = if self.tier_ms[1].is_finite() {
            self.tier_ms[1].max(t0)
        } else {
            t0
        };
        let t2 = if self.tier_ms[2].is_finite() {
            self.tier_ms[2].max(t1)
        } else {
            t1
        };
        let t3 = if self.tier_ms[3].is_finite() {
            self.tier_ms[3].max(t2)
        } else {
            t2
        };
        match Self::tier_index(width) {
            0 => t0,
            1 => t1,
            2 => t2,
            _ => t3,
        }
    }

    /// Update live verify latency EWMA for the tier containing `width`.
    /// Ignores non-finite, non-positive, or outlier (`> 60_000 ms`) readings.
    /// On the first observation of any tier, rescales unmeasured tiers proportionally to
    /// `init_ratios` so calibration adapts immediately across `Ora-2.5bpw` / `Q4_K` / chips.
    pub fn observe_latency(&mut self, width: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 || ms > 60_000.0 {
            return;
        }
        let b = Self::tier_index(width);
        let a = self.alpha.clamp(0.01, 1.0);
        if !self.tier_seen[b] {
            self.tier_ms[b] = ms;
            self.tier_seen[b] = true;
            let implied_base = (ms / self.init_ratios[b].max(1e-6)).max(1e-3);
            for j in 0..4 {
                if !self.tier_seen[j] {
                    self.tier_ms[j] = implied_base * self.init_ratios[j];
                }
            }
        } else {
            self.tier_ms[b] = (1.0 - a) * self.tier_ms[b] + a * ms;
        }
    }

    /// FuseSpec Appendix D.1 DP selection over a linear chain of per-position acceptance
    /// confidences `d_1..d_k` (`confidences`), returning optimal verify width `w* in 1..=max_w`
    /// (`w* = 1` means standalone `T=1`, `w* = k + 1` verifies `k` drafts + 1 anchor).
    pub fn select_width_chain(
        &self,
        confidences: &[f32],
        max_width: usize,
        cal_factor: f64,
    ) -> usize {
        let cap = max_width
            .min(confidences.len() + 1)
            .min(GLIMMER_MAX_VERIFY_T);
        if cap <= 1 {
            return 1;
        }
        if self.is_streamed {
            return cap;
        }

        let cal = if cal_factor.is_finite() && cal_factor > 0.0 {
            cal_factor.clamp(0.45, 1.25)
        } else {
            1.0
        };

        let mut best_w = 1usize;
        let mut best_score = 1.0 / self.round_latency_ms(1).max(1e-6);

        let mut prod = 1.0f64;
        let mut exp_acc = 1.0f64;
        for w in 2..=cap {
            let raw = confidences[w - 2] as f64;
            let d = if raw.is_finite() {
                (raw * cal).clamp(0.0, 1.0)
            } else {
                0.0
            };
            prod *= d;
            exp_acc += prod;
            let score = exp_acc / self.round_latency_ms(w).max(1e-6);
            if score.is_finite() && score > best_score {
                best_score = score;
                best_w = w;
            }
        }
        best_w
    }

    /// FuseSpec Appendix D.1 DP selection generalized to a branching draft tree (`<= 16` nodes):
    /// computes calibrated reach `reach[u] = reach[parent[u]] * d_u`, orders nodes by descending
    /// reach so prefix `0..w` maximizes `E[accept(w)]`, and returns `w* = argmax_w (E[w] / T(w))`.
    pub fn select_width_tree(
        &self,
        tree: &GlimmerDraftTree,
        max_width: usize,
        cal_factor: f64,
    ) -> usize {
        let cap = max_width.min(tree.len()).min(GLIMMER_MAX_VERIFY_T);
        if cap <= 1 {
            return 1;
        }
        if self.is_streamed {
            return cap;
        }

        let cal = if cal_factor.is_finite() && cal_factor > 0.0 {
            cal_factor.clamp(0.45, 1.25)
        } else {
            1.0
        };

        let total = tree.len();
        let mut reach = vec![1.0f64; total];
        for i in 1..total {
            let par = tree.parents[i].max(0) as usize;
            let raw = tree.step_probs[i] as f64;
            let d = if raw.is_finite() {
                (raw * cal).clamp(0.0, 1.0)
            } else {
                0.0
            };
            reach[i] = if par < i { reach[par] * d } else { d };
        }

        let mut order: Vec<usize> = (0..total).collect();
        order[1..].sort_by(|&a, &b| {
            reach[b]
                .total_cmp(&reach[a])
                .then_with(|| tree.depths[a].cmp(&tree.depths[b]))
                .then_with(|| a.cmp(&b))
        });

        let mut best_w = 1usize;
        let mut best_score = 1.0 / self.round_latency_ms(1).max(1e-6);
        let mut exp_acc = 1.0f64;

        for w in 2..=cap {
            let idx = order[w - 1];
            exp_acc += reach[idx];
            let score = exp_acc / self.round_latency_ms(w).max(1e-6);
            if score.is_finite() && score > best_score {
                best_score = score;
                best_w = w;
            }
        }
        best_w
    }
}

// =============================================================================
// Live 5-Sample Median-Winsorized Round Cost Table + Adaptive Roofline Tree Pruning
// (`beamivalice/sushi` cost_model.zig + `annul` PR #296 / `TensorFold` 8acb2170ff)
// =============================================================================

/// Fixed-size 5-sample sliding ring buffer with exact 20%-winsorized median estimator
/// (completely immune to single high/low scheduling or thermal jitter spikes).
#[derive(Debug, Clone, Copy, Default)]
pub struct WinsorRing5 {
    samples: [f64; 5],
    len: u8,
    cursor: u8,
}

impl WinsorRing5 {
    #[inline]
    pub fn push(&mut self, val: f64) {
        if !val.is_finite() || val <= 0.0 {
            return;
        }
        self.samples[self.cursor as usize] = val;
        self.cursor = (self.cursor + 1) % 5;
        if self.len < 5 {
            self.len += 1;
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Median-winsorized estimate over the active `1..=5` samples:
    /// - `n == 1`: `s[0]`
    /// - `n == 2`: `0.5 * (s[0] + s[1])`
    /// - `n == 3`: `s[1]` (exact median)
    /// - `n == 4`: `0.5 * (s[1] + s[2])` (trimmed inner mean)
    /// - `n == 5`: `(2*s[1] + s[2] + 2*s[3]) / 5` (exact 20%-winsorized mean clamping `s[0]->s[1]`, `s[4]->s[3]`)
    pub fn estimate(&self) -> Option<f64> {
        let n = self.len as usize;
        if n == 0 {
            return None;
        }
        let mut sorted = [0.0f64; 5];
        sorted[..n].copy_from_slice(&self.samples[..n]);
        sorted[..n].sort_by(|a, b| a.total_cmp(b));
        Some(match n {
            1 => sorted[0],
            2 => 0.5 * (sorted[0] + sorted[1]),
            3 => sorted[1],
            4 => 0.5 * (sorted[1] + sorted[2]),
            _ => (2.0 * sorted[1] + sorted[2] + 2.0 * sorted[3]) / 5.0,
        })
    }
}

/// Online 5-sample median-winsorized round cost table with `epoch_moved` isolation
/// (`beamivalice/sushi` `cost_model.zig`):
/// - Tracks per-width verify latency `cost(m)` (`m = 1..=16`), draft latency, and append latency
///   in 5-sample median-winsorized rings so single OS/GPU preemption spikes never poison gates.
/// - `mark_epoch_moved()` (called right after prefill, KV cache growth/eviction, or reset) drops
///   the immediately following timing observation so async prefill tails never corrupt decode costs.
/// - Enforces strict non-decreasing monotonicity `verify_cost_ms(1) <= ... <= verify_cost_ms(16)`.
#[derive(Debug, Clone)]
pub struct GlimmerRoundCostTable {
    pub is_streamed: bool,
    verify_rings: [WinsorRing5; GLIMMER_MAX_VERIFY_T],
    draft_ring: WinsorRing5,
    append_ring: WinsorRing5,
    priors_ms: [f64; GLIMMER_MAX_VERIFY_T],
    prior_draft_ms: f64,
    prior_append_ms: f64,
    epoch: u64,
    epoch_moved: bool,
    pub dropped_observations: u64,
    pub recorded_observations: u64,
}

impl GlimmerRoundCostTable {
    pub fn new(is_streamed: bool) -> Self {
        let priors_ms = if is_streamed {
            core::array::from_fn(|i| 1200.0 + 4.0 * (i as f64))
        } else {
            // Apple Silicon Metal resident verify tier priors (ms) for m = 1..=16:
            //   m=1:     t1 (~92 ms)
            //   m=2..4:  specialized B=2/3/4 zero-waste kernels (~118, 148, 184 ms)
            //   m=5..8:  dedicated B<=8 MMA (~214..223 ms)
            //   m=9..16: 16-row MMA (~295..326.5 ms)
            [
                92.0, 118.0, 148.0, 184.0, 214.0, 217.0, 220.0, 223.0, 295.0, 299.5, 304.0, 308.5,
                313.0, 317.5, 322.0, 326.5,
            ]
        };
        let prior_draft_ms = if is_streamed { 75.0 } else { 62.0 };
        let prior_append_ms = 4.0;
        Self {
            is_streamed,
            verify_rings: [WinsorRing5::default(); GLIMMER_MAX_VERIFY_T],
            draft_ring: WinsorRing5::default(),
            append_ring: WinsorRing5::default(),
            priors_ms,
            prior_draft_ms,
            prior_append_ms,
            epoch: 0,
            epoch_moved: false,
            dropped_observations: 0,
            recorded_observations: 0,
        }
    }

    /// Signal a KV/prefill/eviction epoch boundary: the very next timing observation will be
    /// dropped cleanly so async prefill/eviction tails never poison speculation cost gates.
    #[inline]
    pub fn mark_epoch_moved(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.epoch_moved = true;
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn is_epoch_moved(&self) -> bool {
        self.epoch_moved
    }

    /// Record one completed decode/verify round `(width, draft_ms, verify_ms, append_ms)`.
    /// Returns `false` if dropped due to `epoch_moved` isolation or out-of-range timing.
    pub fn observe_round(
        &mut self,
        width: usize,
        draft_ms: Option<f64>,
        verify_ms: f64,
        append_ms: Option<f64>,
    ) -> bool {
        if self.epoch_moved {
            self.epoch_moved = false;
            self.dropped_observations = self.dropped_observations.saturating_add(1);
            return false;
        }
        let w = width.clamp(1, GLIMMER_MAX_VERIFY_T);
        if !verify_ms.is_finite() || verify_ms < 0.5 || verify_ms > 60_000.0 {
            return false;
        }
        self.verify_rings[w - 1].push(verify_ms);
        if let Some(d_ms) = draft_ms
            && d_ms.is_finite()
            && d_ms >= 0.5
            && d_ms <= 5_000.0
        {
            self.draft_ring.push(d_ms);
        }
        if let Some(a_ms) = append_ms
            && a_ms.is_finite()
            && a_ms >= 0.05
            && a_ms <= 500.0
        {
            self.append_ring.push(a_ms);
        }
        self.recorded_observations = self.recorded_observations.saturating_add(1);
        true
    }

    /// Raw anchor scale factor relative to priors, calibrated from `m = 1` if observed or
    /// the nearest observed width so unmeasured widths immediately adapt to the current hardware.
    fn anchor_scale_for(&self, width: usize) -> f64 {
        if let Some(est1) = self.verify_rings[0].estimate() {
            return (est1 / self.priors_ms[0].max(1e-6)).clamp(0.1, 20.0);
        }
        let mut best_dist = usize::MAX;
        let mut best_ratio = 1.0f64;
        for idx in 0..GLIMMER_MAX_VERIFY_T {
            if let Some(est) = self.verify_rings[idx].estimate() {
                let d = (idx + 1).abs_diff(width);
                if d < best_dist {
                    best_dist = d;
                    best_ratio = (est / self.priors_ms[idx].max(1e-6)).clamp(0.1, 20.0);
                }
            }
        }
        best_ratio
    }

    /// Live monotonically non-decreasing verify latency `cost(m)` (ms) for `m in 1..=16`.
    pub fn verify_cost_ms(&self, width: usize) -> f64 {
        let w = width.clamp(1, GLIMMER_MAX_VERIFY_T);
        let mut running = 0.0f64;
        for m in 1..=w {
            let raw = match self.verify_rings[m - 1].estimate() {
                Some(est) => est,
                None => self.priors_ms[m - 1] * self.anchor_scale_for(m),
            };
            let clean = if raw.is_finite() && raw > 0.0 {
                raw.max(1e-3)
            } else {
                self.priors_ms[m - 1]
            };
            if m == 1 || clean > running {
                running = clean;
            }
        }
        running
    }

    #[inline]
    pub fn draft_cost_ms(&self) -> f64 {
        self.draft_ring.estimate().unwrap_or(self.prior_draft_ms)
    }

    #[inline]
    pub fn append_cost_ms(&self) -> f64 {
        self.append_ring.estimate().unwrap_or(self.prior_append_ms)
    }

    /// Total expected round latency (ms) for verify width `m`:
    /// - `m <= 1`: standalone `T=1` verify latency (`verify_cost_ms(1)`).
    /// - `m >= 2`: `draft_cost_ms() + verify_cost_ms(m) + append_cost_ms()`.
    #[inline]
    pub fn round_cost_ms(&self, width: usize) -> f64 {
        if width <= 1 {
            self.verify_cost_ms(1)
        } else {
            self.draft_cost_ms() + self.verify_cost_ms(width) + self.append_cost_ms()
        }
    }

    /// Number of recorded samples in the 5-sample ring for verify width `m`.
    #[inline]
    pub fn sample_count(&self, width: usize) -> usize {
        let w = width.clamp(1, GLIMMER_MAX_VERIFY_T);
        self.verify_rings[w - 1].len()
    }
}

/// Adaptive probability/roofline DFlash-2 tree width selector (`GLIMMER_ROOFLINE_TREE`):
/// computes exact calibrated reach `reach[u] = reach[parent[u]] * clamp(step_prob[u] * cal, 0, 1)`
/// (guaranteed `reach[child] <= reach[parent]`, so every descending-reach prefix is a valid
/// parent-closed `0.000`-KLD subtree!) and returns the optimal tree size `m* in 1..=cap`
/// maximizing `E[emit(m)] / cost_table.round_cost_ms(m)` while pruning low-EV leaves.
pub fn choose_roofline_glimmer_tree_m(
    tree: &GlimmerDraftTree,
    max_nodes: usize,
    cal_factor: f64,
    cost_table: &GlimmerRoundCostTable,
) -> usize {
    let cap = max_nodes.min(tree.len()).min(GLIMMER_MAX_VERIFY_T);
    if cap <= 1 {
        return 1;
    }
    if cost_table.is_streamed {
        return cap;
    }

    let cal = if cal_factor.is_finite() && cal_factor > 0.0 {
        cal_factor.clamp(0.45, 1.25)
    } else {
        1.0
    };

    let total = tree.len();
    let mut reach = vec![1.0f64; total];
    for i in 1..total {
        let par = tree.parents[i].max(0) as usize;
        let raw = tree.step_probs[i] as f64;
        let d = if raw.is_finite() {
            (raw * cal).clamp(0.0, 1.0)
        } else {
            0.0
        };
        reach[i] = if par < i { reach[par] * d } else { d };
    }

    let mut order: Vec<usize> = (0..total).collect();
    order[1..].sort_by(|&a, &b| {
        reach[b]
            .total_cmp(&reach[a])
            .then_with(|| tree.depths[a].cmp(&tree.depths[b]))
            .then_with(|| a.cmp(&b))
    });

    // Global roofline argmax across m in 2..=cap: automatically jumps across cheap intra-tier
    // slots (e.g. m=5..8) while pruning low-EV leaves that cross expensive kernel tier steps!
    let mut best_m = 2usize;
    let mut best_tps = f64::NEG_INFINITY;
    let mut best_emit = 1.0f64;
    let mut exp_emit = 1.0f64;

    for m in 2..=cap {
        let idx = order[m - 1];
        let leaf_ev = reach[idx];
        exp_emit += leaf_ev;
        let cyc_ms = cost_table.round_cost_ms(m).max(1e-6);
        let tps = exp_emit / cyc_ms;
        // Require positive marginal EV (> 0.015 expected tokens) to expand past best_m
        if tps.is_finite() && tps > best_tps && (m == 2 || leaf_ev >= 0.015) {
            best_tps = tps;
            best_m = m;
            best_emit = exp_emit;
        }
    }

    // Abort to fast standalone T=1 when marginal verify throughput cannot beat T=1.
    let mut depth1_reach = 0.0f64;
    for &idx in &order[1..best_m] {
        if tree.depths[idx] == 1 {
            depth1_reach += reach[idx];
        }
    }
    let marginal_spec_tps = best_emit / cost_table.verify_cost_ms(best_m).max(1e-6);
    let standalone_tps = 1.0 / cost_table.verify_cost_ms(1).max(1e-6);
    let abort_margin = if best_m <= 4 { 1.10 } else { 1.0 };
    if depth1_reach < 0.30 || marginal_spec_tps < standalone_tps * abort_margin {
        return 1;
    }

    best_m
}

/// Prune `tree` in-place using adaptive probability/roofline EV pruning and reorder likeliest-first.
/// Returns optimal kept node count `m* in 1..=max_nodes` (`1` signals standalone `T=1` abort).
pub fn prune_draft_tree_roofline(
    tree: &mut GlimmerDraftTree,
    max_nodes: usize,
    cal_factor: f64,
    cost_table: &GlimmerRoundCostTable,
) -> usize {
    let m_opt = choose_roofline_glimmer_tree_m(tree, max_nodes, cal_factor, cost_table);
    if m_opt >= 2 && m_opt < tree.len() {
        let cal = if cal_factor.is_finite() && cal_factor > 0.0 {
            cal_factor.clamp(0.45, 1.25)
        } else {
            1.0
        };
        // Update cum_probs to calibrated reach before truncating so `truncate_by_reach` keeps
        // the exact parent-closed top-m* calibrated subtree!
        let total = tree.len();
        tree.cum_probs[0] = 1.0;
        for i in 1..total {
            let par = tree.parents[i].max(0) as usize;
            let raw = tree.step_probs[i] as f64;
            let d = if raw.is_finite() {
                (raw * cal).clamp(0.0, 1.0)
            } else {
                0.0
            };
            tree.cum_probs[i] = if par < i {
                (tree.cum_probs[par] as f64 * d) as f32
            } else {
                d as f32
            };
        }
        tree.truncate_by_reach(m_opt);
    }
    m_opt
}

/// Adaptive roofline draft-length selector `k* in 0..=max_k` for linear DFlash-2 chains using
/// the live median-winsorized `GlimmerRoundCostTable`.
pub fn choose_roofline_glimmer_k(
    slot_probs: &[f32],
    max_k: usize,
    cal_factor: f64,
    cost_table: &GlimmerRoundCostTable,
) -> usize {
    let cap = max_k
        .min(slot_probs.len())
        .min(GLIMMER_DFLASH_NUM_PROPOSALS);
    if cap == 0 {
        return 0;
    }
    if cost_table.is_streamed {
        return cap;
    }
    let cal = if cal_factor.is_finite() && cal_factor > 0.0 {
        cal_factor.clamp(0.45, 1.25)
    } else {
        1.0
    };
    let mut best_k = 1usize;
    let mut best_tps = f64::NEG_INFINITY;
    let mut best_emit = 1.0f64;
    let mut prod = 1.0f64;
    let mut exp_emit = 1.0f64;
    for k in 1..=cap {
        let raw = slot_probs[k - 1] as f64;
        let d = if raw.is_finite() {
            (raw * cal).clamp(0.0, 1.0)
        } else {
            0.0
        };
        prod *= d;
        exp_emit += prod;
        let cyc_ms = cost_table.round_cost_ms(k + 1).max(1e-6);
        let tps = exp_emit / cyc_ms;
        if tps.is_finite() && tps > best_tps && (k == 1 || prod >= 0.015) {
            best_tps = tps;
            best_k = k;
            best_emit = exp_emit;
        }
    }
    let p0 = (slot_probs[0] as f64 * cal).clamp(0.0, 1.0);
    let marginal_spec_tps = best_emit / cost_table.verify_cost_ms(best_k + 1).max(1e-6);
    let standalone_tps = 1.0 / cost_table.verify_cost_ms(1).max(1e-6);
    let abort_margin = if best_k <= 3 { 1.10 } else { 1.0 };
    if p0 < 0.30 || marginal_spec_tps < standalone_tps * abort_margin {
        return 0;
    }
    best_k
}

// =============================================================================
// ZeroLattice 4-Bit / 6-Bit Exact 0-ULP Cauchy-Schwarz LM Head Helpers
// =============================================================================

/// Convert a non-negative `f32` L2 norm to IEEE-754 `f16` bits strictly rounded UP toward `+inf`,
/// guaranteeing `f16::from_bits(out).to_f32() >= val` (never underestimates Cauchy upper bounds!).
#[inline]
pub fn f32_to_f16_round_up(val: f32) -> u16 {
    if !val.is_finite() {
        return f16::INFINITY.to_bits();
    }
    if val <= 0.0 {
        return 0u16;
    }
    let h = f16::from_f32(val);
    let mut bits = h.to_bits();
    if h.to_f32() < val && bits < 0x7BFF {
        bits += 1;
    }
    bits
}

/// Precompute compact `[n_rows, 8]` FP16 per-segment L2 upper bounds (rounded UP toward `+inf`)
/// for any GGML quantized `lm_head` matrix (`Q4_K`, `Q6_K`, `Q5_K`, `IQ*`) in parallel via Rayon.
/// Footprint for `V = 202,048`: `202,048 * 8 * 2 B = 3.23 MB`.
pub fn compute_row_segment_l2_norms_f16(
    dtype: GgmlType,
    raw_weights: &[u8],
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<u16>> {
    if !dtype.supports_row_dequant() {
        bail!("Unsupported dtype {dtype:?} for Cauchy-Schwarz segment L2 norms");
    }
    if !n_cols.is_multiple_of(256) || n_cols == 0 {
        bail!("Cauchy-Schwarz segment L2 norms require non-zero n_cols multiple of 256, got {n_cols}");
    }
    let row_bytes = dtype.checked_row_bytes(n_cols)?;
    let expected = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("Cauchy-Schwarz weight byte size overflow"))?;
    if raw_weights.len() < expected {
        bail!(
            "Cauchy-Schwarz raw_weights too short: {} < {}",
            raw_weights.len(),
            expected
        );
    }
    let n_blocks = n_cols / 256;
    let mut seg_bounds = [(0usize, 0usize); GLIMMER_CAUCHY_SEGS];
    for s in 0..GLIMMER_CAUCHY_SEGS {
        let b_lo = (s * n_blocks) / GLIMMER_CAUCHY_SEGS;
        let b_hi = ((s + 1) * n_blocks) / GLIMMER_CAUCHY_SEGS;
        seg_bounds[s] = (b_lo * 256, b_hi * 256);
    }

    let mut out = vec![0u16; n_rows * GLIMMER_CAUCHY_SEGS];
    out.par_chunks_exact_mut(GLIMMER_CAUCHY_SEGS)
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<()> {
            let mut row_f32 = vec![0.0f32; n_cols];
            let src = &raw_weights[r * row_bytes..(r + 1) * row_bytes];
            dequant_row_f32(dtype, src, &mut row_f32)?;
            for (s, &(c_lo, c_hi)) in seg_bounds.iter().enumerate() {
                let mut ss = 0.0f64;
                for &v in &row_f32[c_lo..c_hi] {
                    let vf = v as f64;
                    ss += vf * vf;
                }
                let norm = ss.sqrt() as f32;
                dst[s] = f32_to_f16_round_up(norm);
            }
            Ok(())
        })?;
    Ok(out)
}

/// Pure CPU verification helper returning `(exact_dot, cauchy_upper_bound)` for one row against `x`,
/// using the exact same 8-segment partition and upward safety margins as `glimmer_cauchy_lm_head_*`.
pub fn verify_cauchy_upper_bound_f32(
    w_row: &[f32],
    x: &[f32],
    seg_norms_f16: &[u16],
    n_blocks: usize,
) -> (f32, f32) {
    let n = w_row.len().min(x.len());
    let mut exact = 0.0f64;
    for i in 0..n {
        exact += (w_row[i] as f64) * (x[i] as f64);
    }
    let mut ub = 0.0f32;
    for s in 0..GLIMMER_CAUCHY_SEGS {
        let b_lo = (s * n_blocks) / GLIMMER_CAUCHY_SEGS;
        let b_hi = ((s + 1) * n_blocks) / GLIMMER_CAUCHY_SEGS;
        let c_lo = (b_lo * 256).min(n);
        let c_hi = (b_hi * 256).min(n);
        let mut x_ss = 0.0f64;
        for &xv in &x[c_lo..c_hi] {
            x_ss += (xv as f64) * (xv as f64);
        }
        let x_norm = (x_ss.sqrt() as f32) * GLIMMER_CAUCHY_SAFETY_MULT;
        let w_norm = f16::from_bits(seg_norms_f16[s]).to_f32();
        ub += w_norm * x_norm;
    }
    (exact as f32, ub + GLIMMER_CAUCHY_SAFETY_ADD)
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

/// Mathematically lossless speculative verification for deterministic `ContextCopyOnly`
/// proposals (`q_j = delta_{drafts[j]}`) supporting up to 15 drafts.
///
/// - When `params.is_greedy()`: exact argmax prefix match (100% bit-exact with `T=1`).
/// - When `params.temperature > 0.0`: exact Leviathan-Chen rejection sampling for one-hot
///   `q_j = delta_{d_j}` (`P(accept d_j) = p_j(d_j)`, residual `(p_j - delta_{d_j})_+ / (1 - p_j(d_j))`),
///   which is mathematically identical (`0.000` KLD) to sampling `t_j ~ p_j` and accepting iff
///   `t_j == d_j` with zero catastrophic cancellation near `p_j(d_j) -> 1`.
pub fn glimmer_verify_context_copy_exact(
    drafts: &[u32],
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
        let sampled = sample_from_logits(row, params, rng);
        if sampled == drafts[j] {
            n_accepted += 1;
        } else {
            return (n_accepted, sampled);
        }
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
        if !tensor.dtype.supports_row_dequant() {
            bail!(
                "Unsupported dtype {:?} for token_embd.weight",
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
                    ssd.read_rows_bf16(&self.tensor, &[tok], out_row)?;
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
            ssd.read_rows_bf16(&self.tensor, &misses, &mut fetched)?;
        }

        for (i, &raw_tok) in tokens.iter().enumerate() {
            let tok = self.clamp_tok(raw_tok);
            let out_row = &mut dst[i * h..(i + 1) * h];
            if let Ok(m_idx) = misses.binary_search(&tok) {
                out_row.copy_from_slice(&fetched[m_idx * h..(m_idx + 1) * h]);
            } else if let Some(hit) = self.get(tok) {
                out_row.copy_from_slice(hit);
            } else {
                ssd.read_rows_bf16(&self.tensor, &[tok], out_row)?;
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

#[derive(Debug, Clone, Copy)]
struct GlimmerLayerDtypes {
    attn_q: GgmlType,
    attn_k: GgmlType,
    attn_v: GgmlType,
    attn_gate: GgmlType,
    attn_output: GgmlType,
    ffn_gate: GgmlType,
    ffn_up: GgmlType,
    ffn_down: GgmlType,
}

#[derive(Debug, Clone)]
struct GlimmerLayerLayout {
    file_offset: u64,
    span_bytes: usize,
    offsets: GlimmerLayerOffsets,
    dtypes: GlimmerLayerDtypes,
}

#[inline]
fn iq_kernel_prefix(dtype: GgmlType) -> Result<&'static str> {
    match dtype {
        GgmlType::Q5_K => Ok("q5k"),
        GgmlType::Q6_K => Ok("q6k"),
        GgmlType::IQ4_XS => Ok("iq4xs"),
        GgmlType::IQ3_S => Ok("iq3s"),
        GgmlType::IQ3_XXS => Ok("iq3xxs"),
        GgmlType::IQ2_S => Ok("iq2s"),
        GgmlType::IQ2_XS => Ok("iq2xs"),
        GgmlType::IQ2_XXS => Ok("iq2xxs"),
        GgmlType::IQ1_M => Ok("iq1m"),
        other => bail!("No iq_gemv.metal kernel for GGML type {other:?}"),
    }
}

/// Returns `(rows_per_tg, threads_per_tg)` for `iq_*_gemv_t1` / `iq_*_lm_head_t1`.
#[inline]
fn iq_t1_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::IQ2_XXS | GgmlType::Q6_K => (16, 64),
        GgmlType::IQ1_M => (32, 128),
        GgmlType::IQ2_S => (32, 256),
        _ => (16, 128), // IQ3_S, IQ3_XXS, IQ2_XS
    }
}

/// Returns `(rows_per_tg, threads_per_tg)` for `iq_*_gemv_t{2,3,4}[_xt]` / `iq_*_lm_head_t{2,3,4}[_xt]`.
#[inline]
fn iq_t24_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::Q6_K => (8, 64),
        GgmlType::IQ2_S => (32, 256),
        _ => (16, 128), // IQ3_S, IQ3_XXS, IQ2_XS, IQ2_XXS, IQ1_M
    }
}

/// Returns `(rows_per_tg, threads_per_tg)` for `iq_*_gemv_smallb` / `iq_*_lm_head_batch`.
/// L1-hot 2–4 KB grid types (`IQ2_XXS`, `IQ2_XS`, `IQ1_M`) use 1-SG zero-TG-barrier MMA (`TG=32`, 32 rows/TG);
/// all other formats use 4-SG TG-LUT MMA (`TG=128`, 64 rows/TG).
#[inline]
fn iq_smallb_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ1_M => (32, 32),
        _ => (64, 128),
    }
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

/// Per-layer KV cache supporting Q8_0 (`[n_kv_heads, k_cap, 128]` int8 + `[n_kv_heads, k_cap, 4]` fp16),
/// mixed K8V4 (`Q8_0` K `136 B` + group-32 4-bit V `72 B` = `208 B/head/tok`), and opt-in
/// Block-H64 4-bit FWHT-TurboQuant (`[n_kv_heads, k_cap, 64]` uchar + `[n_kv_heads, k_cap, 2]` fp16).
pub struct GlimmerKvLayer {
    pub is_local: bool,
    pub k_cap: usize,
    pub window: u32,
    pub quant: GlimmerKvQuant,
    pub k_q: MtlBuffer,
    pub k_s: MtlBuffer,
    pub v_q: MtlBuffer,
    pub v_s: MtlBuffer,
    /// Lazy `[bsa_max_blocks, n_kv_heads, head_dim]` FP16 mean-K block centroids (`0 B` when BSA is off).
    pub bsa_blk_k: Option<MtlBuffer>,
    pub bsa_max_blocks: usize,
    pub bsa_valid_blocks: usize,
}

impl GlimmerKvLayer {
    fn new_with_quant(
        device: &ProtocolObject<dyn MTLDevice>,
        n_kv_heads: usize,
        head_dim: usize,
        is_local: bool,
        sliding_window: usize,
        max_seq: usize,
        quant: GlimmerKvQuant,
    ) -> Result<Self> {
        let (k_cap, window) = if is_local {
            (sliding_window + GLIMMER_MAX_PREFILL_CHUNK, sliding_window as u32)
        } else {
            (max_seq, 0)
        };
        let (k_q_row, k_s_row, v_q_row, v_s_row) = Self::row_byte_strides(head_dim, quant);
        Ok(Self {
            is_local,
            k_cap,
            window,
            quant,
            k_q: MtlBuffer::alloc(device, n_kv_heads * k_cap * k_q_row)?,
            k_s: MtlBuffer::alloc(device, n_kv_heads * k_cap * k_s_row)?,
            v_q: MtlBuffer::alloc(device, n_kv_heads * k_cap * v_q_row)?,
            v_s: MtlBuffer::alloc(device, n_kv_heads * k_cap * v_s_row)?,
            bsa_blk_k: None,
            bsa_max_blocks: 0,
            bsa_valid_blocks: 0,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.k_q.len()
            + self.k_s.len()
            + self.v_q.len()
            + self.v_s.len()
            + self.bsa_blk_k.as_ref().map_or(0, |b| b.len())
    }

    /// Returns `(k_q_row, k_s_row, v_q_row, v_s_row)` byte strides per `(kv_head, token)`.
    #[inline]
    fn row_byte_strides(head_dim: usize, quant: GlimmerKvQuant) -> (usize, usize, usize, usize) {
        match quant {
            GlimmerKvQuant::Q8 => (head_dim, 4 * 2, head_dim, 4 * 2),
            GlimmerKvQuant::K8V4 => (head_dim, 4 * 2, head_dim / 2, 4 * 2),
            GlimmerKvQuant::Tq4 => (
                head_dim / 2,
                (head_dim / 64) * 2,
                head_dim / 2,
                (head_dim / 64) * 2,
            ),
        }
    }

    /// Allocate replacement buffers for a global layer grown to `new_k_cap` and encode
    /// bit-exact per-head blits of `0..valid_tokens` into `blit` (if `valid_tokens > 0`).
    fn alloc_and_encode_grow_global(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        blit: Option<&ProtocolObject<dyn MTLBlitCommandEncoder>>,
        n_kv_heads: usize,
        head_dim: usize,
        new_k_cap: usize,
        valid_tokens: usize,
    ) -> Result<(MtlBuffer, MtlBuffer, MtlBuffer, MtlBuffer)> {
        debug_assert!(!self.is_local);
        debug_assert!(new_k_cap > self.k_cap);
        let (k_q_row, k_s_row, v_q_row, v_s_row) = Self::row_byte_strides(head_dim, self.quant);
        let new_k_q = MtlBuffer::alloc(device, n_kv_heads * new_k_cap * k_q_row)?;
        let new_k_s = MtlBuffer::alloc(device, n_kv_heads * new_k_cap * k_s_row)?;
        let new_v_q = MtlBuffer::alloc(device, n_kv_heads * new_k_cap * v_q_row)?;
        let new_v_s = MtlBuffer::alloc(device, n_kv_heads * new_k_cap * v_s_row)?;

        let copy_toks = valid_tokens.min(self.k_cap);
        if copy_toks > 0
            && let Some(b) = blit
        {
            let k_q_copy = copy_toks * k_q_row;
            let k_s_copy = copy_toks * k_s_row;
            let v_q_copy = copy_toks * v_q_row;
            let v_s_copy = copy_toks * v_s_row;
            for h in 0..n_kv_heads {
                let src_kq = h * self.k_cap * k_q_row;
                let dst_kq = h * new_k_cap * k_q_row;
                let src_ks = h * self.k_cap * k_s_row;
                let dst_ks = h * new_k_cap * k_s_row;
                let src_vq = h * self.k_cap * v_q_row;
                let dst_vq = h * new_k_cap * v_q_row;
                let src_vs = h * self.k_cap * v_s_row;
                let dst_vs = h * new_k_cap * v_s_row;
                unsafe {
                    b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        self.k_q.raw(),
                        src_kq,
                        new_k_q.raw(),
                        dst_kq,
                        k_q_copy,
                    );
                    b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        self.v_q.raw(),
                        src_vq,
                        new_v_q.raw(),
                        dst_vq,
                        v_q_copy,
                    );
                    b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        self.k_s.raw(),
                        src_ks,
                        new_k_s.raw(),
                        dst_ks,
                        k_s_copy,
                    );
                    b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        self.v_s.raw(),
                        src_vs,
                        new_v_s.raw(),
                        dst_vs,
                        v_s_copy,
                    );
                }
            }
        }
        Ok((new_k_q, new_k_s, new_v_q, new_v_s))
    }

    /// Grow a single global KV layer to `new_k_cap`, preserving `0..valid_tokens` bit-exactly
    /// and re-attaching the new buffers to `MTLResidencySet`.
    pub fn grow_global_to(
        &mut self,
        ctx: &MetalContext,
        n_kv_heads: usize,
        head_dim: usize,
        new_k_cap: usize,
        valid_tokens: usize,
    ) -> Result<()> {
        if self.is_local || new_k_cap <= self.k_cap {
            return Ok(());
        }
        let copy_toks = valid_tokens.min(self.k_cap);
        let (new_k_q, new_k_s, new_v_q, new_v_s) = if copy_toks > 0 {
            let cb = ctx.new_command_buffer();
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            let bufs = self.alloc_and_encode_grow_global(
                &ctx.device,
                Some(&blit),
                n_kv_heads,
                head_dim,
                new_k_cap,
                copy_toks,
            )?;
            blit.endEncoding();
            cb.commit();
            crate::metal::wait_command_buffer(&cb);
            if let Some(err) = cb.error() {
                bail!(
                    "Metal blit failed growing global KV layer ({} -> {}): {}",
                    self.k_cap,
                    new_k_cap,
                    err.localizedDescription()
                );
            }
            bufs
        } else {
            self.alloc_and_encode_grow_global(
                &ctx.device,
                None,
                n_kv_heads,
                head_dim,
                new_k_cap,
                0,
            )?
        };

        self.k_q = new_k_q;
        self.k_s = new_k_s;
        self.v_q = new_v_q;
        self.v_s = new_v_s;
        self.k_cap = new_k_cap;
        self.bsa_blk_k = None;
        self.bsa_max_blocks = 0;
        self.bsa_valid_blocks = 0;
        ctx.register_resident(&[&self.k_q, &self.k_s, &self.v_q, &self.v_s]);
        Ok(())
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
    /// Pre-transposed `XT_h16` activation scratch (`[max_K, 4]` `half4` = ~156 KB) for zero-spill `B=2..4` IQ GEMV.
    pub xt_buf: MtlBuffer,
    pub taps_verify: Option<MtlBuffer>,
    /// Lazy Block-Sparse Attention scratch (`0 B` when `GLIMMER_BLOCK_SPARSE=0`).
    pub bsa_scores: Option<MtlBuffer>,
    pub bsa_selected: Option<MtlBuffer>,
    pub bsa_score_cap: usize,
    pub bsa_sel_cap: usize,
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
            xt_buf: MtlBuffer::alloc(device, hp.inter.max(hp.hidden).max(hp.q_dim) * 8)?,
            taps_verify,
            bsa_scores: None,
            bsa_selected: None,
            bsa_score_cap: 0,
            bsa_sel_cap: 0,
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
            + self.xt_buf.len()
            + self.taps_verify.as_ref().map_or(0, |b| b.len())
            + self.bsa_scores.as_ref().map_or(0, |b| b.len())
            + self.bsa_selected.as_ref().map_or(0, |b| b.len())
    }
}

/// Complete session KV + scratch state for Muse Glimmer 1.5-30B.
pub struct GlimmerState {
    pub kv_layers: Vec<GlimmerKvLayer>,
    pub kv_quant: GlimmerKvQuant,
    pub scratch: GlimmerScratch,
    pub seq_pos: usize,
    pub max_seq: usize,
    /// Current allocated capacity (`k_cap`) of global KV layers (`<= max_seq`).
    /// Starts at `min(max_seq, 4096)` when `GLIMMER_DYNAMIC_KV` is enabled and doubles on demand.
    pub global_alloc_ctx: usize,
    pub dynamic_kv: bool,
    /// Opt-in GPU-resident Block-Sparse Deep-Context Attention toggle (`GLIMMER_BLOCK_SPARSE`).
    pub block_sparse: bool,
    /// Optional FWHT-128 / 1-bit `hi_plane` cascade scratch when `GLIMMER_S3_PACK=1`.
    pub s3_scratch: Option<crate::s3_pack::S3CascadeScratch>,
}

impl GlimmerState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        max_seq: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        Self::new_with_options(
            device,
            hp,
            max_seq,
            enable_dflash,
            glimmer_kv_quant(),
            glimmer_dynamic_kv_enabled(),
        )
    }

    pub fn new_with_quant(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        max_seq: usize,
        enable_dflash: bool,
        kv_quant: GlimmerKvQuant,
    ) -> Result<Self> {
        Self::new_with_options(
            device,
            hp,
            max_seq,
            enable_dflash,
            kv_quant,
            glimmer_dynamic_kv_enabled(),
        )
    }

    pub fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        max_seq: usize,
        enable_dflash: bool,
        kv_quant: GlimmerKvQuant,
        dynamic_kv: bool,
    ) -> Result<Self> {
        let max_seq = max_seq.max(64);
        let global_alloc_ctx = if dynamic_kv && max_seq > GLIMMER_DYNAMIC_KV_INITIAL_CTX {
            GLIMMER_DYNAMIC_KV_INITIAL_CTX
        } else {
            max_seq
        };
        let mut kv_layers = Vec::with_capacity(hp.num_layers);
        for l in 0..hp.num_layers {
            kv_layers.push(GlimmerKvLayer::new_with_quant(
                device,
                hp.n_kv_heads,
                hp.head_dim,
                hp.is_local_layer[l],
                hp.sliding_window,
                global_alloc_ctx,
                kv_quant,
            )?);
        }
        let scratch = GlimmerScratch::new(device, hp, enable_dflash)?;
        Ok(Self {
            kv_layers,
            kv_quant,
            scratch,
            seq_pos: 0,
            max_seq,
            global_alloc_ctx,
            dynamic_kv,
            block_sparse: glimmer_block_sparse_enabled(),
            s3_scratch: None,
        })
    }

    /// Enable or disable Block-Sparse Deep-Context Attention on this state.
    #[inline]
    pub fn set_block_sparse(&mut self, on: bool) {
        self.block_sparse = on;
    }

    /// Whether Block-Sparse Deep-Context Attention is enabled on this state.
    #[inline]
    pub fn block_sparse(&self) -> bool {
        self.block_sparse
    }

    /// Lazily allocate or grow GPU-resident BSA block-summary (`[max_blocks, n_kv, head_dim]` FP16)
    /// and selection scratch buffers across global NoPE layers (`0 B` overhead when BSA is off).
    /// If a layer was restored from checkpoint (`bsa_blk_k.is_none()` or `bsa_valid_blocks == 0`),
    /// its summaries are rebuilt lazily on GPU from `k_cache` on the next sparse decode step.
    pub fn ensure_bsa_buffers(
        &mut self,
        ctx: &MetalContext,
        hp: &GlimmerHyperParams,
    ) -> Result<()> {
        let mut max_blocks_any = 0usize;
        for kv in &mut self.kv_layers {
            if kv.is_local {
                continue;
            }
            let needed_blocks = kv.k_cap.div_ceil(BSA_BLOCK_SIZE).max(1);
            max_blocks_any = max_blocks_any.max(needed_blocks);
            if kv.bsa_blk_k.is_none() || kv.bsa_max_blocks < needed_blocks {
                let buf = MtlBuffer::alloc(
                    &ctx.device,
                    needed_blocks * hp.n_kv_heads * hp.head_dim * 2,
                )?;
                ctx.register_resident(&[&buf]);
                kv.bsa_blk_k = Some(buf);
                kv.bsa_max_blocks = needed_blocks;
                kv.bsa_valid_blocks = 0;
            }
        }
        let needed_scores = max_blocks_any.max(1);
        if self.scratch.bsa_scores.is_none() || self.scratch.bsa_score_cap < needed_scores {
            let buf = MtlBuffer::alloc(&ctx.device, hp.n_kv_heads * needed_scores * 4)?;
            ctx.register_resident(&[&buf]);
            self.scratch.bsa_scores = Some(buf);
            self.scratch.bsa_score_cap = needed_scores;
        }
        let needed_sel = (BSA_SINK_BLOCKS + BSA_TOP_K_BLOCKS + BSA_LOCAL_BLOCKS).max(64);
        if self.scratch.bsa_selected.is_none() || self.scratch.bsa_sel_cap < needed_sel {
            let buf = MtlBuffer::alloc(&ctx.device, hp.n_kv_heads * needed_sel * 4)?;
            ctx.register_resident(&[&buf]);
            self.scratch.bsa_selected = Some(buf);
            self.scratch.bsa_sel_cap = needed_sel;
        }
        Ok(())
    }

    /// Compute the next doubled global KV capacity (`4096 -> 8192 -> 16384 -> 32768 -> max_seq`)
    /// sufficient to hold `needed_len` tokens.
    #[inline]
    pub fn next_global_kv_cap(cur_cap: usize, needed_len: usize, max_seq: usize) -> usize {
        let mut cap = cur_cap.max(GLIMMER_DYNAMIC_KV_INITIAL_CTX).min(max_seq);
        while cap < needed_len && cap < max_seq {
            cap = cap.saturating_mul(2).min(max_seq);
        }
        cap.max(needed_len).min(max_seq)
    }

    /// Ensure all global KV layers have allocated capacity `>= needed_len`, smoothly doubling
    /// `global_alloc_ctx` (`4096 -> 8192 -> 16384 -> 32768 -> max_seq`) and copying all existing
    /// per-layer/per-head KV entries (`0..seq_pos`) bit-exactly in a single Metal blit pass,
    /// then re-attaching the newly allocated buffers to `MTLResidencySet`.
    ///
    /// Returns `Ok(true)` if a growth occurred, `Ok(false)` if capacity was already sufficient.
    pub fn ensure_global_kv_capacity(
        &mut self,
        ctx: &MetalContext,
        hp: &GlimmerHyperParams,
        needed_len: usize,
    ) -> Result<bool> {
        if needed_len > self.max_seq {
            bail!(
                "Requested KV length {needed_len} exceeds max_seq ({})",
                self.max_seq
            );
        }
        if needed_len <= self.global_alloc_ctx {
            return Ok(false);
        }

        let new_cap = Self::next_global_kv_cap(self.global_alloc_ctx, needed_len, self.max_seq);
        let copy_toks = self.seq_pos.min(self.global_alloc_ctx);
        let global_indices: Vec<usize> = self
            .kv_layers
            .iter()
            .enumerate()
            .filter(|(_, kv)| !kv.is_local && kv.k_cap < new_cap)
            .map(|(i, _)| i)
            .collect();

        if global_indices.is_empty() {
            self.global_alloc_ctx = new_cap;
            return Ok(false);
        }

        let mut replacements: Vec<(usize, MtlBuffer, MtlBuffer, MtlBuffer, MtlBuffer)> =
            Vec::with_capacity(global_indices.len());

        if copy_toks > 0 {
            let cb = ctx.new_command_buffer();
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for &l in &global_indices {
                let (nq, ns, nvq, nvs) = self.kv_layers[l].alloc_and_encode_grow_global(
                    &ctx.device,
                    Some(&blit),
                    hp.n_kv_heads,
                    hp.head_dim,
                    new_cap,
                    copy_toks,
                )?;
                replacements.push((l, nq, ns, nvq, nvs));
            }
            blit.endEncoding();
            cb.commit();
            crate::metal::wait_command_buffer(&cb);
            if let Some(err) = cb.error() {
                bail!(
                    "Metal blit failed growing global KV cache ({} -> {}): {}",
                    self.global_alloc_ctx,
                    new_cap,
                    err.localizedDescription()
                );
            }
        } else {
            for &l in &global_indices {
                let (nq, ns, nvq, nvs) = self.kv_layers[l].alloc_and_encode_grow_global(
                    &ctx.device,
                    None,
                    hp.n_kv_heads,
                    hp.head_dim,
                    new_cap,
                    0,
                )?;
                replacements.push((l, nq, ns, nvq, nvs));
            }
        }

        for (l, nq, ns, nvq, nvs) in replacements {
            let kv = &mut self.kv_layers[l];
            kv.k_q = nq;
            kv.k_s = ns;
            kv.v_q = nvq;
            kv.v_s = nvs;
            kv.k_cap = new_cap;
            kv.bsa_blk_k = None;
            kv.bsa_max_blocks = 0;
            kv.bsa_valid_blocks = 0;
        }
        self.global_alloc_ctx = new_cap;

        // Re-attach all newly allocated global KV buffers to `MTLResidencySet`.
        let mut res_bufs: Vec<&MtlBuffer> = Vec::with_capacity(global_indices.len() * 4);
        for &l in &global_indices {
            let kv = &self.kv_layers[l];
            res_bufs.push(&kv.k_q);
            res_bufs.push(&kv.k_s);
            res_bufs.push(&kv.v_q);
            res_bufs.push(&kv.v_s);
        }
        ctx.register_resident(&res_bufs);
        Ok(true)
    }

    /// Register all currently allocated KV buffers into `MTLResidencySet`.
    pub fn register_kv_resident(&self, ctx: &MetalContext) {
        let mut res_bufs: Vec<&MtlBuffer> = Vec::with_capacity(self.kv_layers.len() * 4);
        for kv in &self.kv_layers {
            res_bufs.push(&kv.k_q);
            res_bufs.push(&kv.k_s);
            res_bufs.push(&kv.v_q);
            res_bufs.push(&kv.v_s);
        }
        ctx.register_resident(&res_bufs);
    }

    /// Lazily allocate or grow `S3CascadeScratch` when `GLIMMER_S3_PACK=1`.
    pub fn ensure_s3_scratch(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        t_len: usize,
    ) -> Result<()> {
        if let Some(sc) = self.s3_scratch.as_mut() {
            sc.ensure_t_capacity(device, t_len)?;
        } else {
            self.s3_scratch = Some(crate::s3_pack::S3CascadeScratch::new(
                device,
                hp.num_layers,
                hp.hidden,
                hp.inter,
                t_len.max(16),
            )?);
        }
        Ok(())
    }

    /// O(1) sequence reset.
    #[inline]
    pub fn reset(&mut self) {
        self.seq_pos = 0;
        for kv in &mut self.kv_layers {
            kv.bsa_valid_blocks = 0;
        }
        if let Some(s3) = self.s3_scratch.as_mut() {
            s3.reset();
        }
    }

    /// O(1) rollback for rejected speculative tokens (pure attention: 0.00 ms!).
    #[inline]
    pub fn rollback(&mut self, new_pos: usize) {
        self.seq_pos = new_pos.min(self.seq_pos);
        let max_valid_blocks = self.seq_pos / BSA_BLOCK_SIZE;
        for kv in &mut self.kv_layers {
            if kv.bsa_valid_blocks > max_valid_blocks {
                kv.bsa_valid_blocks = max_valid_blocks;
            }
        }
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_layers.iter().map(|k| k.resident_bytes()).sum()
    }

    pub fn resident_bytes(&self) -> usize {
        self.kv_bytes()
            + self.scratch.resident_bytes()
            + self.s3_scratch.as_ref().map_or(0, |s| s.resident_bytes())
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

/// Per-shape tiling plan for hybrid concurrent `GPU || ANE` MLP prefill in Muse Glimmer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GlimmerAneMlpPlan {
    // Gate + Up plan (K = hidden, N_each = inter, total rows = 2 * inter)
    k_t_gu: usize,
    n_k_gu: usize,
    n_t_gu: usize,
    n_n_up: usize,
    n_n_gate: usize,
    gpu_up_rows: usize,
    gpu_gate_rows: usize,
    // Down plan (K = inter, N = hidden)
    k_t_dn: usize,
    n_k_dn: usize,
    n_t_dn: usize,
    n_n_dn: usize,
    gpu_down_rows: usize,
}

#[inline]
fn is_ane_prefill_bucket(t_len: usize) -> bool {
    matches!(t_len, 128 | 256 | 512)
}

#[inline]
fn plan_ane_k_tiles(k_full: usize) -> (usize, usize) {
    let n_k = if k_full <= 2048 {
        1
    } else if k_full <= 4096 {
        2
    } else if k_full <= 8192 {
        4
    } else {
        6
    };
    let k_t = k_full.div_ceil(n_k).div_ceil(256) * 256;
    (n_k, k_t)
}

fn plan_glimmer_ane_mlp(hidden: usize, inter: usize, split_pct: usize) -> Option<GlimmerAneMlpPlan> {
    if hidden < 256 || inter < 256 || !hidden.is_multiple_of(256) || !inter.is_multiple_of(256) {
        return None;
    }

    let (n_k_gu, k_t_gu) = plan_ane_k_tiles(hidden);
    let (n_k_dn, k_t_dn) = plan_ane_k_tiles(inter);

    // Choose an exact multiple-of-64 divisor of `inter` whose FP16 weight tile fits squarely
    // inside M1 Pro's 32 MB ANE SRAM (<= 16 MiB weight tile).
    // For Muse Glimmer `inter = 19968, k_t_gu = 1792`:
    //   `3328` (`19968 / 6`, W = 11.93 MB) maximizes ANE utilization (~3.36 TFLOPS) with the
    //   fewest `_ANERequest` dispatches per layer.
    let max_gu_w_bytes = 16 * 1024 * 1024usize;
    let n_t_gu = if inter.is_multiple_of(3328) && 3328 * k_t_gu * 2 <= max_gu_w_bytes {
        3328
    } else if inter.is_multiple_of(2496) && 2496 * k_t_gu * 2 <= max_gu_w_bytes {
        2496
    } else {
        let max_nt = (max_gu_w_bytes / (k_t_gu * 2)).min(3328);
        let mut chosen = 0usize;
        let mut cand = (max_nt / 64) * 64;
        while cand >= 64 {
            if inter.is_multiple_of(cand) && (inter / cand >= 2 || inter < 128) {
                chosen = cand;
                break;
            }
            cand -= 64;
        }
        if chosen == 0 {
            return None;
        }
        chosen
    };

    let tiles_per_mat = inter / n_t_gu;
    let total_gu_tiles = 2 * tiles_per_mat;
    if total_gu_tiles < 2 {
        return None;
    }
    let ane_gu_tiles = ((total_gu_tiles * split_pct + 50) / 100).clamp(1, total_gu_tiles - 1);
    let n_n_up = ane_gu_tiles.min(tiles_per_mat);
    let n_n_gate = ane_gu_tiles.saturating_sub(tiles_per_mat);
    let gpu_up_rows = inter - n_n_up * n_t_gu;
    let gpu_gate_rows = inter - n_n_gate * n_t_gu;

    // Down projection (K = inter, N = hidden): keep each weight tile <= 20 MiB inside ANE SRAM
    // (1 N-tile x 6 K-tiles = only 6 ANE evals for split_pct <= 45%, 2 N-tiles for >= 48%).
    let max_dn_w_bytes = 20 * 1024 * 1024usize;
    let max_n_t_dn = ((max_dn_w_bytes / (k_t_dn * 2)) / 64 * 64).max(64);
    let raw_dn = (hidden * split_pct + 50) / 100;
    let target_ane_dn = (((raw_dn + 32) / 64) * 64).clamp(64, hidden.saturating_sub(64));
    let n_n_dn = target_ane_dn.div_ceil(max_n_t_dn).max(1);
    let mut n_t_dn = ((((target_ane_dn / n_n_dn) + 32) / 64) * 64).clamp(64, max_n_t_dn);
    while n_n_dn * n_t_dn >= hidden && n_t_dn > 64 {
        n_t_dn -= 64;
    }
    let ane_dn_rows = n_n_dn * n_t_dn;
    if ane_dn_rows == 0 || ane_dn_rows >= hidden {
        return None;
    }
    let gpu_down_rows = hidden - ane_dn_rows;

    Some(GlimmerAneMlpPlan {
        k_t_gu,
        n_k_gu,
        n_t_gu,
        n_n_up,
        n_n_gate,
        gpu_up_rows,
        gpu_gate_rows,
        k_t_dn,
        n_k_dn,
        n_t_dn,
        n_n_dn,
        gpu_down_rows,
    })
}

struct GlimmerAnePools {
    gate_up: crate::ane::AneTilePool,
    down: crate::ane::AneTilePool,
}

struct GlimmerAneRuntime {
    bridge: crate::ane::AneBridgePipelines,
    pools: Mutex<GlimmerAnePools>,
    split_pct: usize,
}

/// Precomputed GPU buffers for Two-Phase exact `0-ULP` Cauchy-Schwarz `lm_head` pruning
/// (`GLIMMER_CAUCHY_LM_HEAD=1`). Only allocated when opted in (~3.23 MB for `V = 202,048`).
struct GlimmerCauchyLmHead {
    seg_norms: MtlBuffer,
    x_seg_norms: MtlBuffer,
    tau_atomic: MtlBuffer,
    seed_rows: usize,
}

impl GlimmerCauchyLmHead {
    fn resident_bytes(&self) -> usize {
        self.seg_norms.len() + self.x_seg_norms.len() + self.tau_atomic.len()
    }
}

/// Startup GPU-quantized 2-bit Gaussian Lloyd-Max draft `lm_head` (`GLIMMER_DRAFT_LMQ_BITS=2`).
/// Uses `{-107, -32, +32, +107}` centroids per 32-weight group (`10 B / 32 weights = 2.5 bpw`,
/// ~1/4 of Q8 BW, 0 disk bytes, 0 OOV across all 202,048 vocab rows).
pub struct GlimmerDraftLmq2 {
    pub q_codes: MtlBuffer,
    pub scales: MtlBuffer,
    pub quantize_ms: f64,
}

impl GlimmerDraftLmq2 {
    pub fn quantize_from_target(
        ctx: &MetalContext,
        output_weight: &MappedMetalSlice,
        dtype: GgmlType,
        iq_tables: &MtlBuffer,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<Self> {
        if vocab_size == 0 || hidden == 0 || !hidden.is_multiple_of(256) {
            bail!(
                "GlimmerDraftLmq2 requires vocab_size > 0 and hidden multiple of 256 (got {vocab_size} x {hidden})"
            );
        }
        let t0 = Instant::now();
        let n_grp = hidden / 32;
        let n_blocks = hidden / 256;
        let q_codes = MtlBuffer::alloc(&ctx.device, vocab_size * n_grp * 8)?;
        let scales = MtlBuffer::alloc(&ctx.device, vocab_size * n_grp * 2)?;

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        if dtype == GgmlType::Q4_K {
            let p = GlimmerLmq2Params {
                m: vocab_size as u32,
                n: hidden as u32,
                b: 0,
                fmt: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let pso = ctx.pipeline("glimmer_lmq2_quantize_q4k")?;
            MetalContext::dispatch_2d(
                &enc,
                pso,
                &[
                    (output_weight.buf.raw(), output_weight.inner_offset),
                    (q_codes.raw(), 0),
                    (scales.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&p))],
                (vocab_size, n_blocks, 1),
                (256, 1, 1),
            );
        } else {
            let fmt = glimmer_idx_fmt_for_dtype(dtype)?;
            let p = GlimmerLmq2Params {
                m: vocab_size as u32,
                n: hidden as u32,
                b: 0,
                fmt,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let pso = ctx.pipeline("glimmer_lmq2_quantize_iq")?;
            MetalContext::dispatch_2d(
                &enc,
                pso,
                &[
                    (output_weight.buf.raw(), output_weight.inner_offset),
                    (iq_tables.raw(), 0),
                    (q_codes.raw(), 0),
                    (scales.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p))],
                (vocab_size, n_blocks, 1),
                (256, 1, 1),
            );
        }
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
        if let Some(err) = cb.error() {
            bail!("Metal error during GlimmerDraftLmq2 quantization ({dtype:?}): {err:?}");
        }
        let quantize_ms = t0.elapsed().as_secs_f64() * 1000.0;
        ctx.register_resident(&[&q_codes, &scales]);
        Ok(Self {
            q_codes,
            scales,
            quantize_ms,
        })
    }

    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.q_codes.len() + self.scales.len()
    }
}

/// Native Rust + Metal 3.1/4.0 Muse Glimmer 1.5-30B inference engine.
pub struct GlimmerEngine {
    pub ctx: MetalContext,
    pub hp: GlimmerHyperParams,
    pub gguf_path: PathBuf,
    ssd: GgufSsdReader,
    embed_cache: Mutex<GlimmerEmbedCache>,
    output_weight: MappedMetalSlice,
    output_weight_dtype: GgmlType,
    output_norm: MappedMetalSlice,
    cauchy_lm_head: Option<GlimmerCauchyLmHead>,
    draft_lmq2: Option<GlimmerDraftLmq2>,
    iq_tables: MtlBuffer,
    layer_layouts: Vec<GlimmerLayerLayout>,
    weights: GlimmerWeightStore,
    s3_pack: Option<crate::s3_pack::S3ModelPack>,
    s3_pipes: Option<crate::s3_pack::S3Pipelines>,
    s3_cascade: crate::s3_pack::CascadeConfig,
    ane: Option<GlimmerAneRuntime>,
    tap_layers: [usize; 5],
    tap_after: bool,
    /// Validated at load via `iq_fd_probe` when `GLIMMER_FD_GEMV=1`.
    fd_gemv_active: bool,
    /// Engine-level default/override for Block-Sparse Deep-Context Attention (`GLIMMER_BLOCK_SPARSE`).
    block_sparse: bool,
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

        // Upload compact 21.0 KB IQ codebook lookup tables once and register in MTLResidencySet.
        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes())?;
        ctx.register_resident(&[&iq_tables]);

        // Opt-in Field-Denormal T=1 GEMV + Zero-LUT Quartic IQ4_XS (`GLIMMER_FD_GEMV=1`):
        // Run the 1,040-element hardware subnormal + quartic probe once at load; fall back cleanly on failure.
        let fd_gemv_active = if glimmer_fd_gemv_enabled() {
            let ok = probe_iq_field_denormal(&ctx);
            if !ok {
                eprintln!(
                    "[glimmer-fd] Hardware subnormal probe (iq_fd_probe) failed; falling back to standard T=1 GEMV"
                );
            }
            ok
        } else {
            false
        };
        let block_sparse = glimmer_block_sparse_enabled();

        let ssd = GgufSsdReader::open(&gguf)?;
        let emb_info = gguf.tensor("token_embd.weight")?.clone();
        let embed_cache = Mutex::new(GlimmerEmbedCache::new(emb_info)?);

        let output_weight_dtype = gguf.tensor("output.weight")?.dtype;
        if !output_weight_dtype.is_glimmer_quant() {
            bail!("Unsupported dtype {output_weight_dtype:?} for output.weight");
        }
        let output_weight = gguf.map_tensor_metal("output.weight", &ctx.device)?;
        let output_norm = gguf.map_tensor_metal("output_norm.weight", &ctx.device)?;

        // Opt-in ZeroLattice Cauchy-Schwarz per-row 8-segment L2 upper bounds (`GLIMMER_CAUCHY_LM_HEAD=1`)
        let cauchy_lm_head = if glimmer_cauchy_lm_head_enabled()
            && matches!(output_weight_dtype, GgmlType::Q4_K | GgmlType::Q6_K)
            && hp.logit_scale >= 0.0
        {
            let raw_all = output_weight
                .buf
                .as_slice::<u8>(output_weight.inner_offset + output_weight.byte_len);
            let raw_w =
                &raw_all[output_weight.inner_offset..output_weight.inner_offset + output_weight.byte_len];
            let seg_norms_u16 = compute_row_segment_l2_norms_f16(
                output_weight_dtype,
                raw_w,
                hp.vocab_size,
                hp.hidden,
            )?;
            let seg_norms = MtlBuffer::from_slice(&ctx.device, &seg_norms_u16)?;
            let x_seg_norms = MtlBuffer::alloc(&ctx.device, GLIMMER_CAUCHY_SEGS * 4)?;
            let tau_atomic = MtlBuffer::alloc(&ctx.device, 4)?;
            ctx.register_resident(&[&seg_norms, &x_seg_norms, &tau_atomic]);
            Some(GlimmerCauchyLmHead {
                seg_norms,
                x_seg_norms,
                tau_atomic,
                seed_rows: GLIMMER_CAUCHY_SEED_ROWS.min(hp.vocab_size).max(1),
            })
        } else {
            None
        };

        let draft_lmq2 = if glimmer_draft_lmq_bits() == 2 {
            let lmq = GlimmerDraftLmq2::quantize_from_target(
                &ctx,
                &output_weight,
                output_weight_dtype,
                &iq_tables,
                hp.vocab_size,
                hp.hidden,
            )?;
            eprintln!(
                "[glimmer-lmq2] GPU-quantized 2-bit Lloyd-Max draft lm_head ({} x {}, {:.1} MB, 0 OOV) in {:.1} ms",
                hp.vocab_size,
                hp.hidden,
                lmq.resident_bytes() as f64 / (1024.0 * 1024.0),
                lmq.quantize_ms,
            );
            Some(lmq)
        } else {
            None
        };

        // Build contiguous byte span layouts + per-tensor quant dtypes for all 52 transformer blocks.
        let mut layer_layouts = Vec::with_capacity(hp.num_layers);
        let mut max_layer_span = 0usize;
        for l in 0..hp.num_layers {
            let get_f32 = |suffix: &str| -> Result<&GgufTensorInfo> {
                let name = format!("blk.{l}.{suffix}");
                let info = gguf.tensor(&name)?;
                if info.dtype != GgmlType::F32 {
                    bail!("Layer norm tensor '{name}' expected F32, got {:?}", info.dtype);
                }
                Ok(info)
            };
            let get_quant = |suffix: &str| -> Result<&GgufTensorInfo> {
                let name = format!("blk.{l}.{suffix}");
                let info = gguf.tensor(&name)?;
                if !info.dtype.is_glimmer_quant() {
                    bail!(
                        "Layer weight tensor '{name}' has unsupported quant dtype {:?}",
                        info.dtype
                    );
                }
                Ok(info)
            };

            let t_attn_norm = get_f32("attn_norm.weight")?;
            let t_attn_q = get_quant("attn_q.weight")?;
            let t_attn_k = get_quant("attn_k.weight")?;
            let t_attn_v = get_quant("attn_v.weight")?;
            let t_attn_gate = get_quant("attn_gate.weight")?;
            let t_attn_q_norm = get_f32("attn_q_norm.weight")?;
            let t_attn_k_norm = get_f32("attn_k_norm.weight")?;
            let t_attn_output = get_quant("attn_output.weight")?;
            let t_post_attn_norm = get_f32("post_attention_norm.weight")?;
            let t_ffn_norm = get_f32("ffn_norm.weight")?;
            let t_ffn_gate = get_quant("ffn_gate.weight")?;
            let t_ffn_up = get_quant("ffn_up.weight")?;
            let t_ffn_down = get_quant("ffn_down.weight")?;
            let t_post_ffw_norm = get_f32("post_ffw_norm.weight")?;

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
                dtypes: GlimmerLayerDtypes {
                    attn_q: t_attn_q.dtype,
                    attn_k: t_attn_k.dtype,
                    attn_v: t_attn_v.dtype,
                    attn_gate: t_attn_gate.dtype,
                    attn_output: t_attn_output.dtype,
                    ffn_gate: t_ffn_gate.dtype,
                    ffn_up: t_ffn_up.dtype,
                    ffn_down: t_ffn_down.dtype,
                },
            });
        }

        let num_pinned = plan_pinned_layers(layer_cache_mib, hp.num_layers, max_layer_span);
        let s3_cascade = crate::s3_pack::cascade_config_from_env();
        let (s3_pack, s3_pipes) =
            if (layer_cache_mib.is_none() || num_pinned >= hp.num_layers)
                && crate::s3_pack::s3_pack_enabled_from_env()
            {
                let pack = crate::s3_pack::S3ModelPack::load_or_build(
                    &gguf,
                    &ctx.device,
                    hp.num_layers,
                    s3_cascade.is_active(),
                    false,
                )?;
                let pipes = crate::s3_pack::S3Pipelines::from_context(&ctx)?;
                let total_s3_bytes = output_norm.buf.len() as u64
                    + output_weight.buf.len() as u64
                    + pack.resident_bytes() as u64;
                if total_s3_bytes <= ctx.max_working_set_bytes() {
                    ctx.register_resident(&[&output_norm.buf, &output_weight.buf]);
                    pack.register_resident(&ctx);
                }
                (Some(pack), Some(pipes))
            } else {
                (None, None)
            };

        let weights = if layer_cache_mib.is_none() || num_pinned >= hp.num_layers {
            let mut layers = Vec::with_capacity(hp.num_layers);
            for lay in &layer_layouts {
                layers.push(gguf.map_range_metal(lay.file_offset, lay.span_bytes, &ctx.device)?);
            }
            // Pin resident weight buffers in MTLResidencySet when they fit within
            // recommendedMaxWorkingSetSize so macOS keeps weights wired across wide prefills.
            // Skip pinning raw GGUF weight slabs when `S3ModelPack` is active so unused GGUF
            // weight pages are never wired alongside `.pewters3`.
            if s3_pack.is_none() {
                let total_w_bytes: u64 = output_norm.buf.len() as u64
                    + output_weight.buf.len() as u64
                    + layers.iter().map(|s| s.buf.len() as u64).sum::<u64>();
                if total_w_bytes <= ctx.max_working_set_bytes() {
                    let mut res_bufs: Vec<&MtlBuffer> = Vec::with_capacity(layers.len() + 2);
                    res_bufs.push(&output_norm.buf);
                    res_bufs.push(&output_weight.buf);
                    for s in &layers {
                        res_bufs.push(&s.buf);
                    }
                    ctx.register_resident(&res_bufs);
                }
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

        // Optional hybrid concurrent GPU || ANE prefill (`PEWTER_ANE_PREFILL=1`):
        // Resident mode only (and when S3-Pack is not active), falling back silently to 100% Metal.
        let ane = if !weights.is_streamed()
            && s3_pack.is_none()
            && crate::ane::ane_prefill_enabled_from_env()
        {
            match (
                crate::ane::AneRuntime::new(),
                crate::ane::AneBridgePipelines::from_context(&ctx),
            ) {
                (Ok(rt), Ok(bridge)) => {
                    let split_pct =
                        crate::ane::ane_split_pct_from_env(GLIMMER_DEFAULT_ANE_SPLIT_PCT);
                    let mut gate_up = crate::ane::AneTilePool::new(rt);
                    let mut down = crate::ane::AneTilePool::new(rt);
                    // Pre-compile the primary B=512 MIL programs once at load (0 IOSurface RAM)
                    // so the very first 512-token prefill chunk incurs zero cold ANE compile latency.
                    if let Some(plan) = plan_glimmer_ane_mlp(hp.hidden, hp.inter, split_pct) {
                        if let Err(e) =
                            gate_up.get_or_compile_program(GLIMMER_MAX_PREFILL_CHUNK, plan.k_t_gu, plan.n_t_gu)
                                .and_then(|_| {
                                    down.get_or_compile_program(
                                        GLIMMER_MAX_PREFILL_CHUNK,
                                        plan.k_t_dn,
                                        plan.n_t_dn,
                                    )
                                })
                        {
                            eprintln!(
                                "[glimmer-ane] ANE B=512 pre-compile failed ({e}); will retry lazily or fall back to Metal GPU"
                            );
                        }
                    }
                    Some(GlimmerAneRuntime {
                        bridge,
                        pools: Mutex::new(GlimmerAnePools { gate_up, down }),
                        split_pct,
                    })
                }
                (Err(e), _) | (_, Err(e)) => {
                    eprintln!(
                        "[glimmer-ane] ANE prefill unavailable ({e}); falling back to 100% Metal GPU"
                    );
                    None
                }
            }
        } else {
            None
        };

        Ok((
            Self {
                ctx,
                hp,
                gguf_path: gguf_path.to_path_buf(),
                ssd,
                embed_cache,
                output_weight,
                output_weight_dtype,
                output_norm,
                cauchy_lm_head,
                draft_lmq2,
                iq_tables,
                layer_layouts,
                weights,
                s3_pack,
                s3_pipes,
                s3_cascade,
                ane,
                tap_layers: tap_layers.unwrap_or(GLIMMER_DEFAULT_TAP_LAYERS),
                tap_after,
                fd_gemv_active,
                block_sparse,
            },
            gguf,
        ))
    }

    pub fn set_tap_layers(&mut self, layers: [usize; 5]) {
        self.tap_layers = layers;
    }

    /// Enable or disable Block-Sparse Deep-Context Attention on this engine.
    #[inline]
    pub fn set_block_sparse(&mut self, on: bool) {
        self.block_sparse = on;
    }

    /// Whether Block-Sparse Deep-Context Attention is enabled on this engine.
    #[inline]
    pub fn block_sparse(&self) -> bool {
        self.block_sparse
    }

    /// Whether Field-Denormal T=1 GEMV (`GLIMMER_FD_GEMV=1`) passed `iq_fd_probe` and is active.
    #[inline]
    pub fn fd_gemv_active(&self) -> bool {
        self.fd_gemv_active
    }

    #[inline]
    pub fn is_streamed(&self) -> bool {
        self.weights.is_streamed()
    }

    /// Refresh `MTLResidencySet` (`requestResidency()`) between prefill chunks when weights
    /// are pinned resident so macOS never unwires weight pages mid-prefill (`#2725`).
    #[inline]
    pub fn keep_residency_warm(&self) {
        if !self.is_streamed() {
            self.ctx.register_resident(&[&self.iq_tables]);
        }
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

    #[inline]
    pub fn output_weight_dtype(&self) -> GgmlType {
        self.output_weight_dtype
    }

    #[inline]
    pub fn iq_tables_buf(&self) -> &MtlBuffer {
        &self.iq_tables
    }

    #[inline]
    pub fn draft_lmq2(&self) -> Option<&GlimmerDraftLmq2> {
        self.draft_lmq2.as_ref()
    }

    /// Gather raw BF16 token embeddings directly from the SSD-streamed cache (also used by DFlash-2).
    pub fn gather_embeddings_bf16(&self, tokens: &[u32], dst: &mut [u16]) -> Result<()> {
        let mut cache = self
            .embed_cache
            .lock()
            .map_err(|_| anyhow!("GlimmerEmbedCache mutex poisoned"))?;
        cache.gather_bf16(&self.ssd, tokens, dst)
    }

    /// Returns `true` when hybrid concurrent GPU || ANE prefill is initialized and active.
    #[inline]
    pub fn ane_prefill_active(&self) -> bool {
        self.ane.is_some()
    }

    /// Configured ANE row-split percentage (`PEWTER_ANE_SPLIT_PCT`) when ANE prefill is active.
    #[inline]
    pub fn ane_split_pct(&self) -> Option<usize> {
        self.ane.as_ref().map(|a| a.split_pct)
    }

    /// Active ephemeral ANE `IOSurface` scratch bytes (drops to `0` after `release_ane_scratch()`).
    pub fn ane_scratch_bytes(&self) -> usize {
        let Some(ref ane) = self.ane else {
            return 0;
        };
        ane.pools
            .lock()
            .map(|p| p.gate_up.scratch_bytes() + p.down.scratch_bytes())
            .unwrap_or(0)
    }

    /// Reclaim all ephemeral ANE `IOSurface` scratch buffers while keeping compiled ANE programs
    /// cached for instant reuse on subsequent prefills (0 extra decode RAM).
    pub fn release_ane_scratch(&self) {
        if let Some(ref ane) = self.ane
            && let Ok(mut pools) = ane.pools.lock()
        {
            pools.gate_up.release_scratch();
            pools.down.release_scratch();
        }
    }

    pub fn active_ram_bytes(&self, state: &GlimmerState) -> usize {
        let embed_bytes = self
            .embed_cache
            .lock()
            .map(|c| c.cache_bytes())
            .unwrap_or(0);
        let layer_w_bytes = if let Some(s3) = &self.s3_pack {
            s3.resident_bytes()
        } else {
            self.weights.resident_bytes()
        };
        self.output_weight.byte_len
            + self.output_norm.byte_len
            + self.cauchy_lm_head.as_ref().map_or(0, |c| c.resident_bytes())
            + self.draft_lmq2.as_ref().map_or(0, |l| l.resident_bytes())
            + self.iq_tables.len()
            + layer_w_bytes
            + state.resident_bytes()
            + embed_bytes
            + self.ane_scratch_bytes()
    }

    fn encode_iq_transpose_x(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        xt_buf: &ProtocolObject<dyn MTLBuffer>,
        k: usize,
        b: usize,
    ) -> Result<()> {
        let name = match b {
            2 => "iq_transpose_x2",
            3 => "iq_transpose_x3",
            4 => "iq_transpose_x4",
            _ => return Ok(()),
        };
        let pso = self.ctx.pipeline(name)?;
        let k_u32 = k as u32;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(x_buf, x_off), (xt_buf, 0)],
            &[(2, bytemuck::bytes_of(&k_u32))],
            (k.div_ceil(256), 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_proj(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        xt_buf: Option<&ProtocolObject<dyn MTLBuffer>>,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        w_dtype: GgmlType,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        self.encode_quant_proj_strided(
            enc, x_buf, x_off, xt_buf, w_buf, w_off, w_dtype, y_buf, y_off, m, n, b, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_proj_strided(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        xt_buf: Option<&ProtocolObject<dyn MTLBuffer>>,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        w_dtype: GgmlType,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
        y_stride: usize,
    ) -> Result<()> {
        debug_assert!(y_stride == 0 || b > 16);
        let verify_b24 = glimmer_verify_b24_enabled();
        let trim_prefill = b > 16 && glimmer_partial_tile_trim_enabled();
        let p = Q4kGemvParams {
            m: m as u32,
            n: n as u32,
            b: b as u32,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: y_stride as u32,
            pad1: u32::from(trim_prefill),
        };
        if w_dtype == GgmlType::Q4_K {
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
            } else if verify_b24 && (2..=4).contains(&b) {
                let pso = self.ctx.pipeline(match b {
                    2 => "q4k_gemv_t2",
                    3 => "q4k_gemv_t3",
                    _ => "q4k_gemv_t4",
                })?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            } else if b <= 8 {
                let pso = self.ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_gemv_smallb_b8",
                    "q4k_gemv_smallb_b8_ora",
                    "q4k_gemv_smallb_b8_regreuse",
                    "q4k_gemv_smallb_b8_ora_regreuse",
                ]))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (32, 1, 1),
                );
            } else if b <= 16 {
                let pso = self.ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_gemv_smallb",
                    "q4k_gemv_smallb_ora",
                    "q4k_gemv_smallb_regreuse",
                    "q4k_gemv_smallb_ora_regreuse",
                ]))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            } else if use_quant_prefill_bm64(b) {
                let pso = self.ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_gemm_prefill_bm64",
                    "q4k_gemm_prefill_bm64_ora",
                    "q4k_gemm_prefill_bm64_regreuse",
                    "q4k_gemm_prefill_bm64_ora_regreuse",
                ]))?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), b.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_gemm_prefill",
                    "q4k_gemm_prefill_ora",
                    "q4k_gemm_prefill_regreuse",
                    "q4k_gemm_prefill_ora_regreuse",
                ]))?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(64), b.div_ceil(32), 1),
                    (128, 1, 1),
                );
            }
            return Ok(());
        }

        let prefix = iq_kernel_prefix(w_dtype)?;
        let ora_t14 = iq_ora_suffix(w_dtype, false);
        let ora_mma = iq_ora_suffix(w_dtype, true);
        let bufs = [
            (x_buf, x_off),
            (w_buf, w_off),
            (y_buf, y_off),
            (self.iq_tables.raw(), 0),
        ];
        if b == 1 {
            let (rows_tg, tgs) = iq_t1_rows_tgs(w_dtype);
            let use_fd = self.fd_gemv_active
                && matches!(w_dtype, GgmlType::IQ4_XS | GgmlType::Q5_K | GgmlType::Q6_K);
            let pso = if use_fd {
                self.ctx.pipeline(&format!("iq_{prefix}_gemv_t1_fd"))?
            } else {
                self.ctx.pipeline(&format!("iq_{prefix}_gemv_t1{ora_t14}"))?
            };
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if verify_b24 && (2..=4).contains(&b) {
            let (rows_tg, tgs) = iq_t24_rows_tgs(w_dtype);
            if let Some(xt) = xt_buf {
                let xt_bufs = [
                    (xt, 0),
                    (w_buf, w_off),
                    (y_buf, y_off),
                    (self.iq_tables.raw(), 0),
                ];
                let pso = self
                    .ctx
                    .pipeline(&format!("iq_{prefix}_gemv_t{b}_xt{ora_t14}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &xt_bufs,
                    &[(4, bytemuck::bytes_of(&p))],
                    (m.div_ceil(rows_tg), 1, 1),
                    (tgs, 1, 1),
                );
            } else {
                let pso = self
                    .ctx
                    .pipeline(&format!("iq_{prefix}_gemv_t{b}{ora_t14}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(4, bytemuck::bytes_of(&p))],
                    (m.div_ceil(rows_tg), 1, 1),
                    (tgs, 1, 1),
                );
            }
        } else if verify_b24 && b <= 8 {
            let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(w_dtype);
            let pso = self
                .ctx
                .pipeline(&format!("iq_{prefix}_gemv_smallb_b8{ora_mma}"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(sb_rows), 1, 1),
                (sb_tgs, 1, 1),
            );
        } else if b <= 16 {
            let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(w_dtype);
            let pso = self
                .ctx
                .pipeline(&format!("iq_{prefix}_gemv_smallb{ora_mma}"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(sb_rows), 1, 1),
                (sb_tgs, 1, 1),
            );
        } else if use_quant_prefill_bm64(b) {
            let pso = self
                .ctx
                .pipeline(&format!("iq_{prefix}_gemm_prefill_bm64{ora_mma}"))?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), b.div_ceil(64), 1),
                (128, 1, 1),
            );
        } else {
            let pso = self
                .ctx
                .pipeline(&format!("iq_{prefix}_gemm_prefill{ora_mma}"))?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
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

    /// Encode steps 1..6 of layer `layer_idx` up to FFN-normalized `sc.x_norm` ready.
    /// Returns `Ok(true)` when `skip_post_kv` terminated the layer early after KV write.
    #[allow(clippy::too_many_arguments)]
    fn encode_layer_pre_mlp(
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
        prenorm_ready: bool,
        skip_post_kv: bool,
    ) -> Result<bool> {
        let offs = &self.layer_layouts[layer_idx].offsets;
        let dtypes = &self.layer_layouts[layer_idx].dtypes;
        let kv = &state.kv_layers[layer_idx];
        let sc = &state.scratch;
        let hp = &self.hp;

        // Layer-0 entering tap fallback (only if custom tap_layers includes layer 0;
        // default [2, 14, 26, 38, 50] are written inline by the preceding layer's fused post_ffw!).
        if layer_idx == 0
            && !self.tap_after
            && let Some((taps_buf, base_off)) = tap_out
            && let Some(slot) = self.tap_layers.iter().position(|&l| l == 0)
        {
            enc.endEncoding();
            self.encode_tap_blit(cb, &sc.h, taps_buf, base_off, slot, t_len);
            *enc = MetalContext::new_concurrent_encoder(cb);
        }

        let pso_rms = self.ctx.pipeline("glimmer_rmsnorm")?;
        let pso_post_pre = self.ctx.pipeline("glimmer_post_norm_add_prenorm")?;
        let v_unroll = glimmer_v_unroll();
        let (q8_1pass_name, q8_p1_name) = match v_unroll {
            8 => (
                "glimmer_gqa_attn_gated_1pass_vu8",
                "glimmer_gqa_attn_gated_p1_vu8",
            ),
            16 => (
                "glimmer_gqa_attn_gated_1pass_vu16",
                "glimmer_gqa_attn_gated_p1_vu16",
            ),
            _ => ("glimmer_gqa_attn_gated_1pass", "glimmer_gqa_attn_gated_p1"),
        };
        let (pso_qk_rope, pso_attn_1pass, pso_attn_p1, attn_tg) = match kv.quant {
            GlimmerKvQuant::Q8 => (
                self.ctx.pipeline("glimmer_qk_norm_rope_kv_write")?,
                self.ctx.pipeline(q8_1pass_name)?,
                self.ctx.pipeline(q8_p1_name)?,
                (32, 4, 1),
            ),
            GlimmerKvQuant::K8V4 => (
                self.ctx.pipeline("glimmer_kv_write_k8v4")?,
                self.ctx.pipeline("glimmer_gqa_attn_gated_k8v4_1pass")?,
                self.ctx.pipeline("glimmer_gqa_attn_gated_k8v4_p1")?,
                (32, 4, 1),
            ),
            GlimmerKvQuant::Tq4 => (
                self.ctx.pipeline("glimmer_qk_norm_rope_kv_write_tq4")?,
                self.ctx.pipeline("glimmer_gqa_attn_gated_tq4_1pass")?,
                self.ctx.pipeline("glimmer_gqa_attn_gated_tq4_p1")?,
                (32, 8, 1),
            ),
        };
        let pso_attn_p2 = self.ctx.pipeline("glimmer_gqa_attn_gated_p2")?;

        // 1. attn_norm: h -> x_norm (skipped when fused into previous layer's post_ffw_norm!)
        if !prenorm_ready {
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
        }

        let s3_ctx = match (&self.s3_pack, &self.s3_pipes, state.s3_scratch.as_ref()) {
            (Some(pack), Some(pipes), Some(s3_sc)) => Some((&pack.layers[layer_idx], pipes, s3_sc)),
            _ => None,
        };

        // 2. CONCURRENT Q, K, V, Gate projections reading immutable `x_norm` into disjoint buffers.
        //    When `skip_post_kv` is active on the final untapped layer of a non-final prefill chunk
        //    (`#11820`), only K and V are needed to populate the KV cache.
        if let Some((s3_lay, s3_pipes, s3_sc)) = s3_ctx {
            s3_pipes.encode_fwht128(
                enc,
                sc.x_norm.raw(),
                0,
                s3_sc.x_rot.raw(),
                0,
                t_len,
                hp.hidden,
            );
            MetalContext::barrier_all(enc);
            if !skip_post_kv {
                s3_pipes.encode_linear(
                    enc,
                    s3_sc.x_rot.raw(),
                    0,
                    &s3_lay.attn_q,
                    sc.q_buf.raw(),
                    0,
                    t_len,
                    false,
                );
            }
            s3_pipes.encode_linear(
                enc,
                s3_sc.x_rot.raw(),
                0,
                &s3_lay.attn_k,
                sc.k_buf.raw(),
                0,
                t_len,
                false,
            );
            s3_pipes.encode_linear(
                enc,
                s3_sc.x_rot.raw(),
                0,
                &s3_lay.attn_v,
                sc.v_buf.raw(),
                0,
                t_len,
                false,
            );
            if !skip_post_kv {
                s3_pipes.encode_linear(
                    enc,
                    s3_sc.x_rot.raw(),
                    0,
                    &s3_lay.attn_gate,
                    sc.gate_buf.raw(),
                    0,
                    t_len,
                    false,
                );
            }
            MetalContext::barrier_all(enc);
        } else {
            let verify_b24 = glimmer_verify_b24_enabled();
            let qkvg_xt = if verify_b24
                && (2..=4).contains(&t_len)
                && ((!skip_post_kv
                    && (dtypes.attn_q != GgmlType::Q4_K || dtypes.attn_gate != GgmlType::Q4_K))
                    || dtypes.attn_k != GgmlType::Q4_K
                    || dtypes.attn_v != GgmlType::Q4_K)
            {
                self.encode_iq_transpose_x(
                    enc,
                    sc.x_norm.raw(),
                    0,
                    sc.xt_buf.raw(),
                    hp.hidden,
                    t_len,
                )?;
                MetalContext::barrier_all(enc);
                Some(sc.xt_buf.raw())
            } else {
                None
            };
            if !skip_post_kv {
                self.encode_quant_proj(
                    enc,
                    sc.x_norm.raw(),
                    0,
                    qkvg_xt,
                    w_buf,
                    w_base + offs.attn_q,
                    dtypes.attn_q,
                    sc.q_buf.raw(),
                    0,
                    hp.q_dim,
                    hp.hidden,
                    t_len,
                )?;
            }
            self.encode_quant_proj(
                enc,
                sc.x_norm.raw(),
                0,
                qkvg_xt,
                w_buf,
                w_base + offs.attn_k,
                dtypes.attn_k,
                sc.k_buf.raw(),
                0,
                hp.kv_dim,
                hp.hidden,
                t_len,
            )?;
            self.encode_quant_proj(
                enc,
                sc.x_norm.raw(),
                0,
                qkvg_xt,
                w_buf,
                w_base + offs.attn_v,
                dtypes.attn_v,
                sc.v_buf.raw(),
                0,
                hp.kv_dim,
                hp.hidden,
                t_len,
            )?;
            if !skip_post_kv {
                self.encode_quant_proj(
                    enc,
                    sc.x_norm.raw(),
                    0,
                    qkvg_xt,
                    w_buf,
                    w_base + offs.attn_gate,
                    dtypes.attn_gate,
                    sc.gate_buf.raw(),
                    0,
                    hp.q_dim,
                    hp.hidden,
                    t_len,
                )?;
            }
            MetalContext::barrier_all(enc);
        }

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

        // `#11820`: On non-final prefill chunks, the final untapped layer only needs its KV
        // cache populated — skip Attention, O_proj, post-norms, and the entire dense MLP!
        if skip_post_kv {
            return Ok(true);
        }

        // 4. Hardware MMA GQA 32Q/2KV FlashAttention over Q8_0 KV + fused sigmoid(gate) * attn_out
        //    - Multi-row (`R=2`) KV-sharing GQA=16 Split-K (`glimmer_gqa_attn_gated_r2_p1`) for
        //      Q8 `T >= 2` (`GLIMMER_R2_KVSHARE`, default ON), halving KV DRAM traffic over one 4 KiB KV tile!
        //    - Single-pass `glimmer_gqa_attn_gated_1pass` for decode/verify (`T=1`, or `GLIMMER_R2_KVSHARE=0`,
        //      `eff_keys <= 4096`), eliminating p2 merge dispatches (`#11819`).
        //    - Wave-aligned BK=16 balanced Split-K (`p1 + p2`) for `eff_keys > 4096` and prefill `T > 16`.
        let eff_keys = if kv.window > 0 {
            (pos0 + t_len).min(kv.window as usize)
        } else {
            pos0 + t_len
        };
        let bsa_enabled = self.block_sparse || state.block_sparse;
        let bsa_active = use_glimmer_block_sparse(bsa_enabled, kv.window, pos0, t_len)
            && kv.bsa_blk_k.is_some()
            && sc.bsa_scores.is_some()
            && sc.bsa_selected.is_some();
        if bsa_active
            && let (Some(bsa_blk_k), Some(bsa_scores), Some(bsa_selected)) = (
                kv.bsa_blk_k.as_ref(),
                sc.bsa_scores.as_ref(),
                sc.bsa_selected.as_ref(),
            )
        {
            // 4-BSA. Training-Free GPU-Resident Block-Sparse Deep-Context Attention
            //        (13 global NoPE layers, pos > 3200, decode/verify T <= 16).
            let completed_blocks = if tree.is_some() {
                pos0 / BSA_BLOCK_SIZE
            } else {
                (pos0 + t_len) / BSA_BLOCK_SIZE
            };
            if kv.bsa_valid_blocks < completed_blocks {
                let n_new = completed_blocks - kv.bsa_valid_blocks;
                let summary_p = GlimmerBsaSummaryParams {
                    blk_start: kv.bsa_valid_blocks as u32,
                    n_blocks: n_new as u32,
                    k_cap: kv.k_cap as u32,
                    num_kv_heads: hp.n_kv_heads as u32,
                    kv_fmt: match kv.quant {
                        GlimmerKvQuant::Q8 | GlimmerKvQuant::K8V4 => 0,
                        GlimmerKvQuant::Tq4 => 1,
                    },
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                let pso_sum = self.ctx.pipeline("glimmer_bsa_update_k_summary")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_sum,
                    &[
                        (kv.k_q.raw(), 0),
                        (kv.k_s.raw(), 0),
                        (bsa_blk_k.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&summary_p))],
                    (n_new, hp.n_kv_heads, 1),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(enc);
            }

            let n_blocks = (pos0 + t_len).div_ceil(BSA_BLOCK_SIZE);
            let sink_blocks = BSA_SINK_BLOCKS.min(n_blocks);
            let local_start_block = n_blocks.saturating_sub(BSA_LOCAL_BLOCKS).max(sink_blocks);
            let n_middle = local_start_block.saturating_sub(sink_blocks);
            let k_sel = BSA_TOP_K_BLOCKS.min(n_middle);
            let n_local = n_blocks.saturating_sub(local_start_block);
            let total_sel = sink_blocks + k_sel + n_local;

            let sel_p = GlimmerBsaSelectParams {
                t: t_len as u32,
                num_q_heads: hp.n_heads as u32,
                num_kv_heads: hp.n_kv_heads as u32,
                n_blocks: n_blocks as u32,
                sink_blocks: sink_blocks as u32,
                top_k_blocks: k_sel as u32,
                local_start_block: local_start_block as u32,
                score_stride: sc.bsa_score_cap as u32,
                sel_stride: total_sel as u32,
                scale: hp.attn_scale,
                pad0: 0,
                pad1: 0,
            };
            if n_middle > k_sel {
                let pso_score = self.ctx.pipeline("glimmer_bsa_score_blocks")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_score,
                    &[
                        (sc.q_buf.raw(), 0),
                        (bsa_blk_k.raw(), 0),
                        (bsa_scores.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&sel_p))],
                    (n_middle, hp.n_kv_heads, 1),
                    (32, 4, 1),
                );
                MetalContext::barrier_all(enc);
            }
            let pso_topk = self.ctx.pipeline("glimmer_bsa_topk_blocks")?;
            MetalContext::dispatch_2d(
                enc,
                pso_topk,
                &[(bsa_scores.raw(), 0), (bsa_selected.raw(), 0)],
                &[(2, bytemuck::bytes_of(&sel_p))],
                (1, hp.n_kv_heads, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            let sparse_eff_keys = (total_sel * BSA_BLOCK_SIZE).min(eff_keys);
            let splits = choose_glimmer_attn_splits_for_layer(t_len, sparse_eff_keys, false, false)
                .min(total_sel as u32)
                .max(1);
            let bsa_attn_p = GlimmerBsaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: kv.k_cap as u32,
                num_q_heads: hp.n_heads as u32,
                num_kv_heads: hp.n_kv_heads as u32,
                splits,
                has_gate: 1,
                total_sel: total_sel as u32,
                kv_fmt: u32::from(kv.quant == GlimmerKvQuant::K8V4),
                is_tree: is_tree_u32,
                scale: hp.attn_scale,
                use_sqs: u32::from(glimmer_swa_half_splitk_enabled()),
                tree_depths,
                tree_anc_mask,
            };
            let (pso_bsa_part, bsa_tg) = match kv.quant {
                GlimmerKvQuant::Tq4 => (
                    self.ctx.pipeline("glimmer_attn_global_bsa_splitk_part_tq4")?,
                    (32, 8, 1),
                ),
                GlimmerKvQuant::Q8 | GlimmerKvQuant::K8V4 => (
                    self.ctx.pipeline("glimmer_attn_global_bsa_splitk_part")?,
                    (32, 4, 1),
                ),
            };
            MetalContext::dispatch_3d(
                enc,
                pso_bsa_part,
                &[
                    (sc.q_buf.raw(), 0),
                    (kv.k_q.raw(), 0),
                    (kv.k_s.raw(), 0),
                    (kv.v_q.raw(), 0),
                    (kv.v_s.raw(), 0),
                    (sc.gate_buf.raw(), 0),
                    (bsa_selected.raw(), 0),
                    (sc.attn_out.raw(), 0),
                    (sc.part_o.raw(), 0),
                    (sc.part_m.raw(), 0),
                    (sc.part_l.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&bsa_attn_p))],
                (1, hp.n_kv_heads, t_len * splits as usize),
                bsa_tg,
            );
            MetalContext::barrier_all(enc);
            if splits > 1 {
                let p2_p = GlimmerGqaAttnParams {
                    t: t_len as u32,
                    pos0: pos0 as u32,
                    k_cap: kv.k_cap as u32,
                    window: 0,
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
                    pso_attn_p2,
                    &[
                        (sc.part_o.raw(), 0),
                        (sc.part_m.raw(), 0),
                        (sc.part_l.raw(), 0),
                        (sc.gate_buf.raw(), 0),
                        (sc.attn_out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&p2_p))],
                    (1, hp.n_heads, t_len),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(enc);
            }
        } else {
        let force_swa_ring4 = glimmer_swa_ring4_env_override() == Some(true)
            && use_glimmer_swa_ring4_direct_l1(
                &self.ctx,
                kv.quant,
                kv.window,
                hp.n_heads,
                hp.n_kv_heads,
                t_len,
                eff_keys,
            );
        let is_swa = kv.window > 0;
        let swa_half_splitk = glimmer_swa_half_splitk_enabled();
        let use_r2 = !force_swa_ring4
            && use_glimmer_r2_kvshare(kv.quant, hp.n_heads, hp.n_kv_heads, t_len);
        let use_1pass = !use_r2 && use_glimmer_attn_1pass(t_len, eff_keys);
        let splits: u32 = if use_r2 {
            choose_glimmer_r2_splits_for_layer(t_len, eff_keys, is_swa, swa_half_splitk)
        } else if use_1pass {
            1
        } else {
            choose_glimmer_attn_splits_for_layer(t_len, eff_keys, is_swa, swa_half_splitk)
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
            pad1: u32::from(!swa_half_splitk),
            pad2: 0,
            tree_depths,
            tree_anc_mask,
        };
        if force_swa_ring4
            || (!use_r2
                && use_glimmer_swa_ring4_direct_l1(
                    &self.ctx,
                    kv.quant,
                    kv.window,
                    hp.n_heads,
                    hp.n_kv_heads,
                    t_len,
                    eff_keys,
                ))
        {
            let pso_swa_l1 = self.ctx.pipeline("glimmer_gqa_swa_ring4_direct_l1")?;
            MetalContext::dispatch_3d(
                enc,
                pso_swa_l1,
                &[
                    (sc.q_buf.raw(), 0),
                    (kv.k_q.raw(), 0),
                    (kv.k_s.raw(), 0),
                    (kv.v_q.raw(), 0),
                    (kv.v_s.raw(), 0),
                    (sc.gate_buf.raw(), 0),
                    (sc.attn_out.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn_p))],
                (4, hp.n_kv_heads, t_len),
                (32, 4, 1),
            );
            MetalContext::barrier_all(enc);
        } else if use_r2 {
            let pso_r2_p1 = self.ctx.pipeline("glimmer_gqa_attn_gated_r2_p1")?;
            let q_pairs = t_len.div_ceil(2);
            MetalContext::dispatch_3d(
                enc,
                pso_r2_p1,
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
                (1, hp.n_kv_heads, q_pairs * splits as usize),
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
        } else if use_1pass {
            MetalContext::dispatch_3d(
                enc,
                pso_attn_1pass,
                &[
                    (sc.q_buf.raw(), 0),
                    (kv.k_q.raw(), 0),
                    (kv.k_s.raw(), 0),
                    (kv.v_q.raw(), 0),
                    (kv.v_s.raw(), 0),
                    (sc.gate_buf.raw(), 0),
                    (sc.attn_out.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn_p))],
                (1, hp.n_kv_heads, t_len),
                attn_tg,
            );
            MetalContext::barrier_all(enc);
        } else {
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
                attn_tg,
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
        }
        }

        // 5. o_proj -> post_attention_norm + residual add into h
        if let Some((s3_lay, s3_pipes, s3_sc)) = s3_ctx {
            s3_pipes.encode_fwht128(
                enc,
                sc.attn_out.raw(),
                0,
                s3_sc.x_rot.raw(),
                0,
                t_len,
                hp.q_dim,
            );
            MetalContext::barrier_all(enc);
            s3_pipes.encode_linear(
                enc,
                s3_sc.x_rot.raw(),
                0,
                &s3_lay.attn_output,
                sc.o_out.raw(),
                0,
                t_len,
                false,
            );
        } else {
            let o_xt = if glimmer_verify_b24_enabled()
                && (2..=4).contains(&t_len)
                && dtypes.attn_output != GgmlType::Q4_K
            {
                self.encode_iq_transpose_x(
                    enc,
                    sc.attn_out.raw(),
                    0,
                    sc.xt_buf.raw(),
                    hp.q_dim,
                    t_len,
                )?;
                MetalContext::barrier_all(enc);
                Some(sc.xt_buf.raw())
            } else {
                None
            };
            self.encode_quant_proj(
                enc,
                sc.attn_out.raw(),
                0,
                o_xt,
                w_buf,
                w_base + offs.attn_output,
                dtypes.attn_output,
                sc.o_out.raw(),
                0,
                hp.hidden,
                hp.q_dim,
                t_len,
            )?;
        }
        MetalContext::barrier_all(enc);

        // 5 & 6. Fused post_attention_norm + residual add into h -> ffn_norm into x_norm (1 dispatch!)
        let post_attn_pre_ffn_p = GlimmerPostNormAddPreNormParams {
            t: t_len as u32,
            d: hp.hidden as u32,
            eps_post: hp.post_norm_eps,
            eps_next: hp.rms_eps,
            next_norm_mode: 1,
            write_tap: 0,
            tap_row_stride: 0,
            tap_slot_offset: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_post_pre,
            &[
                (sc.h.raw(), 0),
                (sc.o_out.raw(), 0),
                (w_buf, w_base + offs.post_attention_norm),
                (w_buf, w_base + offs.ffn_norm),
                (sc.x_norm.raw(), 0),
                (sc.h.raw(), 0), // unused when write_tap == 0
            ],
            &[(6, bytemuck::bytes_of(&post_attn_pre_ffn_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);
        Ok(false)
    }

    /// Encode step 8b: fused `post_ffw_norm` + residual add into `h` + optional inline DFlash-2 tap
    /// write + optional next-layer `attn_norm` (or `output_norm`) into `x_norm`.
    #[allow(clippy::too_many_arguments)]
    fn encode_layer_post_ffw(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &GlimmerState,
        layer_idx: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_base: usize,
        t_len: usize,
        tap_out: Option<(&MtlBuffer, usize)>,
        next_norm: Option<(&ProtocolObject<dyn MTLBuffer>, usize, u32)>,
    ) -> Result<()> {
        let offs = &self.layer_layouts[layer_idx].offsets;
        let sc = &state.scratch;
        let hp = &self.hp;
        let pso_post_pre = self.ctx.pipeline("glimmer_post_norm_add_prenorm")?;

        let inline_tap_slot = tap_out.and_then(|_| {
            let match_layer = if self.tap_after {
                layer_idx
            } else {
                layer_idx + 1
            };
            self.tap_layers.iter().position(|&l| l == match_layer)
        });
        let (tap_raw, tap_off, write_tap, tap_row_stride, tap_slot_offset) =
            match (tap_out, inline_tap_slot) {
                (Some((taps_buf, base_off)), Some(slot)) => (
                    taps_buf.raw(),
                    base_off,
                    1u32,
                    (5 * hp.hidden) as u32,
                    (slot * hp.hidden) as u32,
                ),
                _ => (sc.h.raw(), 0usize, 0u32, 0u32, 0u32),
            };
        let (next_w_raw, next_w_off, next_norm_mode) = match next_norm {
            Some((nw_buf, nw_off, mode)) => (nw_buf, nw_off, mode),
            None => (w_buf, w_base + offs.post_ffw_norm, 0u32),
        };
        let post_ffw_pre_next_p = GlimmerPostNormAddPreNormParams {
            t: t_len as u32,
            d: hp.hidden as u32,
            eps_post: hp.post_norm_eps,
            eps_next: hp.rms_eps,
            next_norm_mode,
            write_tap,
            tap_row_stride,
            tap_slot_offset,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_post_pre,
            &[
                (sc.h.raw(), 0),
                (sc.down_out.raw(), 0),
                (w_buf, w_base + offs.post_ffw_norm),
                (next_w_raw, next_w_off),
                (sc.x_norm.raw(), 0),
                (tap_raw, tap_off),
            ],
            &[(6, bytemuck::bytes_of(&post_ffw_pre_next_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);
        Ok(())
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
        prenorm_ready: bool,
        next_norm: Option<(&ProtocolObject<dyn MTLBuffer>, usize, u32)>,
        skip_post_kv: bool,
    ) -> Result<()> {
        if self.encode_layer_pre_mlp(
            cb,
            enc,
            state,
            layer_idx,
            w_buf,
            w_base,
            t_len,
            pos0,
            tap_out,
            tree,
            prenorm_ready,
            skip_post_kv,
        )? {
            return Ok(());
        }

        let offs = &self.layer_layouts[layer_idx].offsets;
        let dtypes = &self.layer_layouts[layer_idx].dtypes;
        let sc = &state.scratch;
        let hp = &self.hp;
        let pso_swiglu = self.ctx.pipeline("glimmer_swiglu")?;
        let s3_ctx = match (&self.s3_pack, &self.s3_pipes, state.s3_scratch.as_ref()) {
            (Some(pack), Some(pipes), Some(s3_sc)) => Some((&pack.layers[layer_idx], pipes, s3_sc)),
            _ => None,
        };

        // 7 & 8. FFN SwiGLU + ffn_down -> post_ffw_norm + residual add into h
        if let Some((s3_lay, s3_pipes, s3_sc)) = s3_ctx {
            s3_pipes.encode_fwht128(
                enc,
                sc.x_norm.raw(),
                0,
                s3_sc.x_rot.raw(),
                0,
                t_len,
                hp.hidden,
            );
            MetalContext::barrier_all(enc);
            if t_len == 1 && self.s3_cascade.is_active() && s3_lay.mlp.supports_cascade() {
                s3_pipes.encode_mlp_cascade_t1(
                    enc,
                    s3_sc.x_rot.raw(),
                    0,
                    &s3_lay.mlp,
                    layer_idx,
                    sc.down_out.raw(),
                    0,
                    false,
                    &self.s3_cascade,
                    s3_sc,
                )?;
                MetalContext::barrier_all(enc);
            } else {
                if t_len == 1 {
                    s3_pipes.encode_swiglu_pair_t1(
                        enc,
                        s3_sc.x_rot.raw(),
                        0,
                        &s3_lay.mlp.gate,
                        &s3_lay.mlp.up,
                        sc.mlp_mid.raw(),
                        0,
                        false,
                    );
                    MetalContext::barrier_all(enc);
                } else {
                    s3_pipes.encode_linear(
                        enc,
                        s3_sc.x_rot.raw(),
                        0,
                        &s3_lay.mlp.gate,
                        sc.ffn_gate.raw(),
                        0,
                        t_len,
                        false,
                    );
                    s3_pipes.encode_linear(
                        enc,
                        s3_sc.x_rot.raw(),
                        0,
                        &s3_lay.mlp.up,
                        sc.ffn_up.raw(),
                        0,
                        t_len,
                        false,
                    );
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
                s3_pipes.encode_fwht128(
                    enc,
                    sc.mlp_mid.raw(),
                    0,
                    s3_sc.x_rot.raw(),
                    0,
                    t_len,
                    hp.inter,
                );
                MetalContext::barrier_all(enc);
                s3_pipes.encode_linear(
                    enc,
                    s3_sc.x_rot.raw(),
                    0,
                    &s3_lay.mlp.down,
                    sc.down_out.raw(),
                    0,
                    t_len,
                    false,
                );
                MetalContext::barrier_all(enc);
            }
        } else {
            // 7. FFN SwiGLU: fused `q4k_swiglu_pair_t1` (T=1) / specialized `q4k_swiglu_pair_t{2,3,4}`
            //    (`GLIMMER_VERIFY_B24`) when BOTH gate and up are Q4_K; otherwise concurrent gate+up -> glimmer_swiglu
            let verify_b24 = glimmer_verify_b24_enabled();
            if dtypes.ffn_gate == GgmlType::Q4_K
                && dtypes.ffn_up == GgmlType::Q4_K
                && (t_len == 1 || (verify_b24 && (2..=4).contains(&t_len)))
            {
                let pso_pair = self.ctx.pipeline(match t_len {
                    1 => "q4k_swiglu_pair_t1",
                    2 => "q4k_swiglu_pair_t2",
                    3 => "q4k_swiglu_pair_t3",
                    _ => "q4k_swiglu_pair_t4",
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
                let gu_xt = if verify_b24
                    && (2..=4).contains(&t_len)
                    && (dtypes.ffn_gate != GgmlType::Q4_K || dtypes.ffn_up != GgmlType::Q4_K)
                {
                    self.encode_iq_transpose_x(
                        enc,
                        sc.x_norm.raw(),
                        0,
                        sc.xt_buf.raw(),
                        hp.hidden,
                        t_len,
                    )?;
                    MetalContext::barrier_all(enc);
                    Some(sc.xt_buf.raw())
                } else {
                    None
                };
                self.encode_quant_proj(
                    enc,
                    sc.x_norm.raw(),
                    0,
                    gu_xt,
                    w_buf,
                    w_base + offs.ffn_gate,
                    dtypes.ffn_gate,
                    sc.ffn_gate.raw(),
                    0,
                    hp.inter,
                    hp.hidden,
                    t_len,
                )?;
                self.encode_quant_proj(
                    enc,
                    sc.x_norm.raw(),
                    0,
                    gu_xt,
                    w_buf,
                    w_base + offs.ffn_up,
                    dtypes.ffn_up,
                    sc.ffn_up.raw(),
                    0,
                    hp.inter,
                    hp.hidden,
                    t_len,
                )?;
                MetalContext::barrier_all(enc);

                // Opt-in `GLIMMER_FUSED_EPILOGUE=1`: on non-paired T=1 paths with Q4_K down_proj,
                // compute `bf16(silu(g)*u)` inline during `q4k_down_swiglu_t1` input staging,
                // eliminating the separate `glimmer_swiglu` dispatch, `mlp_mid` DRAM roundtrip, and barrier!
                if t_len == 1
                    && dtypes.ffn_down == GgmlType::Q4_K
                    && glimmer_fused_epilogue_enabled()
                {
                    let pso_down_sw = self.ctx.pipeline("q4k_down_swiglu_t1")?;
                    let dp = Q4kGemvParams {
                        m: hp.hidden as u32,
                        n: hp.inter as u32,
                        b: 1,
                        out_f32: 0,
                        logit_scale: 0.0,
                        softcap: 0.0,
                        pad0: 0,
                        pad1: 0,
                    };
                    MetalContext::dispatch_1d(
                        enc,
                        pso_down_sw,
                        &[
                            (sc.ffn_gate.raw(), 0),
                            (sc.ffn_up.raw(), 0),
                            (w_buf, w_base + offs.ffn_down),
                            (sc.down_out.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&dp))],
                        (hp.hidden.div_ceil(16), 1, 1),
                        (64, 1, 1),
                    );
                    MetalContext::barrier_all(enc);
                    return self.encode_layer_post_ffw(
                        enc, state, layer_idx, w_buf, w_base, t_len, tap_out, next_norm,
                    );
                }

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
            let dn_xt = if verify_b24
                && (2..=4).contains(&t_len)
                && dtypes.ffn_down != GgmlType::Q4_K
            {
                self.encode_iq_transpose_x(
                    enc,
                    sc.mlp_mid.raw(),
                    0,
                    sc.xt_buf.raw(),
                    hp.inter,
                    t_len,
                )?;
                MetalContext::barrier_all(enc);
                Some(sc.xt_buf.raw())
            } else {
                None
            };
            self.encode_quant_proj(
                enc,
                sc.mlp_mid.raw(),
                0,
                dn_xt,
                w_buf,
                w_base + offs.ffn_down,
                dtypes.ffn_down,
                sc.down_out.raw(),
                0,
                hp.hidden,
                hp.inter,
                t_len,
            )?;
            MetalContext::barrier_all(enc);
        }

        self.encode_layer_post_ffw(
            enc, state, layer_idx, w_buf, w_base, t_len, tap_out, next_norm,
        )
    }

    /// Execute a full Resident prefill bucket (`t_len in {128, 256, 512}`) using zero-handshake
    /// concurrent `GPU || ANE` execution for MLP `gate+up` and `down_proj`, merging
    /// `down_accum -> post_ffw -> next_layer_attn -> next_layer_gu_prep` into a single CB so
    /// only 2 Metal syncs occur per layer.
    ///
    /// Returns `Ok(Some(logit_rows))` on success, or `Ok(None)` if ANE tile preparation fails
    /// (allowing the caller to fall back cleanly to 100% Metal GPU).
    #[allow(clippy::too_many_arguments)]
    fn forward_resident_ane_hybrid(
        &self,
        layers: &[MappedMetalSlice],
        ane: &GlimmerAneRuntime,
        state: &GlimmerState,
        t_len: usize,
        pos0: usize,
        logits_mode: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        final_norm_opt: Option<(&ProtocolObject<dyn MTLBuffer>, usize, u32)>,
    ) -> Result<Option<usize>> {
        let hp = &self.hp;
        let sc = &state.scratch;
        let Some(plan) = plan_glimmer_ane_mlp(hp.hidden, hp.inter, ane.split_pct) else {
            return Ok(None);
        };
        let n_n_gu_total = plan.n_n_up + plan.n_n_gate;
        let n_tiles_gu = n_n_gu_total * plan.n_k_gu;
        let n_tiles_dn = plan.n_n_dn * plan.n_k_dn;

        let mut pools = ane
            .pools
            .lock()
            .map_err(|_| anyhow!("GlimmerAnePools mutex poisoned"))?;
        if let Err(e) = pools.gate_up.prepare(
            &self.ctx.device,
            t_len,
            plan.k_t_gu,
            plan.n_t_gu,
            plan.n_k_gu,
            n_tiles_gu,
        ) {
            pools.gate_up.release_scratch();
            pools.down.release_scratch();
            eprintln!(
                "[glimmer-ane] ANE gate+up prepare failed ({e}); falling back to 100% Metal GPU"
            );
            return Ok(None);
        }
        if let Err(e) = pools.down.prepare(
            &self.ctx.device,
            t_len,
            plan.k_t_dn,
            plan.n_t_dn,
            plan.n_k_dn,
            n_tiles_dn,
        ) {
            pools.gate_up.release_scratch();
            pools.down.release_scratch();
            eprintln!(
                "[glimmer-ane] ANE down prepare failed ({e}); falling back to 100% Metal GPU"
            );
            return Ok(None);
        }

        let bridge = &ane.bridge;
        let pso_rms = self.ctx.pipeline("glimmer_rmsnorm")?;
        let pso_swiglu = self.ctx.pipeline("glimmer_swiglu")?;
        let n_layers = layers.len();

        let embd_norm_p = GlimmerRmsNormParams {
            t: t_len as u32,
            d: hp.hidden as u32,
            has_weight: 0,
            eps: hp.rms_eps,
        };

        let mut cb = self.ctx.new_command_buffer();
        let mut enc = MetalContext::new_concurrent_encoder(&cb);

        // Weightless `embd_norm` in-place on `h`.
        MetalContext::dispatch_1d(
            &enc,
            pso_rms,
            &[
                (sc.h.raw(), 0),
                (self.output_norm.buf.raw(), self.output_norm.inner_offset),
                (sc.h.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&embd_norm_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        let mut y_tile_refs: Vec<&MtlBuffer> = Vec::with_capacity(plan.n_k_gu.max(plan.n_k_dn));

        for (l, slice) in layers.iter().enumerate() {
            let next_norm = if l + 1 < n_layers {
                let next_slice = &layers[l + 1];
                Some((
                    next_slice.buf.raw(),
                    next_slice.inner_offset + self.layer_layouts[l + 1].offsets.attn_norm,
                    1u32,
                ))
            } else {
                final_norm_opt
            };
            let skip_post_kv = can_skip_final_layer_post_kv(
                l,
                n_layers,
                logits_mode,
                tap_out.is_some(),
                &self.tap_layers,
                self.tap_after,
            );

            // 1..6: attn_norm -> QKVG -> QK-rope+KV -> FlashAttn -> o_proj -> post_attn+ffn_norm
            if self.encode_layer_pre_mlp(
                &cb,
                &mut enc,
                state,
                l,
                slice.buf.raw(),
                slice.inner_offset,
                t_len,
                pos0,
                tap_out,
                None,
                l > 0,
                skip_post_kv,
            )? {
                continue;
            }

            let offs = &self.layer_layouts[l].offsets;
            let dtypes = &self.layer_layouts[l].dtypes;
            let w_base = slice.inner_offset;
            let w_raw = slice.buf.raw();

            // 7. Hybrid Concurrent GPU || ANE for MLP gate_proj + up_proj -> glimmer_swiglu
            let can_ane_gu = crate::ane::AneBridgePipelines::supports_ggml_type(dtypes.ffn_up)
                && (plan.n_n_gate == 0
                    || crate::ane::AneBridgePipelines::supports_ggml_type(dtypes.ffn_gate));

            if can_ane_gu {
                // Stage 7a (still in `cb`): slice X_norm & dequantize all ANE weight tiles in parallel.
                for ki in 0..plan.n_k_gu {
                    bridge.encode_bf16_to_fp16_tile(
                        &enc,
                        &sc.x_norm,
                        0,
                        pools.gate_up.x_surfs()[ki].mtl_buf(),
                        t_len,
                        hp.hidden,
                        ki * plan.k_t_gu,
                        plan.k_t_gu,
                    );
                }
                for ni in 0..plan.n_n_up {
                    let row0 = plan.gpu_up_rows + ni * plan.n_t_gu;
                    for ki in 0..plan.n_k_gu {
                        let t_idx = ni * plan.n_k_gu + ki;
                        bridge.encode_dequant_ggml_tile(
                            &enc,
                            dtypes.ffn_up,
                            &slice.buf,
                            w_base + offs.ffn_up,
                            Some(&self.iq_tables),
                            pools.gate_up.w_surfs()[t_idx].mtl_buf(),
                            hp.inter,
                            hp.hidden,
                            row0,
                            ki * plan.k_t_gu,
                            plan.n_t_gu,
                            plan.k_t_gu,
                        )?;
                    }
                }
                for gi in 0..plan.n_n_gate {
                    let row0 = plan.gpu_gate_rows + gi * plan.n_t_gu;
                    for ki in 0..plan.n_k_gu {
                        let t_idx = (plan.n_n_up + gi) * plan.n_k_gu + ki;
                        bridge.encode_dequant_ggml_tile(
                            &enc,
                            dtypes.ffn_gate,
                            &slice.buf,
                            w_base + offs.ffn_gate,
                            Some(&self.iq_tables),
                            pools.gate_up.w_surfs()[t_idx].mtl_buf(),
                            hp.inter,
                            hp.hidden,
                            row0,
                            ki * plan.k_t_gu,
                            plan.n_t_gu,
                            plan.k_t_gu,
                        )?;
                    }
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal command buffer failed in Glimmer ANE gate+up prep (layer {l}): {}",
                        err.localizedDescription()
                    );
                }

                // Stage 7b: CONCURRENT PHASE — ANE evaluates all offloaded tiles while Metal GPU
                // executes the remaining rows of gate_proj + up_proj with strided output!
                let gu_pool_ref = &pools.gate_up;
                std::thread::scope(|s| -> Result<()> {
                    let ane_handle = s.spawn(|| gu_pool_ref.eval_tiles(n_tiles_gu));

                    if plan.gpu_gate_rows > 0 || plan.gpu_up_rows > 0 {
                        let cb_gpu = self.ctx.new_command_buffer();
                        let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
                        if plan.gpu_gate_rows > 0 {
                            self.encode_quant_proj_strided(
                                &enc_gpu,
                                sc.x_norm.raw(),
                                0,
                                None,
                                w_raw,
                                w_base + offs.ffn_gate,
                                dtypes.ffn_gate,
                                sc.ffn_gate.raw(),
                                0,
                                plan.gpu_gate_rows,
                                hp.hidden,
                                t_len,
                                hp.inter,
                            )?;
                        }
                        if plan.gpu_up_rows > 0 {
                            self.encode_quant_proj_strided(
                                &enc_gpu,
                                sc.x_norm.raw(),
                                0,
                                None,
                                w_raw,
                                w_base + offs.ffn_up,
                                dtypes.ffn_up,
                                sc.ffn_up.raw(),
                                0,
                                plan.gpu_up_rows,
                                hp.hidden,
                                t_len,
                                hp.inter,
                            )?;
                        }
                        enc_gpu.endEncoding();
                        cb_gpu.commit();
                        crate::metal::wait_command_buffer(&cb_gpu);
                        if let Some(err) = cb_gpu.error() {
                            bail!(
                                "Metal command buffer failed in Glimmer ANE gate+up GPU split (layer {l}): {}",
                                err.localizedDescription()
                            );
                        }
                    }

                    ane_handle
                        .join()
                        .map_err(|_| anyhow!("ANE gate+up worker thread panicked (layer {l})"))?
                        .with_context(|| format!("ANE gate+up eval failed (layer {l})"))
                })?;

                // Stage 7c: Fresh CB for FP32 K-reduction -> SwiGLU -> down_proj ANE prep!
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
                for ni in 0..plan.n_n_up {
                    let base = ni * plan.n_k_gu;
                    y_tile_refs.clear();
                    for ki in 0..plan.n_k_gu {
                        y_tile_refs.push(pools.gate_up.y_surfs()[base + ki].mtl_buf());
                    }
                    bridge.encode_accum_fp16_k_tiles_to_bf16(
                        &enc,
                        &y_tile_refs,
                        None,
                        &sc.ffn_up,
                        0,
                        t_len,
                        hp.inter,
                        plan.gpu_up_rows + ni * plan.n_t_gu,
                        plan.n_t_gu,
                        plan.n_t_gu,
                        false,
                    )?;
                }
                for gi in 0..plan.n_n_gate {
                    let base = (plan.n_n_up + gi) * plan.n_k_gu;
                    y_tile_refs.clear();
                    for ki in 0..plan.n_k_gu {
                        y_tile_refs.push(pools.gate_up.y_surfs()[base + ki].mtl_buf());
                    }
                    bridge.encode_accum_fp16_k_tiles_to_bf16(
                        &enc,
                        &y_tile_refs,
                        None,
                        &sc.ffn_gate,
                        0,
                        t_len,
                        hp.inter,
                        plan.gpu_gate_rows + gi * plan.n_t_gu,
                        plan.n_t_gu,
                        plan.n_t_gu,
                        false,
                    )?;
                }
                MetalContext::barrier_all(&enc);
            } else {
                self.encode_quant_proj(
                    &enc,
                    sc.x_norm.raw(),
                    0,
                    None,
                    w_raw,
                    w_base + offs.ffn_gate,
                    dtypes.ffn_gate,
                    sc.ffn_gate.raw(),
                    0,
                    hp.inter,
                    hp.hidden,
                    t_len,
                )?;
                self.encode_quant_proj(
                    &enc,
                    sc.x_norm.raw(),
                    0,
                    None,
                    w_raw,
                    w_base + offs.ffn_up,
                    dtypes.ffn_up,
                    sc.ffn_up.raw(),
                    0,
                    hp.inter,
                    hp.hidden,
                    t_len,
                )?;
                MetalContext::barrier_all(&enc);
            }

            let sw_p = GlimmerSwiGluParams {
                t: t_len as u32,
                inter: hp.inter as u32,
                gate_stride: hp.inter as u32,
                up_stride: hp.inter as u32,
            };
            MetalContext::dispatch_2d(
                &enc,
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
            MetalContext::barrier_all(&enc);

            // 8. Hybrid Concurrent GPU || ANE for MLP down_proj
            let can_ane_dn = crate::ane::AneBridgePipelines::supports_ggml_type(dtypes.ffn_down);
            if can_ane_dn {
                // Stage 8a (still in `cb`, right after SwiGLU!): prep down_proj ANE inputs & weights.
                for ki in 0..plan.n_k_dn {
                    bridge.encode_bf16_to_fp16_tile(
                        &enc,
                        &sc.mlp_mid,
                        0,
                        pools.down.x_surfs()[ki].mtl_buf(),
                        t_len,
                        hp.inter,
                        ki * plan.k_t_dn,
                        plan.k_t_dn,
                    );
                }
                for ni in 0..plan.n_n_dn {
                    let row0 = plan.gpu_down_rows + ni * plan.n_t_dn;
                    for ki in 0..plan.n_k_dn {
                        let t_idx = ni * plan.n_k_dn + ki;
                        bridge.encode_dequant_ggml_tile(
                            &enc,
                            dtypes.ffn_down,
                            &slice.buf,
                            w_base + offs.ffn_down,
                            Some(&self.iq_tables),
                            pools.down.w_surfs()[t_idx].mtl_buf(),
                            hp.hidden,
                            hp.inter,
                            row0,
                            ki * plan.k_t_dn,
                            plan.n_t_dn,
                            plan.k_t_dn,
                        )?;
                    }
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal command buffer failed in Glimmer ANE down prep (layer {l}): {}",
                        err.localizedDescription()
                    );
                }

                // Stage 8b: CONCURRENT PHASE — ANE evaluates down_proj offloaded rows while Metal
                // GPU runs rows `0..gpu_down_rows` with `y_stride = hp.hidden`!
                let dn_pool_ref = &pools.down;
                std::thread::scope(|s| -> Result<()> {
                    let ane_handle = s.spawn(|| dn_pool_ref.eval_tiles(n_tiles_dn));

                    if plan.gpu_down_rows > 0 {
                        let cb_gpu = self.ctx.new_command_buffer();
                        let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
                        self.encode_quant_proj_strided(
                            &enc_gpu,
                            sc.mlp_mid.raw(),
                            0,
                            None,
                            w_raw,
                            w_base + offs.ffn_down,
                            dtypes.ffn_down,
                            sc.down_out.raw(),
                            0,
                            plan.gpu_down_rows,
                            hp.inter,
                            t_len,
                            hp.hidden,
                        )?;
                        enc_gpu.endEncoding();
                        cb_gpu.commit();
                        crate::metal::wait_command_buffer(&cb_gpu);
                        if let Some(err) = cb_gpu.error() {
                            bail!(
                                "Metal command buffer failed in Glimmer ANE down GPU split (layer {l}): {}",
                                err.localizedDescription()
                            );
                        }
                    }

                    ane_handle
                        .join()
                        .map_err(|_| anyhow!("ANE down worker thread panicked (layer {l})"))?
                        .with_context(|| format!("ANE down eval failed (layer {l})"))
                })?;

                // Stage 8c: Fresh CB for FP32 K-reduction -> post_ffw_norm -> NEXT layer attn + prep!
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
                for ni in 0..plan.n_n_dn {
                    let base = ni * plan.n_k_dn;
                    y_tile_refs.clear();
                    for ki in 0..plan.n_k_dn {
                        y_tile_refs.push(pools.down.y_surfs()[base + ki].mtl_buf());
                    }
                    bridge.encode_accum_fp16_k_tiles_to_bf16(
                        &enc,
                        &y_tile_refs,
                        None,
                        &sc.down_out,
                        0,
                        t_len,
                        hp.hidden,
                        plan.gpu_down_rows + ni * plan.n_t_dn,
                        plan.n_t_dn,
                        plan.n_t_dn,
                        false,
                    )?;
                }
                MetalContext::barrier_all(&enc);
            } else {
                self.encode_quant_proj(
                    &enc,
                    sc.mlp_mid.raw(),
                    0,
                    None,
                    w_raw,
                    w_base + offs.ffn_down,
                    dtypes.ffn_down,
                    sc.down_out.raw(),
                    0,
                    hp.hidden,
                    hp.inter,
                    t_len,
                )?;
                MetalContext::barrier_all(&enc);
            }

            // 8b. Fused post_ffw_norm + residual + optional tap + next-layer attn_norm
            self.encode_layer_post_ffw(
                &enc, state, l, w_raw, w_base, t_len, tap_out, next_norm,
            )?;
        }

        let logit_rows = self.encode_final_lm_head(&enc, state, t_len, logits_mode, true, false)?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in Glimmer ANE hybrid final CB: {}",
                err.localizedDescription()
            );
        }

        Ok(Some(logit_rows))
    }

    /// Encode LM head (`output.weight`) + 2-pass argmax over `logit_rows` (`1..=16`) normalized
    /// hidden rows starting at byte offset `x_norm_byte_off` inside `state.scratch.x_norm`,
    /// writing into `state.scratch.logits` and `state.scratch.argmax_out` at offset 0.
    ///
    /// When `argmax_only && logit_rows == 1` and `GLIMMER_CAUCHY_LM_HEAD=1`, dispatches the
    /// Two-Phase exact `0-ULP` ZeroLattice Cauchy-Schwarz pruned `lm_head` (`Q4_K` / `Q6_K`).
    fn encode_lm_head_and_argmax_slice(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &GlimmerState,
        x_norm_byte_off: usize,
        logit_rows: usize,
        argmax_only: bool,
    ) -> Result<()> {
        let hp = &self.hp;
        let sc = &state.scratch;
        let verify_b24 = glimmer_verify_b24_enabled();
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
        if argmax_only
            && logit_rows == 1
            && hp.logit_scale >= 0.0
            && let Some(ref cauchy) = self.cauchy_lm_head
        {
            let cp = GlimmerCauchyLmHeadParams {
                m: hp.vocab_size as u32,
                n: hp.hidden as u32,
                seed_rows: cauchy.seed_rows as u32,
                n_segs: GLIMMER_CAUCHY_SEGS as u32,
                logit_scale: hp.logit_scale,
                softcap: hp.logit_softcap,
                safety_mult: GLIMMER_CAUCHY_SAFETY_MULT,
                safety_add: GLIMMER_CAUCHY_SAFETY_ADD,
            };
            let cp_bytes = bytemuck::bytes_of(&cp);
            let pso_xnorms = self.ctx.pipeline("glimmer_cauchy_x_norms")?;
            MetalContext::dispatch_1d(
                enc,
                pso_xnorms,
                &[
                    (sc.x_norm.raw(), x_norm_byte_off),
                    (cauchy.x_seg_norms.raw(), 0),
                    (cauchy.tau_atomic.raw(), 0),
                ],
                &[(3, cp_bytes)],
                (1, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            let (p1_name, p2_name, rows_per_tg) = if self.output_weight_dtype == GgmlType::Q4_K {
                (
                    "glimmer_cauchy_lm_head_q4k_p1",
                    "glimmer_cauchy_lm_head_q4k_p2",
                    8usize,
                )
            } else {
                (
                    "glimmer_cauchy_lm_head_q6k_p1",
                    "glimmer_cauchy_lm_head_q6k_p2",
                    4usize,
                )
            };
            let pso_p1 = self.ctx.pipeline(p1_name)?;
            MetalContext::dispatch_1d(
                enc,
                pso_p1,
                &[
                    (sc.x_norm.raw(), x_norm_byte_off),
                    (
                        self.output_weight.buf.raw(),
                        self.output_weight.inner_offset,
                    ),
                    (sc.logits.raw(), 0),
                    (cauchy.tau_atomic.raw(), 0),
                ],
                &[(4, cp_bytes)],
                (cauchy.seed_rows.div_ceil(rows_per_tg), 1, 1),
                (64, 1, 1),
            );
            MetalContext::barrier_all(enc);

            if hp.vocab_size > cauchy.seed_rows {
                let rem_rows = hp.vocab_size - cauchy.seed_rows;
                let pso_p2 = self.ctx.pipeline(p2_name)?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_p2,
                    &[
                        (sc.x_norm.raw(), x_norm_byte_off),
                        (
                            self.output_weight.buf.raw(),
                            self.output_weight.inner_offset,
                        ),
                        (cauchy.seg_norms.raw(), 0),
                        (cauchy.x_seg_norms.raw(), 0),
                        (cauchy.tau_atomic.raw(), 0),
                        (sc.logits.raw(), 0),
                    ],
                    &[(6, cp_bytes)],
                    (rem_rows.div_ceil(rows_per_tg), 1, 1),
                    (64, 1, 1),
                );
            }
        } else if self.output_weight_dtype == GgmlType::Q4_K {
            let lm_bufs = [
                (sc.x_norm.raw(), x_norm_byte_off),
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
            } else if verify_b24 && (2..=4).contains(&logit_rows) {
                let pso_lm = self.ctx.pipeline(match logit_rows {
                    2 => "q4k_lm_head_t2",
                    3 => "q4k_lm_head_t3",
                    _ => "q4k_lm_head_t4",
                })?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &lm_bufs,
                    &[(3, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            } else if logit_rows <= 8 {
                let pso_lm = self.ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_lm_head_batch_b8",
                    "q4k_lm_head_batch_b8_ora",
                    "q4k_lm_head_batch_b8_regreuse",
                    "q4k_lm_head_batch_b8_ora_regreuse",
                ]))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &lm_bufs,
                    &[(3, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            } else {
                let pso_lm = self.ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_lm_head_batch",
                    "q4k_lm_head_batch_ora",
                    "q4k_lm_head_batch_regreuse",
                    "q4k_lm_head_batch_ora_regreuse",
                ]))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &lm_bufs,
                    &[(3, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            }
        } else {
            let prefix = iq_kernel_prefix(self.output_weight_dtype)?;
            let ora_t14 = iq_ora_suffix(self.output_weight_dtype, false);
            let ora_mma = iq_ora_suffix(self.output_weight_dtype, true);
            let lm_bufs = [
                (sc.x_norm.raw(), x_norm_byte_off),
                (
                    self.output_weight.buf.raw(),
                    self.output_weight.inner_offset,
                ),
                (sc.logits.raw(), 0),
                (self.iq_tables.raw(), 0),
            ];
            if logit_rows == 1 {
                let (rows_tg, tgs) = iq_t1_rows_tgs(self.output_weight_dtype);
                let use_fd = self.fd_gemv_active
                    && matches!(
                        self.output_weight_dtype,
                        GgmlType::IQ4_XS | GgmlType::Q5_K | GgmlType::Q6_K
                    );
                let pso_lm = if use_fd {
                    self.ctx.pipeline(&format!("iq_{prefix}_lm_head_t1_fd"))?
                } else {
                    self.ctx
                        .pipeline(&format!("iq_{prefix}_lm_head_t1{ora_t14}"))?
                };
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &lm_bufs,
                    &[(4, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(rows_tg), 1, 1),
                    (tgs, 1, 1),
                );
            } else if verify_b24 && (2..=4).contains(&logit_rows) {
                let (rows_tg, tgs) = iq_t24_rows_tgs(self.output_weight_dtype);
                self.encode_iq_transpose_x(
                    enc,
                    sc.x_norm.raw(),
                    x_norm_byte_off,
                    sc.xt_buf.raw(),
                    hp.hidden,
                    logit_rows,
                )?;
                MetalContext::barrier_all(enc);
                let xt_lm_bufs = [
                    (sc.xt_buf.raw(), 0),
                    (
                        self.output_weight.buf.raw(),
                        self.output_weight.inner_offset,
                    ),
                    (sc.logits.raw(), 0),
                    (self.iq_tables.raw(), 0),
                ];
                let pso_lm = self
                    .ctx
                    .pipeline(&format!("iq_{prefix}_lm_head_t{logit_rows}_xt{ora_t14}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &xt_lm_bufs,
                    &[(4, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(rows_tg), 1, 1),
                    (tgs, 1, 1),
                );
            } else if verify_b24 && logit_rows <= 8 {
                let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(self.output_weight_dtype);
                let pso_lm = self
                    .ctx
                    .pipeline(&format!("iq_{prefix}_lm_head_batch_b8{ora_mma}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &lm_bufs,
                    &[(4, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(sb_rows), 1, 1),
                    (sb_tgs, 1, 1),
                );
            } else {
                let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(self.output_weight_dtype);
                let pso_lm = self
                    .ctx
                    .pipeline(&format!("iq_{prefix}_lm_head_batch{ora_mma}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &lm_bufs,
                    &[(4, bytemuck::bytes_of(&lm_p))],
                    (hp.vocab_size.div_ceil(sb_rows), 1, 1),
                    (sb_tgs, 1, 1),
                );
            }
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

        Ok(())
    }

    fn encode_final_lm_head(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &GlimmerState,
        t_len: usize,
        logits_mode: LogitsMode,
        output_norm_ready: bool,
        argmax_only: bool,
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

        if !output_norm_ready {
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
        }

        self.encode_lm_head_and_argmax_slice(enc, state, 0, logit_rows, argmax_only)?;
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
        self.forward_step_tree_ex(state, tokens, logits_mode, tap_out, tree, false)
    }

    fn forward_step_tree_ex(
        &self,
        state: &mut GlimmerState,
        tokens: &[u32],
        logits_mode: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        tree: Option<&GlimmerTreeSpec>,
        argmax_only: bool,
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

        // Smoothly grow global-layer KV buffers (`4096 -> 8192 -> ... -> max_seq`) before write.
        state.ensure_global_kv_capacity(&self.ctx, &self.hp, pos0 + t_len)?;

        // Lazily allocate GPU-resident BSA block-summary & selection buffers when active.
        let bsa_step_active =
            use_glimmer_block_sparse(self.block_sparse || state.block_sparse, 0, pos0, t_len);
        if bsa_step_active {
            state.ensure_bsa_buffers(&self.ctx, &self.hp)?;
        }

        state
            .scratch
            .ensure_prefill_capacity(&self.ctx.device, &self.hp, t_len)?;
        if self.s3_pack.is_some() {
            state.ensure_s3_scratch(&self.ctx.device, &self.hp, t_len)?;
        }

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

        let final_norm_opt = match logits_mode {
            LogitsMode::None => None,
            LogitsMode::AllTokens => Some((
                self.output_norm.buf.raw(),
                self.output_norm.inner_offset,
                1u32,
            )),
            LogitsMode::LastTokenOnly => Some((
                self.output_norm.buf.raw(),
                self.output_norm.inner_offset,
                2u32,
            )),
        };

        if t_len < 128 {
            self.release_ane_scratch();
        }

        let logit_rows: usize;

        match &self.weights {
            GlimmerWeightStore::Resident { layers } => {
                let ane_done = if tree.is_none()
                    && self.s3_pack.is_none()
                    && is_ane_prefill_bucket(t_len)
                    && let Some(ref ane_rt) = self.ane
                {
                    self.forward_resident_ane_hybrid(
                        layers,
                        ane_rt,
                        state,
                        t_len,
                        pos0,
                        logits_mode,
                        tap_out,
                        final_norm_opt,
                    )?
                } else {
                    None
                };

                if let Some(rows) = ane_done {
                    logit_rows = rows;
                } else {
                    let n_layers = layers.len();
                    let cb_slice_layers = glimmer_prefill_cb_layers();
                    let slice_prefill =
                        t_len >= 128 && cb_slice_layers > 0 && cb_slice_layers < n_layers;

                    let mut cb = self.ctx.new_command_buffer();
                    let mut enc = MetalContext::new_concurrent_encoder(&cb);
                    let mut prev_cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;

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
                        let next_norm = if l + 1 < n_layers {
                            let next_slice = &layers[l + 1];
                            Some((
                                next_slice.buf.raw(),
                                next_slice.inner_offset
                                    + self.layer_layouts[l + 1].offsets.attn_norm,
                                1u32,
                            ))
                        } else {
                            final_norm_opt
                        };
                        let skip_post_kv = can_skip_final_layer_post_kv(
                            l,
                            n_layers,
                            logits_mode,
                            tap_out.is_some(),
                            &self.tap_layers,
                            self.tap_after,
                        );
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
                            l > 0,
                            next_norm,
                            skip_post_kv,
                        )?;

                        // 8-Layer Prefill Command-Buffer Slicing (`orochi` #3):
                        // During long prefills (`t_len >= 128`), commit every `GLIMMER_PREFILL_CB_LAYERS`
                        // layers with depth-2 pipelining so macOS WindowServer gets preemption boundaries
                        // without starving the GPU!
                        if slice_prefill
                            && (l + 1) < n_layers
                            && (l + 1).is_multiple_of(cb_slice_layers)
                        {
                            enc.endEncoding();
                            cb.commit();
                            if let Some(pcb) = prev_cb.replace(cb) {
                                crate::metal::wait_command_buffer(&pcb);
                                if let Some(err) = pcb.error() {
                                    bail!(
                                        "Metal command buffer failed in GlimmerEngine::forward_step prefill slice: {}",
                                        err.localizedDescription()
                                    );
                                }
                            }
                            cb = self.ctx.new_command_buffer();
                            enc = MetalContext::new_concurrent_encoder(&cb);
                        }
                    }

                    logit_rows = self.encode_final_lm_head(
                        &enc,
                        state,
                        t_len,
                        logits_mode,
                        true,
                        argmax_only,
                    )?;
                    enc.endEncoding();
                    cb.commit();
                    if let Some(pcb) = prev_cb {
                        crate::metal::wait_command_buffer(&pcb);
                        if let Some(err) = pcb.error() {
                            bail!(
                                "Metal command buffer failed in GlimmerEngine::forward_step prefill slice: {}",
                                err.localizedDescription()
                            );
                        }
                    }
                    crate::metal::wait_command_buffer(&cb);
                    if let Some(err) = cb.error() {
                        bail!(
                            "Metal command buffer failed in GlimmerEngine::forward_step: {}",
                            err.localizedDescription()
                        );
                    }
                    if t_len == 1 && self.s3_pack.is_some() && self.s3_cascade.is_active() {
                        if let Some(s3_sc) = state.s3_scratch.as_mut() {
                            s3_sc.advance_step();
                        }
                    }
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
                    let next_norm = if l + 1 < num_pinned {
                        let next_slice = &pinned[l + 1];
                        Some((
                            next_slice.buf.raw(),
                            next_slice.inner_offset + self.layer_layouts[l + 1].offsets.attn_norm,
                            1u32,
                        ))
                    } else if l + 1 == n_layers {
                        final_norm_opt
                    } else {
                        None
                    };
                    let skip_post_kv = can_skip_final_layer_post_kv(
                        l,
                        n_layers,
                        logits_mode,
                        tap_out.is_some(),
                        &self.tap_layers,
                        self.tap_after,
                    );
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
                        l > 0,
                        next_norm,
                        skip_post_kv,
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
                    let next_norm = if l + 1 == n_layers {
                        final_norm_opt
                    } else {
                        None
                    };
                    let skip_post_kv = can_skip_final_layer_post_kv(
                        l,
                        n_layers,
                        logits_mode,
                        tap_out.is_some(),
                        &self.tap_layers,
                        self.tap_after,
                    );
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
                        false,
                        next_norm,
                        skip_post_kv,
                    )?;
                    if l + 1 == n_layers {
                        final_logit_rows = self.encode_final_lm_head(
                            &enc,
                            state,
                            t_len,
                            logits_mode,
                            true,
                            argmax_only,
                        )?;
                    }
                    enc.endEncoding();
                    cb.commit();

                    // Wait for `cb(l - 1)` (which read `stage[(l - 1) & 1] == stage[(l + 1) & 1]`)
                    // before loading layer `l + 1` into that ping-pong slot while GPU executes `cb(l)`!
                    if let Some(pcb) = prev_cb.take() {
                        crate::metal::wait_command_buffer(&pcb);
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
                    crate::metal::wait_command_buffer(&last_cb);
                    if let Some(err) = last_cb.error() {
                        bail!(
                            "Metal command buffer failed at final streamed layer: {}",
                            err.localizedDescription()
                        );
                    }
                } else {
                    crate::metal::wait_command_buffer(&cb_init);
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
        if bsa_step_active {
            let completed_blocks = if tree.is_some() {
                pos0 / BSA_BLOCK_SIZE
            } else {
                (pos0 + t_len) / BSA_BLOCK_SIZE
            };
            for kv in &mut state.kv_layers {
                if !kv.is_local && kv.bsa_valid_blocks < completed_blocks {
                    kv.bsa_valid_blocks = completed_blocks;
                }
            }
        }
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

    /// Execute one multi-row `--bulk-copy` verification pass over `tokens` (`1 + k_bulk <= 129`):
    /// runs the 52-layer transformer backbone ONCE writing all `t_len` normalized hidden rows
    /// into `state.scratch.x_norm`, then evaluates LM head + exact greedy/sampled verification
    /// in 8-row batches (`q4k_lm_head_batch_b8` / IQ batch) and stops immediately on the first
    /// mismatch! Advances `state.seq_pos = pos0 + t_len`; caller rolls back to `pos0 + n_acc + 1`.
    pub fn forward_bulk_verify(
        &self,
        state: &mut GlimmerState,
        tokens: &[u32],
        tap_out: Option<(&MtlBuffer, usize)>,
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(usize, u32)> {
        let t_len = tokens.len();
        if t_len == 0 {
            bail!("forward_bulk_verify requires at least 1 anchor token");
        }
        if t_len > GLIMMER_MAX_PREFILL_CHUNK {
            bail!(
                "forward_bulk_verify token count {} exceeds GLIMMER_MAX_PREFILL_CHUNK ({})",
                t_len,
                GLIMMER_MAX_PREFILL_CHUNK
            );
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

        state.ensure_global_kv_capacity(&self.ctx, &self.hp, pos0 + t_len)?;
        state
            .scratch
            .ensure_prefill_capacity(&self.ctx.device, &self.hp, t_len)?;
        if self.s3_pack.is_some() {
            state.ensure_s3_scratch(&self.ctx.device, &self.hp, t_len)?;
        }

        // Gather BF16 token embeddings directly into `state.scratch.h`.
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
        // Final layer fuses `output_norm` across ALL `t_len` rows into `state.scratch.x_norm`!
        let final_norm_opt = Some((
            self.output_norm.buf.raw(),
            self.output_norm.inner_offset,
            1u32,
        ));

        match &self.weights {
            GlimmerWeightStore::Resident { layers } => {
                let n_layers = layers.len();
                let cb_slice_layers = glimmer_prefill_cb_layers();
                let slice_prefill =
                    t_len >= 128 && cb_slice_layers > 0 && cb_slice_layers < n_layers;

                let mut cb = self.ctx.new_command_buffer();
                let mut enc = MetalContext::new_concurrent_encoder(&cb);
                let mut prev_cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;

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
                    let next_norm = if l + 1 < n_layers {
                        let next_slice = &layers[l + 1];
                        Some((
                            next_slice.buf.raw(),
                            next_slice.inner_offset + self.layer_layouts[l + 1].offsets.attn_norm,
                            1u32,
                        ))
                    } else {
                        final_norm_opt
                    };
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
                        None,
                        l > 0,
                        next_norm,
                        false,
                    )?;
                    if slice_prefill
                        && (l + 1) < n_layers
                        && (l + 1).is_multiple_of(cb_slice_layers)
                    {
                        enc.endEncoding();
                        cb.commit();
                        if let Some(pcb) = prev_cb.replace(cb) {
                            crate::metal::wait_command_buffer(&pcb);
                            if let Some(err) = pcb.error() {
                                bail!(
                                    "Metal command buffer failed in GlimmerEngine::forward_bulk_verify slice: {}",
                                    err.localizedDescription()
                                );
                            }
                        }
                        cb = self.ctx.new_command_buffer();
                        enc = MetalContext::new_concurrent_encoder(&cb);
                    }
                }
                enc.endEncoding();
                cb.commit();
                if let Some(pcb) = prev_cb {
                    crate::metal::wait_command_buffer(&pcb);
                    if let Some(err) = pcb.error() {
                        bail!(
                            "Metal command buffer failed in GlimmerEngine::forward_bulk_verify slice: {}",
                            err.localizedDescription()
                        );
                    }
                }
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal command buffer failed in GlimmerEngine::forward_bulk_verify: {}",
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
                    let next_norm = if l + 1 < num_pinned {
                        let next_slice = &pinned[l + 1];
                        Some((
                            next_slice.buf.raw(),
                            next_slice.inner_offset + self.layer_layouts[l + 1].offsets.attn_norm,
                            1u32,
                        ))
                    } else if l + 1 == n_layers {
                        final_norm_opt
                    } else {
                        None
                    };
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
                        None,
                        l > 0,
                        next_norm,
                        false,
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

                let mut prev_cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;
                for l in num_pinned..n_layers {
                    let cb = self.ctx.new_command_buffer();
                    let mut enc = MetalContext::new_concurrent_encoder(&cb);
                    let next_norm = if l + 1 == n_layers {
                        final_norm_opt
                    } else {
                        None
                    };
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
                        None,
                        false,
                        next_norm,
                        false,
                    )?;
                    enc.endEncoding();
                    cb.commit();

                    if let Some(pcb) = prev_cb.take() {
                        crate::metal::wait_command_buffer(&pcb);
                        if let Some(err) = pcb.error() {
                            bail!(
                                "Metal command buffer failed at bulk-verify streamed layer {}: {}",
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
                    crate::metal::wait_command_buffer(&last_cb);
                    if let Some(err) = last_cb.error() {
                        bail!(
                            "Metal command buffer failed at final bulk-verify streamed layer: {}",
                            err.localizedDescription()
                        );
                    }
                } else {
                    crate::metal::wait_command_buffer(&cb_init);
                }
                if let Some(err) = cb_init.error() {
                    bail!(
                        "Metal command buffer failed in GlimmerEngine::forward_bulk_verify pinned phase: {}",
                        err.localizedDescription()
                    );
                }
            }
        }

        state.seq_pos = pos0 + t_len;

        // Evaluate LM head + exact greedy/sampled verification in 8-row batches, stopping on first mismatch!
        let drafts = &tokens[1..];
        let greedy = sampling.is_greedy();
        let vocab = self.hp.vocab_size;
        let row_bytes = self.hp.hidden * 2;
        let mut row_start = 0usize;
        while row_start < t_len {
            let batch_rows = 8usize.min(t_len - row_start);
            let cb_lm = self.ctx.new_command_buffer();
            let enc_lm = MetalContext::new_concurrent_encoder(&cb_lm);
            self.encode_lm_head_and_argmax_slice(
                &enc_lm,
                state,
                row_start * row_bytes,
                batch_rows,
                greedy,
            )?;
            enc_lm.endEncoding();
            cb_lm.commit();
            crate::metal::wait_command_buffer(&cb_lm);
            if let Some(err) = cb_lm.error() {
                bail!(
                    "Metal command buffer failed in GlimmerEngine::forward_bulk_verify LM head batch: {}",
                    err.localizedDescription()
                );
            }

            let verdict = if greedy {
                let argmax_batch = state.scratch.argmax_out.as_slice::<u32>(batch_rows);
                verify_bulk_copy_batch_greedy(drafts, row_start, argmax_batch)
            } else {
                let logits_batch = state.scratch.logits.as_slice::<f32>(batch_rows * vocab);
                verify_bulk_copy_batch_exact(
                    drafts,
                    row_start,
                    batch_rows,
                    logits_batch,
                    vocab,
                    vocab,
                    sampling,
                    rng,
                )
            };
            if let BulkCopyBatchVerdict::Done {
                n_accepted,
                next_tok,
            } = verdict
            {
                return Ok((n_accepted, next_tok));
            }
            row_start += batch_rows;
        }

        bail!("forward_bulk_verify exhausted all rows without producing a bonus token")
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
        let pso = match state.kv_quant {
            GlimmerKvQuant::Q8 => self.ctx.pipeline("glimmer_compact_kv_tree")?,
            GlimmerKvQuant::K8V4 => self.ctx.pipeline("glimmer_compact_kv_tree_k8v4")?,
            GlimmerKvQuant::Tq4 => self.ctx.pipeline("glimmer_compact_kv_tree_tq4")?,
        };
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
        crate::metal::wait_command_buffer(&cb);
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
            self.release_ane_scratch();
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

/// GPU-backed dynamic pruned draft vocabulary (`vocab.bin`: 70,659 base IDs + dynamic history
/// tail) for 2.7–2.86× smaller DFlash-2 draft `lm_head` projection while target verification
/// remains over the full 202,048 vocabulary (100% lossless).
pub struct GlimmerDraftVocabGpu {
    vocab: PrunedDraftVocab,
    row_ids_buf: MtlBuffer,
    synced_len: usize,
    padded_len: usize,
    max_padded_len: usize,
}

impl GlimmerDraftVocabGpu {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, vocab: PrunedDraftVocab) -> Result<Self> {
        let max_padded_len = vocab.max_len().div_ceil(4) * 4;
        let row_ids_buf = MtlBuffer::alloc(device, max_padded_len.max(4) * 4)?;
        let mut dv = Self {
            vocab,
            row_ids_buf,
            synced_len: 0,
            padded_len: 0,
            max_padded_len,
        };
        dv.sync();
        Ok(dv)
    }

    pub fn observe_tokens(&mut self, ids: &[u32]) {
        let _ = self.vocab.augment_from_history(ids);
    }

    pub fn reset(&mut self) {
        let base_len = self.vocab.base_len();
        self.vocab.reset();
        if self.synced_len > base_len {
            self.synced_len = base_len;
        }
    }

    pub fn sync(&mut self) {
        let n = self.vocab.active_ids().len();
        let n_padded = n.div_ceil(4) * 4;
        if !self.vocab.is_dirty() && self.synced_len == n && self.padded_len == n_padded {
            return;
        }
        let ids = self.vocab.active_ids();
        let buf = self.row_ids_buf.as_mut_slice::<u32>(n_padded);
        if self.synced_len < n {
            buf[self.synced_len..n].copy_from_slice(&ids[self.synced_len..n]);
        }
        let pad_id = self.vocab.n_vocab() as u32;
        for slot in &mut buf[n..n_padded] {
            *slot = pad_id;
        }
        self.synced_len = n;
        self.padded_len = n_padded;
        self.vocab.clear_dirty();
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.vocab.active_ids().len()
    }

    #[inline]
    pub fn base_len(&self) -> usize {
        self.vocab.base_len()
    }

    #[inline]
    pub fn padded_len(&self) -> usize {
        self.padded_len
    }

    #[inline]
    pub fn max_padded_len(&self) -> usize {
        self.max_padded_len
    }

    #[inline]
    pub fn buffer(&self) -> &MtlBuffer {
        &self.row_ids_buf
    }

    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.row_ids_buf.len()
    }
}

/// Bounded 2-way set-associative CPU BF16 hot-row cache (exact selector ranking, default).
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
        let slots = (SELECTOR_CACHE_SETS / 2) * SELECTOR_CACHE_WAYS;
        Self {
            rank,
            tags: vec![EMPTY_CACHE_TAG; slots],
            victim: vec![0u8; SELECTOR_CACHE_SETS / 2],
            data: vec![0u16; slots * rank],
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        let sets = SELECTOR_CACHE_SETS / 2;
        let set = (tok as usize) & (sets - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        self.tags[base] == tok || self.tags[base + 1] == tok
    }

    #[inline]
    fn get(&mut self, tok: u32) -> Option<&[u16]> {
        let sets = SELECTOR_CACHE_SETS / 2;
        let set = (tok as usize) & (sets - 1);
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
    fn pick_slot(&mut self, tok: u32) -> usize {
        let sets = SELECTOR_CACHE_SETS / 2;
        let set = (tok as usize) & (sets - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        if self.tags[base] == tok {
            self.victim[set] = 1;
            return base;
        }
        if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            return base + 1;
        }
        if self.tags[base] == EMPTY_CACHE_TAG {
            self.tags[base] = tok;
            self.victim[set] = 1;
            return base;
        }
        if self.tags[base + 1] == EMPTY_CACHE_TAG {
            self.tags[base + 1] = tok;
            self.victim[set] = 0;
            return base + 1;
        }
        let way = self.victim[set] as usize;
        self.victim[set] = (way ^ 1) as u8;
        let slot = base + way;
        self.tags[slot] = tok;
        slot
    }

    fn insert_bf16(&mut self, tok: u32, row: &[u16]) -> &[u16] {
        let slot = self.pick_slot(tok);
        let off = slot * self.rank;
        self.data[off..off + self.rank].copy_from_slice(&row[..self.rank]);
        &self.data[off..off + self.rank]
    }

    fn insert_f32(&mut self, tok: u32, row: &[f32]) {
        let slot = self.pick_slot(tok);
        let off = slot * self.rank;
        for (dst, &val) in self.data[off..off + self.rank]
            .iter_mut()
            .zip(row.iter().take(self.rank))
        {
            *dst = half::bf16::from_f32(val).to_bits();
        }
    }

    fn byte_size(&self) -> usize {
        self.tags.len() * std::mem::size_of::<u32>()
            + self.victim.len() * std::mem::size_of::<u8>()
            + self.data.len() * std::mem::size_of::<u16>()
    }
}

/// Exact BF16 (default) or opt-in 2×-capacity INT8 (`GLIMMER_SELECTOR_INT8=1`) row cache.
enum SelectorRowCache {
    Bf16(Bf16RowCache),
    Int8(Int8RowCache),
}

impl SelectorRowCache {
    fn new(rank: usize, use_int8: bool) -> Self {
        if use_int8 {
            Self::Int8(Int8RowCache::new(rank))
        } else {
            Self::Bf16(Bf16RowCache::new(rank))
        }
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        match self {
            Self::Bf16(c) => c.contains(tok),
            Self::Int8(c) => c.contains(tok),
        }
    }

    fn byte_size(&self) -> usize {
        match self {
            Self::Bf16(c) => c.byte_size(),
            Self::Int8(c) => c.byte_size(),
        }
    }

    #[inline]
    fn add_misses(&mut self, n: u64) {
        match self {
            Self::Bf16(c) => c.misses += n,
            Self::Int8(c) => c.misses += n,
        }
    }

    #[inline]
    fn insert_f32(&mut self, tok: u32, row: &[f32]) {
        match self {
            Self::Bf16(c) => c.insert_f32(tok, row),
            Self::Int8(c) => {
                c.insert_f32(tok, row);
            }
        }
    }

    #[inline]
    fn scale_pred_row(
        &mut self,
        pid: u32,
        hp: &[u16],
        scaled: &mut [f32],
        ssd: &GgufSsdReader,
        pred_tensor: &GgufTensorInfo,
        cold_bf16: &mut [u16],
        rank: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16(c) => {
                let row = if let Some(hit) = c.get(pid) {
                    hit
                } else {
                    let row_bytes = rank * 2;
                    let off = ssd.data_start() + pred_tensor.offset + (pid as u64) * (row_bytes as u64);
                    ssd.pread_exact_at(off, bytemuck::cast_slice_mut(&mut cold_bf16[..rank]))?;
                    c.insert_bf16(pid, &cold_bf16[..rank])
                };
                for r in 0..rank {
                    let prod = bf16_to_f32(row[r]) * bf16_to_f32(hp[r]);
                    scaled[r] = bf16_to_f32(f32_to_bf16_rne(prod));
                }
                Ok(())
            }
            Self::Int8(c) => {
                let (q, scale) = if let Some(hit) = c.get(pid) {
                    hit
                } else {
                    let row_bytes = rank * 2;
                    let off = ssd.data_start() + pred_tensor.offset + (pid as u64) * (row_bytes as u64);
                    ssd.pread_exact_at(off, bytemuck::cast_slice_mut(&mut cold_bf16[..rank]))?;
                    c.insert_bf16(pid, &cold_bf16[..rank])
                };
                for r in 0..rank {
                    scaled[r] = (q[r] as f32 * scale) * bf16_to_f32(hp[r]);
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn dot_succ_row(
        &mut self,
        sid: u32,
        scaled: &[f32],
        ssd: &GgufSsdReader,
        succ_tensor: &GgufTensorInfo,
        cold_bf16: &mut [u16],
        rank: usize,
    ) -> Result<f32> {
        match self {
            Self::Bf16(c) => {
                let row = if let Some(hit) = c.get(sid) {
                    hit
                } else {
                    let row_bytes = rank * 2;
                    let off = ssd.data_start() + succ_tensor.offset + (sid as u64) * (row_bytes as u64);
                    ssd.pread_exact_at(off, bytemuck::cast_slice_mut(&mut cold_bf16[..rank]))?;
                    c.insert_bf16(sid, &cold_bf16[..rank])
                };
                let mut acc = 0.0f32;
                for r in 0..rank {
                    acc += scaled[r] * bf16_to_f32(row[r]);
                }
                Ok(acc)
            }
            Self::Int8(c) => {
                let (q, scale) = if let Some(hit) = c.get(sid) {
                    hit
                } else {
                    let row_bytes = rank * 2;
                    let off = ssd.data_start() + succ_tensor.offset + (sid as u64) * (row_bytes as u64);
                    ssd.pread_exact_at(off, bytemuck::cast_slice_mut(&mut cold_bf16[..rank]))?;
                    c.insert_bf16(sid, &cold_bf16[..rank])
                };
                Ok(selector_int8_dot_f32(scaled, q, scale))
            }
        }
    }
}

/// Bounded 2-way set-associative CPU INT8 hot-row cache (`8,192` rows × (`256` i8 + `f32` scale)
/// ≈ `2.07 MiB` per table — 2× more cached predecessor/successor vectors inside the same L2/L3
/// cache budget as the previous `4,096`-row BF16 cache, 100% target-lossless, `orochi` v0.3.3).
struct Int8RowCache {
    rank: usize,
    tags: Vec<u32>,
    victim: Vec<u8>,
    scales: Vec<f32>,
    data: Vec<i8>,
    hits: u64,
    misses: u64,
}

impl Int8RowCache {
    fn new(rank: usize) -> Self {
        let slots = SELECTOR_CACHE_SETS * SELECTOR_CACHE_WAYS;
        Self {
            rank,
            tags: vec![EMPTY_CACHE_TAG; slots],
            victim: vec![0u8; SELECTOR_CACHE_SETS],
            scales: vec![0.0f32; slots],
            data: vec![0i8; slots * rank],
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.tags.len()
    }

    #[inline]
    fn row_payload_bytes(&self) -> usize {
        self.rank + std::mem::size_of::<f32>()
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        let set = (tok as usize) & (SELECTOR_CACHE_SETS - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        self.tags[base] == tok || self.tags[base + 1] == tok
    }

    #[inline]
    fn get(&mut self, tok: u32) -> Option<(&[i8], f32)> {
        let set = (tok as usize) & (SELECTOR_CACHE_SETS - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        if self.tags[base] == tok {
            self.victim[set] = 1;
            self.hits += 1;
            let off = base * self.rank;
            return Some((&self.data[off..off + self.rank], self.scales[base]));
        }
        if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            self.hits += 1;
            let off = (base + 1) * self.rank;
            return Some((&self.data[off..off + self.rank], self.scales[base + 1]));
        }
        self.misses += 1;
        None
    }

    #[inline]
    fn pick_slot(&mut self, tok: u32) -> usize {
        let set = (tok as usize) & (SELECTOR_CACHE_SETS - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        if self.tags[base] == tok {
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
        }
    }

    #[inline]
    fn insert_f32(&mut self, tok: u32, row: &[f32]) -> (&[i8], f32) {
        let slot = self.pick_slot(tok);
        self.tags[slot] = tok;
        let off = slot * self.rank;
        let scale = quantize_selector_row_f32_to_int8(
            &row[..self.rank],
            &mut self.data[off..off + self.rank],
        );
        self.scales[slot] = scale;
        (&self.data[off..off + self.rank], scale)
    }

    #[inline]
    fn insert_bf16(&mut self, tok: u32, row: &[u16]) -> (&[i8], f32) {
        let slot = self.pick_slot(tok);
        self.tags[slot] = tok;
        let off = slot * self.rank;
        let scale = quantize_selector_row_bf16_to_int8(
            &row[..self.rank],
            &mut self.data[off..off + self.rank],
        );
        self.scales[slot] = scale;
        (&self.data[off..off + self.rank], scale)
    }

    fn byte_size(&self) -> usize {
        self.tags.len() * std::mem::size_of::<u32>()
            + self.victim.len()
            + self.scales.len() * std::mem::size_of::<f32>()
            + self.data.len()
    }
}

/// SSD-streamed BF16 `selector_predecessor` / `selector_successor` reader + bounded ~4.1 MiB
/// row-wise symmetric INT8 CPU hot-row cache (`8,192` rows/table = 2× capacity vs BF16, saving
/// `206.9 MB` of Metal RAM while running the `15 x 16 x 256` lattice walk in `< 0.1 ms`).
struct GlimmerSsdSelector {
    ssd: GgufSsdReader,
    pred_tensor: GgufTensorInfo,
    succ_tensor: GgufTensorInfo,
    rank: usize,
    vocab_size: usize,
    pred_cache: SelectorRowCache,
    succ_cache: SelectorRowCache,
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
        let use_int8 = std::env::var("GLIMMER_SELECTOR_INT8")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        Ok(Self {
            ssd,
            pred_tensor,
            succ_tensor,
            rank,
            vocab_size,
            pred_cache: SelectorRowCache::new(rank, use_int8),
            succ_cache: SelectorRowCache::new(rank, use_int8),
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
        self.succ_cache.add_misses(missing.len() as u64);

        let rank = self.rank;
        let mut fetched_f32 = vec![0.0f32; missing.len() * rank];
        self.ssd
            .read_bf16_rows_f32(&self.succ_tensor, &missing, &mut fetched_f32)?;
        for (i, &sid) in missing.iter().enumerate() {
            let src = &fetched_f32[i * rank..(i + 1) * rank];
            self.succ_cache.insert_f32(sid, src);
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
        let mut pred_cold_bf16 = [0u16; SELECTOR_MAX_RANK];
        let mut succ_cold_bf16 = [0u16; SELECTOR_MAX_RANK];

        let (chosen, scores_flat) = lattice_walk_with_scores_core(
            GLIMMER_DFLASH_NUM_PROPOSALS,
            GLIMMER_DFLASH_TOPK,
            rank,
            safe_anchor,
            cand_ids,
            cand_logits,
            h_proj_bf16,
            |pid, hp, scaled| {
                let pid = clamp(pid);
                pred_cache.scale_pred_row(
                    pid,
                    hp,
                    scaled,
                    ssd,
                    &pred_tensor,
                    &mut pred_cold_bf16,
                    rank,
                )
            },
            |sid, scaled| {
                let sid = clamp(sid);
                succ_cache.dot_succ_row(
                    sid,
                    scaled,
                    ssd,
                    &succ_tensor,
                    &mut succ_cold_bf16,
                    rank,
                )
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

    /// Build a calibrated greedy-reach DFlash-2 speculative draft tree (`<= max_nodes`,
    /// `<= max_depth`) with likeliest-first spine ordering (`0..L`), optional 2-stage lazy
    /// depth-7+8 scoring via `score_stage2`, high-confidence linear fast-path, unary rescue,
    /// and optional SAM suffix prefix-merging (`orochi` #2).
    #[allow(clippy::too_many_arguments)]
    fn build_draft_tree_lazy_cpu<FStage2>(
        &mut self,
        cand_ids: &mut [u32],
        cand_logits: &mut [f32],
        h_proj_bf16: &mut [u16],
        anchor_id: u32,
        tree_temp: f32,
        max_depth: usize,
        max_nodes: usize,
        lazy_stage1_depth: usize,
        rest_chance: f32,
        sam_suffix: Option<&[u32]>,
        mut score_stage2: FStage2,
    ) -> Result<(GlimmerDraftTree, bool)>
    where
        FStage2: FnMut(&mut [u32], &mut [f32], &mut [u16]) -> Result<()>,
    {
        let stage1_cands =
            (lazy_stage1_depth.min(max_depth).min(GLIMMER_DFLASH_NUM_PROPOSALS) * GLIMMER_DFLASH_TOPK)
                .min(cand_ids.len());
        self.prefetch_succ_misses(&cand_ids[..stage1_cands])?;

        let rank = self.rank;
        let vocab_size = self.vocab_size;
        let safe_anchor = self.clamp_tok(anchor_id);
        let ssd = &self.ssd;
        let pred_tensor = &self.pred_tensor;
        let succ_tensor = &self.succ_tensor;
        let pred_cache = &mut self.pred_cache;
        let succ_cache = std::cell::RefCell::new(&mut self.succ_cache);

        let clamp = |t: u32| if (t as usize) < vocab_size { t } else { 0 };
        let mut pred_cold_bf16 = [0u16; SELECTOR_MAX_RANK];
        let mut succ_cold_bf16 = [0u16; SELECTOR_MAX_RANK];

        build_unified_draft_tree_core(
            cand_ids,
            cand_logits,
            h_proj_bf16,
            rank,
            safe_anchor,
            tree_temp,
            max_depth,
            max_nodes,
            lazy_stage1_depth,
            rest_chance,
            sam_suffix,
            |pid, hp, scaled| {
                let pid = clamp(pid);
                pred_cache.scale_pred_row(
                    pid,
                    hp,
                    scaled,
                    ssd,
                    pred_tensor,
                    &mut pred_cold_bf16,
                    rank,
                )
            },
            |sid, scaled| {
                let sid = clamp(sid);
                let mut sc = succ_cache.borrow_mut();
                sc.dot_succ_row(
                    sid,
                    scaled,
                    ssd,
                    succ_tensor,
                    &mut succ_cold_bf16,
                    rank,
                )
            },
            |c_ids, c_logits, h_proj| {
                score_stage2(c_ids, c_logits, h_proj)?;
                // Batch-prefetch Stage 2 successor misses in parallel before resuming expansion.
                let start = lazy_stage1_depth * GLIMMER_DFLASH_TOPK;
                let end = (max_depth.min(GLIMMER_DFLASH_NUM_PROPOSALS) * GLIMMER_DFLASH_TOPK)
                    .min(c_ids.len());
                if start < end {
                    let mut sc = succ_cache.borrow_mut();
                    let mut missing = Vec::new();
                    for &raw_id in &c_ids[start..end] {
                        let sid = clamp(raw_id);
                        if !sc.contains(sid) {
                            missing.push(sid);
                        }
                    }
                    if !missing.is_empty() {
                        missing.sort_unstable();
                        missing.dedup();
                        sc.add_misses(missing.len() as u64);
                        let mut fetched_f32 = vec![0.0f32; missing.len() * rank];
                        ssd.read_bf16_rows_f32(succ_tensor, &missing, &mut fetched_f32)?;
                        for (i, &sid) in missing.iter().enumerate() {
                            let src = &fetched_f32[i * rank..(i + 1) * rank];
                            sc.insert_f32(sid, src);
                        }
                    }
                }
                Ok(())
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_draft_tree_cpu(
        &mut self,
        cand_ids: &[u32],
        cand_logits: &[f32],
        h_proj_bf16: &[u16],
        anchor_id: u32,
        tree_temp: f32,
        max_depth: usize,
        max_nodes: usize,
    ) -> Result<GlimmerDraftTree> {
        let mut c_ids = cand_ids.to_vec();
        let mut c_logits = cand_logits.to_vec();
        let mut h_proj = h_proj_bf16.to_vec();
        let (tree, _) = self.build_draft_tree_lazy_cpu(
            &mut c_ids,
            &mut c_logits,
            &mut h_proj,
            anchor_id,
            tree_temp,
            max_depth,
            max_nodes,
            max_depth,
            0.0,
            None,
            |_, _, _| Ok(()),
        )?;
        Ok(tree)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_neural_tree_cpu(
        &mut self,
        neural: &MuseNeuralTreeSelector,
        cand_ids: &[u32],
        cand_logits: &[f32],
        h_proj_bf16: &[u16],
        anchor_id: u32,
        history: &[u32],
        max_depth: usize,
        max_nodes: usize,
    ) -> Result<GlimmerDraftTree> {
        let eff_depth = max_depth
            .min(MUSE_TREE_DEPTHS)
            .min(GLIMMER_DFLASH_NUM_PROPOSALS);
        let eff_nodes = max_nodes.clamp(1, MUSE_TREE_MAX_NODES);
        let prefetch_end = (eff_depth * GLIMMER_DFLASH_TOPK).min(cand_ids.len());
        self.prefetch_succ_misses(&cand_ids[..prefetch_end])?;

        let rank = self.rank;
        let vocab_size = self.vocab_size;
        let safe_anchor = self.clamp_tok(anchor_id);
        let ssd = &self.ssd;
        let pred_tensor = &self.pred_tensor;
        let succ_tensor = &self.succ_tensor;
        let pred_cache = &mut self.pred_cache;
        let succ_cache = &mut self.succ_cache;

        let clamp = |t: u32| if (t as usize) < vocab_size { t } else { 0 };
        let mut pred_cold_bf16 = [0u16; SELECTOR_MAX_RANK];
        let mut succ_cold_bf16 = [0u16; SELECTOR_MAX_RANK];
        let mut scaled = [0.0f32; SELECTOR_MAX_RANK];

        let selected = neural.select_tree(
            safe_anchor,
            cand_ids,
            cand_logits,
            history,
            eff_depth,
            eff_nodes,
            |depth, parent_tok, cids, edge_out| {
                let hp_end = (depth + 1) * rank;
                if hp_end > h_proj_bf16.len() {
                    edge_out.fill(0.0);
                    return Ok(());
                }
                let hp = &h_proj_bf16[depth * rank..hp_end];
                pred_cache.scale_pred_row(
                    clamp(parent_tok),
                    hp,
                    &mut scaled[..rank],
                    ssd,
                    pred_tensor,
                    &mut pred_cold_bf16,
                    rank,
                )?;
                for k in 0..GLIMMER_DFLASH_TOPK {
                    edge_out[k] = succ_cache.dot_succ_row(
                        clamp(cids[k]),
                        &scaled[..rank],
                        ssd,
                        succ_tensor,
                        &mut succ_cold_bf16,
                        rank,
                    )?;
                }
                Ok(())
            },
        )?;

        let mut tree = GlimmerDraftTree {
            tokens: selected.tokens,
            parents: selected.parents,
            depths: selected.depths,
            cum_probs: selected.cum_probs,
            step_probs: selected.step_probs,
        };
        tree.reorder_likeliest_first();
        Ok(tree)
    }

    fn cache_bytes(&self) -> usize {
        self.pred_cache.byte_size() + self.succ_cache.byte_size()
    }
}

// =============================================================================
// NVFP-Dual (NVFP3-DUAL 3.50 bpw & NVFP2.5-DUAL 2.50 bpw) Load-Time Encoder
// =============================================================================

const NVFP_SEARCH_MULTS: [f32; 9] = [0.68, 0.76, 0.84, 0.90, 0.96, 1.00, 1.06, 1.14, 1.24];

/// Returns `true` when load-time NVFP-Dual compression for the DFlash-2 drafter should activate:
/// - Explicit `GLIMMER_DFLASH_NVFP_DUAL=1|0` always wins.
/// - Default (`auto`): automatically enables on high-precision (`BF16`/`F16`/`F32`/`Q8_0`) drafter
///   GGUFs (massive `-60%..-80%` RAM savings with zero double-quantization), while keeping zero-copy
///   `mmap` on already-4-bit `Q4_K` drafters (`0.67 s` load, `0.26 GB` dirty Phys, higher acceptance).
pub fn glimmer_dflash_nvfp_dual_enabled_for_dtype(gate_dtype: Option<GgmlType>) -> bool {
    parse_env_bool("GLIMMER_DFLASH_NVFP_DUAL").unwrap_or_else(|| {
        matches!(
            gate_dtype,
            Some(GgmlType::BF16 | GgmlType::F16 | GgmlType::F32 | GgmlType::Q8_0)
        )
    })
}

/// Legacy helper returning `true` when `GLIMMER_DFLASH_NVFP_DUAL` is explicitly enabled.
pub fn glimmer_dflash_nvfp_dual_enabled() -> bool {
    glimmer_dflash_nvfp_dual_enabled_for_dtype(None)
}

/// Branchless UE4M3 micro-scale decode (`c in 0..=126`, max `448.0`), bit-exact with Metal `nvfp_ue4m3_fast`.
#[inline]
pub fn nvfp_ue4m3_to_f32(c: u8) -> f32 {
    let c = (c & 0x7F) as u32;
    if c >= 8 {
        f32::from_bits((c << 20) + 0x3C00_0000)
    } else {
        (c as f32) * 0.001_953_125
    }
}

/// Round-to-nearest UE4M3 micro-scale encode (`0..=126`).
#[inline]
pub fn nvfp_f32_to_ue4m3(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    if x >= 448.0 {
        return 126;
    }
    if x < 0.015_625 {
        return (x * 512.0).round().clamp(0.0, 8.0) as u8;
    }
    let bits = x.to_bits();
    let c = (bits.wrapping_add(0x0008_0000).wrapping_sub(0x3C00_0000)) >> 20;
    c.clamp(8, 126) as u8
}

/// Dequantize a single GGUF tensor row into `f32` (delegates to [`dequant_row_f32`]).
fn dequant_gguf_row_f32(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    dequant_row_f32(dtype, src, dst)
}

#[inline]
fn nvfp3_dual_quantize_row(
    row: &[f32],
    gscale: f32,
    inv_gscale: f32,
    base_out: &mut [u8],
    hi_out: &mut [u8],
    sc_out: &mut [u8],
) {
    let n_sb = row.len() / 16;
    for sb in 0..n_sb {
        let w = &row[sb * 16..(sb + 1) * 16];
        let mut abs_w = [0.0f32; 16];
        let mut sb_amax = 0.0f32;
        for i in 0..16 {
            let a = w[i].abs();
            abs_w[i] = a;
            if a > sb_amax {
                sb_amax = a;
            }
        }
        if !sb_amax.is_finite() || sb_amax == 0.0 {
            sc_out[sb] = 0;
            base_out[sb * 4..sb * 4 + 4].fill(0);
            hi_out[sb * 2..sb * 2 + 2].fill(0);
            continue;
        }

        let mut best_err = f32::INFINITY;
        let mut best_odd = 0u8;
        let mut best_c = 0u8;

        // Grid 0 (odd=0): {0, 1, 2, 4}
        {
            let base_s = (sb_amax * 0.25) * inv_gscale;
            let mut prev_c = u8::MAX;
            for &mult in &NVFP_SEARCH_MULTS {
                let c = nvfp_f32_to_ue4m3(base_s * mult);
                if c == prev_c {
                    continue;
                }
                prev_c = c;
                let s = nvfp_ue4m3_to_f32(c) * gscale;
                let t0 = 0.5 * s;
                let t1 = 1.5 * s;
                let t2 = 3.0 * s;
                let v1 = s;
                let v2 = 2.0 * s;
                let v3 = 4.0 * s;
                let mut err = 0.0f32;
                for &a in &abs_w {
                    let q = if a < t0 {
                        0.0
                    } else if a < t1 {
                        v1
                    } else if a < t2 {
                        v2
                    } else {
                        v3
                    };
                    let d = a - q;
                    err = d.mul_add(d, err);
                }
                if err < best_err {
                    best_err = err;
                    best_odd = 0;
                    best_c = c;
                }
            }
        }

        // Grid 1 (odd=1): {0.5, 1.5, 3.0, 6.0}
        {
            let base_s = (sb_amax / 6.0) * inv_gscale;
            let mut prev_c = u8::MAX;
            for &mult in &NVFP_SEARCH_MULTS {
                let c = nvfp_f32_to_ue4m3(base_s * mult);
                if c == prev_c {
                    continue;
                }
                prev_c = c;
                let s = nvfp_ue4m3_to_f32(c) * gscale;
                let t0 = s;
                let t1 = 2.25 * s;
                let t2 = 4.5 * s;
                let v0 = 0.5 * s;
                let v1 = 1.5 * s;
                let v2 = 3.0 * s;
                let v3 = 6.0 * s;
                let mut err = 0.0f32;
                for &a in &abs_w {
                    let q = if a < t0 {
                        v0
                    } else if a < t1 {
                        v1
                    } else if a < t2 {
                        v2
                    } else {
                        v3
                    };
                    let d = a - q;
                    err = d.mul_add(d, err);
                }
                if err < best_err {
                    best_err = err;
                    best_odd = 1;
                    best_c = c;
                }
            }
        }

        sc_out[sb] = (best_odd << 7) | (best_c & 0x7F);
        let s = nvfp_ue4m3_to_f32(best_c) * gscale;
        let (t0, t1, t2) = if best_odd == 0 {
            (0.5 * s, 1.5 * s, 3.0 * s)
        } else {
            (s, 2.25 * s, 4.5 * s)
        };

        let mut b_word = 0u32;
        let mut h_word = 0u16;
        for i in 0..16usize {
            let a = abs_w[i];
            let m2: u32 = if a < t0 {
                0
            } else if a < t1 {
                1
            } else if a < t2 {
                2
            } else {
                3
            };
            b_word |= m2 << (i * 2);
            if w[i] < 0.0 {
                h_word |= 1u16 << i;
            }
        }
        base_out[sb * 4..sb * 4 + 4].copy_from_slice(&b_word.to_le_bytes());
        hi_out[sb * 2..sb * 2 + 2].copy_from_slice(&h_word.to_le_bytes());
    }
}

#[inline]
fn nvfp25_dual_quantize_row(
    row: &[f32],
    gscale: f32,
    inv_gscale: f32,
    base_out: &mut [u8],
    sc_out: &mut [u8],
) {
    let n_sb = row.len() / 16;
    for sb in 0..n_sb {
        let w = &row[sb * 16..(sb + 1) * 16];
        let mut abs_w = [0.0f32; 16];
        let mut sb_amax = 0.0f32;
        for i in 0..16 {
            let a = w[i].abs();
            abs_w[i] = a;
            if a > sb_amax {
                sb_amax = a;
            }
        }
        if !sb_amax.is_finite() || sb_amax == 0.0 {
            sc_out[sb] = 0;
            base_out[sb * 4..sb * 4 + 4].fill(0);
            continue;
        }

        let mut best_err = f32::INFINITY;
        let mut best_odd = 0u8;
        let mut best_c = 0u8;

        // Grid 0 (odd=0): {-3, -1, +1, +3} -> symmetric magnitude levels {1, 3}, midpoint 2.0
        {
            let base_s = (sb_amax / 3.0) * inv_gscale;
            let mut prev_c = u8::MAX;
            for &mult in &NVFP_SEARCH_MULTS {
                let c = nvfp_f32_to_ue4m3(base_s * mult);
                if c == prev_c {
                    continue;
                }
                prev_c = c;
                let s = nvfp_ue4m3_to_f32(c) * gscale;
                let t = 2.0 * s;
                let v1 = s;
                let v3 = 3.0 * s;
                let mut err = 0.0f32;
                for &a in &abs_w {
                    let q = if a < t { v1 } else { v3 };
                    let d = a - q;
                    err = d.mul_add(d, err);
                }
                if err < best_err {
                    best_err = err;
                    best_odd = 0;
                    best_c = c;
                }
            }
        }

        // Grid 1 (odd=1): {-6, -1, +1, +6} -> symmetric magnitude levels {1, 6}, midpoint 3.5
        {
            let base_s = (sb_amax / 6.0) * inv_gscale;
            let mut prev_c = u8::MAX;
            for &mult in &NVFP_SEARCH_MULTS {
                let c = nvfp_f32_to_ue4m3(base_s * mult);
                if c == prev_c {
                    continue;
                }
                prev_c = c;
                let s = nvfp_ue4m3_to_f32(c) * gscale;
                let t = 3.5 * s;
                let v1 = s;
                let v6 = 6.0 * s;
                let mut err = 0.0f32;
                for &a in &abs_w {
                    let q = if a < t { v1 } else { v6 };
                    let d = a - q;
                    err = d.mul_add(d, err);
                }
                if err < best_err {
                    best_err = err;
                    best_odd = 1;
                    best_c = c;
                }
            }
        }

        sc_out[sb] = (best_odd << 7) | (best_c & 0x7F);
        let s = nvfp_ue4m3_to_f32(best_c) * gscale;
        let thresh = if best_odd == 0 { 2.0 * s } else { 3.5 * s };

        let mut b_word = 0u32;
        for i in 0..16usize {
            let v = w[i];
            let c2: u32 = if v < 0.0 {
                if -v >= thresh { 0 } else { 1 }
            } else if v >= thresh {
                3
            } else {
                2
            };
            b_word |= c2 << (i * 2);
        }
        base_out[sb * 4..sb * 4 + 4].copy_from_slice(&b_word.to_le_bytes());
    }
}

/// Parallel CPU encoder from `[rows, cols]` f32 weights to `NVFP3-DUAL` (`base`, `hi`, `sc`, `gscale`).
pub fn nvfp3_dual_quantize_f32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, f32) {
    assert!(rows.is_multiple_of(16) && cols.is_multiple_of(128));
    assert_eq!(weights.len(), rows * cols);
    let amax = weights
        .par_chunks_exact(cols)
        .map(|row| row.iter().fold(0.0f32, |m, &v| m.max(v.abs())))
        .reduce(|| 0.0f32, f32::max);
    let gscale = (amax / (6.0 * 448.0)).max(1e-12);
    let inv_gscale = 1.0 / gscale;

    let base_stride = cols / 4;
    let hi_stride = cols / 8;
    let sc_stride = cols / 16;
    let mut base = vec![0u8; rows * base_stride];
    let mut hi = vec![0u8; rows * hi_stride];
    let mut sc = vec![0u8; rows * sc_stride];

    base.par_chunks_exact_mut(base_stride)
        .zip(hi.par_chunks_exact_mut(hi_stride))
        .zip(sc.par_chunks_exact_mut(sc_stride))
        .enumerate()
        .for_each(|(r, ((b_row, h_row), s_row))| {
            let w_row = &weights[r * cols..(r + 1) * cols];
            nvfp3_dual_quantize_row(w_row, gscale, inv_gscale, b_row, h_row, s_row);
        });
    (base, hi, sc, gscale)
}

/// Parallel CPU encoder from `[rows, cols]` f32 weights to `NVFP2.5-DUAL` (`base`, `sc`, `gscale`).
pub fn nvfp25_dual_quantize_f32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, f32) {
    assert!(rows.is_multiple_of(16) && cols.is_multiple_of(128));
    assert_eq!(weights.len(), rows * cols);
    let amax = weights
        .par_chunks_exact(cols)
        .map(|row| row.iter().fold(0.0f32, |m, &v| m.max(v.abs())))
        .reduce(|| 0.0f32, f32::max);
    let gscale = (amax / (6.0 * 448.0)).max(1e-12);
    let inv_gscale = 1.0 / gscale;

    let base_stride = cols / 4;
    let sc_stride = cols / 16;
    let mut base = vec![0u8; rows * base_stride];
    let mut sc = vec![0u8; rows * sc_stride];

    base.par_chunks_exact_mut(base_stride)
        .zip(sc.par_chunks_exact_mut(sc_stride))
        .enumerate()
        .for_each(|(r, (b_row, s_row))| {
            let w_row = &weights[r * cols..(r + 1) * cols];
            nvfp25_dual_quantize_row(w_row, gscale, inv_gscale, b_row, s_row);
        });
    (base, sc, gscale)
}

/// CPU reference dequantizer for `NVFP3-DUAL`.
pub fn nvfp3_dual_dequant_f32(
    base: &[u8],
    hi: &[u8],
    sc: &[u8],
    gscale: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let base_stride = cols / 4;
    let hi_stride = cols / 8;
    let sc_stride = cols / 16;
    const MAG0: [f32; 4] = [0.0, 1.0, 2.0, 4.0];
    const MAG1: [f32; 4] = [0.5, 1.5, 3.0, 6.0];
    for r in 0..rows {
        let b_row = &base[r * base_stride..(r + 1) * base_stride];
        let h_row = &hi[r * hi_stride..(r + 1) * hi_stride];
        let s_row = &sc[r * sc_stride..(r + 1) * sc_stride];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for sb in 0..sc_stride {
            let sc_b = s_row[sb];
            let odd = (sc_b >> 7) & 1;
            let scale = nvfp_ue4m3_to_f32(sc_b) * gscale;
            let lut = if odd == 0 { &MAG0 } else { &MAG1 };
            let b_word = u32::from_le_bytes(b_row[sb * 4..sb * 4 + 4].try_into().unwrap());
            let h_word = u16::from_le_bytes(h_row[sb * 2..sb * 2 + 2].try_into().unwrap());
            for i in 0..16usize {
                let m2 = ((b_word >> (i * 2)) & 3) as usize;
                let sgn = if ((h_word >> i) & 1) != 0 { -1.0f32 } else { 1.0f32 };
                o_row[sb * 16 + i] = sgn * lut[m2] * scale;
            }
        }
    }
    out
}

/// CPU reference dequantizer for `NVFP2.5-DUAL`.
pub fn nvfp25_dual_dequant_f32(
    base: &[u8],
    sc: &[u8],
    gscale: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let base_stride = cols / 4;
    let sc_stride = cols / 16;
    const CODE0: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
    const CODE1: [f32; 4] = [-6.0, -1.0, 1.0, 6.0];
    for r in 0..rows {
        let b_row = &base[r * base_stride..(r + 1) * base_stride];
        let s_row = &sc[r * sc_stride..(r + 1) * sc_stride];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for sb in 0..sc_stride {
            let sc_b = s_row[sb];
            let odd = (sc_b >> 7) & 1;
            let scale = nvfp_ue4m3_to_f32(sc_b) * gscale;
            let lut = if odd == 0 { &CODE0 } else { &CODE1 };
            let b_word = u32::from_le_bytes(b_row[sb * 4..sb * 4 + 4].try_into().unwrap());
            for i in 0..16usize {
                let c2 = ((b_word >> (i * 2)) & 3) as usize;
                o_row[sb * 16 + i] = lut[c2] * scale;
            }
        }
    }
    out
}

/// Streaming two-pass parallel CPU transcode directly from raw GGUF bytes into pre-allocated
/// `NVFP3-DUAL` destination slices inside a single Metal slab (zero full-tensor f32 spike!).
#[allow(clippy::too_many_arguments)]
fn nvfp3_dual_transcode_gguf_into(
    dtype: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    base_dst: &mut [u8],
    hi_dst: &mut [u8],
    sc_dst: &mut [u8],
) -> Result<f32> {
    let src_row_bytes = dtype.checked_row_bytes(cols)?;
    let amax = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |scratch, r| -> Result<f32> {
                let src = &raw[r * src_row_bytes..(r + 1) * src_row_bytes];
                dequant_gguf_row_f32(dtype, src, scratch)?;
                Ok(scratch.iter().fold(0.0f32, |m, &v| m.max(v.abs())))
            },
        )
        .try_reduce(|| 0.0f32, |a, b| Ok(a.max(b)))?;

    let gscale = (amax / (6.0 * 448.0)).max(1e-12);
    let inv_gscale = 1.0 / gscale;

    let base_stride = cols / 4;
    let hi_stride = cols / 8;
    let sc_stride = cols / 16;

    base_dst
        .par_chunks_exact_mut(base_stride)
        .zip(hi_dst.par_chunks_exact_mut(hi_stride))
        .zip(sc_dst.par_chunks_exact_mut(sc_stride))
        .enumerate()
        .try_for_each_init(
            || vec![0.0f32; cols],
            |scratch, (r, ((b_row, h_row), s_row))| -> Result<()> {
                let src = &raw[r * src_row_bytes..(r + 1) * src_row_bytes];
                dequant_gguf_row_f32(dtype, src, scratch)?;
                nvfp3_dual_quantize_row(scratch, gscale, inv_gscale, b_row, h_row, s_row);
                Ok(())
            },
        )?;
    Ok(gscale)
}

/// Streaming two-pass parallel CPU transcode directly from raw GGUF bytes into pre-allocated
/// `NVFP2.5-DUAL` destination slices inside a single Metal slab (zero full-tensor f32 spike!).
fn nvfp25_dual_transcode_gguf_into(
    dtype: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    base_dst: &mut [u8],
    sc_dst: &mut [u8],
) -> Result<f32> {
    let src_row_bytes = dtype.checked_row_bytes(cols)?;
    let amax = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |scratch, r| -> Result<f32> {
                let src = &raw[r * src_row_bytes..(r + 1) * src_row_bytes];
                dequant_gguf_row_f32(dtype, src, scratch)?;
                Ok(scratch.iter().fold(0.0f32, |m, &v| m.max(v.abs())))
            },
        )
        .try_reduce(|| 0.0f32, |a, b| Ok(a.max(b)))?;

    let gscale = (amax / (6.0 * 448.0)).max(1e-12);
    let inv_gscale = 1.0 / gscale;

    let base_stride = cols / 4;
    let sc_stride = cols / 16;

    base_dst
        .par_chunks_exact_mut(base_stride)
        .zip(sc_dst.par_chunks_exact_mut(sc_stride))
        .enumerate()
        .try_for_each_init(
            || vec![0.0f32; cols],
            |scratch, (r, (b_row, s_row))| -> Result<()> {
                let src = &raw[r * src_row_bytes..(r + 1) * src_row_bytes];
                dequant_gguf_row_f32(dtype, src, scratch)?;
                nvfp25_dual_quantize_row(scratch, gscale, inv_gscale, b_row, s_row);
                Ok(())
            },
        )?;
    Ok(gscale)
}

#[derive(Clone, Copy)]
struct BodyRef {
    seg: u8,
    off: usize,
}

impl BodyRef {
    #[inline]
    const fn at(off: usize) -> Self {
        Self { seg: 0, off }
    }

    #[inline]
    const fn seg(seg: u8, off: usize) -> Self {
        Self { seg, off }
    }

    #[inline]
    const fn add(self, delta: usize) -> Self {
        Self {
            seg: self.seg,
            off: self.off + delta,
        }
    }
}

enum DFlashBodyStorage {
    Mapped(MappedMetalSlice),
    /// Per-segment zero-copy mmap used when skipping a draft layer (`GLIMMER_SKIP_DRAFT_LAYER`)
    /// on raw Q4_K GGUFs so the skipped layer's ~170–250 MiB is never mapped into Metal.
    MappedSegments(Vec<MappedMetalSlice>),
    NvfpSlab(MtlBuffer),
}

impl DFlashBodyStorage {
    #[inline]
    fn byte_len(&self) -> usize {
        match self {
            Self::Mapped(m) => m.byte_len,
            Self::MappedSegments(segs) => segs.iter().map(|m| m.byte_len).sum(),
            Self::NvfpSlab(b) => b.len(),
        }
    }

    #[inline]
    fn bind(&self, r: BodyRef) -> (&ProtocolObject<dyn MTLBuffer>, usize) {
        match self {
            Self::Mapped(m) => (m.buf.raw(), m.inner_offset + r.off),
            Self::MappedSegments(segs) => {
                let m = &segs[r.seg as usize];
                (m.buf.raw(), m.inner_offset + r.off)
            }
            Self::NvfpSlab(b) => (b.raw(), r.off),
        }
    }
}

#[derive(Clone, Copy)]
enum DFlashProjWeight {
    Q4k(BodyRef),
    Nvfp3 {
        base_off: usize,
        hi_off: usize,
        sc_off: usize,
        gscale: f32,
    },
    Nvfp25 {
        base_off: usize,
        sc_off: usize,
        gscale: f32,
    },
}

#[derive(Clone, Copy)]
struct GlimmerDFlashLayerOffsets {
    attn_norm: BodyRef,
    attn_conv_base_s0: BodyRef,
    attn_conv_base_s1: BodyRef,
    attn_conv_proj: BodyRef,
    attn_q: DFlashProjWeight,
    attn_k: DFlashProjWeight,
    attn_v: DFlashProjWeight,
    attn_q_norm: BodyRef,
    attn_k_norm: BodyRef,
    attn_output: DFlashProjWeight,
    ffn_norm: BodyRef,
    ffn_conv_base_s0: BodyRef,
    ffn_conv_base_s1: BodyRef,
    ffn_conv_proj: BodyRef,
    ffn_gate: DFlashProjWeight,
    ffn_up: DFlashProjWeight,
    ffn_down: DFlashProjWeight,
}

/// Geometry descriptor for allocating [`GlimmerDFlashRingState`] (supports both default 5-layer
/// and opt-in 4-layer `GLIMMER_SKIP_DRAFT_LAYER=1` layouts).
#[derive(Debug, Clone)]
pub struct GlimmerDFlashRingLayout {
    pub active_layers: Vec<usize>,
    pub ring_cap: usize,
    pub n_kv_heads: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub inter: usize,
    pub block_size: usize,
    pub num_proposals: usize,
    pub conv_proj_dim: usize,
    pub use_shortlist: bool,
    pub draft_vocab_max_len: Option<usize>,
    pub vocab_size: usize,
    pub selector_rank: usize,
}

impl GlimmerDFlashRingLayout {
    /// Standard Muse Glimmer DFlash-2 geometry with optional draft layer skip (`skip_layer = Some(1)` -> 4L).
    pub fn glimmer_default(skip_layer: Option<usize>) -> Self {
        let active_layers = resolve_dflash_active_layers(GLIMMER_DFLASH_LAYERS, skip_layer);
        let hidden = 6656;
        let conv_groups = hidden / 16;
        Self {
            active_layers,
            ring_cap: 2048 - GLIMMER_DFLASH_BLOCK_SIZE,
            n_kv_heads: 8,
            n_heads: 32,
            head_dim: 128,
            hidden,
            inter: 19_968,
            block_size: GLIMMER_DFLASH_BLOCK_SIZE,
            num_proposals: GLIMMER_DFLASH_NUM_PROPOSALS,
            conv_proj_dim: 2 * 2 * conv_groups,
            use_shortlist: false,
            draft_vocab_max_len: None,
            vocab_size: 202_048,
            selector_rank: 256,
        }
    }
}

/// Per-session DFlash-2 circular context KV ring (`[8, 2032, 128]` BF16 × `active_layers.len()`) +
/// pre-allocated GPU scratch buffers for zero-allocation block drafting.
pub struct GlimmerDFlashRingState {
    pub ring_k: Vec<MtlBuffer>,
    pub ring_v: Vec<MtlBuffer>,
    pub active_layers: Vec<usize>,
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

    // Context append scratch (`ctx_k` / `ctx_v` hold all active layers concurrently!)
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
        Self::new_with_draft_vocab(device, drafter, max_chunk, None)
    }

    pub fn new_with_draft_vocab(
        device: &ProtocolObject<dyn MTLDevice>,
        drafter: &GlimmerDFlashDrafter,
        max_chunk: usize,
        draft_vocab_max_len: Option<usize>,
    ) -> Result<Self> {
        let layout = GlimmerDFlashRingLayout {
            active_layers: drafter.active_layers.clone(),
            ring_cap: drafter.ring_cap,
            n_kv_heads: drafter.n_kv_heads,
            n_heads: drafter.n_heads,
            head_dim: drafter.head_dim,
            hidden: drafter.hidden,
            inter: drafter.inter,
            block_size: drafter.block_size,
            num_proposals: drafter.num_proposals,
            conv_proj_dim: 2 * drafter.conv_taps * drafter.conv_groups,
            use_shortlist: drafter.use_shortlist,
            draft_vocab_max_len,
            vocab_size: drafter.vocab_size,
            selector_rank: drafter.selector_rank,
        };
        Self::new_for_layout(device, &layout, max_chunk)
    }

    pub fn new_for_layout(
        device: &ProtocolObject<dyn MTLDevice>,
        layout: &GlimmerDFlashRingLayout,
        max_chunk: usize,
    ) -> Result<Self> {
        let max_chunk = max_chunk.clamp(16, GLIMMER_DFLASH_DEFAULT_MAX_CHUNK);
        let n_active = layout.active_layers.len();
        if n_active == 0 {
            bail!("GlimmerDFlashRingState requires at least 1 active draft layer");
        }
        let ring_cap = layout.ring_cap;
        let n_kv = layout.n_kv_heads;
        let n_q = layout.n_heads;
        let d = layout.head_dim;
        let h = layout.hidden;
        let inter = layout.inter;
        let blk = layout.block_size;
        let props = layout.num_proposals;
        let conv_proj_dim = layout.conv_proj_dim;

        let ring_bytes = n_kv * ring_cap * d * 2;
        let mut ring_k = Vec::with_capacity(n_active);
        let mut ring_v = Vec::with_capacity(n_active);
        for _ in 0..n_active {
            ring_k.push(MtlBuffer::alloc(device, ring_bytes)?);
            ring_v.push(MtlBuffer::alloc(device, ring_bytes)?);
        }

        let draft_logits_cols = if let Some(dv_max) = layout.draft_vocab_max_len {
            dv_max.div_ceil(4) * 4
        } else if layout.use_shortlist {
            GLIMMER_SHORTLIST_MAX_TILES * 16
        } else {
            layout.vocab_size
        };

        Ok(Self {
            ring_k,
            ring_v,
            active_layers: layout.active_layers.clone(),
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
            ctx_k: MtlBuffer::alloc(device, n_active * max_chunk * n_kv * d * 2)?,
            ctx_v: MtlBuffer::alloc(device, n_active * max_chunk * n_kv * d * 2)?,

            mask_embed_bf16: None,

            draft_logits: MtlBuffer::alloc(device, props * draft_logits_cols * 4)?,
            cand_ids: MtlBuffer::alloc(device, props * GLIMMER_DFLASH_TOPK * 4)?,
            cand_logits: MtlBuffer::alloc(device, props * GLIMMER_DFLASH_TOPK * 4)?,
            h_proj: MtlBuffer::alloc(device, props * layout.selector_rank * 2)?,
            last_slot_scores: [[0.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
        })
    }

    /// Total bytes allocated for the circular context KV ring (`ring_k` + `ring_v`).
    pub fn kv_ring_bytes(&self) -> usize {
        self.ring_k
            .iter()
            .chain(self.ring_v.iter())
            .map(|b| b.len())
            .sum()
    }

    /// Total bytes allocated for context-append KV scratch (`ctx_k` + `ctx_v`).
    pub fn ctx_kv_bytes(&self) -> usize {
        self.ctx_k.len() + self.ctx_v.len()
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
    body: DFlashBodyStorage,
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
    /// When `true` (default, toggle via `GLIMMER_DFLASH_NVFP_DUAL=0`), DFlash-2 body projections
    /// are transcoded at load time into compact `NVFP3-DUAL` (3.50 bpw) + `NVFP2.5-DUAL` (2.50 bpw)
    /// inside a single Metal slab (`-486 MB` RAM, 100% target-lossless).
    pub nvfp_dual_active: bool,
    /// Ordered original GGUF layer indices loaded and executed (`[0, 1, 2, 3, 4]` by default,
    /// or `[0, 2, 3, 4]` when `GLIMMER_SKIP_DRAFT_LAYER=1` drops quiet `D1`).
    pub active_layers: Vec<usize>,
    /// Optional skipped draft layer index (`Some(1)` when `GLIMMER_SKIP_DRAFT_LAYER=1`).
    pub skipped_layer: Option<usize>,

    fc_weight: DFlashProjWeight,
    enc_norm_off: BodyRef,
    output_norm_off: BodyRef,
    layers: Vec<GlimmerDFlashLayerOffsets>,
}

impl GlimmerDFlashDrafter {
    /// Load `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, transcoding the 5-layer body projections into
    /// compact `NVFP3-DUAL` / `NVFP2.5-DUAL` in a single Metal slab when `GLIMMER_DFLASH_NVFP_DUAL`
    /// is enabled (default ON, `-486 MB` RAM), or zero-copy mapping raw `Q4_K` when disabled, while
    /// SSD-streaming `selector_predecessor` and `selector_successor` (`-206.9 MB` RAM!).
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
        let gate0_dtype = gguf.tensor("blk.0.ffn_gate.weight").ok().map(|t| t.dtype);
        let use_nvfp_dual = glimmer_dflash_nvfp_dual_enabled_for_dtype(gate0_dtype);
        let skipped_layer = glimmer_skip_draft_layer();
        let active_layers = resolve_dflash_active_layers(n_layers, skipped_layer);

        let selector_hidden = gguf.map_tensor_metal("selector_hidden.weight", device)?;
        let ssd_selector = Mutex::new(GlimmerSsdSelector::open(&gguf)?);

        // Compute original contiguous body byte span (used both for raw fallback and RAM savings reporting).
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
        let conv_side_stride = conv_taps * hidden * std::mem::size_of::<f32>();

        let (body, fc_weight, fc_in_dim, enc_norm_off, output_norm_off, layers, nvfp_dual_active) =
            if use_nvfp_dual {
                let t0 = Instant::now();
                enum SlabPlanOp {
                    CopyRaw {
                        name: String,
                        dst_off: usize,
                        len: usize,
                    },
                    Nvfp3 {
                        name: String,
                        dtype: GgmlType,
                        rows: usize,
                        cols: usize,
                        base_off: usize,
                        hi_off: usize,
                        sc_off: usize,
                    },
                    Nvfp25 {
                        name: String,
                        dtype: GgmlType,
                        rows: usize,
                        cols: usize,
                        base_off: usize,
                        sc_off: usize,
                    },
                }

                let mut cursor = 0usize;
                let mut alloc64 = |bytes: usize| -> usize {
                    let off = cursor.div_ceil(64) * 64;
                    cursor = off + bytes;
                    off
                };
                let mut ops: Vec<SlabPlanOp> = Vec::with_capacity(90);

                let plan_raw = |name: &str,
                                expected_dt: GgmlType,
                                alloc64: &mut dyn FnMut(usize) -> usize,
                                ops: &mut Vec<SlabPlanOp>|
                 -> Result<usize> {
                    let info = gguf.tensor(name)?;
                    if info.dtype != expected_dt {
                        bail!(
                            "DFlash tensor '{name}' expected {expected_dt:?}, got {:?}",
                            info.dtype
                        );
                    }
                    let len = info.n_bytes as usize;
                    let off = alloc64(len);
                    ops.push(SlabPlanOp::CopyRaw {
                        name: name.to_string(),
                        dst_off: off,
                        len,
                    });
                    Ok(off)
                };

                let plan_proj = |name: &str,
                                 use_nvfp25: bool,
                                 alloc64: &mut dyn FnMut(usize) -> usize,
                                 ops: &mut Vec<SlabPlanOp>|
                 -> Result<(usize, DFlashProjWeight)> {
                    let info = gguf.tensor(name)?;
                    let rows = info.n_rows();
                    let cols = info.n_cols();
                    let eligible = rows.is_multiple_of(16) && cols.is_multiple_of(128);
                    let op_idx = ops.len();
                    if eligible {
                        if use_nvfp25 {
                            let base_off = alloc64(rows * (cols / 4));
                            let sc_off = alloc64(rows * (cols / 16));
                            ops.push(SlabPlanOp::Nvfp25 {
                                name: name.to_string(),
                                dtype: info.dtype,
                                rows,
                                cols,
                                base_off,
                                sc_off,
                            });
                            Ok((
                                op_idx,
                                DFlashProjWeight::Nvfp25 {
                                    base_off,
                                    sc_off,
                                    gscale: 1.0,
                                },
                            ))
                        } else {
                            let base_off = alloc64(rows * (cols / 4));
                            let hi_off = alloc64(rows * (cols / 8));
                            let sc_off = alloc64(rows * (cols / 16));
                            ops.push(SlabPlanOp::Nvfp3 {
                                name: name.to_string(),
                                dtype: info.dtype,
                                rows,
                                cols,
                                base_off,
                                hi_off,
                                sc_off,
                            });
                            Ok((
                                op_idx,
                                DFlashProjWeight::Nvfp3 {
                                    base_off,
                                    hi_off,
                                    sc_off,
                                    gscale: 1.0,
                                },
                            ))
                        }
                    } else {
                        if info.dtype != GgmlType::Q4_K {
                            bail!(
                                "DFlash fallback tensor '{name}' expected Q4_K, got {:?}",
                                info.dtype
                            );
                        }
                        let len = info.n_bytes as usize;
                        let off = alloc64(len);
                        ops.push(SlabPlanOp::CopyRaw {
                            name: name.to_string(),
                            dst_off: off,
                            len,
                        });
                        Ok((op_idx, DFlashProjWeight::Q4k(BodyRef::at(off))))
                    }
                };

                let fc_in_dim = gguf.tensor("fc.weight")?.n_cols();
                let (fc_op_idx, mut fc_w) = plan_proj("fc.weight", false, &mut alloc64, &mut ops)?;
                let enc_norm_off = BodyRef::at(plan_raw(
                    "enc.output_norm.weight",
                    GgmlType::F32,
                    &mut alloc64,
                    &mut ops,
                )?);
                let output_norm_off = BodyRef::at(plan_raw(
                    "output_norm.weight",
                    GgmlType::F32,
                    &mut alloc64,
                    &mut ops,
                )?);

                struct LayerOpRefs {
                    q: usize,
                    k: usize,
                    v: usize,
                    o: usize,
                    gate: usize,
                    up: usize,
                    down: usize,
                }
                let mut layer_vec = Vec::with_capacity(active_layers.len());
                let mut layer_op_refs = Vec::with_capacity(active_layers.len());

                for &l in &active_layers {
                    let attn_norm = BodyRef::at(plan_raw(
                        &format!("blk.{l}.attn_norm.weight"),
                        GgmlType::F32,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let attn_conv_base_s0 = BodyRef::at(plan_raw(
                        &format!("blk.{l}.attn_conv_base"),
                        GgmlType::F32,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let attn_conv_proj = BodyRef::at(plan_raw(
                        &format!("blk.{l}.attn_conv_proj.weight"),
                        GgmlType::BF16,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let (q_op, attn_q) =
                        plan_proj(&format!("blk.{l}.attn_q.weight"), false, &mut alloc64, &mut ops)?;
                    let (k_op, attn_k) =
                        plan_proj(&format!("blk.{l}.attn_k.weight"), false, &mut alloc64, &mut ops)?;
                    let (v_op, attn_v) =
                        plan_proj(&format!("blk.{l}.attn_v.weight"), false, &mut alloc64, &mut ops)?;
                    let attn_q_norm = BodyRef::at(plan_raw(
                        &format!("blk.{l}.attn_q_norm.weight"),
                        GgmlType::F32,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let attn_k_norm = BodyRef::at(plan_raw(
                        &format!("blk.{l}.attn_k_norm.weight"),
                        GgmlType::F32,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let (o_op, attn_output) = plan_proj(
                        &format!("blk.{l}.attn_output.weight"),
                        false,
                        &mut alloc64,
                        &mut ops,
                    )?;
                    let ffn_norm = BodyRef::at(plan_raw(
                        &format!("blk.{l}.ffn_norm.weight"),
                        GgmlType::F32,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let ffn_conv_base_s0 = BodyRef::at(plan_raw(
                        &format!("blk.{l}.ffn_conv_base"),
                        GgmlType::F32,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let ffn_conv_proj = BodyRef::at(plan_raw(
                        &format!("blk.{l}.ffn_conv_proj.weight"),
                        GgmlType::BF16,
                        &mut alloc64,
                        &mut ops,
                    )?);
                    let (gate_op, ffn_gate) =
                        plan_proj(&format!("blk.{l}.ffn_gate.weight"), true, &mut alloc64, &mut ops)?;
                    let (up_op, ffn_up) =
                        plan_proj(&format!("blk.{l}.ffn_up.weight"), true, &mut alloc64, &mut ops)?;
                    let (down_op, ffn_down) = plan_proj(
                        &format!("blk.{l}.ffn_down.weight"),
                        false,
                        &mut alloc64,
                        &mut ops,
                    )?;

                    layer_vec.push(GlimmerDFlashLayerOffsets {
                        attn_norm,
                        attn_conv_base_s0,
                        attn_conv_base_s1: attn_conv_base_s0.add(conv_side_stride),
                        attn_conv_proj,
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_q_norm,
                        attn_k_norm,
                        attn_output,
                        ffn_norm,
                        ffn_conv_base_s0,
                        ffn_conv_base_s1: ffn_conv_base_s0.add(conv_side_stride),
                        ffn_conv_proj,
                        ffn_gate,
                        ffn_up,
                        ffn_down,
                    });
                    layer_op_refs.push(LayerOpRefs {
                        q: q_op,
                        k: k_op,
                        v: v_op,
                        o: o_op,
                        gate: gate_op,
                        up: up_op,
                        down: down_op,
                    });
                }

                // Allocate one compact Metal slab and stream-read each tensor uncached (F_NOCACHE)
                // so the original 1.66 GB body is NEVER mapped into Metal RAM or page cache!
                let slab = MtlBuffer::alloc(device, cursor)?;
                let slab_mut = slab.as_mut_slice::<u8>(cursor);
                let ssd = GgufSsdReader::open(&gguf)?;
                let mut raw_scratch: Vec<u8> = Vec::new();
                let mut gscales = vec![1.0f32; ops.len()];

                for (op_idx, op) in ops.iter().enumerate() {
                    match op {
                        SlabPlanOp::CopyRaw { name, dst_off, len } => {
                            let info = gguf.tensor(name)?;
                            ssd.pread_exact_at(
                                gguf.abs_offset(info),
                                &mut slab_mut[*dst_off..*dst_off + *len],
                            )?;
                        }
                        SlabPlanOp::Nvfp3 {
                            name,
                            dtype,
                            rows,
                            cols,
                            base_off,
                            hi_off,
                            sc_off,
                        } => {
                            let info = gguf.tensor(name)?;
                            let n_bytes = info.n_bytes as usize;
                            raw_scratch.resize(n_bytes, 0);
                            ssd.pread_exact_at(gguf.abs_offset(info), &mut raw_scratch)?;

                            let base_len = rows * (cols / 4);
                            let hi_len = rows * (cols / 8);
                            let sc_len = rows * (cols / 16);
                            // Split slab_mut into 3 disjoint mutable slices (base_off < hi_off < sc_off)
                            let (_, rest0) = slab_mut.split_at_mut(*base_off);
                            let (base_dst, rest1) = rest0.split_at_mut(base_len);
                            let (_, rest2) = rest1.split_at_mut(*hi_off - (*base_off + base_len));
                            let (hi_dst, rest3) = rest2.split_at_mut(hi_len);
                            let (_, rest4) = rest3.split_at_mut(*sc_off - (*hi_off + hi_len));
                            let sc_dst = &mut rest4[..sc_len];

                            gscales[op_idx] = nvfp3_dual_transcode_gguf_into(
                                *dtype,
                                &raw_scratch,
                                *rows,
                                *cols,
                                base_dst,
                                hi_dst,
                                sc_dst,
                            )?;
                        }
                        SlabPlanOp::Nvfp25 {
                            name,
                            dtype,
                            rows,
                            cols,
                            base_off,
                            sc_off,
                        } => {
                            let info = gguf.tensor(name)?;
                            let n_bytes = info.n_bytes as usize;
                            raw_scratch.resize(n_bytes, 0);
                            ssd.pread_exact_at(gguf.abs_offset(info), &mut raw_scratch)?;

                            let base_len = rows * (cols / 4);
                            let sc_len = rows * (cols / 16);
                            let (_, rest0) = slab_mut.split_at_mut(*base_off);
                            let (base_dst, rest1) = rest0.split_at_mut(base_len);
                            let (_, rest2) = rest1.split_at_mut(*sc_off - (*base_off + base_len));
                            let sc_dst = &mut rest2[..sc_len];

                            gscales[op_idx] = nvfp25_dual_transcode_gguf_into(
                                *dtype,
                                &raw_scratch,
                                *rows,
                                *cols,
                                base_dst,
                                sc_dst,
                            )?;
                        }
                    }
                }
                drop(raw_scratch);
                drop(ssd);

                let set_gscale = |w: &mut DFlashProjWeight, g: f32| match w {
                    DFlashProjWeight::Nvfp3 { gscale, .. }
                    | DFlashProjWeight::Nvfp25 { gscale, .. } => *gscale = g,
                    DFlashProjWeight::Q4k(_) => {}
                };
                set_gscale(&mut fc_w, gscales[fc_op_idx]);
                for (layer, refs) in layer_vec.iter_mut().zip(layer_op_refs.iter()) {
                    set_gscale(&mut layer.attn_q, gscales[refs.q]);
                    set_gscale(&mut layer.attn_k, gscales[refs.k]);
                    set_gscale(&mut layer.attn_v, gscales[refs.v]);
                    set_gscale(&mut layer.attn_output, gscales[refs.o]);
                    set_gscale(&mut layer.ffn_gate, gscales[refs.gate]);
                    set_gscale(&mut layer.ffn_up, gscales[refs.up]);
                    set_gscale(&mut layer.ffn_down, gscales[refs.down]);
                }

                let saved_mb = (body_span_bytes as f64 - cursor as f64) / (1024.0 * 1024.0);
                let skip_note = match skipped_layer {
                    Some(sl) => format!(" | layers={}/{} (skip=D{sl})", active_layers.len(), n_layers),
                    None => String::new(),
                };
                eprintln!(
                    "[glimmer-dflash] NVFP-Dual transcoded in {:.1} ms{} | body {:.1} MiB -> {:.1} MiB (saved {:.1} MiB)",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    skip_note,
                    body_span_bytes as f64 / (1024.0 * 1024.0),
                    cursor as f64 / (1024.0 * 1024.0),
                    saved_mb,
                );

                (
                    DFlashBodyStorage::NvfpSlab(slab),
                    fc_w,
                    fc_in_dim,
                    enc_norm_off,
                    output_norm_off,
                    layer_vec,
                    true,
                )
            } else if let Some(skip_idx) = skipped_layer {
                // Opt-in lossless 4-layer drafter (`GLIMMER_SKIP_DRAFT_LAYER=1`):
                // map `fc`, norms, and each active layer as separate zero-copy Metal segments so
                // the skipped layer's ~170-250 MiB is NEVER mapped into Metal RAM!
                let check_dt = |name: &str, expected_dt: GgmlType| -> Result<&GgufTensorInfo> {
                    let info = gguf.tensor(name)?;
                    if info.dtype != expected_dt {
                        bail!(
                            "DFlash tensor '{name}' expected {expected_dt:?}, got {:?}",
                            info.dtype
                        );
                    }
                    Ok(info)
                };

                let fc_info = check_dt("fc.weight", GgmlType::Q4_K)?;
                let fc_in_dim = fc_info.n_cols();
                let _ = check_dt("enc.output_norm.weight", GgmlType::F32)?;
                let _ = check_dt("output_norm.weight", GgmlType::F32)?;

                let mut segs: Vec<MappedMetalSlice> = Vec::with_capacity(3 + active_layers.len());
                segs.push(gguf.map_tensor_metal("fc.weight", device)?);
                segs.push(gguf.map_tensor_metal("enc.output_norm.weight", device)?);
                segs.push(gguf.map_tensor_metal("output_norm.weight", device)?);

                let mut layer_vec = Vec::with_capacity(active_layers.len());
                for &l in &active_layers {
                    let names: [(String, GgmlType); 15] = [
                        (format!("blk.{l}.attn_norm.weight"), GgmlType::F32),
                        (format!("blk.{l}.attn_conv_base"), GgmlType::F32),
                        (format!("blk.{l}.attn_conv_proj.weight"), GgmlType::BF16),
                        (format!("blk.{l}.attn_q.weight"), GgmlType::Q4_K),
                        (format!("blk.{l}.attn_k.weight"), GgmlType::Q4_K),
                        (format!("blk.{l}.attn_v.weight"), GgmlType::Q4_K),
                        (format!("blk.{l}.attn_q_norm.weight"), GgmlType::F32),
                        (format!("blk.{l}.attn_k_norm.weight"), GgmlType::F32),
                        (format!("blk.{l}.attn_output.weight"), GgmlType::Q4_K),
                        (format!("blk.{l}.ffn_norm.weight"), GgmlType::F32),
                        (format!("blk.{l}.ffn_conv_base"), GgmlType::F32),
                        (format!("blk.{l}.ffn_conv_proj.weight"), GgmlType::BF16),
                        (format!("blk.{l}.ffn_gate.weight"), GgmlType::Q4_K),
                        (format!("blk.{l}.ffn_up.weight"), GgmlType::Q4_K),
                        (format!("blk.{l}.ffn_down.weight"), GgmlType::Q4_K),
                    ];
                    let mut spans = Vec::with_capacity(15);
                    for (name, dt) in &names {
                        let info = check_dt(name, *dt)?;
                        spans.push((info.offset, info.n_bytes));
                    }
                    let (min_off, span_bytes) = compute_layer_span(&spans)?;
                    let seg_idx = segs.len() as u8;
                    segs.push(gguf.map_range_metal(
                        gguf.data_start + min_off,
                        span_bytes,
                        device,
                    )?);
                    let r = |idx: usize| -> BodyRef {
                        BodyRef::seg(seg_idx, (spans[idx].0 - min_off) as usize)
                    };
                    let attn_conv_base_s0 = r(1);
                    let ffn_conv_base_s0 = r(10);
                    layer_vec.push(GlimmerDFlashLayerOffsets {
                        attn_norm: r(0),
                        attn_conv_base_s0,
                        attn_conv_base_s1: attn_conv_base_s0.add(conv_side_stride),
                        attn_conv_proj: r(2),
                        attn_q: DFlashProjWeight::Q4k(r(3)),
                        attn_k: DFlashProjWeight::Q4k(r(4)),
                        attn_v: DFlashProjWeight::Q4k(r(5)),
                        attn_q_norm: r(6),
                        attn_k_norm: r(7),
                        attn_output: DFlashProjWeight::Q4k(r(8)),
                        ffn_norm: r(9),
                        ffn_conv_base_s0,
                        ffn_conv_base_s1: ffn_conv_base_s0.add(conv_side_stride),
                        ffn_conv_proj: r(11),
                        ffn_gate: DFlashProjWeight::Q4k(r(12)),
                        ffn_up: DFlashProjWeight::Q4k(r(13)),
                        ffn_down: DFlashProjWeight::Q4k(r(14)),
                    });
                }

                let mapped_bytes: usize = segs.iter().map(|s| s.byte_len).sum();
                let saved_mb =
                    (body_span_bytes.saturating_sub(mapped_bytes)) as f64 / (1024.0 * 1024.0);
                eprintln!(
                    "[glimmer-dflash] Opt-in 4L drafter (skip=D{skip_idx}, active={:?}) | body {:.1} MiB -> {:.1} MiB (saved {:.1} MiB weights + 20% KV ring)",
                    active_layers,
                    body_span_bytes as f64 / (1024.0 * 1024.0),
                    mapped_bytes as f64 / (1024.0 * 1024.0),
                    saved_mb,
                );

                (
                    DFlashBodyStorage::MappedSegments(segs),
                    DFlashProjWeight::Q4k(BodyRef::seg(0, 0)),
                    fc_in_dim,
                    BodyRef::seg(1, 0),
                    BodyRef::seg(2, 0),
                    layer_vec,
                    false,
                )
            } else {
                let body =
                    gguf.map_range_metal(gguf.data_start + body_min_off, body_span_bytes, device)?;

                let rel = |name: &str, expected_dt: GgmlType| -> Result<(BodyRef, &GgufTensorInfo)> {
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
                    Ok((BodyRef::at(off), info))
                };

                let (fc_off, fc_info) = rel("fc.weight", GgmlType::Q4_K)?;
                let fc_in_dim = fc_info.n_cols();
                let (enc_norm_off, _) = rel("enc.output_norm.weight", GgmlType::F32)?;
                let (output_norm_off, _) = rel("output_norm.weight", GgmlType::F32)?;

                let mut layer_vec = Vec::with_capacity(active_layers.len());
                for &l in &active_layers {
                    let (attn_norm, _) = rel(&format!("blk.{l}.attn_norm.weight"), GgmlType::F32)?;
                    let (attn_conv_base_s0, _) =
                        rel(&format!("blk.{l}.attn_conv_base"), GgmlType::F32)?;
                    let (attn_conv_proj, _) =
                        rel(&format!("blk.{l}.attn_conv_proj.weight"), GgmlType::BF16)?;
                    let (attn_q, _) = rel(&format!("blk.{l}.attn_q.weight"), GgmlType::Q4_K)?;
                    let (attn_k, _) = rel(&format!("blk.{l}.attn_k.weight"), GgmlType::Q4_K)?;
                    let (attn_v, _) = rel(&format!("blk.{l}.attn_v.weight"), GgmlType::Q4_K)?;
                    let (attn_q_norm, _) =
                        rel(&format!("blk.{l}.attn_q_norm.weight"), GgmlType::F32)?;
                    let (attn_k_norm, _) =
                        rel(&format!("blk.{l}.attn_k_norm.weight"), GgmlType::F32)?;
                    let (attn_output, _) =
                        rel(&format!("blk.{l}.attn_output.weight"), GgmlType::Q4_K)?;
                    let (ffn_norm, _) = rel(&format!("blk.{l}.ffn_norm.weight"), GgmlType::F32)?;
                    let (ffn_conv_base_s0, _) =
                        rel(&format!("blk.{l}.ffn_conv_base"), GgmlType::F32)?;
                    let (ffn_conv_proj, _) =
                        rel(&format!("blk.{l}.ffn_conv_proj.weight"), GgmlType::BF16)?;
                    let (ffn_gate, _) = rel(&format!("blk.{l}.ffn_gate.weight"), GgmlType::Q4_K)?;
                    let (ffn_up, _) = rel(&format!("blk.{l}.ffn_up.weight"), GgmlType::Q4_K)?;
                    let (ffn_down, _) = rel(&format!("blk.{l}.ffn_down.weight"), GgmlType::Q4_K)?;

                    layer_vec.push(GlimmerDFlashLayerOffsets {
                        attn_norm,
                        attn_conv_base_s0,
                        attn_conv_base_s1: attn_conv_base_s0.add(conv_side_stride),
                        attn_conv_proj,
                        attn_q: DFlashProjWeight::Q4k(attn_q),
                        attn_k: DFlashProjWeight::Q4k(attn_k),
                        attn_v: DFlashProjWeight::Q4k(attn_v),
                        attn_q_norm,
                        attn_k_norm,
                        attn_output: DFlashProjWeight::Q4k(attn_output),
                        ffn_norm,
                        ffn_conv_base_s0,
                        ffn_conv_base_s1: ffn_conv_base_s0.add(conv_side_stride),
                        ffn_conv_proj,
                        ffn_gate: DFlashProjWeight::Q4k(ffn_gate),
                        ffn_up: DFlashProjWeight::Q4k(ffn_up),
                        ffn_down: DFlashProjWeight::Q4k(ffn_down),
                    });
                }

                (
                    DFlashBodyStorage::Mapped(body),
                    DFlashProjWeight::Q4k(fc_off),
                    fc_in_dim,
                    enc_norm_off,
                    output_norm_off,
                    layer_vec,
                    false,
                )
            };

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
            nvfp_dual_active,
            active_layers,
            skipped_layer,
            fc_weight,
            enc_norm_off,
            output_norm_off,
            layers: layers,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let sel_cache = self
            .ssd_selector
            .lock()
            .map(|s| s.cache_bytes())
            .unwrap_or(0);
        self.selector_hidden.byte_len + self.body.byte_len() + sel_cache
    }

    #[inline]
    fn body_bind(&self, rel_off: BodyRef) -> (&ProtocolObject<dyn MTLBuffer>, usize) {
        self.body.bind(rel_off)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_proj(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        weight: DFlashProjWeight,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        match weight {
            DFlashProjWeight::Q4k(w_rel) => {
                let verify_b24 = glimmer_verify_b24_enabled();
                let trim_tile = b > 16 && glimmer_partial_tile_trim_enabled();
                let p = Q4kGemvParams {
                    m: m as u32,
                    n: n as u32,
                    b: b as u32,
                    out_f32: 0,
                    logit_scale: 0.0,
                    softcap: 0.0,
                    pad0: 0,
                    pad1: u32::from(trim_tile),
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
                    let kname = if verify_b24 {
                        match b {
                            2 => "q4k_gemv_t2",
                            3 => "q4k_gemv_t3",
                            _ => "q4k_gemv_t4",
                        }
                    } else {
                        "q4k_gemv_t24"
                    };
                    let pso = ctx.pipeline(kname)?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &bufs,
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(16), 1, 1),
                        (64, 1, 1),
                    );
                } else if b <= 8 {
                    let pso = ctx.pipeline(select_q4k_mma_kernel([
                        "q4k_gemv_smallb_b8",
                        "q4k_gemv_smallb_b8_ora",
                        "q4k_gemv_smallb_b8_regreuse",
                        "q4k_gemv_smallb_b8_ora_regreuse",
                    ]))?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &bufs,
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(16), 1, 1),
                        (32, 1, 1),
                    );
                } else if b <= 16 {
                    let pso = ctx.pipeline(select_q4k_mma_kernel([
                        "q4k_gemv_smallb",
                        "q4k_gemv_smallb_ora",
                        "q4k_gemv_smallb_regreuse",
                        "q4k_gemv_smallb_ora_regreuse",
                    ]))?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &bufs,
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(32), 1, 1),
                        (32, 1, 1),
                    );
                } else if use_quant_prefill_bm64(b) {
                    let pso = ctx.pipeline(select_q4k_mma_kernel([
                        "q4k_gemm_prefill_bm64",
                        "q4k_gemm_prefill_bm64_ora",
                        "q4k_gemm_prefill_bm64_regreuse",
                        "q4k_gemm_prefill_bm64_ora_regreuse",
                    ]))?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &bufs,
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(32), b.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                } else {
                    let pso = ctx.pipeline(select_q4k_mma_kernel([
                        "q4k_gemm_prefill",
                        "q4k_gemm_prefill_ora",
                        "q4k_gemm_prefill_regreuse",
                        "q4k_gemm_prefill_ora_regreuse",
                    ]))?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &bufs,
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            }
            DFlashProjWeight::Nvfp3 {
                base_off,
                hi_off,
                sc_off,
                gscale,
            } => {
                let p = NvfpDualParams {
                    m: m as u32,
                    k: n as u32,
                    b: b as u32,
                    pad0: 0,
                    gscale,
                    pad1: 0,
                    pad2: 0,
                    pad3: 0,
                };
                let bufs = [
                    (x_buf, x_off),
                    self.body_bind(BodyRef::at(base_off)),
                    self.body_bind(BodyRef::at(hi_off)),
                    self.body_bind(BodyRef::at(sc_off)),
                    (y_buf, y_off),
                ];
                if b == 1 {
                    let pso = ctx.pipeline("nvfp3_dual_gemv_t1_bf16")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &bufs,
                        &[(5, bytemuck::bytes_of(&p))],
                        (m.div_ceil(16), 1, 1),
                        (64, 1, 1),
                    );
                } else if b <= 16 {
                    let pso = ctx.pipeline("nvfp3_dual_matmul_bf16")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &bufs,
                        &[(5, bytemuck::bytes_of(&p))],
                        (m.div_ceil(32), 1, 1),
                        (32, 1, 1),
                    );
                } else {
                    let pso = ctx.pipeline("nvfp3_dual_gemm_prefill_bf16")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &bufs,
                        &[(5, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            }
            DFlashProjWeight::Nvfp25 {
                base_off,
                sc_off,
                gscale,
            } => {
                let p = NvfpDualParams {
                    m: m as u32,
                    k: n as u32,
                    b: b as u32,
                    pad0: 0,
                    gscale,
                    pad1: 0,
                    pad2: 0,
                    pad3: 0,
                };
                let bufs = [
                    (x_buf, x_off),
                    self.body_bind(BodyRef::at(base_off)),
                    self.body_bind(BodyRef::at(sc_off)),
                    (y_buf, y_off),
                ];
                if b <= 16 {
                    let pso = ctx.pipeline("nvfp25_dual_matmul_bf16")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &bufs,
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(32), 1, 1),
                        (32, 1, 1),
                    );
                } else {
                    let pso = ctx.pipeline("nvfp25_dual_gemm_prefill_bf16")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &bufs,
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            }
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
            self.encode_proj(
                ctx,
                &enc,
                taps_buf.raw(),
                tap_off,
                self.fc_weight,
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
                self.encode_proj(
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
                self.encode_proj(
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
        crate::metal::wait_command_buffer(&cb);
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

    /// Choose the optimal BF16 MMA matmul pipeline for `(b, m, k)`:
    /// - Apple M3+ (`arch_gen >= 15`, Dynamic Caching + native BF16 MMA) with aligned L2-resident
    ///   shapes (`m <= 4096`, `m % 16 == 0`, `k % 64 == 0`, `b % 8 == 0`):
    ///   zero-K-barrier direct-L1 `glimmer_dflash_bf16_matmul_mma_direct_l1`.
    /// - M1/M2 (`arch_gen < 15`) or general/unaligned shapes: proven TG-staged
    ///   `glimmer_dflash_bf16_matmul_mma`.
    #[inline]
    fn select_dflash_bf16_matmul_pipeline<'a>(
        ctx: &'a MetalContext,
        b: usize,
        m: usize,
        k: usize,
    ) -> Result<&'a ProtocolObject<dyn objc2_metal::MTLComputePipelineState>> {
        let name = Self::dflash_bf16_matmul_kernel_name(ctx.metal_arch_gen(), b, m, k);
        ctx.pipeline(name)
    }

    #[inline]
    fn dflash_bf16_matmul_kernel_name(arch_gen: u32, b: usize, m: usize, k: usize) -> &'static str {
        if arch_gen >= 15
            && b > 0
            && b.is_multiple_of(8)
            && m > 0
            && m <= 4096
            && m.is_multiple_of(16)
            && k > 0
            && k.is_multiple_of(64)
        {
            "glimmer_dflash_bf16_matmul_mma_direct_l1"
        } else {
            "glimmer_dflash_bf16_matmul_mma"
        }
    }

    /// Encode the 5-layer DFlash-2 transformer body + final `output_norm` into `enc`,
    /// populating `ring.x_norm [16, 6656]` (rows `1..16` = the 15 proposal hidden states).
    fn encode_dflash_body(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ring: &GlimmerDFlashRingState,
    ) -> Result<()> {
        let blk = self.block_size;
        let conv_proj_dim = 2 * self.conv_taps * self.conv_groups;
        let pso_rms = ctx.pipeline("glimmer_rmsnorm")?;
        let pso_bf16 =
            Self::select_dflash_bf16_matmul_pipeline(ctx, blk, conv_proj_dim, self.hidden)?;
        let pso_conv = ctx.pipeline("glimmer_dflash_conv")?;
        let pso_conv_res_rms = ctx.pipeline("glimmer_dflash_conv_res_rmsnorm")?;
        let pso_rope = ctx.pipeline("glimmer_dflash_qk_rope")?;
        let pso_attn_p1 = ctx.pipeline("glimmer_dflash_ring_attn_p1")?;
        let pso_attn_p2 = ctx.pipeline("glimmer_dflash_ring_attn_p2")?;
        let pso_swiglu = ctx.pipeline("glimmer_swiglu")?;

        if self.apply_embd_norm {
            let emb_norm_p = GlimmerRmsNormParams {
                t: self.block_size as u32,
                d: self.hidden as u32,
                has_weight: 0,
                eps: self.rms_eps,
            };
            MetalContext::dispatch_1d(
                enc,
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
            MetalContext::barrier_all(enc);
        }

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
        let conv_s1_rms_p = GlimmerDFlashConvRmsNormParams {
            l: blk as u32,
            h: self.hidden as u32,
            g: self.conv_groups as u32,
            gs: self.conv_group_size as u32,
            taps: self.conv_taps as u32,
            side: 1,
            has_residual: 1,
            has_weight: 1,
            eps: self.rms_eps,
            pad0: 0,
            pad1: 0,
            pad2: 0,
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

        // 2. 5 DFlash-2 decoder layers + fused epilogue (conv_stage1 + residual + next_rmsnorm)
        //    Only layer 0's initial attn_norm runs standalone; every subsequent ffn_norm (5x),
        //    next layer's attn_norm (4x), and final output_norm (1x) are fused into the preceding
        //    conv_stage1 epilogue -> eliminates 10 dispatches + 10 full barriers per draft round!
        if self.layers.is_empty() {
            MetalContext::dispatch_1d(
                enc,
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
            MetalContext::barrier_all(enc);
            return Ok(());
        }

        // Initial layer 0 attn_norm: hidden -> x_norm
        MetalContext::dispatch_1d(
            enc,
            pso_rms,
            &[
                (ring.hidden.raw(), 0),
                self.body_bind(self.layers[0].attn_norm),
                (ring.x_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&norm_p))],
            (blk, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        for (l, layer) in self.layers.iter().enumerate() {
            // 2b. attn_conv_proj + attn_conv (side=0): x_norm -> conv_out
            MetalContext::dispatch_2d(
                enc,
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
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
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
            MetalContext::barrier_all(enc);

            // 2c. CONCURRENT Q, K, V projections from `conv_out`
            self.encode_proj(
                ctx,
                enc,
                ring.conv_out.raw(),
                0,
                layer.attn_q,
                ring.q_in.raw(),
                0,
                self.q_dim,
                self.hidden,
                blk,
            )?;
            self.encode_proj(
                ctx,
                enc,
                ring.conv_out.raw(),
                0,
                layer.attn_k,
                ring.k_in.raw(),
                0,
                self.kv_dim,
                self.hidden,
                blk,
            )?;
            self.encode_proj(
                ctx,
                enc,
                ring.conv_out.raw(),
                0,
                layer.attn_v,
                ring.v_in.raw(),
                0,
                self.kv_dim,
                self.hidden,
                blk,
            )?;
            MetalContext::barrier_all(enc);

            // 2d. QK-norm + RoPE + transpose (mode=0)
            MetalContext::dispatch_3d(
                enc,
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
            MetalContext::barrier_all(enc);

            // 2e. Bidirectional circular-ring + block GQA 32Q/8KV attention
            MetalContext::dispatch_3d(
                enc,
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
            MetalContext::barrier_all(enc);
            if splits > 1 {
                MetalContext::dispatch_3d(
                    enc,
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
                MetalContext::barrier_all(enc);
            }

            // 2f. attn_output -> attn_conv (side=1, fused residual into hidden)
            self.encode_proj(
                ctx,
                enc,
                ring.attn_out.raw(),
                0,
                layer.attn_output,
                ring.conv_out.raw(),
                0,
                self.hidden,
                self.q_dim,
                blk,
            )?;
            MetalContext::barrier_all(enc);
            // 2f+2g. Fused attn_conv (side=1) + residual add to hidden + ffn_norm -> x_norm
            MetalContext::dispatch_1d(
                enc,
                pso_conv_res_rms,
                &[
                    (ring.conv_out.raw(), 0),
                    (ring.conv_proj.raw(), 0),
                    self.body_bind(layer.attn_conv_base_s1),
                    (ring.hidden.raw(), 0),
                    self.body_bind(layer.ffn_norm),
                    (ring.x_norm.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&conv_s1_rms_p))],
                (blk, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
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
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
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
            MetalContext::barrier_all(enc);

            // 2h. Fused NVFP2.5 SwiGLU pair (or concurrent gate & up -> glimmer_swiglu) -> ffn_down
            if blk <= 16
                && let (
                    DFlashProjWeight::Nvfp25 {
                        base_off: g_base,
                        sc_off: g_sc,
                        gscale: g_scale,
                    },
                    DFlashProjWeight::Nvfp25 {
                        base_off: u_base,
                        sc_off: u_sc,
                        gscale: u_scale,
                    },
                ) = (layer.ffn_gate, layer.ffn_up)
            {
                let pso_fused = ctx.pipeline("nvfp25_dual_swiglu_pair_bf16")?;
                let sp = NvfpDualSwigluParams {
                    m: self.inter as u32,
                    k: self.hidden as u32,
                    b: blk as u32,
                    pad0: 0,
                    gscale_gate: g_scale,
                    gscale_up: u_scale,
                    pad1: 0,
                    pad2: 0,
                };
                MetalContext::dispatch_1d(
                    enc,
                    pso_fused,
                    &[
                        (ring.conv_out.raw(), 0),
                        self.body_bind(BodyRef::at(g_base)),
                        self.body_bind(BodyRef::at(g_sc)),
                        self.body_bind(BodyRef::at(u_base)),
                        self.body_bind(BodyRef::at(u_sc)),
                        (ring.mlp_mid.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&sp))],
                    (self.inter.div_ceil(16), 1, 1),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(enc);
            } else {
                self.encode_proj(
                    ctx,
                    enc,
                    ring.conv_out.raw(),
                    0,
                    layer.ffn_gate,
                    ring.mlp_gate.raw(),
                    0,
                    self.inter,
                    self.hidden,
                    blk,
                )?;
                self.encode_proj(
                    ctx,
                    enc,
                    ring.conv_out.raw(),
                    0,
                    layer.ffn_up,
                    ring.mlp_up.raw(),
                    0,
                    self.inter,
                    self.hidden,
                    blk,
                )?;
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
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
                MetalContext::barrier_all(enc);
            }
            self.encode_proj(
                ctx,
                enc,
                ring.mlp_mid.raw(),
                0,
                layer.ffn_down,
                ring.mlp_out.raw(),
                0,
                self.hidden,
                self.inter,
                blk,
            )?;
            MetalContext::barrier_all(enc);

            // 2i. Fused ffn_conv (side=1) + residual add to hidden + next RMSNorm
            //     (next layer's attn_norm, or final output_norm on the last layer) -> x_norm
            let next_norm_off = if l + 1 < self.layers.len() {
                self.layers[l + 1].attn_norm
            } else {
                self.output_norm_off
            };
            MetalContext::dispatch_1d(
                enc,
                pso_conv_res_rms,
                &[
                    (ring.mlp_out.raw(), 0),
                    (ring.conv_proj.raw(), 0),
                    self.body_bind(layer.ffn_conv_base_s1),
                    (ring.hidden.raw(), 0),
                    self.body_bind(next_norm_off),
                    (ring.x_norm.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&conv_s1_rms_p))],
                (blk, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);
        }

        Ok(())
    }

    /// Encode LM head + concurrent (top-16 shortlist + selector_hidden projection) for proposal
    /// slots `slot_start .. slot_start + n_slots` (using `q4k_lm_head_batch_b8` when `n_slots <= 8`,
    /// or `glimmer_lm_head_indexed_*` over ~71K active IDs when `draft_vocab` is opted in).
    #[allow(clippy::too_many_arguments)]
    fn encode_score_slots(
        &self,
        target: &GlimmerEngine,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ring: &GlimmerDFlashRingState,
        shortlist: &GlimmerDFlashShortlist,
        draft_vocab: Option<&GlimmerDraftVocabGpu>,
        m_active: usize,
        slot_start: usize,
        n_slots: usize,
    ) -> Result<()> {
        if n_slots == 0 {
            return Ok(());
        }
        let ctx = &target.ctx;
        let pso_bf16 = Self::select_dflash_bf16_matmul_pipeline(
            ctx,
            n_slots,
            self.selector_rank,
            self.hidden,
        )?;
        let pso_topk16 = ctx.pipeline("glimmer_dflash_topk16_shortlist")?;

        // Proposal rows = x_norm[1 + slot_start .. 1 + slot_start + n_slots]
        let proposal_hs_off = (1 + slot_start) * self.hidden * 2;
        let cand_off = slot_start * GLIMMER_DFLASH_TOPK * 4;
        let h_proj_off = slot_start * self.selector_rank * 2;
        let out_w = target.output_weight_slice();
        let out_dtype = target.output_weight_dtype();

        // 4. Quantized LM head: opt-in 2-bit Lloyd-Max (`GLIMMER_DRAFT_LMQ_BITS=2`),
        //    pruned draft vocab (`vocab.bin`), 49k-tile shortlist, or full 202K vocab
        if let Some(lmq2) = target.draft_lmq2() {
            if n_slots * self.vocab_size * 4 > ring.draft_logits.len() {
                bail!(
                    "ring.draft_logits ({} B) too small for lmq2 n_slots={n_slots} x vocab={}",
                    ring.draft_logits.len(),
                    self.vocab_size
                );
            }
            let lmq_p = GlimmerLmq2Params {
                m: self.vocab_size as u32,
                n: self.hidden as u32,
                b: n_slots as u32,
                fmt: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let pso_lmq2 = ctx.pipeline("glimmer_lmq2_lm_head_batch")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lmq2,
                &[
                    (ring.x_norm.raw(), proposal_hs_off),
                    (lmq2.q_codes.raw(), 0),
                    (lmq2.scales.raw(), 0),
                    (ring.draft_logits.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&lmq_p))],
                (self.vocab_size.div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        } else if let Some(dv) = draft_vocab {
            let n_active = dv.padded_len();
            if n_slots * n_active * 4 > ring.draft_logits.len() {
                bail!(
                    "ring.draft_logits ({} B) too small for n_slots={n_slots} x n_active={n_active}",
                    ring.draft_logits.len()
                );
            }
            let idx_p = GlimmerIndexedLmHeadParams {
                b: n_slots as u32,
                n: self.hidden as u32,
                n_active: n_active as u32,
                valid_vocab: self.vocab_size as u32,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            if out_dtype == GgmlType::Q4_K {
                let pso_lm_idx = ctx.pipeline("glimmer_lm_head_indexed_q4k")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm_idx,
                    &[
                        (ring.x_norm.raw(), proposal_hs_off),
                        (out_w.buf.raw(), out_w.inner_offset),
                        (dv.buffer().raw(), 0),
                        (ring.draft_logits.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&idx_p))],
                    (n_active.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            } else {
                let prefix = iq_kernel_prefix(out_dtype)?;
                let pso_lm_idx = ctx.pipeline(&format!("glimmer_lm_head_indexed_{prefix}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm_idx,
                    &[
                        (ring.x_norm.raw(), proposal_hs_off),
                        (out_w.buf.raw(), out_w.inner_offset),
                        (dv.buffer().raw(), 0),
                        (ring.draft_logits.raw(), 0),
                        (target.iq_tables_buf().raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&idx_p))],
                    (n_active.div_ceil(64), 1, 1),
                    (128, 1, 1),
                );
            }
        } else if self.use_shortlist {
            let sl_p = Q4kShortlistParams {
                b: n_slots as u32,
                n: self.hidden as u32,
                m_active: m_active as u32,
                valid_vocab: self.vocab_size as u32,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            if out_dtype == GgmlType::Q4_K {
                let pso_lm_short = ctx.pipeline(select_q4k_mma_kernel([
                    "q4k_lm_head_shortlist",
                    "q4k_lm_head_shortlist_ora",
                    "q4k_lm_head_shortlist_regreuse",
                    "q4k_lm_head_shortlist_ora_regreuse",
                ]))?;
                MetalContext::dispatch_1d(
                    enc,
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
                let prefix = iq_kernel_prefix(out_dtype)?;
                let ora_mma = iq_ora_suffix(out_dtype, true);
                let pso_lm_short =
                    ctx.pipeline(&format!("iq_{prefix}_lm_head_shortlist{ora_mma}"))?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm_short,
                    &[
                        (ring.x_norm.raw(), proposal_hs_off),
                        (out_w.buf.raw(), out_w.inner_offset),
                        (shortlist.buffer().raw(), 0),
                        (ring.draft_logits.raw(), 0),
                        (target.iq_tables_buf().raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&sl_p))],
                    ((m_active * 16).div_ceil(64), 1, 1),
                    (128, 1, 1),
                );
            }
        } else {
            let lm_p = Q4kGemvParams {
                m: self.vocab_size as u32,
                n: self.hidden as u32,
                b: n_slots as u32,
                out_f32: 1,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            if out_dtype == GgmlType::Q4_K {
                let pso_lm = if n_slots <= 8 {
                    ctx.pipeline(select_q4k_mma_kernel([
                        "q4k_lm_head_batch_b8",
                        "q4k_lm_head_batch_b8_ora",
                        "q4k_lm_head_batch_b8_regreuse",
                        "q4k_lm_head_batch_b8_ora_regreuse",
                    ]))?
                } else {
                    ctx.pipeline(select_q4k_mma_kernel([
                        "q4k_lm_head_batch",
                        "q4k_lm_head_batch_ora",
                        "q4k_lm_head_batch_regreuse",
                        "q4k_lm_head_batch_ora_regreuse",
                    ]))?
                };
                MetalContext::dispatch_1d(
                    enc,
                    pso_lm,
                    &[
                        (ring.x_norm.raw(), proposal_hs_off),
                        (out_w.buf.raw(), out_w.inner_offset),
                        (ring.draft_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&lm_p))],
                    (self.vocab_size.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            } else {
                let prefix = iq_kernel_prefix(out_dtype)?;
                let ora_t14 = iq_ora_suffix(out_dtype, false);
                let ora_mma = iq_ora_suffix(out_dtype, true);
                let verify_b24 = glimmer_verify_b24_enabled();
                if verify_b24 && (2..=4).contains(&n_slots) {
                    let (rows_tg, tgs) = iq_t24_rows_tgs(out_dtype);
                    let pso_lm =
                        ctx.pipeline(&format!("iq_{prefix}_lm_head_t{n_slots}{ora_t14}"))?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_lm,
                        &[
                            (ring.x_norm.raw(), proposal_hs_off),
                            (out_w.buf.raw(), out_w.inner_offset),
                            (ring.draft_logits.raw(), 0),
                            (target.iq_tables_buf().raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&lm_p))],
                        (self.vocab_size.div_ceil(rows_tg), 1, 1),
                        (tgs, 1, 1),
                    );
                } else if verify_b24 && n_slots <= 8 {
                    let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(out_dtype);
                    let pso_lm =
                        ctx.pipeline(&format!("iq_{prefix}_lm_head_batch_b8{ora_mma}"))?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_lm,
                        &[
                            (ring.x_norm.raw(), proposal_hs_off),
                            (out_w.buf.raw(), out_w.inner_offset),
                            (ring.draft_logits.raw(), 0),
                            (target.iq_tables_buf().raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&lm_p))],
                        (self.vocab_size.div_ceil(sb_rows), 1, 1),
                        (sb_tgs, 1, 1),
                    );
                } else {
                    let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(out_dtype);
                    let pso_lm = ctx.pipeline(&format!("iq_{prefix}_lm_head_batch{ora_mma}"))?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_lm,
                        &[
                            (ring.x_norm.raw(), proposal_hs_off),
                            (out_w.buf.raw(), out_w.inner_offset),
                            (ring.draft_logits.raw(), 0),
                            (target.iq_tables_buf().raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&lm_p))],
                        (self.vocab_size.div_ceil(sb_rows), 1, 1),
                        (sb_tgs, 1, 1),
                    );
                }
            }
        }
        MetalContext::barrier_all(enc);

        // 5 & 6 CONCURRENTLY: top-16 reduction || selector_hidden projection
        let (v_short, map_tiles, map_buf_raw) = if target.draft_lmq2().is_some() {
            (self.vocab_size as u32, 0u32, shortlist.buffer().raw())
        } else if let Some(dv) = draft_vocab {
            (dv.padded_len() as u32, 2u32, dv.buffer().raw())
        } else if self.use_shortlist {
            ((m_active * 16) as u32, 1u32, shortlist.buffer().raw())
        } else {
            (self.vocab_size as u32, 0u32, shortlist.buffer().raw())
        };
        let topk_p = GlimmerDFlashTopk16Params {
            s: n_slots as u32,
            v_short,
            map_tiles,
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
            enc,
            pso_topk16,
            &[
                (ring.draft_logits.raw(), 0),
                (map_buf_raw, 0),
                (ring.cand_ids.raw(), cand_off),
                (ring.cand_logits.raw(), cand_off),
            ],
            &[(4, bytemuck::bytes_of(&topk_p))],
            (n_slots, 1, 1),
            (128, 1, 1),
        );

        let hp_p = GlimmerBf16MatmulParams {
            b: n_slots as u32,
            m: self.selector_rank as u32,
            k: self.hidden as u32,
            pad: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_bf16,
            &[
                (ring.x_norm.raw(), proposal_hs_off),
                (
                    self.selector_hidden.buf.raw(),
                    self.selector_hidden.inner_offset,
                ),
                (ring.h_proj.raw(), h_proj_off),
            ],
            &[(3, bytemuck::bytes_of(&hp_p))],
            (
                self.selector_rank.div_ceil(16),
                n_slots.div_ceil(16),
                1,
            ),
            (128, 1, 1),
        );
        Ok(())
    }

    fn prepare_block_inputs(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        draft_vocab: Option<&mut GlimmerDraftVocabGpu>,
        anchor_tok: u32,
    ) -> Result<(u32, usize)> {
        let m_active = if let Some(dv) = draft_vocab {
            dv.sync();
            if dv.padded_len() == 0 {
                bail!("GlimmerDraftVocabGpu has 0 active rows");
            }
            0
        } else if self.use_shortlist {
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

        // Gather [anchor_tok, mask_token_id x 15] -> ring.hidden [16, 6656] BF16 (1 lookup + 15 memcpy!)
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
        Ok((safe_anchor, m_active))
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
        self.propose_block_with_vocab(target, ring, shortlist, None, anchor_tok)
    }

    /// Variant of [`Self::propose_block`] accepting an optional opt-in [`GlimmerDraftVocabGpu`]
    /// (`vocab.bin`, ~71K indexed draft rows).
    pub fn propose_block_with_vocab(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        mut draft_vocab: Option<&mut GlimmerDraftVocabGpu>,
        anchor_tok: u32,
    ) -> Result<[u32; GLIMMER_DFLASH_NUM_PROPOSALS]> {
        let (safe_anchor, m_active) =
            self.prepare_block_inputs(target, ring, shortlist, draft_vocab.as_deref_mut(), anchor_tok)?;

        let ctx = &target.ctx;
        let cb = ctx.new_aux_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        self.encode_dflash_body(ctx, &enc, ring)?;
        self.encode_score_slots(
            target,
            &enc,
            ring,
            shortlist,
            draft_vocab.as_deref(),
            m_active,
            0,
            self.num_proposals,
        )?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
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

    /// Run DFlash-2 + AtomicBot's `MUSETR01` neural tree selector (`selector.bin`, 1,634 params),
    /// projecting ONLY `eff_depth <= 7` proposal slots (`B <= 8` fast path) and returning an
    /// 8-node (`1` anchor + `7` drafted nodes) likeliest-first verification tree.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_neural_tree(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        mut draft_vocab: Option<&mut GlimmerDraftVocabGpu>,
        neural: &MuseNeuralTreeSelector,
        anchor_tok: u32,
        history: &[u32],
        max_depth: usize,
        max_nodes: usize,
    ) -> Result<GlimmerDraftTree> {
        let eff_depth = max_depth
            .min(MUSE_TREE_DEPTHS)
            .min(self.num_proposals)
            .max(1);
        let eff_nodes = max_nodes.clamp(1, MUSE_TREE_MAX_NODES);
        let (safe_anchor, m_active) =
            self.prepare_block_inputs(target, ring, shortlist, draft_vocab.as_deref_mut(), anchor_tok)?;

        let ctx = &target.ctx;
        let cb = ctx.new_aux_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        self.encode_dflash_body(ctx, &enc, ring)?;
        self.encode_score_slots(
            target,
            &enc,
            ring,
            shortlist,
            draft_vocab.as_deref(),
            m_active,
            0,
            eff_depth,
        )?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in GlimmerDFlashDrafter::propose_neural_tree: {}",
                err.localizedDescription()
            );
        }

        let n_cands = eff_depth * GLIMMER_DFLASH_TOPK;
        let n_hp = eff_depth * self.selector_rank;
        let cand_ids = ring.cand_ids.as_slice::<u32>(n_cands);
        let cand_logits = ring.cand_logits.as_slice::<f32>(n_cands);
        let h_proj = ring.h_proj.as_slice::<u16>(n_hp);

        let mut sel = self
            .ssd_selector
            .lock()
            .map_err(|_| anyhow!("GlimmerSsdSelector mutex poisoned"))?;
        sel.build_neural_tree_cpu(
            neural,
            cand_ids,
            cand_logits,
            h_proj,
            safe_anchor,
            history,
            eff_depth,
            eff_nodes,
        )
    }

    /// Run DFlash-2 + calibrated (`T=1.5`) greedy-reach draft-tree construction with likeliest-first
    /// spine ordering and optional 2-stage lazy depth-7+8 scoring (`GLIMMER_TREE_REST_CHANCE`).
    ///
    /// When `rest_chance > 0.0` and `max_depth > 7`, Stage 1 scores depths `0..7` (`q4k_lm_head_batch_b8`),
    /// and Stage 2 (`7..15`, `q4k_lm_head_batch_b8`) is only launched if the greedy-reach tree frontier
    /// reaches depth 7 with cumulative reach probability `>= rest_chance`.
    /// When `rest_chance <= 0.0` or `max_depth <= 7`, all needed depths are scored in a single GPU pass.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        anchor_tok: u32,
        max_depth: usize,
        max_nodes: usize,
        tree_temp: f32,
        rest_chance: f32,
    ) -> Result<(GlimmerDraftTree, bool)> {
        self.propose_unified_tree(
            target,
            ring,
            shortlist,
            anchor_tok,
            max_depth,
            max_nodes,
            tree_temp,
            rest_chance,
            None,
        )
    }

    /// Run DFlash-2 + unified adaptive 16-node draft-tree construction (`orochi` #2):
    /// high-confidence linear fast-path (`margin > 4.0 && unary[0] == sel[0]`), CandidateSelector
    /// divergence unary argmax rescue branch, and optional SAM suffix prefix-merging into the
    /// same `<= 16`-node verification tree.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_unified_tree(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        anchor_tok: u32,
        max_depth: usize,
        max_nodes: usize,
        tree_temp: f32,
        rest_chance: f32,
        sam_suffix: Option<&[u32]>,
    ) -> Result<(GlimmerDraftTree, bool)> {
        self.propose_unified_tree_with_vocab(
            target,
            ring,
            shortlist,
            None,
            anchor_tok,
            max_depth,
            max_nodes,
            tree_temp,
            rest_chance,
            sam_suffix,
        )
    }

    /// Variant of [`Self::propose_unified_tree`] accepting an optional opt-in
    /// [`GlimmerDraftVocabGpu`] (`vocab.bin`, ~71K indexed draft rows).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_unified_tree_with_vocab(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        mut draft_vocab: Option<&mut GlimmerDraftVocabGpu>,
        anchor_tok: u32,
        max_depth: usize,
        max_nodes: usize,
        tree_temp: f32,
        rest_chance: f32,
        sam_suffix: Option<&[u32]>,
    ) -> Result<(GlimmerDraftTree, bool)> {
        let max_depth = max_depth.min(self.num_proposals);
        let (safe_anchor, m_active) =
            self.prepare_block_inputs(target, ring, shortlist, draft_vocab.as_deref_mut(), anchor_tok)?;

        let use_lazy = rest_chance > 0.0 && max_depth > GLIMMER_TREE_STAGE1_DEPTH;
        let stage1_slots = if use_lazy {
            GLIMMER_TREE_STAGE1_DEPTH
        } else {
            max_depth.max(1)
        };

        // Stage 1 GPU pass: 5-layer DFlash body + LM head + topk16 + selector_hidden for `0..stage1_slots`
        let ctx = &target.ctx;
        let cb1 = ctx.new_aux_command_buffer();
        let enc1 = MetalContext::new_concurrent_encoder(&cb1);
        self.encode_dflash_body(ctx, &enc1, ring)?;
        self.encode_score_slots(
            target,
            &enc1,
            ring,
            shortlist,
            draft_vocab.as_deref(),
            m_active,
            0,
            stage1_slots,
        )?;
        enc1.endEncoding();
        cb1.commit();
        crate::metal::wait_command_buffer(&cb1);
        if let Some(err) = cb1.error() {
            bail!(
                "Metal command buffer failed in GlimmerDFlashDrafter::propose_tree (stage 1): {}",
                err.localizedDescription()
            );
        }

        let rank = self.selector_rank;
        let total_cands = GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK;
        let total_hp = GLIMMER_DFLASH_NUM_PROPOSALS * rank;
        let mut cand_ids = vec![0u32; total_cands];
        let mut cand_logits = vec![0.0f32; total_cands];
        let mut h_proj = vec![0u16; total_hp];

        let s1_cands = stage1_slots * GLIMMER_DFLASH_TOPK;
        let s1_hp = stage1_slots * rank;
        cand_ids[..s1_cands].copy_from_slice(ring.cand_ids.as_slice::<u32>(s1_cands));
        cand_logits[..s1_cands].copy_from_slice(ring.cand_logits.as_slice::<f32>(s1_cands));
        h_proj[..s1_hp].copy_from_slice(ring.h_proj.as_slice::<u16>(s1_hp));

        let dv_ref = draft_vocab.as_deref();
        let mut sel = self
            .ssd_selector
            .lock()
            .map_err(|_| anyhow!("GlimmerSsdSelector mutex poisoned"))?;
        sel.build_draft_tree_lazy_cpu(
            &mut cand_ids,
            &mut cand_logits,
            &mut h_proj,
            safe_anchor,
            tree_temp,
            max_depth,
            max_nodes,
            stage1_slots,
            rest_chance,
            sam_suffix,
            |c_ids, c_logits, hp_buf| {
                let stage2_slots = max_depth.saturating_sub(stage1_slots);
                if stage2_slots == 0 {
                    return Ok(());
                }
                let cb2 = ctx.new_aux_command_buffer();
                let enc2 = MetalContext::new_concurrent_encoder(&cb2);
                self.encode_score_slots(
                    target,
                    &enc2,
                    ring,
                    shortlist,
                    dv_ref,
                    m_active,
                    stage1_slots,
                    stage2_slots,
                )?;
                enc2.endEncoding();
                cb2.commit();
                crate::metal::wait_command_buffer(&cb2);
                if let Some(err) = cb2.error() {
                    bail!(
                        "Metal command buffer failed in GlimmerDFlashDrafter::propose_tree (stage 2): {}",
                        err.localizedDescription()
                    );
                }
                let end_cands = (stage1_slots + stage2_slots) * GLIMMER_DFLASH_TOPK;
                let end_hp = (stage1_slots + stage2_slots) * rank;
                c_ids[s1_cands..end_cands]
                    .copy_from_slice(&ring.cand_ids.as_slice::<u32>(end_cands)[s1_cands..end_cands]);
                c_logits[s1_cands..end_cands].copy_from_slice(
                    &ring.cand_logits.as_slice::<f32>(end_cands)[s1_cands..end_cands],
                );
                hp_buf[s1_hp..end_hp]
                    .copy_from_slice(&ring.h_proj.as_slice::<u16>(end_hp)[s1_hp..end_hp]);
                Ok(())
            },
        )
    }

    /// Build a calibrated greedy-reach DFlash-2 speculative draft tree (`<= max_nodes`,
    /// `<= max_depth`, likeliest-first ordered) from the last `propose_block`'s GPU outputs.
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
        let tree_temp = if prob_scale.is_finite() && prob_scale > 0.0 {
            (1.0 / prob_scale).max(1e-3)
        } else {
            glimmer_tree_temp()
        };
        let mut sel = self
            .ssd_selector
            .lock()
            .map_err(|_| anyhow!("GlimmerSsdSelector mutex poisoned"))?;
        sel.build_draft_tree_cpu(
            cand_ids,
            cand_logits,
            h_proj,
            anchor_id,
            tree_temp,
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
    tokenizer: Arc<GlimmerTokenizer>,
    drafter: Option<GlimmerDFlashDrafter>,
    df_ring: Option<GlimmerDFlashRingState>,
    df_shortlist: Option<GlimmerDFlashShortlist>,
    neural_selector: Option<MuseNeuralTreeSelector>,
    draft_vocab: Option<GlimmerDraftVocabGpu>,
    context_copy_only: bool,
    bulk_copy: bool,
    thinking_answer_room: usize,
    active_think_cap: Option<usize>,
    timing: GlimmerTimingModel,
    dp_budget: GlimmerDpBudgetSelector,
    round_cost: GlimmerRoundCostTable,
    think_gear: ThinkGearTracker,
    sam: SuffixAutomatonDrafter,
    global_sam: Option<Arc<GlobalSamCache>>,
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

        let env_copy_only = glimmer_context_copy_only_env();
        let force_copy_only = cfg.context_copy_only || env_copy_only == Some(true);
        let dflash_resolved = if cfg.enable_dflash && !force_copy_only {
            cfg.dflash_path
                .clone()
                .filter(|p| p.is_file())
                .or_else(|| discover_glimmer_dflash_gguf(&cfg.model_path))
        } else {
            None
        };

        let (drafter, df_ring, df_shortlist, neural_selector, draft_vocab) =
            if let Some(ref df_path) = dflash_resolved {
                let dr =
                    GlimmerDFlashDrafter::load(df_path, &engine.ctx.device, engine.hp.vocab_size)?;
                engine.set_tap_layers(dr.target_layers);
                let neural_sel = match cfg.neural_selector_path {
                    Some(ref p) => Some(MuseNeuralTreeSelector::load(p)?),
                    None => None,
                };
                let dv_gpu = if engine.draft_lmq2().is_some() {
                    None
                } else {
                    match cfg.draft_vocab_path {
                        Some(ref p) => {
                            let pv = PrunedDraftVocab::load(p, engine.hp.vocab_size)?;
                            Some(GlimmerDraftVocabGpu::new(&engine.ctx.device, pv)?)
                        }
                        None => None,
                    }
                };
                let draft_logits_override = if engine.draft_lmq2().is_some() {
                    Some(engine.hp.vocab_size)
                } else {
                    dv_gpu.as_ref().map(|dv| dv.max_padded_len())
                };
                let ring = GlimmerDFlashRingState::new_with_draft_vocab(
                    &engine.ctx.device,
                    &dr,
                    GLIMMER_DFLASH_DEFAULT_MAX_CHUNK,
                    draft_logits_override,
                )?;
                let sl = GlimmerDFlashShortlist::new(&engine.ctx.device, engine.hp.vocab_size)?;
                (Some(dr), Some(ring), Some(sl), neural_sel, dv_gpu)
            } else {
                (None, None, None, None, None)
            };
        let context_copy_only =
            force_copy_only || (drafter.is_none() && env_copy_only != Some(false));

        let state = GlimmerState::new(
            &engine.ctx.device,
            &engine.hp,
            cfg.max_seq,
            drafter.is_some(),
        )?;
        state.register_kv_resident(&engine.ctx);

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
        let dp_budget = GlimmerDpBudgetSelector::new(engine.is_streamed());
        let round_cost = GlimmerRoundCostTable::new(engine.is_streamed());
        let think_gear = ThinkGearTracker::new(ThinkGearProfile::Glimmer);
        let sam = SuffixAutomatonDrafter::new();

        let rt = Self {
            engine,
            state,
            tokenizer: tokenizer.clone(),
            drafter,
            df_ring,
            df_shortlist,
            neural_selector,
            draft_vocab,
            context_copy_only,
            bulk_copy: cfg.bulk_copy,
            thinking_answer_room: crate::think_leash::thinking_answer_room_from_env(),
            active_think_cap: None,
            timing,
            dp_budget,
            round_cost,
            think_gear,
            sam,
            global_sam: None,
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
            let kv_tag = match (
                rt.state.kv_quant,
                rt.state.global_alloc_ctx < rt.state.max_seq,
            ) {
                (GlimmerKvQuant::Q8, false) => String::new(),
                (GlimmerKvQuant::K8V4, false) => " (k8v4)".to_string(),
                (GlimmerKvQuant::Tq4, false) => " (tq4)".to_string(),
                (GlimmerKvQuant::Q8, true) => {
                    format!(" (dyn {}/{})", rt.state.global_alloc_ctx, rt.state.max_seq)
                }
                (GlimmerKvQuant::K8V4, true) => {
                    format!(
                        " (k8v4, dyn {}/{})",
                        rt.state.global_alloc_ctx, rt.state.max_seq
                    )
                }
                (GlimmerKvQuant::Tq4, true) => {
                    format!(
                        " (tq4, dyn {}/{})",
                        rt.state.global_alloc_ctx, rt.state.max_seq
                    )
                }
            };
            let ane_tag = match rt.engine.ane_split_pct() {
                Some(pct) => format!(" | ane_prefill=on(split={pct}%)"),
                None => String::new(),
            };
            eprintln!(
                "[glimmer-metal] Loaded in {:.1} ms | layers={}/{} pinned{} | kv={:.1} MB{} | dflash={}{} | max_seq={} | metal_active={:.2} GB | phys={:.2} GB | rss={:.2} GB",
                load_ms,
                rt.engine.num_pinned_layers(),
                rt.engine.hp.num_layers,
                stage_note,
                rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
                kv_tag,
                if let Some(ref dr) = rt.drafter {
                    let layer_note = match dr.skipped_layer {
                        Some(sl) => format!(", layers={}/5(skip=D{sl})", dr.active_layers.len()),
                        None => String::new(),
                    };
                    let vocab_tag = if let Some(lmq2) = rt.engine.draft_lmq2() {
                        format!("lmq2-full202k({:.0}ms)", lmq2.quantize_ms)
                    } else if let Some(ref dv) = rt.draft_vocab {
                        format!("pruned({})", dv.base_len())
                    } else if dr.use_shortlist {
                        "shortlist".to_string()
                    } else {
                        "full202k".to_string()
                    };
                    let tree_tag = if rt.neural_selector.is_some() {
                        ", tree=neural(MUSETR01)"
                    } else {
                        ""
                    };
                    format!(
                        "on(k={}, weights={}, vocab={}, rope={}, tap={}{}{})",
                        dflash_k,
                        if dr.nvfp_dual_active { "nvfp-dual" } else { "q4k" },
                        vocab_tag,
                        if dr.rope_is_neox { "neox" } else { "norm" },
                        if rt.engine.tap_after { "after" } else { "before" },
                        tree_tag,
                        layer_note,
                    )
                } else if rt.context_copy_only {
                    "context-copy-only(sam 7->15, 0 MB)".to_string()
                } else {
                    "off".to_string()
                },
                ane_tag,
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
            + self.df_ring.as_ref().map_or(0, |r| r.resident_bytes())
            + self.draft_vocab.as_ref().map_or(0, |v| v.resident_bytes());
        self.engine.active_ram_bytes(&self.state) + df_bytes
    }

    fn reset(&mut self) {
        self.state.reset();
        self.fed_tokens.clear();
        self.sam.reset();
        self.timing.reset_sequence();
        self.round_cost.mark_epoch_moved();
        self.think_gear.reset();
        if let Some(ref mut r) = self.df_ring {
            r.reset();
        }
        if let Some(ref mut sl) = self.df_shortlist {
            sl.reset();
        }
        if let Some(ref mut dv) = self.draft_vocab {
            dv.reset();
        }
    }

    /// Feed newly emitted token IDs into the 4-gear reasoning-phase tracker (`ThinkGearTracker`).
    /// On a `</think>` / `to=user` burst transition, immediately clears any `<think>` cooldown.
    #[inline]
    fn observe_think_gear_tokens(&mut self, toks: &[u32]) {
        if !self.think_gear.is_enabled() || toks.is_empty() {
            return;
        }
        if let Ok(piece) = self.tokenizer.decode(toks, false)
            && self.think_gear.observe_text(&piece)
        {
            self.timing.skip_draft_remaining = 0;
        }
    }

    fn propose_sam_with_global(&mut self, cur_tok: u32, max_k: usize) -> Option<(Vec<u32>, bool)> {
        if max_k == 0 {
            return None;
        }
        if let Some(local) = self.sam.propose_after(cur_tok, max_k)
            && !local.is_empty()
        {
            return Some((local, true));
        }
        if let Some(ref gsam) = self.global_sam
            && gsam.is_enabled()
        {
            let tail_keep = self.fed_tokens.len().min(63);
            let mut tail = Vec::with_capacity(tail_keep + 1);
            tail.extend_from_slice(&self.fed_tokens[self.fed_tokens.len() - tail_keep..]);
            tail.push(cur_tok);
            if let Some(global) = gsam.propose_suffix(&tail, max_k)
                && !global.is_empty()
            {
                return Some((global, false));
            }
        }
        None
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
                    self.sam.reset();
                    self.sam.feed_slice(&self.fed_tokens);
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
        if df_active {
            if let Some(ref mut dv) = self.draft_vocab {
                dv.observe_tokens(slice);
            } else if self.drafter.as_ref().is_some_and(|d| d.use_shortlist)
                && let Some(ref mut sl) = self.df_shortlist
            {
                sl.observe_tokens(slice);
            }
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
            if pos > 0 {
                // Keep MTLResidencySet warm across wide multi-chunk prompt prefills (`#2725`).
                self.engine.keep_residency_warm();
            }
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
            self.sam.feed_slice(chunk);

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

        // Immediately reclaim ephemeral prefill activation buffers back to T=16 + release ANE scratch!
        self.state
            .scratch
            .reclaim_prefill_scratch(&self.engine.ctx.device, &self.engine.hp)?;
        self.engine.release_ane_scratch();
        // Isolate post-prefill decode timing so async prefill/eviction tails never poison cost gates.
        self.round_cost.mark_epoch_moved();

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
        self.decode_with_logprobs(
            first_tok,
            max_tokens,
            use_dflash,
            stop_on_eos,
            eos_set,
            sampling,
            rng,
            None,
            None,
            |tid, _| on_token(tid),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_logprobs<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        eos_set: &HashSet<u32>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        logprobs_top_k: Option<usize>,
        logprobs_tok: Option<&GlimmerTokenizer>,
        mut on_token: F,
    ) -> Result<GlimmerDecodeStats>
    where
        F: FnMut(u32, Option<TokenLogprob>) -> bool,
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

        let vocab = self.engine.hp.vocab_size;
        let first_lp = match (logprobs_top_k, logprobs_tok) {
            (Some(k), Some(tk)) => {
                let logits = self.state.scratch.logits.as_slice::<f32>(vocab);
                Some(compute_token_logprob(logits, first_tok, k, |id| {
                    tk.decode(&[id], false).unwrap_or_default()
                }))
            }
            _ => None,
        };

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
        if !on_token(first_tok, first_lp) {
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

        let df_active = use_dflash && self.drafter.is_some() && logprobs_top_k.is_none();
        let copy_only_active = use_dflash
            && self.drafter.is_none()
            && self.context_copy_only
            && logprobs_top_k.is_none();
        let mut copy_win = ContextCopyWindow::default();
        let mut consecutive_full_copy_blocks = 0usize;
        let greedy = sampling.is_greedy();
        let use_tree = logprobs_top_k.is_none()
            && std::env::var("GLIMMER_DFLASH_TREE")
                .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
                .unwrap_or(!self.engine.is_streamed());
        let base_tree_temp = glimmer_tree_temp();
        let tree_temp = if !greedy && parse_env_f32("GLIMMER_TREE_TEMP").is_none() {
            (base_tree_temp * (1.0 + sampling.temperature.clamp(0.0, 2.0))).clamp(1.0, 3.0)
        } else {
            base_tree_temp
        };
        let tree_rest_chance = glimmer_tree_rest_chance();
        let use_dp_budget = glimmer_dp_budget_enabled();
        let use_roofline_tree = glimmer_roofline_tree_enabled();
        let greedy_argmax_only = greedy && logprobs_top_k.is_none();
        let auto_adaptive = self.dflash_p_min.is_none();
        let p_min = self.effective_p_min();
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

        // Seed 4-gear reasoning-phase tracker from prompt tail + first token (`<think>` / `to=self` vs `</think>` / `to=user`).
        self.think_gear.reset();
        if self.think_gear.is_enabled() {
            let tail_n = self.fed_tokens.len().min(32);
            let mut seed_toks = Vec::with_capacity(tail_n + 1);
            seed_toks.extend_from_slice(&self.fed_tokens[self.fed_tokens.len() - tail_n..]);
            seed_toks.push(first_tok);
            self.observe_think_gear_tokens(&seed_toks);
        }

        while tokens.len() < max_tokens && self.state.seq_pos + 1 < self.state.max_seq {
            let remaining = max_tokens - tokens.len();
            let room_kv = self.state.max_seq.saturating_sub(self.state.seq_pos + 1);
            let base_max_k = self.dflash_k.min(remaining).min(room_kv);
            let max_k = if df_active && self.think_gear.is_enabled() {
                base_max_k.min(self.think_gear.max_draft_k())
            } else {
                base_max_k
            };

            // Opt-in `--bulk-copy`: upgrade sustained exact-copy streaks (`>= 3` consecutive full
            // copy blocks, `pos >= 2051`) to 64–128-row single-pass prefill verification with
            // 8-row early-exit LM head verification and exact O(1) KV/ring rollback!
            // Guard (`gufo-org/gufo` 32bb4fd): clamp chunk length whenever a reasoning-budget /
            // think-leash limit is active so bulk-copy never overshoots a forced-`</think>`
            // transition mid-block, falling back cleanly to regular single-block verify once exhausted.
            if self.bulk_copy
                && (copy_only_active || df_active)
                && consecutive_full_copy_blocks >= GLIMMER_BULK_COPY_TRIGGER_BLOCKS
                && self.state.seq_pos >= GLIMMER_BULK_COPY_MIN_POS
            {
                let raw_bulk_budget = remaining.min(room_kv).min(GLIMMER_BULK_COPY_MAX_SPAN);
                let in_thinking = self.think_gear.phase() != crate::dflash::ThinkPhase::Answer
                    && (self.think_gear.phase() == crate::dflash::ThinkPhase::Thinking
                        || self.thinking_answer_room > 0
                        || self.active_think_cap.is_some());
                let think_cap_rem = self
                    .active_think_cap
                    .map(|cap| cap.saturating_sub(tokens.len()));
                let bulk_budget = clamp_glimmer_bulk_copy_budget_for_think_guard(
                    raw_bulk_budget,
                    remaining,
                    in_thinking,
                    self.thinking_answer_room,
                    think_cap_rem,
                );
                if bulk_budget >= GLIMMER_BULK_COPY_MIN_SPAN
                    && let Some((bulk_drafts, from_local_sam)) =
                        self.propose_sam_with_global(cur_tok, bulk_budget)
                    && let Some(k_bulk) = choose_glimmer_bulk_copy_chunk(
                        self.bulk_copy,
                        consecutive_full_copy_blocks,
                        self.state.seq_pos,
                        GLIMMER_BULK_COPY_MIN_POS,
                        bulk_drafts.len(),
                        bulk_budget,
                    )
                {
                    if df_active && pending_taps > 0 {
                        if let (Some(dr), Some(ring), Some(taps_buf)) = (
                            self.drafter.as_ref(),
                            self.df_ring.as_mut(),
                            taps_buf_opt.as_ref(),
                        ) {
                            dr.append_context_hidden(
                                &self.engine.ctx,
                                ring,
                                taps_buf,
                                0,
                                pending_taps,
                            )?;
                        }
                        pending_taps = 0;
                    }

                    let pre_pos = self.state.seq_pos;
                    let mut verify_toks = Vec::with_capacity(1 + k_bulk);
                    verify_toks.push(cur_tok);
                    verify_toks.extend_from_slice(&bulk_drafts[..k_bulk]);
                    total_drafted += k_bulk;
                    prompt_lookup_hits += 1;

                    let taps_bulk = if df_active {
                        Some(MtlBuffer::alloc(
                            &self.engine.ctx.device,
                            verify_toks.len() * tap_row_bytes,
                        )?)
                    } else {
                        None
                    };
                    let (n_acc, next_tok) = self.engine.forward_bulk_verify(
                        &mut self.state,
                        &verify_toks,
                        taps_bulk.as_ref().map(|b| (b, 0)),
                        sampling,
                        rng,
                    )?;

                    if copy_only_active {
                        copy_win.observe(k_bulk, n_acc);
                    }
                    if from_local_sam {
                        self.sam.observe_outcome(k_bulk, n_acc);
                    }

                    let keep = n_acc + 1;
                    self.state.rollback(pre_pos + keep);
                    self.fed_tokens.extend_from_slice(&verify_toks[..keep]);
                    self.sam.feed_slice(&verify_toks[..keep]);

                    if let (Some(dr), Some(ring), Some(tbuf)) = (
                        self.drafter.as_ref(),
                        self.df_ring.as_mut(),
                        taps_bulk.as_ref(),
                    ) {
                        dr.append_context_hidden(&self.engine.ctx, ring, tbuf, 0, keep)?;
                    }

                    let mut emitted_toks = Vec::with_capacity(keep);
                    emitted_toks.extend_from_slice(&verify_toks[1..=n_acc]);
                    emitted_toks.push(next_tok);

                    if df_active {
                        if let Some(ref mut dv) = self.draft_vocab {
                            dv.observe_tokens(&emitted_toks);
                        } else {
                            let use_shortlist =
                                self.drafter.as_ref().is_some_and(|d| d.use_shortlist);
                            if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                                sl.observe_tokens(&emitted_toks);
                            }
                        }
                        self.think_gear.observe_acceptance(k_bulk, n_acc);
                        self.observe_think_gear_tokens(&emitted_toks);
                    }

                    if n_acc == k_bulk {
                        consecutive_full_copy_blocks += 1;
                    } else {
                        consecutive_full_copy_blocks = 0;
                        self.state
                            .scratch
                            .reclaim_prefill_scratch(&self.engine.ctx.device, &self.engine.hp)?;
                    }
                    self.round_cost.mark_epoch_moved();

                    cycles += 1;
                    total_accepted += n_acc;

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
                        if !on_token(tok, None) {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                    cur_tok = next_tok;
                    continue;
                }
            }

            if copy_only_active && max_k > 0 {
                // Zero-RAM ContextCopyOnly speculation (`VibeCodyH/glimmer15-16gb-mac`):
                // widens burst window `7 -> 15` after a full-window hit; proposes 0 drafts on
                // novel text so the backbone runs pure `T=1` solo with 0 ms miss tax.
                let win_k = copy_win.current_window(max_k);
                if let Some((pl_drafts, from_local_sam)) =
                    self.propose_sam_with_global(cur_tok, win_k)
                {
                    let pre_pos = self.state.seq_pos;
                    let k_draft = pl_drafts.len();
                    let mut verify_toks = Vec::with_capacity(1 + k_draft);
                    verify_toks.push(cur_tok);
                    verify_toks.extend_from_slice(&pl_drafts);
                    total_drafted += k_draft;
                    prompt_lookup_hits += 1;

                    let prev_alloc_ctx = self.state.global_alloc_ctx;
                    let tv0 = Instant::now();
                    let out = self.engine.forward_step_tree_ex(
                        &mut self.state,
                        &verify_toks,
                        LogitsMode::AllTokens,
                        None,
                        None,
                        greedy_argmax_only,
                    )?;
                    let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                    if self.state.global_alloc_ctx != prev_alloc_ctx {
                        self.round_cost.mark_epoch_moved();
                    }
                    self.timing.observe_verify(verify_toks.len(), ver_ms);
                    self.dp_budget.observe_latency(verify_toks.len(), ver_ms);
                    self.round_cost
                        .observe_round(verify_toks.len(), None, ver_ms, None);

                    let (n_acc, next_tok) = if greedy {
                        glimmer_verify_greedy(&verify_toks[1..], &out.argmax_ids)
                    } else {
                        let logits = out.logits_slice(&self.state, vocab);
                        glimmer_verify_context_copy_exact(
                            &verify_toks[1..],
                            logits,
                            vocab,
                            vocab,
                            sampling,
                            rng,
                        )
                    };

                    copy_win.observe(k_draft, n_acc);
                    if from_local_sam {
                        self.sam.observe_outcome(k_draft, n_acc);
                    }
                    if k_draft >= 4 && n_acc == k_draft {
                        consecutive_full_copy_blocks += 1;
                    } else {
                        consecutive_full_copy_blocks = 0;
                    }

                    let keep = n_acc + 1;
                    self.state.rollback(pre_pos + keep);
                    self.fed_tokens.extend_from_slice(&verify_toks[..keep]);
                    self.sam.feed_slice(&verify_toks[..keep]);

                    cycles += 1;
                    total_accepted += n_acc;

                    let mut emitted_toks = Vec::with_capacity(keep);
                    emitted_toks.extend_from_slice(&verify_toks[1..=n_acc]);
                    emitted_toks.push(next_tok);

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
                        if !on_token(tok, None) {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                    cur_tok = next_tok;
                    continue;
                } else {
                    copy_win.observe_miss();
                    consecutive_full_copy_blocks = 0;
                }
            }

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
                let prev_alloc_ctx = self.state.global_alloc_ctx;
                let tv0 = Instant::now();
                let out = self.engine.forward_step_tree_ex(
                    &mut self.state,
                    &[cur_tok],
                    LogitsMode::AllTokens,
                    tap_arg,
                    None,
                    greedy_argmax_only,
                )?;
                let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                if self.state.global_alloc_ctx != prev_alloc_ctx {
                    self.round_cost.mark_epoch_moved();
                }
                self.timing.observe_verify(1, ver_ms);
                self.dp_budget.observe_latency(1, ver_ms);
                self.round_cost.observe_round(1, None, ver_ms, None);
                self.fed_tokens.push(cur_tok);
                self.sam.feed_token(cur_tok);
                if df_active {
                    pending_taps += 1;
                }
                let next_tok = if greedy {
                    out.argmax_ids[0]
                } else {
                    let logits = out.logits_slice(&self.state, vocab);
                    sample_from_logits(logits, sampling, rng)
                };
                let next_lp = match (logprobs_top_k, logprobs_tok) {
                    (Some(k), Some(tk)) => {
                        let logits = out.logits_slice(&self.state, vocab);
                        Some(compute_token_logprob(logits, next_tok, k, |id| {
                            tk.decode(&[id], false).unwrap_or_default()
                        }))
                    }
                    _ => None,
                };
                cycles += 1;
                tokens.push(next_tok);
                if stop_on_eos && eos_set.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                if !on_token(next_tok, next_lp) {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let taps_buf = taps_buf_opt.as_ref().unwrap();
            let use_shortlist = self.drafter.as_ref().is_some_and(|d| d.use_shortlist);

            // Query incremental O(1) Suffix Automaton (SAM) prompt-lookup matcher.
            // In tree mode (`use_tree && max_k >= 2`), SAM is prefix-merged into the same
            // 16-node DFlash-2 + Unary Rescue verification tree (lossless for BOTH greedy & sampled!).
            // Outside tree mode (or when DFlash-2 is suppressed), greedy SAM acts as a standalone drafter.
            let sam_hit = if use_tree || greedy {
                self.propose_sam_with_global(cur_tok, max_k)
                    .map(|(d, _)| d)
            } else {
                None
            };
            let standalone_pl_hit = if (!use_tree || max_k < 2) && greedy {
                sam_hit.clone().and_then(|mut d| {
                    if d.len() < 4.min(max_k) {
                        return None;
                    }
                    if auto_adaptive && !self.engine.is_streamed() && (8..=9).contains(&d.len()) {
                        d.truncate(7);
                    }
                    Some(d)
                })
            } else if greedy
                && auto_adaptive
                && self.timing.should_suppress_probe(max_k)
                && sam_hit.as_ref().is_some_and(|d| d.len() >= 4.min(max_k))
            {
                sam_hit.clone().map(|mut d| {
                    if !self.engine.is_streamed() && (8..=9).contains(&d.len()) {
                        d.truncate(7);
                    }
                    d
                })
            } else {
                None
            };

            // Low-acceptance T=1 circuit breaker + upper-bound no-win probe suppression guard
            // (Resident auto mode): skip doomed DFlash draft probes while buffering target taps
            // in `taps_verify` so context stays 100% synchronized at full standalone T=1 speed!
            if standalone_pl_hit.is_none() && auto_adaptive && self.timing.should_suppress_probe(max_k) {
                consecutive_full_copy_blocks = 0;
                if self.timing.skip_draft_remaining > 0 {
                    self.timing.skip_draft_remaining -= 1;
                }
                if pending_taps >= GLIMMER_MAX_VERIFY_T {
                    if let (Some(dr), Some(ring)) = (self.drafter.as_ref(), self.df_ring.as_mut()) {
                        dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, pending_taps)?;
                    }
                    pending_taps = 0;
                }
                let prev_alloc_ctx = self.state.global_alloc_ctx;
                let tv0 = Instant::now();
                let out = self.engine.forward_step_tree_ex(
                    &mut self.state,
                    &[cur_tok],
                    LogitsMode::AllTokens,
                    Some((taps_buf, pending_taps * tap_row_bytes)),
                    None,
                    greedy_argmax_only,
                )?;
                let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                if self.state.global_alloc_ctx != prev_alloc_ctx {
                    self.round_cost.mark_epoch_moved();
                }
                self.timing.observe_verify(1, ver_ms);
                self.dp_budget.observe_latency(1, ver_ms);
                self.round_cost.observe_round(1, None, ver_ms, None);
                self.fed_tokens.push(cur_tok);
                self.sam.feed_token(cur_tok);
                pending_taps += 1;
                if let Some(ref mut dv) = self.draft_vocab {
                    dv.observe_tokens(&[cur_tok]);
                } else if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                    sl.observe_tokens(&[cur_tok]);
                }

                let next_tok = if greedy {
                    out.argmax_ids[0]
                } else {
                    let logits = out.logits_slice(&self.state, vocab);
                    sample_from_logits(logits, sampling, rng)
                };
                let next_lp = match (logprobs_top_k, logprobs_tok) {
                    (Some(k), Some(tk)) => {
                        let logits = out.logits_slice(&self.state, vocab);
                        Some(compute_token_logprob(logits, next_tok, k, |id| {
                            tk.decode(&[id], false).unwrap_or_default()
                        }))
                    }
                    _ => None,
                };
                cycles += 1;
                tokens.push(next_tok);
                self.observe_think_gear_tokens(&[next_tok]);
                if stop_on_eos && eos_set.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                if !on_token(next_tok, next_lp) {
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

            let mut sam_used_for_verify: Option<Vec<u32>> = None;
            let mut sam_standalone_hit = false;

            if let Some(pl_drafts) = standalone_pl_hit {
                verify_toks.extend_from_slice(&pl_drafts);
                sam_used_for_verify = Some(pl_drafts);
                sam_standalone_hit = true;
                prompt_lookup_hits += 1;
            } else if use_tree && max_k >= 2 {
                // Speculative tree drafting: either opt-in AtomicBot `MUSETR01` neural 8-node tree
                // (`GLIMMER_NEURAL_SELECTOR=1`) or default unified adaptive 16-node DFlash-2 +
                // Unary Rescue + SAM Merged Verification Tree (`orochi` #2).
                let using_neural_tree = self.neural_selector.is_some();
                let max_nodes = if using_neural_tree {
                    (1 + max_k).min(MUSE_TREE_MAX_NODES)
                } else {
                    (1 + max_k).min(GLIMMER_MAX_VERIFY_T)
                };
                let tp0 = Instant::now();
                let mut tree = if let Some(ref neural) = self.neural_selector {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    if let Some(ref mut dv) = self.draft_vocab {
                        dv.observe_tokens(&[cur_tok]);
                    } else if dr.use_shortlist {
                        sl.observe_tokens(&[cur_tok]);
                    }
                    let tail_n = self.fed_tokens.len().min(511);
                    let mut recent_hist = Vec::with_capacity(tail_n + 1);
                    recent_hist.extend_from_slice(&self.fed_tokens[self.fed_tokens.len() - tail_n..]);
                    recent_hist.push(cur_tok);
                    dr.propose_neural_tree(
                        &self.engine,
                        ring,
                        sl,
                        self.draft_vocab.as_mut(),
                        neural,
                        cur_tok,
                        &recent_hist,
                        max_k,
                        max_nodes,
                    )?
                } else {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    if let Some(ref mut dv) = self.draft_vocab {
                        dv.observe_tokens(&[cur_tok]);
                    } else if dr.use_shortlist {
                        sl.observe_tokens(&[cur_tok]);
                    }
                    let (t, _ran_stage2) = dr.propose_unified_tree_with_vocab(
                        &self.engine,
                        ring,
                        sl,
                        self.draft_vocab.as_mut(),
                        cur_tok,
                        max_k,
                        max_nodes,
                        tree_temp,
                        tree_rest_chance,
                        sam_hit.as_deref(),
                    )?;
                    t
                };
                if !using_neural_tree && sam_hit.is_some() {
                    sam_used_for_verify = sam_hit.clone();
                }
                let prop_ms = tp0.elapsed().as_secs_f64() * 1000.0;
                self.timing.observe_prop(prop_ms);
                self.dp_budget.observe_draft_latency(prop_ms);
                dflash_prop_ms = Some(prop_ms);

                // Primary spine occupies rows `0..L` in likeliest-first order.
                let spine_len = tree.spine_len();
                let spine_probs: Vec<f32> = if spine_len > 1 {
                    tree.step_probs[1..spine_len].to_vec()
                } else {
                    Vec::new()
                };
                let slot0_draft = tree.tokens.get(1).copied().unwrap_or(0);

                let mut tree_pruned_in_place = false;
                let m_opt = if auto_adaptive {
                    let cal = if self.think_gear.is_bursting() {
                        self.timing.cal_factor().max(0.95)
                    } else {
                        self.timing.cal_factor()
                    };
                    if use_roofline_tree {
                        tree_pruned_in_place = true;
                        prune_draft_tree_roofline(&mut tree, max_nodes, cal, &self.round_cost)
                    } else if use_dp_budget {
                        self.dp_budget.select_width_tree(&tree, max_nodes, cal)
                    } else {
                        choose_optimal_glimmer_tree_m(&tree, max_nodes, &self.timing)
                    }
                } else if p_min <= 0.0 {
                    tree.len()
                } else {
                    let mut k = 0usize;
                    for &conf in &spine_probs {
                        if conf >= p_min {
                            k += 1;
                        } else {
                            break;
                        }
                    }
                    (1 + k.max(1).min(max_k)).min(tree.len())
                };

                if m_opt <= 1 {
                    consecutive_full_copy_blocks = 0;
                    // Abort speculative verify in favor of T=1 standalone (`~91.7 ms` vs `~233 ms`!)
                    let prev_alloc_ctx = self.state.global_alloc_ctx;
                    let tv0 = Instant::now();
                    let out = self.engine.forward_step_tree_ex(
                        &mut self.state,
                        &[cur_tok],
                        LogitsMode::AllTokens,
                        Some((taps_buf, 0)),
                        None,
                        greedy_argmax_only,
                    )?;
                    let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                    if self.state.global_alloc_ctx != prev_alloc_ctx {
                        self.round_cost.mark_epoch_moved();
                    }
                    self.timing.observe_verify(1, ver_ms);
                    self.dp_budget.observe_latency(1, ver_ms);
                    self.round_cost
                        .observe_round(1, Some(prop_ms), ver_ms, None);
                    self.fed_tokens.push(cur_tok);
                    self.sam.feed_token(cur_tok);
                    pending_taps = 1;

                    let next_tok = if greedy {
                        out.argmax_ids[0]
                    } else {
                        let logits = out.logits_slice(&self.state, vocab);
                        sample_from_logits(logits, sampling, rng)
                    };
                    if let Some(ref sam_d) = sam_used_for_verify {
                        let sam_acc = usize::from(sam_d.first().copied() == Some(next_tok));
                        self.sam.observe_outcome(sam_d.len(), sam_acc);
                    }
                    if greedy {
                        self.timing.observe_acceptance(
                            &spine_probs,
                            1,
                            usize::from(slot0_draft == next_tok),
                        );
                    }
                    self.timing.observe_dflash_cycle(1, prop_ms + ver_ms);
                    if let Some(ref mut dv) = self.draft_vocab {
                        dv.observe_tokens(&[next_tok]);
                    } else if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                        sl.observe_tokens(&[next_tok]);
                    }
                    cycles += 1;
                    tokens.push(next_tok);
                    self.observe_think_gear_tokens(&[next_tok]);
                    if stop_on_eos && eos_set.contains(&next_tok) {
                        hit_eos = true;
                        break;
                    }
                    if !on_token(next_tok, None) {
                        break;
                    }
                    cur_tok = next_tok;
                    continue;
                }

                if !tree_pruned_in_place {
                    tree.truncate_by_reach(m_opt);
                }
                verify_toks = tree.tokens.clone();
                let new_spine_len = tree.spine_len();
                dflash_slot_probs = Some(if new_spine_len > 1 {
                    tree.step_probs[1..new_spine_len].to_vec()
                } else {
                    spine_probs
                });
                active_tree = Some(tree);
            } else {
                let tp0 = Instant::now();
                let (drafts_15, apply_target_scale) = {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    if let Some(ref mut dv) = self.draft_vocab {
                        dv.observe_tokens(&[cur_tok]);
                    } else if dr.use_shortlist {
                        sl.observe_tokens(&[cur_tok]);
                    }
                    let d = dr.propose_block_with_vocab(
                        &self.engine,
                        ring,
                        sl,
                        self.draft_vocab.as_mut(),
                        cur_tok,
                    )?;
                    (d, dr.apply_target_scale)
                };
                let prop_ms = tp0.elapsed().as_secs_f64() * 1000.0;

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

                let k_eff = if auto_adaptive {
                    let cal = if self.think_gear.is_bursting() {
                        self.timing.cal_factor().max(0.95)
                    } else {
                        self.timing.cal_factor()
                    };
                    if use_roofline_tree {
                        choose_roofline_glimmer_k(&slot_probs, max_k, cal, &self.round_cost)
                    } else if use_dp_budget {
                        self.dp_budget
                            .select_width_chain(&slot_probs, max_k + 1, cal)
                            .saturating_sub(1)
                    } else {
                        choose_optimal_glimmer_k(&slot_probs, max_k, &self.timing)
                    }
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
                self.dp_budget.observe_draft_latency(prop_ms);
                dflash_prop_ms = Some(prop_ms);

                if k_eff == 0 {
                    consecutive_full_copy_blocks = 0;
                    // Abort speculative verify in favor of T=1 standalone (`~91.7 ms` vs `~233 ms`!)
                    let prev_alloc_ctx = self.state.global_alloc_ctx;
                    let tv0 = Instant::now();
                    let out = self.engine.forward_step_tree_ex(
                        &mut self.state,
                        &[cur_tok],
                        LogitsMode::AllTokens,
                        Some((taps_buf, 0)),
                        None,
                        greedy_argmax_only,
                    )?;
                    let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                    if self.state.global_alloc_ctx != prev_alloc_ctx {
                        self.round_cost.mark_epoch_moved();
                    }
                    self.timing.observe_verify(1, ver_ms);
                    self.dp_budget.observe_latency(1, ver_ms);
                    self.round_cost
                        .observe_round(1, Some(prop_ms), ver_ms, None);
                    self.fed_tokens.push(cur_tok);
                    self.sam.feed_token(cur_tok);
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
                    if let Some(ref mut dv) = self.draft_vocab {
                        dv.observe_tokens(&[next_tok]);
                    } else if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                        sl.observe_tokens(&[next_tok]);
                    }
                    cycles += 1;
                    tokens.push(next_tok);
                    self.observe_think_gear_tokens(&[next_tok]);
                    if stop_on_eos && eos_set.contains(&next_tok) {
                        hit_eos = true;
                        break;
                    }
                    if !on_token(next_tok, None) {
                        break;
                    }
                    cur_tok = next_tok;
                    continue;
                }

                dflash_slot_probs = Some(slot_probs);
                if greedy {
                    verify_toks.extend_from_slice(&drafts_15[..k_eff]);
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

            let tree_spec_opt = active_tree
                .as_ref()
                .filter(|t| !t.is_linear())
                .map(|t| t.spec());
            let prev_alloc_ctx = self.state.global_alloc_ctx;
            let tv0 = Instant::now();
            let out = self.engine.forward_step_tree_ex(
                &mut self.state,
                &verify_toks,
                LogitsMode::AllTokens,
                Some((taps_buf, 0)),
                tree_spec_opt.as_ref(),
                greedy_argmax_only,
            )?;
            let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
            if self.state.global_alloc_ctx != prev_alloc_ctx {
                self.round_cost.mark_epoch_moved();
            }
            self.timing.observe_verify(verify_toks.len(), ver_ms);
            self.dp_budget.observe_latency(verify_toks.len(), ver_ms);

            let (emitted_toks, win_path, n_acc, next_tok) = if let Some(ref tree) = active_tree {
                let (emitted, wpath) = if greedy {
                    glimmer_verify_tree_greedy(&tree.tokens, &tree.parents, &out.argmax_ids)
                } else {
                    let logits = out.logits_slice(&self.state, vocab);
                    glimmer_verify_tree_speculative_exact(
                        &tree.tokens,
                        &tree.parents,
                        logits,
                        vocab,
                        vocab,
                        sampling,
                        rng,
                    )
                };
                let n_a = wpath.len().saturating_sub(1);
                let nxt = *emitted.last().unwrap_or(&out.argmax_ids[0]);
                let compact_path = if tree.is_linear() { None } else { Some(wpath) };
                (emitted, compact_path, n_a, nxt)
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
                    let tok = verify_toks[node as usize];
                    self.fed_tokens.push(tok);
                    self.sam.feed_token(tok);
                }
            } else {
                // O(1) rollback of target KV cache!
                self.state.rollback(pre_pos + keep);
                self.fed_tokens.extend_from_slice(&verify_toks[..keep]);
                self.sam.feed_slice(&verify_toks[..keep]);
            }

            if let Some(ref sam_d) = sam_used_for_verify {
                let sam_acc = sam_d
                    .iter()
                    .zip(emitted_toks.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if !sam_standalone_hit && sam_acc > 0 {
                    prompt_lookup_hits += 1;
                }
                self.sam.observe_outcome(sam_d.len(), sam_acc);
                if (sam_standalone_hit && k_draft >= 4 && n_acc == k_draft)
                    || (!sam_standalone_hit && sam_d.len() >= 4 && sam_acc == sam_d.len())
                {
                    consecutive_full_copy_blocks += 1;
                } else {
                    consecutive_full_copy_blocks = 0;
                }
            } else {
                consecutive_full_copy_blocks = 0;
            }

            let ta0 = Instant::now();
            if let (Some(dr), Some(ring)) = (self.drafter.as_ref(), self.df_ring.as_mut()) {
                dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, keep)?;
            }
            let app_ms = ta0.elapsed().as_secs_f64() * 1000.0;
            self.timing.observe_append(app_ms);
            self.round_cost
                .observe_round(verify_toks.len(), dflash_prop_ms, ver_ms, Some(app_ms));

            if let Some(prop_ms) = dflash_prop_ms {
                if greedy && let Some(ref probs) = dflash_slot_probs {
                    self.timing.observe_acceptance(probs, k_draft, n_acc);
                }
                self.timing
                    .observe_dflash_cycle(keep, prop_ms + ver_ms + app_ms);
            }

            if let Some(ref mut dv) = self.draft_vocab {
                dv.observe_tokens(&emitted_toks);
            } else if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                sl.observe_tokens(&emitted_toks);
            }

            self.think_gear.observe_acceptance(k_draft, n_acc);
            self.observe_think_gear_tokens(&emitted_toks);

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
                if !on_token(tok, None) {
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

        if self.state.scratch.t_cap > GLIMMER_MAX_VERIFY_T {
            self.state
                .scratch
                .reclaim_prefill_scratch(&self.engine.ctx.device, &self.engine.hp)?;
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
            } else if rt.context_copy_only {
                "Q4_K_XL+CopyOnly".to_string()
            } else {
                "Q4_K_XL".to_string()
            },
            embed_mode: "SsdStream".to_string(),
            engram_mode: "none".to_string(),
            experts_mode,
            dflash_enabled: rt.drafter.is_some() || rt.context_copy_only,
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

/// Normalize an optional OpenAI / CLI `reasoning_effort` string into a canonical Muse Glimmer
/// Jinja2 `reasoning_effort` value (`"low"`, `"medium"`, `"high"`, `"xhigh"`, or `""` for
/// `"none"` / `"off"`), falling back to `"medium"` when `enable_thinking == true` and `"low"`
/// otherwise.
pub fn resolve_glimmer_reasoning_effort(
    effort: Option<&str>,
    enable_thinking: bool,
) -> &'static str {
    if let Some(raw) = effort {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "disabled" => return "",
            "low" | "minimal" | "min" => return "low",
            "medium" | "med" | "moderate" => return "medium",
            "high" => return "high",
            "xhigh" | "extra_high" | "extra-high" | "max" | "very_high" => return "xhigh",
            _ => {}
        }
    }
    if enable_thinking { "medium" } else { "low" }
}

impl InferenceBackend for GlimmerBundle {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn attach_global_sam(&self, sam: Arc<GlobalSamCache>) {
        if let Ok(mut rt) = self.runtime.lock() {
            rt.global_sam = Some(sam);
        }
    }

    fn count_tokens(&self, req: &crate::server::CountTokensInput) -> Result<usize> {
        let effort = resolve_glimmer_reasoning_effort(
            req.reasoning_effort.as_deref(),
            req.enable_thinking,
        );
        let rendered = if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                effort,
                req.tools.as_deref(),
            )?
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effort, req.tools.as_deref())?
        };
        Ok(self.tokenizer.encode(&rendered, false)?.len())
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

        let configured = (!rt.reasoning_effort.is_empty()).then_some(rt.reasoning_effort.as_str());
        let effort = resolve_glimmer_reasoning_effort(
            req.reasoning_effort.as_deref().or(configured),
            req.enable_thinking,
        );
        if let Some(ref store) = self.telemetry {
            let kv_bytes = rt.state.kv_bytes();
            let weights_gb = rt
                .engine
                .active_ram_bytes(&rt.state)
                .saturating_sub(kv_bytes) as f64
                / 1e9;
            let kv_gb = kv_bytes as f64 / 1e9;
            store.update_memory_breakdown(weights_gb, kv_gb);
        }
        let rendered = if let Some(ref raw) = req.raw_prompt {
            raw.clone()
        } else if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json_with_response_format(
                &req.raw_messages,
                effort,
                req.tools.as_deref(),
                req.raw_response_format.as_ref(),
            )?
        } else {
            self.tokenizer.apply_chat_template_with_response_format(
                &req.messages,
                effort,
                req.tools.as_deref(),
                req.raw_response_format.as_ref(),
            )?
        };
        if tx.is_closed() {
            return Err(anyhow!("{}", crate::server::CLIENT_DISCONNECTED_ERR));
        }
        let prompt_ids = self.tokenizer.encode(&rendered, false)?;
        let prompt_len = prompt_ids.len();

        let sampling = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
        };
        let mut rng = Rng64::from_entropy();
        let use_dflash = req.use_dflash && (rt.drafter.is_some() || rt.context_copy_only) && !req.logprobs;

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
        let eff_answer_room = req
            .thinking_answer_room
            .unwrap_or_else(crate::think_leash::thinking_answer_room_from_env);
        let leash_cfg =
            crate::think_leash::ThinkLeashConfig::from_env().with_enabled(req.think_leash);
        let mut leash = crate::think_leash::ThinkLeashDetector::new(leash_cfg, false)
            .with_answer_room(eff_answer_room);
        rt.thinking_answer_room = eff_answer_room;
        rt.active_think_cap = if leash_cfg.enabled {
            Some((leash_cfg.max_think_chars / 4).max(64))
        } else {
            None
        };
        let t_dec = Instant::now();
        let mut token_count = 0usize;
        let mut last_tick_count = 0usize;
        let tele_ref = self.telemetry.clone();
        let base_ctx = prompt_len;

        let mut pending_lps: Vec<TokenLogprob> = Vec::new();
        let lp_opt = req.logprobs.then_some(req.top_logprobs);
        let lp_tok_ref = req.logprobs.then_some(self.tokenizer.as_ref());

        let stats = rt.decode_with_logprobs(
            first_tok,
            req.max_tokens,
            use_dflash,
            true,
            &eos_set,
            sampling,
            &mut rng,
            lp_opt,
            lp_tok_ref,
            |tid, lp| {
                token_count += 1;
                if let Some(entry) = lp {
                    pending_lps.push(entry);
                }
                let piece = stream_dec.push_token(&tok_ref, tid);
                if !piece.is_empty() {
                    full_emitted.push_str(&piece);

                    if let Some(trip) = leash
                        .feed_delta(&piece)
                        .or_else(|| leash.check_answer_room(req.max_tokens.saturating_sub(token_count)))
                    {
                        let tail = format!("{}\n</think>\n", &full_emitted[emitted_len..]);
                        emitted_len = full_emitted.len();
                        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                        let _ = tx.send(Ok(GenChunk {
                            text: tail,
                            finish_reason: None,
                            prompt_tokens: prompt_len,
                            completion_tokens: token_count,
                            tok_per_sec: token_count as f64 / elapsed,
                            token_logprobs: None,
                        }));
                        if let Some(ref store) = tele_ref {
                            store.log_event(
                                "LEASH",
                                format!("Closed runaway <think> ({})", trip.reason),
                                "warn",
                            );
                        }
                        hit_custom_stop = true;
                        return false;
                    }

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
                                    let emit_lps = (!pending_lps.is_empty())
                                        .then(|| std::mem::take(&mut pending_lps));
                                    let _ = tx.send(Ok(GenChunk {
                                        text: safe_delta,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: token_count,
                                        tok_per_sec: token_count as f64 / elapsed,
                                        token_logprobs: emit_lps,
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
                        let emit_lps =
                            (!pending_lps.is_empty()).then(|| std::mem::take(&mut pending_lps));
                        if tx
                            .send(Ok(GenChunk {
                                text: delta,
                                finish_reason: None,
                                prompt_tokens: prompt_len,
                                completion_tokens: token_count,
                                tok_per_sec: tps,
                                token_logprobs: emit_lps,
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
                !tx.is_closed()
            },
        )?;

        if !hit_custom_stop && full_emitted.len() > emitted_len {
            let tail = full_emitted[emitted_len..].to_string();
            let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
            let emit_lps = (!pending_lps.is_empty()).then(|| std::mem::take(&mut pending_lps));
            let _ = tx.send(Ok(GenChunk {
                text: tail,
                finish_reason: None,
                prompt_tokens: prompt_len,
                completion_tokens: stats.tokens.len(),
                tok_per_sec: stats.tokens.len() as f64 / elapsed,
                token_logprobs: emit_lps,
            }));
        }

        let finish = if stats.hit_eos || hit_custom_stop {
            "stop"
        } else {
            "length"
        };
        if let Some(ref gsam) = rt.global_sam
            && gsam.is_enabled()
        {
            let mut req_tokens = Vec::with_capacity(prompt_ids.len() + stats.tokens.len());
            req_tokens.extend_from_slice(&prompt_ids);
            req_tokens.extend_from_slice(&stats.tokens);
            gsam.ingest_request(&req_tokens);
        }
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
            token_logprobs: None,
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
        let configured = (!rt.reasoning_effort.is_empty()).then_some(rt.reasoning_effort.as_str());
        let effort = resolve_glimmer_reasoning_effort(configured, thinking);
        let msgs = vec![("user".to_string(), prompt.to_string())];
        let rendered = tokenizer.apply_chat_template(&msgs, effort, None)?;
        tokenizer.encode(&rendered, false)?
    };

    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();
    let use_dflash = (cfg.enable_dflash && rt.drafter.is_some()) || rt.context_copy_only;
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
    let mut use_dflash = (cfg.enable_dflash && rt.drafter.is_some()) || rt.context_copy_only;

    println!("Muse Glimmer 1.5-30B (Native Metal 4.0 / 3.1) — Interactive Chat");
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
                use_dflash = rt.drafter.is_some() || rt.context_copy_only;
                println!("[DFlash-2 / ContextCopyOnly: {use_dflash}]\n");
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
        let configured = (!rt.reasoning_effort.is_empty()).then_some(rt.reasoning_effort.as_str());
        let effort = resolve_glimmer_reasoning_effort(configured, thinking);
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
    let warm_spec = rt.drafter.is_some() || rt.context_copy_only;
    let (w_tok, _, _) = rt.prefill(&warm_ids, warm_spec, false, sampling, &mut rng)?;
    let _ = rt.decode(w_tok, 8, warm_spec, false, &eos_set, sampling, &mut rng, |_| true)?;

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
    let kv_tag = match rt.state.kv_quant {
        GlimmerKvQuant::Q8 => "",
        GlimmerKvQuant::K8V4 => " (k8v4)",
        GlimmerKvQuant::Tq4 => " (tq4)",
    };
    println!("========================================================================");
    println!(
        "pewter Muse Glimmer 1.5-30B Benchmark — {}\n  layers={}/{} pinned{} | kv={:.1} MB{} | max_seq={} | dflash={}",
        rt.engine.ctx.device_name(),
        rt.engine.num_pinned_layers(),
        rt.engine.hp.num_layers,
        stage_hdr,
        rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
        kv_tag,
        rt.state.max_seq,
        if rt.drafter.is_some() {
            "dflash2"
        } else if rt.context_copy_only {
            "context-copy-only(0 MB)"
        } else {
            "off"
        },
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
        let vocab_label = if let Some(ref dv) = rt.draft_vocab {
            format!("pruned({})", dv.base_len())
        } else if dr.use_shortlist {
            "shortlist".to_string()
        } else {
            "full202k".to_string()
        };
        let tree_label = if rt.neural_selector.is_some() {
            ", tree=neural(MUSETR01)"
        } else {
            ""
        };
        let adapt_label = match rt.dflash_p_min {
            None => "auto-tps".to_string(),
            Some(p) => format!("p_min={p:.2}"),
        };
        println!(
            "  --- Speculative (DFlash-2 k<={}, {}, vocab={}{} + PromptLookup) ---",
            rt.dflash_k, adapt_label, vocab_label, tree_label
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
    } else if rt.context_copy_only {
        println!(
            "  --- Speculative (ContextCopyOnly, 0 MB RAM, SAM 7->15) ---"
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
            "  ContextCopy 3-Domain Mean  : {:8.2} tok/s  ({speedup:.2}x vs standalone)",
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
                if let Some(ref mut dv) = rt.draft_vocab {
                    dv.observe_tokens(&[cur]);
                } else {
                    sl.observe_tokens(&[cur]);
                }
                dr.propose_block_with_vocab(&rt.engine, ring, sl, rt.draft_vocab.as_mut(), cur)?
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

    #[test]
    fn calibrated_t15_likeliest_first_tree_construction_and_parity() {
        // S=15 slots, K=16 candidates, R=4 dims (zero bilinear so raw logits directly drive tree)
        let s_total = GLIMMER_DFLASH_NUM_PROPOSALS;
        let k = GLIMMER_DFLASH_TOPK;
        let r = 4usize;
        let mut cand_ids = vec![0u32; s_total * k];
        let mut cand_logits = vec![-20.0f32; s_total * k];
        let h_proj = vec![f32_to_bf16_rne(0.0); s_total * r];

        for s in 0..s_total {
            for c in 0..k {
                cand_ids[s * k + c] = ((s + 1) * 100 + c) as u32;
            }
            if s == 0 {
                // Depth 1: close race between top-1 (100, logit 4.5) and top-2 (101, logit 3.9)
                // Under T=1.5: gap=0.4 -> p0 ~= 0.599, p1 ~= 0.401 -> BOTH expand!
                cand_logits[s * k + 0] = 4.5;
                cand_logits[s * k + 1] = 3.9;
            } else if s < 6 {
                // Confident continuations so both primary and secondary branches grow multi-level
                cand_logits[s * k + 0] = 6.0;
                cand_logits[s * k + 1] = 2.0;
            } else {
                cand_logits[s * k + 0] = 5.0;
                cand_logits[s * k + 1] = 1.0;
            }
        }

        let (tree_t15, ran_s2) = build_draft_tree_from_rows(
            &mut cand_ids.clone(),
            &mut cand_logits.clone(),
            &mut h_proj.clone(),
            r,
            999,
            1.5,
            15,
            12,
            15,
            0.0,
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, _, _| Ok(()),
        )
        .unwrap();
        assert!(!ran_s2);
        assert_eq!(tree_t15.len(), 12);
        assert!(!tree_t15.is_linear(), "close depth-1 race should branch");

        // Compare temperature calibration: T=1.5 must be softer (lower step_prob) than T=1.0!
        let (tree_t10, _) = build_draft_tree_from_rows(
            &mut cand_ids.clone(),
            &mut cand_logits.clone(),
            &mut h_proj.clone(),
            r,
            999,
            1.0,
            15,
            12,
            15,
            0.0,
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, _, _| Ok(()),
        )
        .unwrap();
        assert!(
            tree_t15.step_probs[1] < tree_t10.step_probs[1],
            "T=1.5 ({}) should produce softer probability than T=1.0 ({})",
            tree_t15.step_probs[1],
            tree_t10.step_probs[1]
        );

        // Verify likeliest-first spine ordering: rows `0..L` form the primary spine with parents[d] == d - 1!
        let l = tree_t15.spine_len();
        assert!(l >= 4 && l < tree_t15.len(), "expected spine len in 4..12, got {l}");
        assert_eq!(tree_t15.tokens[0], 999);
        assert_eq!(tree_t15.parents[0], -1);
        for d in 1..l {
            assert_eq!(tree_t15.parents[d], (d as i32) - 1);
            assert_eq!(tree_t15.depths[d], d as u8);
            assert_eq!(tree_t15.tokens[d], (d * 100) as u32);
        }
        // Every node satisfies topological order parents[i] < i and exact depth = parent_depth + 1
        for i in 1..tree_t15.len() {
            let p = tree_t15.parents[i];
            assert!(p >= 0 && (p as usize) < i, "invalid parent {p} at {i}");
            assert_eq!(tree_t15.depths[i], tree_t15.depths[p as usize] + 1);
        }

        // When primary spine commits, win_path == [0, 1, ..., L-1] -> ZERO KV compaction move!
        let mut target_primary = vec![7777u32; tree_t15.len()];
        for d in 0..(l - 1) {
            target_primary[d] = tree_t15.tokens[d + 1];
        }
        target_primary[l - 1] = 8888;
        let (em_p, wp_p) =
            glimmer_verify_tree_greedy(&tree_t15.tokens, &tree_t15.parents, &target_primary);
        assert_eq!(wp_p, (0..l as u8).collect::<Vec<u8>>());
        assert_eq!(em_p.len(), l);
        assert_eq!(*em_p.last().unwrap(), 8888);

        // When secondary branch (node at index l, token 101) commits, verify exact lossless recovery!
        assert_eq!(tree_t15.parents[l], 0);
        assert_eq!(tree_t15.tokens[l], 101);
        let mut target_sec = vec![7777u32; tree_t15.len()];
        target_sec[0] = 101;
        target_sec[l] = 9999;
        let (em_s, wp_s) =
            glimmer_verify_tree_greedy(&tree_t15.tokens, &tree_t15.parents, &target_sec);
        assert_eq!(em_s, vec![101, 9999]);
        assert_eq!(wp_s, vec![0, l as u8]);
    }

    #[test]
    fn lazy_depth_7_plus_8_tree_gating() {
        let s_total = GLIMMER_DFLASH_NUM_PROPOSALS;
        let k = GLIMMER_DFLASH_TOPK;
        let r = 4usize;

        let make_inputs = |sharp_logit: f32| -> (Vec<u32>, Vec<f32>, Vec<u16>) {
            let mut ids = vec![0u32; s_total * k];
            let mut logs = vec![0.0f32; s_total * k];
            let hp = vec![f32_to_bf16_rne(0.0); s_total * r];
            for s in 0..7 {
                for c in 0..k {
                    ids[s * k + c] = ((s + 1) * 100 + c) as u32;
                }
                logs[s * k + 0] = sharp_logit;
                logs[s * k + 1] = 0.0;
                for c in 2..k {
                    logs[s * k + c] = -30.0;
                }
            }
            (ids, logs, hp)
        };
        let fill_stage2 = |c_ids: &mut [u32], c_logs: &mut [f32], sharp_logit: f32| {
            for s in 7..s_total {
                for c in 0..k {
                    c_ids[s * k + c] = ((s + 1) * 100 + c) as u32;
                    c_logs[s * k + c] = if c == 0 { sharp_logit } else { -30.0 };
                }
            }
        };

        // Case 1: High confidence (logit gap 6.0 at T=1.5 -> p ~= 0.982, p^7 ~= 0.88 >= 0.25)
        // -> Stage 2 MUST run and tree grows past depth 7 up to depth 15!
        let (mut ids1, mut logs1, mut hp1) = make_inputs(6.0);
        let mut s2_calls_1 = 0usize;
        let (tree1, ran1) = build_draft_tree_from_rows(
            &mut ids1,
            &mut logs1,
            &mut hp1,
            r,
            1,
            1.5,
            15,
            16,
            7,
            0.25,
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |c_ids, c_logs, _| {
                s2_calls_1 += 1;
                fill_stage2(c_ids, c_logs, 6.0);
                Ok(())
            },
        )
        .unwrap();
        assert!(ran1);
        assert_eq!(s2_calls_1, 1);
        assert!(*tree1.depths.iter().max().unwrap() > 7);

        // Case 2: Moderate/uncertain (logit gap 1.5 at T=1.5 -> p ~= 0.731, p^7 ~= 0.11 < 0.25)
        // -> Stage 2 MUST NOT run and max depth stays <= 7!
        let (mut ids2, mut logs2, mut hp2) = make_inputs(1.5);
        let mut s2_calls_2 = 0usize;
        let (tree2, ran2) = build_draft_tree_from_rows(
            &mut ids2,
            &mut logs2,
            &mut hp2,
            r,
            1,
            1.5,
            15,
            16,
            7,
            0.25,
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |c_ids, c_logs, _| {
                s2_calls_2 += 1;
                fill_stage2(c_ids, c_logs, 1.5);
                Ok(())
            },
        )
        .unwrap();
        assert!(!ran2);
        assert_eq!(s2_calls_2, 0);
        assert!(*tree2.depths.iter().max().unwrap() <= 7);

        // Case 3: rest_chance <= 0.0 disables gating -> even with low depth-7 reach, Stage 2 runs!
        // Use gap 2.7 (p ~= 0.858, p^7 ~= 0.34? No, use gap 2.1: p ~= 0.802, p^7 ~= 0.214 < 0.25,
        // still linear enough to pop depth 7 before 16 nodes fill up!)
        let (mut ids3, mut logs3, mut hp3) = make_inputs(2.1);
        let mut s2_calls_3 = 0usize;
        let (tree3_gated, ran3_gated) = build_draft_tree_from_rows(
            &mut ids3.clone(),
            &mut logs3.clone(),
            &mut hp3.clone(),
            r,
            1,
            1.5,
            15,
            16,
            7,
            0.25,
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |c_ids, c_logs, _| {
                fill_stage2(c_ids, c_logs, 2.1);
                Ok(())
            },
        )
        .unwrap();
        assert!(!ran3_gated);
        assert!(*tree3_gated.depths.iter().max().unwrap() == 7);

        let (tree3_open, ran3_open) = build_draft_tree_from_rows(
            &mut ids3,
            &mut logs3,
            &mut hp3,
            r,
            1,
            1.5,
            15,
            16,
            7,
            0.0,
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |_, dst| {
                dst.fill(0);
                Ok(())
            },
            |c_ids, c_logs, _| {
                s2_calls_3 += 1;
                fill_stage2(c_ids, c_logs, 2.1);
                Ok(())
            },
        )
        .unwrap();
        assert!(ran3_open);
        assert_eq!(s2_calls_3, 1);
        assert!(*tree3_open.depths.iter().max().unwrap() > 7);
    }

    #[test]
    fn bk16_balanced_split_partition_and_long_context_scaling() {
        // Verify splits scale strictly with eff_keys (never max_seq) and lift > 8 at 4K-32K
        assert_eq!(choose_glimmer_attn_splits(1, 256), 1);
        assert_eq!(choose_glimmer_attn_splits(1, 512), 8);
        assert_eq!(choose_glimmer_attn_splits(1, 2048), 12);
        assert_eq!(choose_glimmer_attn_splits(1, 4096), 16);
        assert_eq!(choose_glimmer_attn_splits(1, 8192), 24);
        assert_eq!(choose_glimmer_attn_splits(1, 16_384), 28);
        assert_eq!(choose_glimmer_attn_splits(1, 32_768), 28);
        assert_eq!(choose_glimmer_attn_splits(16, 4096), 8);
        assert_eq!(choose_glimmer_attn_splits(16, 16_384), 16);
        assert_eq!(choose_glimmer_attn_splits(64, 32_768), 1); // prefill T > 16

        // Verify BK=16 tile alignment, exact disjoint partition, and tile balance (<= 1 tile diff)
        for &(j_start, n_keys, splits) in &[
            (0usize, 4096usize, 16usize),
            (17, 4100, 16),
            (0, 32_768, 28),
            (513, 35, 8),
            (0, 1, 8),
            (2048, 2048, 12),
        ] {
            let parts = partition_kv_splits_bk16(j_start, n_keys, splits);
            assert_eq!(parts.len(), splits);
            let mut cursor = j_start;
            let mut tile_counts = Vec::with_capacity(splits);
            for (k_lo, k_hi) in parts {
                assert_eq!(k_lo, cursor, "gap/overlap for n_keys={n_keys}, splits={splits}");
                assert!(k_hi >= k_lo);
                if k_lo < j_start + n_keys {
                    assert_eq!(
                        (k_lo - j_start) % 16,
                        0,
                        "non-empty split start {k_lo} not BK=16 aligned from {j_start}"
                    );
                }
                if k_hi < j_start + n_keys {
                    assert_eq!(
                        (k_hi - j_start) % 16,
                        0,
                        "interior split end {k_hi} not BK=16 aligned from {j_start}"
                    );
                }
                tile_counts.push((k_hi - k_lo).div_ceil(16));
                cursor = k_hi;
            }
            assert_eq!(cursor, j_start + n_keys);
            let min_t = *tile_counts.iter().min().unwrap();
            let max_t = *tile_counts.iter().max().unwrap();
            assert!(
                max_t - min_t <= 1,
                "unbalanced tile counts {tile_counts:?} for n_keys={n_keys}, splits={splits}"
            );
        }
    }

    #[test]
    fn upper_bound_probe_suppression_and_reasoning_effort_resolver() {
        // Probe suppression: in Resident mode, max_k=1 (m=2: 203ms for <=2 tok = 9.85 tok/s < 10.87 tok/s)
        // is mathematically no-win even at 100% acceptance!
        let mut res = GlimmerTimingModel::new(false);
        assert!(!res.can_dflash_possibly_win(0));
        assert!(!res.can_dflash_possibly_win(1));
        assert!(res.should_suppress_probe(1));
        assert!(res.can_dflash_possibly_win(15));
        assert!(!res.should_suppress_probe(15));

        // If draft latency spikes above any possible win, suppress even at max_k=15
        res.t_prop_ms = 2000.0;
        assert!(!res.can_dflash_possibly_win(15));
        assert!(res.should_suppress_probe(15));

        // Streamed mode is NVMe-dominated: never suppress for max_k >= 1
        let ssd = GlimmerTimingModel::new(true);
        assert!(ssd.can_dflash_possibly_win(1));
        assert!(!ssd.should_suppress_probe(1));

        // resolve_glimmer_reasoning_effort normalization & fallbacks
        assert_eq!(resolve_glimmer_reasoning_effort(None, false), "low");
        assert_eq!(resolve_glimmer_reasoning_effort(None, true), "medium");
        assert_eq!(resolve_glimmer_reasoning_effort(Some(""), false), "low");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("  "), true), "medium");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("LOW"), true), "low");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("minimal"), true), "low");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("Medium"), false), "medium");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("med"), false), "medium");
        assert_eq!(resolve_glimmer_reasoning_effort(Some(" high "), false), "high");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("xhigh"), false), "xhigh");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("extra-high"), false), "xhigh");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("max"), false), "xhigh");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("none"), true), "");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("off"), true), "");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("unknown_val"), true), "medium");
        assert_eq!(resolve_glimmer_reasoning_effort(Some("unknown_val"), false), "low");
    }

    #[test]
    fn nvfp_dual_quantize_and_metal_matmul_matches_cpu_reference() {
        // 1. Exhaustive UE4M3 encode/decode roundtrip across all 127 codes + boundary cases
        for c in 0u8..=126 {
            let v = nvfp_ue4m3_to_f32(c);
            assert!(v.is_finite() && v >= 0.0);
            assert_eq!(nvfp_f32_to_ue4m3(v), c, "UE4M3 roundtrip mismatch for c={c} (v={v})");
        }
        assert_eq!(nvfp_ue4m3_to_f32(0), 0.0);
        assert_eq!(nvfp_ue4m3_to_f32(8), 0.015_625);
        assert_eq!(nvfp_ue4m3_to_f32(56), 1.0);
        assert_eq!(nvfp_ue4m3_to_f32(126), 448.0);
        assert_eq!(nvfp_f32_to_ue4m3(-1.0), 0);
        assert_eq!(nvfp_f32_to_ue4m3(1000.0), 126);

        // 2. Deterministic pseudo-random weights (M=144 tests non-multiple-of-32/64 tails, K=256)
        let m = 144usize;
        let k = 256usize;
        let mut rng = Rng64::new(0x5EED_CAFE_1234_5678);
        let mut gen_normalish = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let s = (rng.next_f32() + rng.next_f32() + rng.next_f32() + rng.next_f32())
                        - 2.0;
                    s * scale
                })
                .collect()
        };

        let w3_f32 = gen_normalish(m * k, 0.08);
        let wg_f32 = gen_normalish(m * k, 0.07);
        let wu_f32 = gen_normalish(m * k, 0.07);

        let (b3, h3, s3, gs3) = nvfp3_dual_quantize_f32(&w3_f32, m, k);
        let (bg, sg, gsg) = nvfp25_dual_quantize_f32(&wg_f32, m, k);
        let (bu, su, gsu) = nvfp25_dual_quantize_f32(&wu_f32, m, k);

        // Ensure dual-grid search utilizes both odd=0 and odd=1 codebooks
        let n_odd3 = s3.iter().filter(|&&b| (b & 0x80) != 0).count();
        let n_odd25 = sg.iter().filter(|&&b| (b & 0x80) != 0).count();
        assert!(n_odd3 > 0 && n_odd3 < s3.len(), "NVFP3 should use both grids: {n_odd3}/{}", s3.len());
        assert!(n_odd25 > 0 && n_odd25 < sg.len(), "NVFP2.5 should use both grids: {n_odd25}/{}", sg.len());

        let w3_deq = nvfp3_dual_dequant_f32(&b3, &h3, &s3, gs3, m, k);
        let wg_deq = nvfp25_dual_dequant_f32(&bg, &sg, gsg, m, k);
        let wu_deq = nvfp25_dual_dequant_f32(&bu, &su, gsu, m, k);

        // Sanity-check dequant_gguf_row_f32 on BF16, F16, F32, Q8_0
        {
            let row0 = &w3_f32[..k];
            let bf16_bytes: Vec<u8> = row0
                .iter()
                .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
                .collect();
            let mut out = vec![0.0f32; k];
            dequant_gguf_row_f32(GgmlType::BF16, &bf16_bytes, &mut out).unwrap();
            for i in 0..k {
                assert_eq!(out[i], bf16_to_f32(f32_to_bf16_rne(row0[i])));
            }
            let f16_bytes: Vec<u8> = row0
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                .collect();
            dequant_gguf_row_f32(GgmlType::F16, &f16_bytes, &mut out).unwrap();
            for i in 0..k {
                assert!((out[i] - f16::from_f32(row0[i]).to_f32()).abs() < 1e-6);
            }
            // Q8_0 roundtrip on 256 elements (8 blocks of 34 bytes)
            let mut q8_bytes = Vec::with_capacity((k / 32) * 34);
            for blk in row0.chunks_exact(32) {
                let amax = blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let d = f16::from_f32((amax / 127.0).max(1e-8));
                let df = d.to_f32();
                q8_bytes.extend_from_slice(&d.to_le_bytes());
                for &v in blk {
                    q8_bytes.push((v / df).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
            dequant_gguf_row_f32(GgmlType::Q8_0, &q8_bytes, &mut out).unwrap();
            let q8_err: f32 = row0
                .iter()
                .zip(out.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(q8_err < 0.01, "Q8_0 dequant max err too high: {q8_err}");
        }

        // 3. Compile full GLIMMER_SHADER_SOURCES (proves zero symbol collisions) and verify GPU vs CPU on B=1, 16, 64
        let mut ctx = MetalContext::new().expect("Metal device required");
        ctx.compile_library(GLIMMER_SHADER_SOURCES, None)
            .expect("Failed to compile GLIMMER_SHADER_SOURCES (including nvfp_dual.metal)");

        let b3_buf = MtlBuffer::from_slice(&ctx.device, &b3).unwrap();
        let h3_buf = MtlBuffer::from_slice(&ctx.device, &h3).unwrap();
        let s3_buf = MtlBuffer::from_slice(&ctx.device, &s3).unwrap();
        let bg_buf = MtlBuffer::from_slice(&ctx.device, &bg).unwrap();
        let sg_buf = MtlBuffer::from_slice(&ctx.device, &sg).unwrap();
        let bu_buf = MtlBuffer::from_slice(&ctx.device, &bu).unwrap();
        let su_buf = MtlBuffer::from_slice(&ctx.device, &su).unwrap();

        let rel_l2 = |got_bf16: &[u16], ref_f32: &[f32]| -> f64 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&g_u16, &r_val) in got_bf16.iter().zip(ref_f32.iter()) {
                let g = bf16_to_f32(g_u16) as f64;
                let r = bf16_to_f32(f32_to_bf16_rne(r_val)) as f64;
                let d = g - r;
                num += d * d;
                den += r * r;
            }
            (num / den.max(1e-12)).sqrt()
        };

        let cpu_matmul = |x_bf16: &[u16], w_f32: &[f32], batch: usize| -> Vec<f32> {
            let mut y = vec![0.0f32; batch * m];
            for bi in 0..batch {
                for r in 0..m {
                    let mut acc = 0.0f32;
                    for ci in 0..k {
                        acc += bf16_to_f32(x_bf16[bi * k + ci]) * w_f32[r * k + ci];
                    }
                    y[bi * m + r] = acc;
                }
            }
            y
        };

        for &batch in &[1usize, 16usize, 64usize] {
            let x_f32 = gen_normalish(batch * k, 0.5);
            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
            let y_buf = MtlBuffer::alloc(&ctx.device, batch * m * 2).unwrap();

            let ref3 = cpu_matmul(&x_bf16, &w3_deq, batch);
            let ref25 = cpu_matmul(&x_bf16, &wg_deq, batch);

            // 3a. NVFP3-DUAL small-B kernel (also loops over B=64)
            let p3 = NvfpDualParams {
                m: m as u32,
                k: k as u32,
                b: batch as u32,
                pad0: 0,
                gscale: gs3,
                pad1: 0,
                pad2: 0,
                pad3: 0,
            };
            {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                let pso = ctx.pipeline("nvfp3_dual_matmul_bf16").unwrap();
                MetalContext::dispatch_1d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (b3_buf.raw(), 0),
                        (h3_buf.raw(), 0),
                        (s3_buf.raw(), 0),
                        (y_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&p3))],
                    (m.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none());
                let err = rel_l2(y_buf.as_slice::<u16>(batch * m), &ref3);
                assert!(
                    err < 1e-3,
                    "nvfp3_dual_matmul_bf16 B={batch} rel_l2={err:.6} >= 1e-3"
                );
            }

            // 3b. NVFP3-DUAL B=1 GEMV and B=64 Prefill GEMM
            if batch == 1 {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                let pso = ctx.pipeline("nvfp3_dual_gemv_t1_bf16").unwrap();
                MetalContext::dispatch_1d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (b3_buf.raw(), 0),
                        (h3_buf.raw(), 0),
                        (s3_buf.raw(), 0),
                        (y_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&p3))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none());
                let err = rel_l2(y_buf.as_slice::<u16>(batch * m), &ref3);
                assert!(err < 1e-3, "nvfp3_dual_gemv_t1_bf16 rel_l2={err:.6} >= 1e-3");
            }
            if batch == 64 {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                let pso = ctx.pipeline("nvfp3_dual_gemm_prefill_bf16").unwrap();
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (b3_buf.raw(), 0),
                        (h3_buf.raw(), 0),
                        (s3_buf.raw(), 0),
                        (y_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&p3))],
                    (m.div_ceil(64), batch.div_ceil(32), 1),
                    (128, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none());
                let err = rel_l2(y_buf.as_slice::<u16>(batch * m), &ref3);
                assert!(
                    err < 1e-3,
                    "nvfp3_dual_gemm_prefill_bf16 B=64 rel_l2={err:.6} >= 1e-3"
                );
            }

            // 3c. NVFP2.5-DUAL small-B kernel (also loops over B=64)
            let p25 = NvfpDualParams {
                m: m as u32,
                k: k as u32,
                b: batch as u32,
                pad0: 0,
                gscale: gsg,
                pad1: 0,
                pad2: 0,
                pad3: 0,
            };
            {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                let pso = ctx.pipeline("nvfp25_dual_matmul_bf16").unwrap();
                MetalContext::dispatch_1d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (bg_buf.raw(), 0),
                        (sg_buf.raw(), 0),
                        (y_buf.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&p25))],
                    (m.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none());
                let err = rel_l2(y_buf.as_slice::<u16>(batch * m), &ref25);
                assert!(
                    err < 1e-3,
                    "nvfp25_dual_matmul_bf16 B={batch} rel_l2={err:.6} >= 1e-3"
                );
            }

            // 3d. NVFP2.5-DUAL Prefill GEMM (B=64) and Fused SwiGLU Pair (B=16)
            if batch == 64 {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                let pso = ctx.pipeline("nvfp25_dual_gemm_prefill_bf16").unwrap();
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (bg_buf.raw(), 0),
                        (sg_buf.raw(), 0),
                        (y_buf.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&p25))],
                    (m.div_ceil(64), batch.div_ceil(32), 1),
                    (128, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none());
                let err = rel_l2(y_buf.as_slice::<u16>(batch * m), &ref25);
                assert!(
                    err < 1e-3,
                    "nvfp25_dual_gemm_prefill_bf16 B=64 rel_l2={err:.6} >= 1e-3"
                );
            }
            if batch == 16 {
                let ref_up = cpu_matmul(&x_bf16, &wu_deq, batch);
                let ref_swiglu: Vec<f32> = ref25
                    .iter()
                    .zip(ref_up.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let sp = NvfpDualSwigluParams {
                    m: m as u32,
                    k: k as u32,
                    b: batch as u32,
                    pad0: 0,
                    gscale_gate: gsg,
                    gscale_up: gsu,
                    pad1: 0,
                    pad2: 0,
                };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                let pso = ctx.pipeline("nvfp25_dual_swiglu_pair_bf16").unwrap();
                MetalContext::dispatch_1d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (bg_buf.raw(), 0),
                        (sg_buf.raw(), 0),
                        (bu_buf.raw(), 0),
                        (su_buf.raw(), 0),
                        (y_buf.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&sp))],
                    (m.div_ceil(16), 1, 1),
                    (32, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none());
                let err = rel_l2(y_buf.as_slice::<u16>(batch * m), &ref_swiglu);
                assert!(
                    err < 1e-3,
                    "nvfp25_dual_swiglu_pair_bf16 B=16 rel_l2={err:.6} >= 1e-3"
                );
            }
        }
    }

    #[test]
    fn sampled_draft_tree_exact_distribution_and_acceptance() {
        // Multi-branch tree (likeliest-first spine in 0..3, secondary branch in 3..5, third branch at 5):
        //   0 (root=100) -> 1 (tok=1) -> 2 (tok=5)
        //                -> 3 (tok=4) -> 4 (tok=7)
        //                -> 5 (tok=9)
        let tree = GlimmerDraftTree {
            tokens: vec![100, 1, 5, 4, 7, 9],
            parents: vec![-1, 0, 1, 0, 3, 0],
            depths: vec![0, 1, 2, 1, 2, 1],
            cum_probs: vec![1.0, 0.45, 0.30, 0.30, 0.20, 0.15],
            step_probs: vec![1.0, 0.45, 0.67, 0.30, 0.67, 0.15],
        };
        let vocab = 24usize;
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
        };

        // Construct distinct target logit rows for all 6 tree nodes
        let mut logits_all = vec![-4.0f32; tree.len() * vocab];
        // Node 0 (root): mass across primary(1), secondary(4), third(9), and out-of-tree(20)
        logits_all[0 * vocab + 1] = 2.0;
        logits_all[0 * vocab + 4] = 1.7;
        logits_all[0 * vocab + 9] = 0.8;
        logits_all[0 * vocab + 20] = 1.4;
        // Node 1 (primary child): favors grandchild 5 and off-tree 11
        logits_all[1 * vocab + 5] = 2.1;
        logits_all[1 * vocab + 11] = 1.2;
        // Node 2 (primary leaf): favors 13
        logits_all[2 * vocab + 13] = 2.5;
        logits_all[2 * vocab + 14] = 1.5;
        // Node 3 (secondary child): strongly favors grandchild 7 and off-tree 15
        logits_all[3 * vocab + 7] = 2.2;
        logits_all[3 * vocab + 15] = 1.3;
        // Node 4 (secondary leaf): favors 17
        logits_all[4 * vocab + 17] = 2.4;
        logits_all[4 * vocab + 18] = 1.0;
        // Node 5 (third leaf): favors 19
        logits_all[5 * vocab + 19] = 2.3;

        let p0 = compute_probs_top_p(&logits_all[0..vocab], params);
        let p3 = compute_probs_top_p(&logits_all[3 * vocab..4 * vocab], params);

        let mut rng = Rng64::new(0x1337_BEEF_4242);
        let trials = 30_000usize;
        let mut first_counts = vec![0usize; vocab];
        let mut sec_branch_acc = 0usize;
        let mut sec_depth2_acc = 0usize;
        let mut out_of_tree_root_only = 0usize;

        for _ in 0..trials {
            let (emitted, win_path) = glimmer_verify_tree_speculative_exact(
                &tree.tokens,
                &tree.parents,
                &logits_all,
                vocab,
                vocab,
                params,
                &mut rng,
            );
            assert_eq!(emitted.len(), win_path.len());
            assert_eq!(win_path[0], 0);
            // Every accepted node matches emitted token at that depth
            for d in 1..win_path.len() {
                assert_eq!(tree.tokens[win_path[d] as usize], emitted[d - 1]);
                assert_eq!(tree.parents[win_path[d] as usize], win_path[d - 1] as i32);
            }

            first_counts[emitted[0] as usize] += 1;
            if win_path.len() >= 2 && win_path[1] == 3 {
                sec_branch_acc += 1;
                if win_path.len() >= 3 && win_path[2] == 4 {
                    sec_depth2_acc += 1;
                }
            }
            if emitted[0] == 20 {
                assert_eq!(win_path, vec![0]);
                assert_eq!(emitted, vec![20]);
                out_of_tree_root_only += 1;
            }
        }

        // 1. Exact first-token marginal distribution vs target p0
        let l1: f32 = p0
            .iter()
            .zip(first_counts.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(l1 < 0.025, "Sampled tree L1 distribution error too high: {l1:.4}");

        // 2. Exact secondary-branch acceptance rate = p0[4]
        let emp_sec = sec_branch_acc as f32 / trials as f32;
        assert!(
            (emp_sec - p0[4]).abs() < 0.015,
            "Secondary branch accept rate {emp_sec:.4} != exact p0[4]={:.4}",
            p0[4]
        );

        // 3. Exact 2-step secondary branch joint acceptance = p0[4] * p3[7]
        let emp_sec2 = sec_depth2_acc as f32 / trials as f32;
        let exp_sec2 = p0[4] * p3[7];
        assert!(
            (emp_sec2 - exp_sec2).abs() < 0.015,
            "Secondary depth-2 joint accept rate {emp_sec2:.4} != exact {exp_sec2:.4}"
        );

        // 4. Out-of-tree token 20 matches p0[20]
        let emp_oot = out_of_tree_root_only as f32 / trials as f32;
        assert!(
            (emp_oot - p0[20]).abs() < 0.015,
            "Out-of-tree rate {emp_oot:.4} != exact p0[20]={:.4}",
            p0[20]
        );

        // 5. Greedy parity: temperature=0 matches glimmer_verify_tree_greedy identically
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
        };
        let target_argmax: Vec<u32> = (0..tree.len())
            .map(|u| {
                let row = &logits_all[u * vocab..(u + 1) * vocab];
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i as u32)
                    .unwrap()
            })
            .collect();
        let greedy_ref = glimmer_verify_tree_greedy(&tree.tokens, &tree.parents, &target_argmax);
        let greedy_got = glimmer_verify_tree_speculative_exact(
            &tree.tokens,
            &tree.parents,
            &logits_all,
            vocab,
            vocab,
            greedy_params,
            &mut rng,
        );
        assert_eq!(greedy_got, greedy_ref);
    }

    #[test]
    fn iq_and_q5k_metal_gpu_matches_cpu_reference() {
        let mut ctx = MetalContext::new().expect("Metal device required");
        ctx.compile_library(GLIMMER_SHADER_SOURCES, None)
            .expect("Failed to compile GLIMMER_SHADER_SOURCES (including iq_gemv.metal)");

        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        ctx.register_resident(&[&iq_tables]);

        // M=83 tests non-multiple-of-16/32/64 tail handling; N=512 = 2 superblocks per row.
        let m = 83usize;
        let n = 512usize;
        let mut rng = Rng64::new(0xC0A5_711E_1001_2026);
        let next_byte = |r: &mut Rng64| -> u8 { (r.next_u64() >> 40) as u8 };

        let gen_x_bf16 = |r: &mut Rng64, rows: usize, cols: usize| -> Vec<u16> {
            (0..rows * cols)
                .map(|_| {
                    let v = (r.next_f32() + r.next_f32() - 1.0) * 0.4;
                    f32_to_bf16_rne(v)
                })
                .collect()
        };

        let build_valid_blocks = |r: &mut Rng64, dtype: GgmlType| -> Vec<u8> {
            let blk_b = dtype.block_bytes();
            let n_blks = (n / 256) * m;
            let mut raw = vec![0u8; n_blks * blk_b];
            for bi in 0..n_blks {
                let blk = &mut raw[bi * blk_b..(bi + 1) * blk_b];
                for byte in blk.iter_mut() {
                    *byte = next_byte(r);
                }
                // Use small realistic f16 scales matching transformer weight magnitudes
                let d_val = 0.004 + (r.next_f32() * 0.012);
                let dmin_val = d_val * 15.5;
                let d_bytes = f16::from_f32(d_val).to_le_bytes();
                let dmin_bytes = f16::from_f32(dmin_val).to_le_bytes();
                match dtype {
                    GgmlType::Q5_K => {
                        blk[0..2].copy_from_slice(&d_bytes);
                        blk[2..4].copy_from_slice(&dmin_bytes);
                    }
                    GgmlType::Q6_K => {
                        blk[208..210].copy_from_slice(&d_bytes);
                    }
                    GgmlType::IQ1_M => {
                        let db = f16::from_f32(d_val).to_bits();
                        for s in 0..4usize {
                            let base = u16::from_le_bytes([blk[48 + 2 * s], blk[49 + 2 * s]]) & 0x0FFF;
                            let nib = (db >> (4 * s)) & 0x000F;
                            let w = base | (nib << 12);
                            blk[48 + 2 * s..50 + 2 * s].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    _ => {
                        blk[0..2].copy_from_slice(&d_bytes);
                    }
                }
            }
            raw
        };

        let cpu_gemm = |x_bf16: &[u16], w_f32: &[f32], batch: usize| -> Vec<f32> {
            let mut y = vec![0.0f32; batch * m];
            for bi in 0..batch {
                for row in 0..m {
                    let mut acc = 0.0f32;
                    for col in 0..n {
                        acc += bf16_to_f32(x_bf16[bi * n + col]) * w_f32[row * n + col];
                    }
                    y[bi * m + row] = acc;
                }
            }
            y
        };

        // For BF16 outputs, `got` is quantized to BF16 (1 ULP = 2^-7 = 7.81e-3, theoretical
        // RMS quantization noise ~2.25e-3). We verify BOTH:
        // 1) `rel_l2_vs_bf16`: relative L2 of `bf16(got)` vs `bf16(ref)`
        // 2) `rel_l2_vs_f32`:  relative L2 of `bf16(got)` vs exact `ref_f32`
        let bf16_parity = |got_bf16: &[u16], ref_f32: &[f32]| -> (f64, f64) {
            let mut num_b = 0.0f64;
            let mut num_f = 0.0f64;
            let mut den = 0.0f64;
            for (&g_u16, &r_val) in got_bf16.iter().zip(ref_f32.iter()) {
                let g = bf16_to_f32(g_u16) as f64;
                let rb = bf16_to_f32(f32_to_bf16_rne(r_val)) as f64;
                let rf = r_val as f64;
                let db = g - rb;
                let df = g - rf;
                num_b += db * db;
                num_f += df * df;
                den += rf * rf;
            }
            let d = den.max(1e-12);
            ((num_b / d).sqrt(), (num_f / d).sqrt())
        };

        let apply_post = |v: f32, scale: f32, softcap: f32| -> f32 {
            let v = if scale != 0.0 && scale != 1.0 {
                v * scale
            } else {
                v
            };
            if softcap > 0.0 {
                softcap * (v / softcap).clamp(-20.0, 20.0).tanh()
            } else {
                v
            }
        };

        let all_types = [
            GgmlType::Q5_K,
            GgmlType::IQ4_XS,
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_M,
            GgmlType::Q6_K,
        ];

        let xt_buf = MtlBuffer::alloc(&ctx.device, n * 8).unwrap();

        for &dtype in &all_types {
            let prefix = iq_kernel_prefix(dtype).unwrap();
            let (t1_rows, t1_tgs) = iq_t1_rows_tgs(dtype);
            let (t24_rows, t24_tgs) = iq_t24_rows_tgs(dtype);
            let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(dtype);
            let raw = build_valid_blocks(&mut rng, dtype);
            let row_b = dtype.row_bytes(n);
            let mut w_f32 = vec![0.0f32; m * n];
            for row in 0..m {
                dequant_row_f32(
                    dtype,
                    &raw[row * row_b..(row + 1) * row_b],
                    &mut w_f32[row * n..(row + 1) * n],
                )
                .unwrap();
            }
            let w_buf = MtlBuffer::from_slice(&ctx.device, &raw).unwrap();

            for &batch in &[1usize, 2usize, 3usize, 4usize, 8usize, 16usize, 64usize] {
                let x_bf16 = gen_x_bf16(&mut rng, batch, n);
                let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
                let y_buf = MtlBuffer::alloc(&ctx.device, batch * m * 2).unwrap();
                let ref_y = cpu_gemm(&x_bf16, &w_f32, batch);

                let p = Q4kGemvParams {
                    m: m as u32,
                    n: n as u32,
                    b: batch as u32,
                    out_f32: 0,
                    logit_scale: 0.0,
                    softcap: 0.0,
                    pad0: 0,
                    pad1: 0,
                };
                let bufs = [
                    (x_buf.raw(), 0),
                    (w_buf.raw(), 0),
                    (y_buf.raw(), 0),
                    (iq_tables.raw(), 0),
                ];

                // 1. T=1 fast16 TG-LUT GEMV
                if batch == 1 {
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_concurrent_encoder(&cb);
                    let pso = ctx.pipeline(&format!("iq_{prefix}_gemv_t1")).unwrap();
                    MetalContext::dispatch_1d(
                        &enc,
                        pso,
                        &bufs,
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(t1_rows), 1, 1),
                        (t1_tgs, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    assert!(cb.error().is_none());
                    let (rl2_b, rl2_f) = bf16_parity(y_buf.as_slice::<u16>(m), &ref_y);
                    assert!(
                        rl2_b < 1e-3 && rl2_f < 3e-3,
                        "iq_{prefix}_gemv_t1 rel_l2_bf16={rl2_b:.6} rel_l2_f32={rl2_f:.6}"
                    );
                }

                // 1b. T=2..4 compile-time specialized direct AND XT_h16 GEMV
                if (2..=4).contains(&batch) {
                    // Direct `t{batch}`
                    {
                        let cb = ctx.new_command_buffer();
                        let enc = MetalContext::new_concurrent_encoder(&cb);
                        let pso = ctx.pipeline(&format!("iq_{prefix}_gemv_t{batch}")).unwrap();
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &bufs,
                            &[(4, bytemuck::bytes_of(&p))],
                            (m.div_ceil(t24_rows), 1, 1),
                            (t24_tgs, 1, 1),
                        );
                        enc.endEncoding();
                        cb.commit();
                        cb.waitUntilCompleted();
                        assert!(cb.error().is_none());
                        let (rl2_b, rl2_f) = bf16_parity(y_buf.as_slice::<u16>(batch * m), &ref_y);
                        assert!(
                            rl2_b < 1e-3 && rl2_f < 3e-3,
                            "iq_{prefix}_gemv_t{batch} rel_l2_bf16={rl2_b:.6} rel_l2_f32={rl2_f:.6}"
                        );
                    }
                    // Pre-transposed `XT_h16` `t{batch}_xt`
                    {
                        let cb = ctx.new_command_buffer();
                        let enc = MetalContext::new_concurrent_encoder(&cb);
                        let pso_xt = ctx.pipeline(&format!("iq_transpose_x{batch}")).unwrap();
                        let k_u32 = n as u32;
                        MetalContext::dispatch_1d(
                            &enc,
                            pso_xt,
                            &[(x_buf.raw(), 0), (xt_buf.raw(), 0)],
                            &[(2, bytemuck::bytes_of(&k_u32))],
                            (n.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::barrier_all(&enc);
                        let pso = ctx
                            .pipeline(&format!("iq_{prefix}_gemv_t{batch}_xt"))
                            .unwrap();
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &[
                                (xt_buf.raw(), 0),
                                (w_buf.raw(), 0),
                                (y_buf.raw(), 0),
                                (iq_tables.raw(), 0),
                            ],
                            &[(4, bytemuck::bytes_of(&p))],
                            (m.div_ceil(t24_rows), 1, 1),
                            (t24_tgs, 1, 1),
                        );
                        enc.endEncoding();
                        cb.commit();
                        cb.waitUntilCompleted();
                        assert!(cb.error().is_none());
                        let (rl2_b, rl2_f) = bf16_parity(y_buf.as_slice::<u16>(batch * m), &ref_y);
                        assert!(
                            rl2_b < 1e-3 && rl2_f < 3e-3,
                            "iq_{prefix}_gemv_t{batch}_xt rel_l2_bf16={rl2_b:.6} rel_l2_f32={rl2_f:.6}"
                        );
                    }
                }

                // 2. Small-batch hybrid 1-SG/4-SG MMA GEMV (tested for B=1, 4, 8, 16)
                if matches!(batch, 1 | 4 | 8 | 16) {
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_concurrent_encoder(&cb);
                    let pso = ctx.pipeline(&format!("iq_{prefix}_gemv_smallb")).unwrap();
                    MetalContext::dispatch_1d(
                        &enc,
                        pso,
                        &bufs,
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(sb_rows), 1, 1),
                        (sb_tgs, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    assert!(cb.error().is_none());
                    let (rl2_b, rl2_f) = bf16_parity(y_buf.as_slice::<u16>(batch * m), &ref_y);
                    assert!(
                        rl2_b < 2e-3 && rl2_f < 3e-3,
                        "iq_{prefix}_gemv_smallb B={batch} rel_l2_bf16={rl2_b:.6} rel_l2_f32={rl2_f:.6}"
                    );
                }

                // 3. Prefill MMA GEMM (tested for B=64)
                if batch == 64 {
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_concurrent_encoder(&cb);
                    let pso = ctx.pipeline(&format!("iq_{prefix}_gemm_prefill")).unwrap();
                    MetalContext::dispatch_2d(
                        &enc,
                        pso,
                        &bufs,
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), batch.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    assert!(cb.error().is_none());
                    let (rl2_b, rl2_f) = bf16_parity(y_buf.as_slice::<u16>(batch * m), &ref_y);
                    assert!(
                        rl2_b < 2e-3 && rl2_f < 3e-3,
                        "iq_{prefix}_gemm_prefill B={batch} rel_l2_bf16={rl2_b:.6} rel_l2_f32={rl2_f:.6}"
                    );
                }

                // 4. LM Head (pure FP32 + fused logit_scale & softcap) for B=1, 2, 3, 4, 8, 16
                if batch <= 16 {
                    let l_scale = 0.196_116_135f32;
                    let softcap = 20.0f32;
                    let logits_buf = MtlBuffer::alloc(&ctx.device, batch * m * 4).unwrap();
                    let lp = Q4kGemvParams {
                        m: m as u32,
                        n: n as u32,
                        b: batch as u32,
                        out_f32: 1,
                        logit_scale: l_scale,
                        softcap,
                        pad0: 0,
                        pad1: 0,
                    };
                    let lbufs = [
                        (x_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (logits_buf.raw(), 0),
                        (iq_tables.raw(), 0),
                    ];
                    let check_logits = |label: &str, got: &[f32], tol: f64| {
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for (&g, &r_raw) in got.iter().zip(ref_y.iter()) {
                            let r = apply_post(r_raw, l_scale, softcap);
                            let d = (g as f64) - (r as f64);
                            num += d * d;
                            den += (r as f64) * (r as f64);
                        }
                        let rl2 = (num / den.max(1e-12)).sqrt();
                        assert!(rl2 < tol, "{label} B={batch} rel_l2={rl2:.6} >= {tol}");
                    };

                    if batch == 1 {
                        let cb = ctx.new_command_buffer();
                        let enc = MetalContext::new_concurrent_encoder(&cb);
                        let pso = ctx.pipeline(&format!("iq_{prefix}_lm_head_t1")).unwrap();
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &lbufs,
                            &[(4, bytemuck::bytes_of(&lp))],
                            (m.div_ceil(t1_rows), 1, 1),
                            (t1_tgs, 1, 1),
                        );
                        enc.endEncoding();
                        cb.commit();
                        cb.waitUntilCompleted();
                        assert!(cb.error().is_none());
                        check_logits(
                            &format!("iq_{prefix}_lm_head_t1"),
                            logits_buf.as_slice::<f32>(m),
                            1e-4,
                        );
                    } else if (2..=4).contains(&batch) {
                        // Direct `lm_head_t{batch}`
                        let cb = ctx.new_command_buffer();
                        let enc = MetalContext::new_concurrent_encoder(&cb);
                        let pso = ctx
                            .pipeline(&format!("iq_{prefix}_lm_head_t{batch}"))
                            .unwrap();
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &lbufs,
                            &[(4, bytemuck::bytes_of(&lp))],
                            (m.div_ceil(t24_rows), 1, 1),
                            (t24_tgs, 1, 1),
                        );
                        enc.endEncoding();
                        cb.commit();
                        cb.waitUntilCompleted();
                        assert!(cb.error().is_none());
                        check_logits(
                            &format!("iq_{prefix}_lm_head_t{batch}"),
                            logits_buf.as_slice::<f32>(batch * m),
                            1e-4,
                        );

                        // Pre-transposed `lm_head_t{batch}_xt`
                        let cb_xt = ctx.new_command_buffer();
                        let enc_xt = MetalContext::new_concurrent_encoder(&cb_xt);
                        let pso_xt = ctx.pipeline(&format!("iq_transpose_x{batch}")).unwrap();
                        let k_u32 = n as u32;
                        MetalContext::dispatch_1d(
                            &enc_xt,
                            pso_xt,
                            &[(x_buf.raw(), 0), (xt_buf.raw(), 0)],
                            &[(2, bytemuck::bytes_of(&k_u32))],
                            (n.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::barrier_all(&enc_xt);
                        let pso_lm = ctx
                            .pipeline(&format!("iq_{prefix}_lm_head_t{batch}_xt"))
                            .unwrap();
                        MetalContext::dispatch_1d(
                            &enc_xt,
                            pso_lm,
                            &[
                                (xt_buf.raw(), 0),
                                (w_buf.raw(), 0),
                                (logits_buf.raw(), 0),
                                (iq_tables.raw(), 0),
                            ],
                            &[(4, bytemuck::bytes_of(&lp))],
                            (m.div_ceil(t24_rows), 1, 1),
                            (t24_tgs, 1, 1),
                        );
                        enc_xt.endEncoding();
                        cb_xt.commit();
                        cb_xt.waitUntilCompleted();
                        assert!(cb_xt.error().is_none());
                        check_logits(
                            &format!("iq_{prefix}_lm_head_t{batch}_xt"),
                            logits_buf.as_slice::<f32>(batch * m),
                            5e-4,
                        );
                    } else {
                        let cb = ctx.new_command_buffer();
                        let enc = MetalContext::new_concurrent_encoder(&cb);
                        let pso = ctx.pipeline(&format!("iq_{prefix}_lm_head_batch")).unwrap();
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &lbufs,
                            &[(4, bytemuck::bytes_of(&lp))],
                            (m.div_ceil(sb_rows), 1, 1),
                            (sb_tgs, 1, 1),
                        );
                        enc.endEncoding();
                        cb.commit();
                        cb.waitUntilCompleted();
                        assert!(cb.error().is_none());
                        check_logits(
                            &format!("iq_{prefix}_lm_head_batch"),
                            logits_buf.as_slice::<f32>(batch * m),
                            1e-3,
                        );
                    }
                }

                // 5. LM Head Shortlist (16-row tiles including partial tail tile 5 -> rows 80..83 valid, 83..96 -INF)
                if batch == 4 || batch == 16 {
                    let tile_ids: [u32; 3] = [0, 3, 5];
                    let out_rows = tile_ids.len() * 16;
                    let tids_buf = MtlBuffer::from_slice(&ctx.device, &tile_ids).unwrap();
                    let sl_out = MtlBuffer::alloc(&ctx.device, batch * out_rows * 4).unwrap();
                    let sl_p = Q4kShortlistParams {
                        b: batch as u32,
                        n: n as u32,
                        m_active: tile_ids.len() as u32,
                        valid_vocab: m as u32,
                        logit_scale: 0.196_116_135,
                        softcap: 20.0,
                        pad0: 0,
                        pad1: 0,
                    };
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_concurrent_encoder(&cb);
                    let pso = ctx
                        .pipeline(&format!("iq_{prefix}_lm_head_shortlist"))
                        .unwrap();
                    MetalContext::dispatch_1d(
                        &enc,
                        pso,
                        &[
                            (x_buf.raw(), 0),
                            (w_buf.raw(), 0),
                            (tids_buf.raw(), 0),
                            (sl_out.raw(), 0),
                            (iq_tables.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&sl_p))],
                        (out_rows.div_ceil(64), 1, 1),
                        (128, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    assert!(cb.error().is_none());

                    let got = sl_out.as_slice::<f32>(batch * out_rows);
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for bi in 0..batch {
                        for (ti, &tid) in tile_ids.iter().enumerate() {
                            for off in 0..16usize {
                                let dst_r = ti * 16 + off;
                                let src_r = (tid as usize) * 16 + off;
                                let g = got[bi * out_rows + dst_r];
                                if src_r >= m {
                                    assert!(
                                        g.is_infinite() && g.is_sign_negative(),
                                        "iq_{prefix}_lm_head_shortlist expected -INF at invalid row {src_r}, got {g}"
                                    );
                                } else {
                                    let r = apply_post(
                                        ref_y[bi * m + src_r],
                                        sl_p.logit_scale,
                                        sl_p.softcap,
                                    );
                                    let d = (g as f64) - (r as f64);
                                    num += d * d;
                                    den += (r as f64) * (r as f64);
                                }
                            }
                        }
                    }
                    let rl2 = (num / den.max(1e-12)).sqrt();
                    assert!(
                        rl2 < 1e-3,
                        "iq_{prefix}_lm_head_shortlist B={batch} rel_l2={rl2:.6} >= 1e-3"
                    );
                }
            }
        }
    }

    #[test]
    fn glimmer_dflash_bf16_matmul_direct_l1_gpu_parity() {
        // 1. Verify runtime arch_gen >= 15 gating & shape alignment policy.
        assert_eq!(
            GlimmerDFlashDrafter::dflash_bf16_matmul_kernel_name(13, 16, 208, 6656),
            "glimmer_dflash_bf16_matmul_mma"
        );
        assert_eq!(
            GlimmerDFlashDrafter::dflash_bf16_matmul_kernel_name(14, 16, 256, 6656),
            "glimmer_dflash_bf16_matmul_mma"
        );
        assert_eq!(
            GlimmerDFlashDrafter::dflash_bf16_matmul_kernel_name(15, 16, 208, 6656),
            "glimmer_dflash_bf16_matmul_mma_direct_l1"
        );
        assert_eq!(
            GlimmerDFlashDrafter::dflash_bf16_matmul_kernel_name(16, 8, 256, 1024),
            "glimmer_dflash_bf16_matmul_mma_direct_l1"
        );
        // Non-L2-resident M > 4096 or unaligned B/M/K fall back to TG-staged MMA.
        assert_eq!(
            GlimmerDFlashDrafter::dflash_bf16_matmul_kernel_name(16, 16, 4112, 1024),
            "glimmer_dflash_bf16_matmul_mma"
        );
        assert_eq!(
            GlimmerDFlashDrafter::dflash_bf16_matmul_kernel_name(16, 7, 256, 6656),
            "glimmer_dflash_bf16_matmul_mma"
        );

        // 2. Directly run BOTH pipelines on GPU (including M1 Pro!) and verify numerical parity.
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let src = include_str!("../shaders/glimmer.metal");
        ctx.compile_library(&[("glimmer.metal", src)], None)
            .expect("compile glimmer.metal");
        let pso_tg = ctx
            .pipeline("glimmer_dflash_bf16_matmul_mma")
            .expect("glimmer_dflash_bf16_matmul_mma");
        let pso_l1 = ctx
            .pipeline("glimmer_dflash_bf16_matmul_mma_direct_l1")
            .expect("glimmer_dflash_bf16_matmul_mma_direct_l1");

        let mut rng = 0xD1F1_A540_2026_1228u64;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*s >> 33) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        };

        let to_bf16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits.wrapping_add(0x7FFF + lsb).wrapping_shr(16) as u16
        };

        for &(b, m, k) in &[(8usize, 208usize, 6656usize), (16, 256, 6656), (16, 256, 1024)] {
            let mut x_bf16 = vec![0u16; b * k];
            let mut w_bf16 = vec![0u16; m * k];
            for v in &mut x_bf16 {
                *v = to_bf16(next_f32(&mut rng) * 0.5);
            }
            for v in &mut w_bf16 {
                *v = to_bf16(next_f32(&mut rng) * 0.1);
            }

            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
            let w_buf = MtlBuffer::from_slice(&ctx.device, &w_bf16).unwrap();
            let y_tg = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let y_l1 = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();

            let p = GlimmerBf16MatmulParams {
                b: b as u32,
                m: m as u32,
                k: k as u32,
                pad: 0,
            };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_tg,
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_tg.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), b.div_ceil(16), 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_l1,
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_l1.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), b.div_ceil(16), 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            let out_tg = y_tg.as_slice::<u16>(b * m);
            let out_l1 = y_l1.as_slice::<u16>(b * m);
            let mut max_diff = 0.0f32;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&a, &c) in out_tg.iter().zip(out_l1.iter()) {
                let fa = bf16_to_f32(a);
                let fc = bf16_to_f32(c);
                assert!(fc.is_finite(), "NaN/Inf in direct_l1 output for B={b}, M={m}, K={k}");
                let d = (fa - fc).abs();
                if d > max_diff {
                    max_diff = d;
                }
                num += ((fa - fc) as f64).powi(2);
                den += (fa as f64).powi(2);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            assert!(
                rel_l2 < 5e-3 && max_diff < 5e-2,
                "direct_l1 parity failed for B={b}, M={m}, K={k}: rel_l2={rel_l2:.3e}, max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn skip_final_untapped_layer_post_kv_gating_and_zero_ulp_parity() {
        // 1. Exhaustive gating logic checks (`#11820`)
        let n_layers = 52usize;
        for l in 0..51 {
            assert!(!can_skip_final_layer_post_kv(
                l,
                n_layers,
                LogitsMode::None,
                false,
                &GLIMMER_DEFAULT_TAP_LAYERS,
                false,
            ));
        }
        assert!(!can_skip_final_layer_post_kv(
            51,
            n_layers,
            LogitsMode::LastTokenOnly,
            false,
            &GLIMMER_DEFAULT_TAP_LAYERS,
            false,
        ));
        assert!(!can_skip_final_layer_post_kv(
            51,
            n_layers,
            LogitsMode::AllTokens,
            false,
            &GLIMMER_DEFAULT_TAP_LAYERS,
            false,
        ));
        // Default taps [2, 14, 26, 38, 50] with tap_after=false never tap layer 51
        assert!(can_skip_final_layer_post_kv(
            51,
            n_layers,
            LogitsMode::None,
            false,
            &GLIMMER_DEFAULT_TAP_LAYERS,
            false,
        ));
        assert!(can_skip_final_layer_post_kv(
            51,
            n_layers,
            LogitsMode::None,
            true,
            &GLIMMER_DEFAULT_TAP_LAYERS,
            false,
        ));
        // Custom tap_after=true tapping layer 51 must disable skip when tap_out is active
        let custom_taps = [2, 14, 26, 38, 51];
        assert!(!can_skip_final_layer_post_kv(
            51,
            n_layers,
            LogitsMode::None,
            true,
            &custom_taps,
            true,
        ));
        assert!(can_skip_final_layer_post_kv(
            51,
            n_layers,
            LogitsMode::None,
            false,
            &custom_taps,
            true,
        ));

        // 2. GPU 0-ULP parity: 2-chunk prefill (chunk 0 LogitsMode::None, chunk 1 LogitsMode::LastTokenOnly)
        //    Verify KV cache and chunk-1 attention output are bit-for-bit identical whether chunk 0
        //    executes full layer 51 post-KV work or skips it after writing K/V.
        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");
        let pso_qk = ctx.pipeline("glimmer_qk_norm_rope_kv_write").unwrap();
        let pso_attn = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let k_cap = 64usize;
        let t0 = 4usize;
        let t1 = 2usize;
        let mut rng = Rng64::new(0x1182_0001_CAFE_BABEu64);
        let mut rand_bf16 = |n: usize| -> Vec<u16> {
            (0..n)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.5))
                .collect()
        };
        let q0_data = rand_bf16(t0 * n_q * d);
        let q0_stale = rand_bf16(t0 * n_q * d);
        let k0_data = rand_bf16(t0 * n_kv * d);
        let v0_data = rand_bf16(t0 * n_kv * d);
        let g0_data = rand_bf16(t0 * n_q * d);
        let q1_data = rand_bf16(t1 * n_q * d);
        let k1_data = rand_bf16(t1 * n_kv * d);
        let v1_data = rand_bf16(t1 * n_kv * d);
        let g1_data = rand_bf16(t1 * n_q * d);
        let q_norm: Vec<f32> = (0..d).map(|i| 0.8 + 0.002 * i as f32).collect();
        let k_norm: Vec<f32> = (0..d).map(|i| 1.1 - 0.002 * i as f32).collect();

        let q_norm_buf = MtlBuffer::from_slice(&ctx.device, &q_norm).unwrap();
        let k_norm_buf = MtlBuffer::from_slice(&ctx.device, &k_norm).unwrap();

        let run_path = |skip_chunk0_post_kv: bool| -> (Vec<i8>, Vec<u16>, Vec<i8>, Vec<u16>, Vec<u16>) {
            let k_q = MtlBuffer::alloc(&ctx.device, n_kv * k_cap * d).unwrap();
            let k_s = MtlBuffer::alloc(&ctx.device, n_kv * k_cap * 4 * 2).unwrap();
            let v_q = MtlBuffer::alloc(&ctx.device, n_kv * k_cap * d).unwrap();
            let v_s = MtlBuffer::alloc(&ctx.device, n_kv * k_cap * 4 * 2).unwrap();
            k_q.as_mut_slice::<i8>(n_kv * k_cap * d).fill(0);
            k_s.as_mut_slice::<u16>(n_kv * k_cap * 4).fill(0);
            v_q.as_mut_slice::<i8>(n_kv * k_cap * d).fill(0);
            v_s.as_mut_slice::<u16>(n_kv * k_cap * 4).fill(0);

            let q0_buf = MtlBuffer::from_slice(
                &ctx.device,
                if skip_chunk0_post_kv { &q0_stale } else { &q0_data },
            )
            .unwrap();
            let k0_buf = MtlBuffer::from_slice(&ctx.device, &k0_data).unwrap();
            let v0_buf = MtlBuffer::from_slice(&ctx.device, &v0_data).unwrap();
            let g0_buf = MtlBuffer::from_slice(&ctx.device, &g0_data).unwrap();
            let o0_buf = MtlBuffer::alloc(&ctx.device, t0 * n_q * d * 2).unwrap();

            let q1_buf = MtlBuffer::from_slice(&ctx.device, &q1_data).unwrap();
            let k1_buf = MtlBuffer::from_slice(&ctx.device, &k1_data).unwrap();
            let v1_buf = MtlBuffer::from_slice(&ctx.device, &v1_data).unwrap();
            let g1_buf = MtlBuffer::from_slice(&ctx.device, &g1_data).unwrap();
            let o1_buf = MtlBuffer::alloc(&ctx.device, t1 * n_q * d * 2).unwrap();

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);

            let qk0_p = GlimmerQkRopeKvParams {
                t: t0 as u32,
                pos0: 0,
                k_cap: k_cap as u32,
                window: 0,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                q_row_stride: (n_q * d) as u32,
                k_row_stride: (n_kv * d) as u32,
                v_row_stride: (n_kv * d) as u32,
                rope_mode: 0,
                eps: 1e-5,
                neg_log2_step: -0.29580576,
                tree_depths: [0; 4],
                is_tree: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_qk,
                &[
                    (q0_buf.raw(), 0),
                    (k0_buf.raw(), 0),
                    (v0_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q0_buf.raw(), 0),
                    (k_q.raw(), 0),
                    (k_s.raw(), 0),
                    (v_q.raw(), 0),
                    (v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk0_p))],
                (n_q + 2 * n_kv, t0, 1),
                (32, 1, 1),
            );
            if !skip_chunk0_post_kv {
                let attn0_p = GlimmerGqaAttnParams {
                    t: t0 as u32,
                    pos0: 0,
                    k_cap: k_cap as u32,
                    window: 0,
                    num_q_heads: n_q as u32,
                    num_kv_heads: n_kv as u32,
                    splits: 1,
                    has_gate: 1,
                    scale: 1.0 / (d as f32).sqrt(),
                    is_tree: 0,
                    pad1: 0,
                    pad2: 0,
                    tree_depths: [0; 4],
                    tree_anc_mask: [0; 8],
                };
                MetalContext::dispatch_3d(
                    &enc,
                    pso_attn,
                    &[
                        (q0_buf.raw(), 0),
                        (k_q.raw(), 0),
                        (k_s.raw(), 0),
                        (v_q.raw(), 0),
                        (v_s.raw(), 0),
                        (g0_buf.raw(), 0),
                        (o0_buf.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&attn0_p))],
                    (1, n_kv, t0),
                    (32, 4, 1),
                );
            }

            let qk1_p = GlimmerQkRopeKvParams {
                t: t1 as u32,
                pos0: t0 as u32,
                ..qk0_p
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_qk,
                &[
                    (q1_buf.raw(), 0),
                    (k1_buf.raw(), 0),
                    (v1_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q1_buf.raw(), 0),
                    (k_q.raw(), 0),
                    (k_s.raw(), 0),
                    (v_q.raw(), 0),
                    (v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk1_p))],
                (n_q + 2 * n_kv, t1, 1),
                (32, 1, 1),
            );
            let attn1_p = GlimmerGqaAttnParams {
                t: t1 as u32,
                pos0: t0 as u32,
                k_cap: k_cap as u32,
                window: 0,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale: 1.0 / (d as f32).sqrt(),
                is_tree: 0,
                pad1: 0,
                pad2: 0,
                tree_depths: [0; 4],
                tree_anc_mask: [0; 8],
            };
            MetalContext::dispatch_3d(
                &enc,
                pso_attn,
                &[
                    (q1_buf.raw(), 0),
                    (k_q.raw(), 0),
                    (k_s.raw(), 0),
                    (v_q.raw(), 0),
                    (v_s.raw(), 0),
                    (g1_buf.raw(), 0),
                    (o1_buf.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn1_p))],
                (1, n_kv, t1),
                (32, 4, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            (
                k_q.as_slice::<i8>(n_kv * k_cap * d).to_vec(),
                k_s.as_slice::<u16>(n_kv * k_cap * 4).to_vec(),
                v_q.as_slice::<i8>(n_kv * k_cap * d).to_vec(),
                v_s.as_slice::<u16>(n_kv * k_cap * 4).to_vec(),
                o1_buf.as_slice::<u16>(t1 * n_q * d).to_vec(),
            )
        };

        let (kq_full, ks_full, vq_full, vs_full, o1_full) = run_path(false);
        let (kq_skip, ks_skip, vq_skip, vs_skip, o1_skip) = run_path(true);
        assert_eq!(kq_full, kq_skip, "K_q mismatch (must be 0-ULP exact)");
        assert_eq!(ks_full, ks_skip, "K_s mismatch (must be 0-ULP exact)");
        assert_eq!(vq_full, vq_skip, "V_q mismatch (must be 0-ULP exact)");
        assert_eq!(vs_full, vs_skip, "V_s mismatch (must be 0-ULP exact)");
        assert_eq!(o1_full, o1_skip, "Chunk-1 output mismatch (must be 0-ULP exact)");
    }

    #[test]
    fn glimmer_gqa_attn_gated_1pass_gpu_parity_swa_and_full() {
        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let pso_1pass = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();
        let pso_p1 = ctx.pipeline("glimmer_gqa_attn_gated_p1").unwrap();
        let pso_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut rng = Rng64::new(0x1181_9001_DEAD_BEEFu64);

        // Cover SWA (T=1, T=8 w/ circular wrap), Full (T=4), and Full tree-verify (T=6)
        let cases: &[(usize, usize, usize, u32, bool)] = &[
            (1, 640, 2560, 2048, false),
            (8, 2200, 2560, 2048, false),
            (4, 1024, 4096, 0, false),
            (6, 700, 4096, 0, true),
        ];

        for &(t_len, pos0, k_cap, window, is_tree) in cases {
            let eff_keys = if window > 0 {
                (pos0 + t_len).min(window as usize)
            } else {
                pos0 + t_len
            };
            let splits = choose_glimmer_attn_splits(t_len, eff_keys).max(2);

            let q_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.4))
                .collect();
            let g_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.5))
                .collect();
            let k_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|_| ((rng.next_u64() % 251) as i32 - 125) as i8)
                .collect();
            let v_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|_| ((rng.next_u64() % 251) as i32 - 125) as i8)
                .collect();
            let k_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.015).to_bits())
                .collect();
            let v_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.015).to_bits())
                .collect();

            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_bf16).unwrap();
            let kq_buf = MtlBuffer::from_slice(&ctx.device, &k_q).unwrap();
            let ks_buf = MtlBuffer::from_slice(&ctx.device, &k_s).unwrap();
            let vq_buf = MtlBuffer::from_slice(&ctx.device, &v_q).unwrap();
            let vs_buf = MtlBuffer::from_slice(&ctx.device, &v_s).unwrap();

            let out_1pass = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_split = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();

            let (is_tree_u32, tree_depths, tree_anc_mask) = if is_tree {
                let spec = GlimmerTreeSpec::from_parents_and_depths(
                    &[-1, 0, 1, 0, 3, 2],
                    &[0, 1, 2, 1, 2, 3],
                );
                (1u32, spec.tree_depths, spec.tree_anc_mask)
            } else {
                (0u32, [0u32; 4], [0u32; 8])
            };

            let p_1pass = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: k_cap as u32,
                window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: is_tree_u32,
                pad1: 0,
                pad2: 0,
                tree_depths,
                tree_anc_mask,
            };
            let p_split = GlimmerGqaAttnParams { splits, ..p_1pass };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_1pass,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_1pass.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&p_1pass))],
                (1, n_kv, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_p1,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_split.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&p_split))],
                (1, n_kv, t_len * splits as usize),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_p2,
                &[
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_split.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&p_split))],
                (1, n_q, t_len),
                (32, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            let a = out_1pass.as_slice::<u16>(t_len * n_q * d);
            let b = out_split.as_slice::<u16>(t_len * n_q * d);
            let mut max_diff = 0.0f32;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&ua, &ub) in a.iter().zip(b.iter()) {
                let fa = bf16_to_f32(ua);
                let fb = bf16_to_f32(ub);
                assert!(fa.is_finite(), "NaN/Inf in 1pass output");
                let diff = (fa - fb).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                num += ((fa - fb) as f64).powi(2);
                den += (fb as f64).powi(2);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            assert!(
                rel_l2 < 1e-3 && max_diff < 1e-2,
                "1pass vs p1+p2 parity failed for T={t_len}, pos0={pos0}, w={window}, tree={is_tree}: rel_l2={rel_l2:.3e}, max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn glimmer_tq4_kv_memory_and_attention_parity() {
        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();

        // 1. Verify exact 2.0x KV buffer size reduction vs Q8 (SWA, Full, and full 52-layer model @ 4K)
        let swa_q8 = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            true,
            GLIMMER_DEFAULT_SLIDING_WINDOW,
            GLIMMER_DEFAULT_MAX_SEQ,
            GlimmerKvQuant::Q8,
        )
        .unwrap();
        let swa_tq4 = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            true,
            GLIMMER_DEFAULT_SLIDING_WINDOW,
            GLIMMER_DEFAULT_MAX_SEQ,
            GlimmerKvQuant::Tq4,
        )
        .unwrap();
        let full_q8 = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            false,
            GLIMMER_DEFAULT_SLIDING_WINDOW,
            GLIMMER_DEFAULT_MAX_SEQ,
            GlimmerKvQuant::Q8,
        )
        .unwrap();
        let full_tq4 = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            false,
            GLIMMER_DEFAULT_SLIDING_WINDOW,
            GLIMMER_DEFAULT_MAX_SEQ,
            GlimmerKvQuant::Tq4,
        )
        .unwrap();
        assert_eq!(swa_q8.resident_bytes(), swa_tq4.resident_bytes() * 2);
        assert_eq!(full_q8.resident_bytes(), full_tq4.resident_bytes() * 2);
        let total_q8_4k = 39 * swa_q8.resident_bytes() + 13 * full_q8.resident_bytes();
        let total_tq4_4k = 39 * swa_tq4.resident_bytes() + 13 * full_tq4.resident_bytes();
        assert_eq!(total_q8_4k, total_tq4_4k * 2);
        assert!(
            (total_tq4_4k as f64 / (1024.0 * 1024.0) - 39.71).abs() < 0.1,
            "unexpected 4K TQ4 KV size: {:.2} MB",
            total_tq4_4k as f64 / (1024.0 * 1024.0)
        );

        // 2. Verify TQ4 vs Q8 attention parity (cosine similarity >= 0.990) on SWA & Full layers,
        //    T=1 and T=4, plus Split-K `tq4_p1 + p2` exact parity with `tq4_1pass`!
        let pso_qk_q8 = ctx.pipeline("glimmer_qk_norm_rope_kv_write").unwrap();
        let pso_qk_tq4 = ctx.pipeline("glimmer_qk_norm_rope_kv_write_tq4").unwrap();
        let pso_attn_q8 = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();
        let pso_attn_tq4 = ctx.pipeline("glimmer_gqa_attn_gated_tq4_1pass").unwrap();
        let pso_attn_tq4_p1 = ctx.pipeline("glimmer_gqa_attn_gated_tq4_p1").unwrap();
        let pso_attn_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();

        let mut rng = Rng64::new(0x7040_2026_CAFE_1234u64);
        let q_norm: Vec<f32> = (0..d).map(|i| 0.85 + 0.002 * i as f32).collect();
        let k_norm: Vec<f32> = (0..d).map(|i| 1.05 - 0.002 * i as f32).collect();
        let q_norm_buf = MtlBuffer::from_slice(&ctx.device, &q_norm).unwrap();
        let k_norm_buf = MtlBuffer::from_slice(&ctx.device, &k_norm).unwrap();

        // Cover SWA (window=2048, NORM RoPE) and Full (window=0, NoPE), for T=1 and T=4
        let cases: &[(usize, usize, usize, u32, u32)] = &[
            (1, 256, 2560, 2048, 1), // SWA T=1
            (4, 256, 2560, 2048, 1), // SWA T=4
            (1, 320, 4096, 0, 0),    // Full T=1
            (4, 320, 4096, 0, 0),    // Full T=4
        ];

        for &(t_len, pos0, k_cap, window, rope_mode) in cases {
            let total_t = pos0 + t_len;
            // Realistic structured activations (mix of smooth + random components)
            let mut rand_bf16 = |n: usize, amp: f32| -> Vec<u16> {
                (0..n)
                    .map(|i| {
                        let base = ((i as f32) * 0.017).sin() * 0.15;
                        f32_to_bf16_rne(base + (rng.next_f32() * 2.0 - 1.0) * amp)
                    })
                    .collect()
            };
            let q_all = rand_bf16(total_t * n_q * d, 0.5);
            let k_all = rand_bf16(total_t * n_kv * d, 0.5);
            let v_all = rand_bf16(total_t * n_kv * d, 0.5);
            let g_cur = rand_bf16(t_len * n_q * d, 1.2);

            let q_in_q8 = MtlBuffer::from_slice(&ctx.device, &q_all).unwrap();
            let q_in_tq4 = MtlBuffer::from_slice(&ctx.device, &q_all).unwrap();
            let k_in_buf = MtlBuffer::from_slice(&ctx.device, &k_all).unwrap();
            let v_in_buf = MtlBuffer::from_slice(&ctx.device, &v_all).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_cur).unwrap();

            let kv_q8 = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                window > 0,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                k_cap,
                GlimmerKvQuant::Q8,
            )
            .unwrap();
            let kv_tq4 = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                window > 0,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                k_cap,
                GlimmerKvQuant::Tq4,
            )
            .unwrap();

            let out_q8 = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_tq4_1p = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_tq4_sp = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let splits = 4u32;
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();

            let qk_p = GlimmerQkRopeKvParams {
                t: total_t as u32,
                pos0: 0,
                k_cap: kv_q8.k_cap as u32,
                window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                q_row_stride: (n_q * d) as u32,
                k_row_stride: (n_kv * d) as u32,
                v_row_stride: (n_kv * d) as u32,
                rope_mode,
                eps: GLIMMER_DEFAULT_RMS_EPS,
                neg_log2_step: -0.29580576,
                tree_depths: [0; 4],
                is_tree: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };

            let attn_p = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: kv_q8.k_cap as u32,
                window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: 0,
                pad1: 0,
                pad2: 0,
                tree_depths: [0; 4],
                tree_anc_mask: [0; 8],
            };
            let attn_sp_p = GlimmerGqaAttnParams { splits, ..attn_p };
            let q_cur_byte_off = pos0 * n_q * d * 2;

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);

            // Populate Q8 and TQ4 KV caches from identical BF16 Q/K/V inputs
            MetalContext::dispatch_2d(
                &enc,
                pso_qk_q8,
                &[
                    (q_in_q8.raw(), 0),
                    (k_in_buf.raw(), 0),
                    (v_in_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q_in_q8.raw(), 0),
                    (kv_q8.k_q.raw(), 0),
                    (kv_q8.k_s.raw(), 0),
                    (kv_q8.v_q.raw(), 0),
                    (kv_q8.v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk_p))],
                (n_q + 2 * n_kv, total_t, 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_qk_tq4,
                &[
                    (q_in_tq4.raw(), 0),
                    (k_in_buf.raw(), 0),
                    (v_in_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q_in_tq4.raw(), 0),
                    (kv_tq4.k_q.raw(), 0),
                    (kv_tq4.k_s.raw(), 0),
                    (kv_tq4.v_q.raw(), 0),
                    (kv_tq4.v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk_p))],
                (n_q + 2 * n_kv, total_t, 1),
                (32, 1, 1),
            );

            // Q8 1-pass attention
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_q8,
                &[
                    (q_in_q8.raw(), q_cur_byte_off),
                    (kv_q8.k_q.raw(), 0),
                    (kv_q8.k_s.raw(), 0),
                    (kv_q8.v_q.raw(), 0),
                    (kv_q8.v_s.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_q8.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn_p))],
                (1, n_kv, t_len),
                (32, 4, 1),
            );
            // TQ4 1-pass attention
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_tq4,
                &[
                    (q_in_tq4.raw(), q_cur_byte_off),
                    (kv_tq4.k_q.raw(), 0),
                    (kv_tq4.k_s.raw(), 0),
                    (kv_tq4.v_q.raw(), 0),
                    (kv_tq4.v_s.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_tq4_1p.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn_p))],
                (1, n_kv, t_len),
                (32, 8, 1),
            );
            // TQ4 Split-K p1 + existing p2 merge
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_tq4_p1,
                &[
                    (q_in_tq4.raw(), q_cur_byte_off),
                    (kv_tq4.k_q.raw(), 0),
                    (kv_tq4.k_s.raw(), 0),
                    (kv_tq4.v_q.raw(), 0),
                    (kv_tq4.v_s.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_tq4_sp.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&attn_sp_p))],
                (1, n_kv, t_len * splits as usize),
                (32, 8, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_p2,
                &[
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_tq4_sp.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&attn_sp_p))],
                (1, n_q, t_len),
                (32, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            let o_q8 = out_q8.as_slice::<u16>(t_len * n_q * d);
            let o_1p = out_tq4_1p.as_slice::<u16>(t_len * n_q * d);
            let o_sp = out_tq4_sp.as_slice::<u16>(t_len * n_q * d);

            let cosine = |a: &[u16], b: &[u16]| -> f64 {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&ua, &ub) in a.iter().zip(b.iter()) {
                    let fa = bf16_to_f32(ua) as f64;
                    let fb = bf16_to_f32(ub) as f64;
                    assert!(fa.is_finite() && fb.is_finite(), "NaN/Inf in TQ4 output");
                    dot += fa * fb;
                    na += fa * fa;
                    nb += fb * fb;
                }
                dot / (na.sqrt() * nb.sqrt()).max(1e-12)
            };

            let cos_1p = cosine(o_q8, o_1p);
            let cos_sp = cosine(o_q8, o_sp);
            let cos_1p_vs_sp = cosine(o_1p, o_sp);
            assert!(
                cos_1p >= 0.990,
                "TQ4 1pass vs Q8 cosine too low for T={t_len}, pos0={pos0}, w={window}: {cos_1p:.6}"
            );
            assert!(
                cos_sp >= 0.990,
                "TQ4 p1+p2 vs Q8 cosine too low for T={t_len}, pos0={pos0}, w={window}: {cos_sp:.6}"
            );
            assert!(
                cos_1p_vs_sp >= 0.9999,
                "TQ4 1pass vs TQ4 p1+p2 mismatch for T={t_len}, pos0={pos0}, w={window}: {cos_1p_vs_sp:.6}"
            );
        }
    }

    #[test]
    fn unified_tree_high_conf_unary_rescue_sam_merge_and_lossless_verify() {
        let s_total = GLIMMER_DFLASH_NUM_PROPOSALS;
        let k = GLIMMER_DFLASH_TOPK;
        let r = 4usize;

        // 1. High-confidence linear fast-path: early margins > 4.0 AND unary[0] == sel[0]
        //    -> pure depth-15 linear chain (16 nodes, zero fork overhead!).
        {
            let mut ids = vec![0u32; s_total * k];
            let mut logs = vec![-20.0f32; s_total * k];
            let mut hp = vec![f32_to_bf16_rne(0.0); s_total * r];
            for s in 0..s_total {
                for c in 0..k {
                    ids[s * k + c] = ((s + 1) * 100 + c) as u32;
                }
                logs[s * k + 0] = 6.0;
                logs[s * k + 1] = 1.0; // margin = 5.0 > 4.0
            }
            let (tree, _) = build_unified_draft_tree_from_rows(
                &mut ids,
                &mut logs,
                &mut hp,
                r,
                42,
                1.0,
                15,
                16,
                15,
                0.0,
                None,
                |_, dst| {
                    dst.fill(0);
                    Ok(())
                },
                |_, dst| {
                    dst.fill(0);
                    Ok(())
                },
                |_, _, _| Ok(()),
            )
            .unwrap();
            tree.validate_invariants().unwrap();
            assert_eq!(tree.len(), 16);
            assert!(tree.is_linear(), "high-confidence tree must be pure linear chain");
            assert_eq!(tree.depths[15], 15);
        }

        // 2. CandidateSelector divergence (unary[0] != sel[0]) + SAM suffix merge into ONE 16-node tree!
        //    Unary argmax at slot 0 is token 100 (logit 5.0), while bilinear selector boosts
        //    token 101 (logit 4.6 + dot 4.0 = 8.6 -> sel[0] = 101 != unary[0] = 100).
        {
            let mut ids = vec![0u32; s_total * k];
            let mut logs = vec![-20.0f32; s_total * k];
            let mut hp = vec![f32_to_bf16_rne(0.0); s_total * r];
            for s in 0..s_total {
                for c in 0..k {
                    ids[s * k + c] = ((s + 1) * 100 + c) as u32;
                }
                if s == 0 {
                    logs[s * k + 0] = 5.0; // unary[0] = 100
                    logs[s * k + 1] = 4.6; // sel[0] = 101 after bilinear boost
                    logs[s * k + 2] = 1.0;
                    hp[s * r] = f32_to_bf16_rne(2.0);
                } else {
                    logs[s * k + 0] = 5.5;
                    logs[s * k + 1] = 1.0;
                }
            }

            let sam_disjoint = [9001u32, 9002, 9003, 9004];
            let (tree, _) = build_unified_draft_tree_from_rows(
                &mut ids,
                &mut logs,
                &mut hp,
                r,
                42,
                1.0,
                15,
                16,
                15,
                0.0,
                Some(&sam_disjoint),
                |pid, dst| {
                    dst.fill(0);
                    if pid == 42 {
                        dst[0] = f32_to_bf16_rne(1.0);
                    }
                    Ok(())
                },
                |sid, dst| {
                    dst.fill(0);
                    if sid == 101 {
                        dst[0] = f32_to_bf16_rne(2.0); // dot = 1.0 * 2.0 * 2.0 = +4.0 -> sel[0] = 101
                    }
                    Ok(())
                },
                |_, _, _| Ok(()),
            )
            .unwrap();

            tree.validate_invariants().unwrap();
            assert_eq!(tree.len(), 16);
            assert!(!tree.is_linear());

            // Verify anc_mask matches exact ancestor bitmasks for every node
            let spec = tree.spec();
            for i in 0..tree.len() {
                let mask = (spec.tree_anc_mask[i >> 1] >> ((i & 1) * 16)) & 0xFFFF;
                let mut expected = 0u32;
                let mut cur = i as i32;
                while cur >= 0 {
                    expected |= 1u32 << (cur as u32);
                    cur = tree.parents[cur as usize];
                }
                assert_eq!(mask, expected, "anc_mask mismatch at node {i}");
            }

            // Root 0 must have ALL THREE branches: CandidateSelector primary (101),
            // Unary argmax rescue (100 + depth-2 continuation 200), AND SAM suffix (9001 -> 9002...)!
            let sel_node = tree.has_child(0, 101).expect("CandidateSelector primary 101 missing");
            let unary_node = tree.has_child(0, 100).expect("Unary rescue 100 missing under root");
            let unary_cont = tree
                .has_child(unary_node, 200)
                .expect("Unary rescue continuation 200 missing");
            let sam_n0 = tree.has_child(0, 9001).expect("SAM branch 9001 missing under root");
            let sam_n1 = tree.has_child(sam_n0, 9002).expect("SAM continuation 9002 missing");
            assert_ne!(sel_node, unary_node);
            assert_ne!(unary_node, sam_n0);

            // Lossless greedy verification recovers Unary Rescue branch!
            let mut target_u = vec![7777u32; tree.len()];
            target_u[0] = 100;
            target_u[unary_node] = 200;
            target_u[unary_cont] = 8888;
            let (em_u, wp_u) = glimmer_verify_tree_greedy(&tree.tokens, &tree.parents, &target_u);
            assert_eq!(em_u, vec![100, 200, 8888]);
            assert_eq!(wp_u, vec![0, unary_node as u8, unary_cont as u8]);

            // Lossless greedy verification recovers merged SAM branch!
            let mut target_s = vec![7777u32; tree.len()];
            target_s[0] = 9001;
            target_s[sam_n0] = 9002;
            target_s[sam_n1] = 7070;
            let (em_s, wp_s) = glimmer_verify_tree_greedy(&tree.tokens, &tree.parents, &target_s);
            assert_eq!(em_s, vec![9001, 9002, 7070]);
            assert_eq!(wp_s, vec![0, sam_n0 as u8, sam_n1 as u8]);

            // Lossless sampled (temp > 0) verification matches sequential target sampling bit-for-bit!
            let vocab = 128usize;
            // Remap tokens into 0..vocab for a compact sampled parity check
            let mut small_tree = tree.clone();
            for (i, t) in small_tree.tokens.iter_mut().enumerate() {
                *t = (i as u32 * 7 + 3) % (vocab as u32);
            }
            small_tree.validate_invariants().unwrap();
            let mut target_logits = vec![-5.0f32; small_tree.len() * vocab];
            for u in 0..small_tree.len() {
                let row = &mut target_logits[u * vocab..(u + 1) * vocab];
                for v in 0..vocab {
                    row[v] = ((u * 13 + v * 5) % 19) as f32 * 0.15 - 1.0;
                }
                // Put mass on children of `u` so multi-step sampled acceptance exercises branching!
                for c in (u + 1)..small_tree.len() {
                    if small_tree.parents[c] == u as i32 {
                        row[small_tree.tokens[c] as usize] = 3.2;
                    }
                }
            }
            let params = SamplingParams {
                temperature: 0.8,
                top_p: 0.95,
            };
            let mut rng_tree = Rng64::new(0xDEADBEEF_1234_5678);
            let mut rng_ref = Rng64::new(0xDEADBEEF_1234_5678);
            let (em_samp, wp_samp) = glimmer_verify_tree_speculative_exact(
                &small_tree.tokens,
                &small_tree.parents,
                &target_logits,
                vocab,
                vocab,
                params,
                &mut rng_tree,
            );
            // Sequential reference sampling on the exact same visited nodes & RNG stream must match 100%!
            for (step, &node) in wp_samp.iter().enumerate() {
                let u = node as usize;
                let ref_tok = sample_from_logits(
                    &target_logits[u * vocab..(u + 1) * vocab],
                    params,
                    &mut rng_ref,
                );
                assert_eq!(em_samp[step], ref_tok, "sampled parity mismatch at step {step}");
            }
        }

        // 3. SAM shared-prefix deduplication: SAM matches first 3 tokens of linear chain, diverges at 4th!
        {
            let mut ids = vec![0u32; s_total * k];
            let mut logs = vec![-20.0f32; s_total * k];
            let mut hp = vec![f32_to_bf16_rne(0.0); s_total * r];
            for s in 0..s_total {
                for c in 0..k {
                    ids[s * k + c] = ((s + 1) * 100 + c) as u32;
                }
                logs[s * k + 0] = 6.0;
                logs[s * k + 1] = 1.0;
            }
            let sam_shared = [100u32, 200, 300, 8001, 8002, 8003];
            let (tree, _) = build_unified_draft_tree_from_rows(
                &mut ids,
                &mut logs,
                &mut hp,
                r,
                42,
                1.0,
                15,
                16,
                15,
                0.0,
                Some(&sam_shared),
                |_, dst| {
                    dst.fill(0);
                    Ok(())
                },
                |_, dst| {
                    dst.fill(0);
                    Ok(())
                },
                |_, _, _| Ok(()),
            )
            .unwrap();
            tree.validate_invariants().unwrap();
            assert_eq!(tree.len(), 16);
            // Shared prefix 100 -> 200 -> 300 must appear ONCE (deduplicated!), with 8001 branching off node 300!
            let n1 = tree.has_child(0, 100).unwrap();
            let n2 = tree.has_child(n1, 200).unwrap();
            let n3 = tree.has_child(n2, 300).unwrap();
            let n4_df = tree.has_child(n3, 400).unwrap();
            let n4_sam = tree.has_child(n3, 8001).unwrap();
            let n5_sam = tree.has_child(n4_sam, 8002).unwrap();
            let n6_sam = tree.has_child(n5_sam, 8003).unwrap();
            assert_ne!(n4_df, n4_sam);
            assert_eq!(tree.depths[n6_sam], 6);
        }
    }

    #[test]
    fn fusespec_dp_budget_monotonicity_ewma_and_nan_safety() {
        let mut dp = GlimmerDpBudgetSelector::new(false);

        // 1. Live EWMA calibration from Ora-2.5bpw-like measurements
        dp.observe_latency(1, 128.0);
        assert!(dp.tier_seen[0]);
        assert!((dp.tier_ms[0] - 128.0).abs() < 1e-6);
        // Unmeasured tiers immediately rescale proportionally to first observation!
        assert!(dp.tier_ms[1] > dp.tier_ms[0]);
        assert!(dp.tier_ms[2] > dp.tier_ms[1]);
        assert!(dp.tier_ms[3] > dp.tier_ms[2]);

        // Second observation on tier 0 applies exact EWMA: 0.75 * 128.0 + 0.25 * 140.0 = 131.0
        dp.observe_latency(1, 140.0);
        assert!((dp.tier_ms[0] - 131.0).abs() < 1e-6);

        // Feed exact tier measurements for tiers 1, 2, 3
        dp.observe_latency(4, 300.0);
        dp.observe_latency(8, 405.0);
        dp.observe_latency(16, 480.0);
        for w in 1..16 {
            assert!(
                dp.latency_ms(w) <= dp.latency_ms(w + 1),
                "latency_ms must be monotonically non-decreasing: w={w}"
            );
        }

        // 2. Monotonicity across uniform confidence sweep 0.0 -> 1.0
        let mut prev_w = 1usize;
        for step in 0..=20 {
            let p = step as f32 * 0.05;
            let confs = [p; 15];
            let w = dp.select_width_chain(&confs, 16, 1.0);
            assert!(w >= 1 && w <= 16);
            assert!(
                w >= prev_w,
                "DP width must be monotone in confidence: p={p:.2}, w={w} < prev={prev_w}"
            );
            prev_w = w;
        }

        // 3. Tier selection: high confidence -> 16, medium-decay -> 8, short-decay -> 4, low -> 1
        assert_eq!(dp.select_width_chain(&[0.95; 15], 16, 1.0), 16);
        let med_confs = [
            0.92, 0.90, 0.88, 0.85, 0.80, 0.75, 0.70, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05,
            0.05,
        ];
        assert_eq!(dp.select_width_chain(&med_confs, 16, 1.0), 8);
        let short_confs = [
            0.92, 0.88, 0.85, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05,
            0.05,
        ];
        assert_eq!(dp.select_width_chain(&short_confs, 16, 1.0), 4);
        assert_eq!(dp.select_width_chain(&[0.15; 15], 16, 1.0), 1);

        // 4. Tree DP matches chain DP identically on a linear tree
        let mut linear_tree = GlimmerDraftTree {
            tokens: (0..16u32).collect(),
            parents: (-1..15i32).collect(),
            depths: (0..16u8).collect(),
            cum_probs: vec![1.0; 16],
            step_probs: vec![1.0; 16],
        };
        for i in 1..16 {
            linear_tree.step_probs[i] = med_confs[i - 1];
            linear_tree.cum_probs[i] = linear_tree.cum_probs[i - 1] * med_confs[i - 1];
        }
        assert_eq!(
            dp.select_width_tree(&linear_tree, 16, 1.0),
            dp.select_width_chain(&med_confs, 16, 1.0)
        );

        // 5. Zero-NaN edge cases
        let saved_tiers = dp.tier_ms;
        dp.observe_latency(1, f64::NAN);
        dp.observe_latency(4, f64::INFINITY);
        dp.observe_latency(8, -10.0);
        dp.observe_latency(16, 0.0);
        assert_eq!(dp.tier_ms, saved_tiers);

        let nasty = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 2.5];
        let w_nasty = dp.select_width_chain(&nasty, 16, f64::NAN);
        assert!(w_nasty >= 1 && w_nasty <= 6);
        assert_eq!(dp.select_width_chain(&[], 16, 1.0), 1);
        assert_eq!(dp.select_width_chain(&[0.99; 15], 0, 1.0), 1);
        assert_eq!(dp.select_width_chain(&[0.99; 15], 1, 1.0), 1);
    }

    #[test]
    fn dynamic_global_kv_growth_4k_to_8k_gpu_bit_exact_q8_and_tq4() {
        // 1. Verify doubling schedule & 32K RAM savings (both Q8 and TQ4)
        assert_eq!(GlimmerState::next_global_kv_cap(4096, 4097, 32768), 8192);
        assert_eq!(GlimmerState::next_global_kv_cap(8192, 8193, 32768), 16384);
        assert_eq!(GlimmerState::next_global_kv_cap(16384, 16385, 32768), 32768);
        assert_eq!(GlimmerState::next_global_kv_cap(16384, 20000, 24576), 24576);

        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();

        // Verify 52-layer KV RAM math at 32K: dynamic starts at 4096 (79.4 MB Q8 / 60.7 MB K8V4 / 39.7 MB TQ4)
        // vs static 32K (272.8 MB Q8 / 208.6 MB K8V4 / 136.4 MB TQ4), with SWA layers fixed at 2560!
        for quant in [GlimmerKvQuant::Q8, GlimmerKvQuant::K8V4, GlimmerKvQuant::Tq4] {
            let swa = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                true,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                4096,
                quant,
            )
            .unwrap();
            assert_eq!(swa.k_cap, GLIMMER_DEFAULT_SLIDING_WINDOW + GLIMMER_MAX_PREFILL_CHUNK);
            let global_4k = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                false,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                4096,
                quant,
            )
            .unwrap();
            let global_32k = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                false,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                32768,
                quant,
            )
            .unwrap();
            let mb_dyn = (39 * swa.resident_bytes() + 13 * global_4k.resident_bytes()) as f64
                / (1024.0 * 1024.0);
            let mb_static = (39 * swa.resident_bytes() + 13 * global_32k.resident_bytes()) as f64
                / (1024.0 * 1024.0);
            match quant {
                GlimmerKvQuant::Q8 => {
                    assert!((mb_dyn - 79.42).abs() < 0.2, "unexpected Q8 dyn KV: {mb_dyn:.2} MB");
                    assert!((mb_static - 272.8).abs() < 0.5, "unexpected Q8 static 32K KV: {mb_static:.2} MB");
                }
                GlimmerKvQuant::K8V4 => {
                    assert!((mb_dyn - 60.73).abs() < 0.2, "unexpected K8V4 dyn KV: {mb_dyn:.2} MB");
                    assert!((mb_static - 208.6).abs() < 0.5, "unexpected K8V4 static 32K KV: {mb_static:.2} MB");
                }
                GlimmerKvQuant::Tq4 => {
                    assert!((mb_dyn - 39.71).abs() < 0.2, "unexpected TQ4 dyn KV: {mb_dyn:.2} MB");
                    assert!((mb_static - 136.4).abs() < 0.5, "unexpected TQ4 static 32K KV: {mb_static:.2} MB");
                }
            }
        }

        // 2. Real GPU bit-exact parity test: 4096 -> 8192 dynamic growth vs static 8192
        //    for Q8, K8V4, and TQ4 KV modes!
        let pso_attn_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();
        let q_norm: Vec<f32> = (0..d).map(|i| 0.90 + 0.0015 * i as f32).collect();
        let k_norm: Vec<f32> = (0..d).map(|i| 1.05 - 0.0015 * i as f32).collect();
        let q_norm_buf = MtlBuffer::from_slice(&ctx.device, &q_norm).unwrap();
        let k_norm_buf = MtlBuffer::from_slice(&ctx.device, &k_norm).unwrap();

        let init_len = 4096usize;
        let extra_len = 16usize;
        let total_len = init_len + extra_len;
        let t_query = 4usize;

        let mut rng = Rng64::new(0xD00B_4096_8192_CAFEu64);
        let mut rand_bf16 = |n: usize, amp: f32| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    let base = ((i as f32) * 0.013).cos() * 0.12;
                    f32_to_bf16_rne(base + (rng.next_f32() * 2.0 - 1.0) * amp)
                })
                .collect()
        };
        let q_all = rand_bf16(total_len * n_q * d, 0.45);
        let k_all = rand_bf16(total_len * n_kv * d, 0.45);
        let v_all = rand_bf16(total_len * n_kv * d, 0.45);
        let g_cur = rand_bf16(t_query * n_q * d, 1.1);

        let k_in_buf = MtlBuffer::from_slice(&ctx.device, &k_all).unwrap();
        let v_in_buf = MtlBuffer::from_slice(&ctx.device, &v_all).unwrap();
        let g_buf = MtlBuffer::from_slice(&ctx.device, &g_cur).unwrap();

        for quant in [GlimmerKvQuant::Q8, GlimmerKvQuant::K8V4, GlimmerKvQuant::Tq4] {
            let (pso_qk, pso_p1, attn_tg) = match quant {
                GlimmerKvQuant::Q8 => (
                    ctx.pipeline("glimmer_qk_norm_rope_kv_write").unwrap(),
                    ctx.pipeline("glimmer_gqa_attn_gated_p1").unwrap(),
                    (32, 4, 1),
                ),
                GlimmerKvQuant::K8V4 => (
                    ctx.pipeline("glimmer_kv_write_k8v4").unwrap(),
                    ctx.pipeline("glimmer_gqa_attn_gated_k8v4_p1").unwrap(),
                    (32, 4, 1),
                ),
                GlimmerKvQuant::Tq4 => (
                    ctx.pipeline("glimmer_qk_norm_rope_kv_write_tq4").unwrap(),
                    ctx.pipeline("glimmer_gqa_attn_gated_tq4_p1").unwrap(),
                    (32, 8, 1),
                ),
            };

            let mut kv_dyn = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                false,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                4096,
                quant,
            )
            .unwrap();
            let kv_ref = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                false,
                GLIMMER_DEFAULT_SLIDING_WINDOW,
                8192,
                quant,
            )
            .unwrap();

            let q_dyn = MtlBuffer::from_slice(&ctx.device, &q_all).unwrap();
            let q_ref = MtlBuffer::from_slice(&ctx.device, &q_all).unwrap();

            // Step A: Populate first 4096 tokens into both `kv_dyn` (cap=4096) and `kv_ref` (cap=8192)
            let qk_p_init_dyn = GlimmerQkRopeKvParams {
                t: init_len as u32,
                pos0: 0,
                k_cap: kv_dyn.k_cap as u32,
                window: 0,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                q_row_stride: (n_q * d) as u32,
                k_row_stride: (n_kv * d) as u32,
                v_row_stride: (n_kv * d) as u32,
                rope_mode: 0,
                eps: GLIMMER_DEFAULT_RMS_EPS,
                neg_log2_step: -0.29580576,
                tree_depths: [0; 4],
                is_tree: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let qk_p_init_ref = GlimmerQkRopeKvParams {
                k_cap: kv_ref.k_cap as u32,
                ..qk_p_init_dyn
            };

            let cb1 = ctx.new_command_buffer();
            let enc1 = MetalContext::new_serial_encoder(&cb1);
            MetalContext::dispatch_2d(
                &enc1,
                pso_qk,
                &[
                    (q_dyn.raw(), 0),
                    (k_in_buf.raw(), 0),
                    (v_in_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q_dyn.raw(), 0),
                    (kv_dyn.k_q.raw(), 0),
                    (kv_dyn.k_s.raw(), 0),
                    (kv_dyn.v_q.raw(), 0),
                    (kv_dyn.v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk_p_init_dyn))],
                (n_q + 2 * n_kv, init_len, 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc1,
                pso_qk,
                &[
                    (q_ref.raw(), 0),
                    (k_in_buf.raw(), 0),
                    (v_in_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q_ref.raw(), 0),
                    (kv_ref.k_q.raw(), 0),
                    (kv_ref.k_s.raw(), 0),
                    (kv_ref.v_q.raw(), 0),
                    (kv_ref.v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk_p_init_ref))],
                (n_q + 2 * n_kv, init_len, 1),
                (32, 1, 1),
            );
            enc1.endEncoding();
            cb1.commit();
            cb1.waitUntilCompleted();
            assert!(cb1.error().is_none(), "Metal error in init write: {:?}", cb1.error());

            // Step B: Dynamically grow `kv_dyn` from 4096 -> 8192 (preserving all 4096 entries!)
            kv_dyn.grow_global_to(&ctx, n_kv, d, 8192, init_len).unwrap();
            assert_eq!(kv_dyn.k_cap, 8192);

            // Step C: Write 16 additional tokens at `pos0 = 4096` into both, then run Split-K attention!
            let qk_p_extra = GlimmerQkRopeKvParams {
                t: extra_len as u32,
                pos0: init_len as u32,
                k_cap: 8192,
                ..qk_p_init_ref
            };
            let q_extra_off = init_len * n_q * d * 2;
            let kv_extra_off = init_len * n_kv * d * 2;
            let splits = 8u32;
            let attn_p = GlimmerGqaAttnParams {
                t: t_query as u32,
                pos0: (init_len + extra_len - t_query) as u32,
                k_cap: 8192,
                window: 0,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits,
                has_gate: 1,
                scale,
                is_tree: 0,
                pad1: 0,
                pad2: 0,
                tree_depths: [0; 4],
                tree_anc_mask: [0; 8],
            };
            let q_query_off = (init_len + extra_len - t_query) * n_q * d * 2;

            let out_dyn = MtlBuffer::alloc(&ctx.device, t_query * n_q * d * 2).unwrap();
            let out_ref = MtlBuffer::alloc(&ctx.device, t_query * n_q * d * 2).unwrap();
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_query * splits as usize * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_query * splits as usize * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_query * splits as usize * 4).unwrap();

            let cb2 = ctx.new_command_buffer();
            let enc2 = MetalContext::new_serial_encoder(&cb2);
            for (q_buf, kv, out_buf) in [(&q_dyn, &kv_dyn, &out_dyn), (&q_ref, &kv_ref, &out_ref)] {
                MetalContext::dispatch_2d(
                    &enc2,
                    pso_qk,
                    &[
                        (q_buf.raw(), q_extra_off),
                        (k_in_buf.raw(), kv_extra_off),
                        (v_in_buf.raw(), kv_extra_off),
                        (q_norm_buf.raw(), 0),
                        (k_norm_buf.raw(), 0),
                        (q_buf.raw(), q_extra_off),
                        (kv.k_q.raw(), 0),
                        (kv.k_s.raw(), 0),
                        (kv.v_q.raw(), 0),
                        (kv.v_s.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&qk_p_extra))],
                    (n_q + 2 * n_kv, extra_len, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_3d(
                    &enc2,
                    pso_p1,
                    &[
                        (q_buf.raw(), q_query_off),
                        (kv.k_q.raw(), 0),
                        (kv.k_s.raw(), 0),
                        (kv.v_q.raw(), 0),
                        (kv.v_s.raw(), 0),
                        (g_buf.raw(), 0),
                        (out_buf.raw(), 0),
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&attn_p))],
                    (1, n_kv, t_query * splits as usize),
                    attn_tg,
                );
                MetalContext::dispatch_3d(
                    &enc2,
                    pso_attn_p2,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (g_buf.raw(), 0),
                        (out_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&attn_p))],
                    (1, n_q, t_query),
                    (32, 1, 1),
                );
            }
            enc2.endEncoding();
            cb2.commit();
            cb2.waitUntilCompleted();
            assert!(cb2.error().is_none(), "Metal error in grown attn: {:?}", cb2.error());

            // Assert 100% bit-exact identical BF16 attention outputs across all 4 query rows!
            let o_dyn = out_dyn.as_slice::<u16>(t_query * n_q * d);
            let o_ref = out_ref.as_slice::<u16>(t_query * n_q * d);
            assert_eq!(
                o_dyn, o_ref,
                "Dynamic 4096->8192 KV growth attention output diverged for quant={:?}",
                quant
            );
        }
    }

    #[test]
    fn context_copy_only_widening_7_to_15_reset_and_zero_draft_solo_fallback() {
        let mut sam = SuffixAutomatonDrafter::new();
        let mut win = ContextCopyWindow::default();

        // Build a prompt containing a 48-token code block (tokens 1000..1048), followed by
        // unrelated novel tokens (5000..5010).
        let code_block: Vec<u32> = (1000..1048).collect();
        let mut prompt = vec![900, 901, 902, 903];
        prompt.extend_from_slice(&code_block);
        prompt.extend(5000..5010);
        sam.feed_slice(&prompt);

        // Phase 1: Novel prose/math tokens (6000..6005) -> 0 drafts proposed -> pure T=1 solo!
        let mut solo_steps = 0usize;
        for tok in 6000..6005u32 {
            let k = win.current_window(GLIMMER_DFLASH_NUM_PROPOSALS);
            assert_eq!(k, 7);
            assert_eq!(sam.propose_after(tok, k), None);
            win.observe_miss();
            sam.feed_token(tok);
            solo_steps += 1;
        }
        assert_eq!(solo_steps, 5);
        assert!(!win.is_wide());

        // Phase 2: Model starts echoing the code block (first 4 tokens 1000..=1003).
        sam.feed_slice(&[1000, 1001, 1002]);
        let cur = 1003u32;

        // First burst: base window = 7 -> proposes [1004..1011] (7 tokens).
        let k1 = win.current_window(GLIMMER_DFLASH_NUM_PROPOSALS);
        assert_eq!(k1, 7);
        let d1 = sam
            .propose_after(cur, k1)
            .expect("expected initial 7-token suffix burst");
        assert_eq!(d1, (1004..1011).collect::<Vec<u32>>());
        // Full-window hit (7/7) -> widens to 15!
        let target1: Vec<u32> = (1004..1012).collect();
        let (acc1, next1) = glimmer_verify_greedy(&d1, &target1);
        assert_eq!(acc1, 7);
        assert_eq!(next1, 1011);
        win.observe(d1.len(), acc1);
        sam.observe_outcome(d1.len(), acc1);
        assert!(win.is_wide());
        sam.feed_token(cur);
        sam.feed_slice(&d1);

        // Second burst: widened window = 15 -> proposes [1012..1027] (15 tokens)!
        let k2 = win.current_window(GLIMMER_DFLASH_NUM_PROPOSALS);
        assert_eq!(k2, 15);
        let d2 = sam
            .propose_after(next1, k2)
            .expect("expected widened 15-token suffix burst");
        assert_eq!(d2, (1012..1027).collect::<Vec<u32>>());
        // Full 15/15 hit -> stays widened at 15!
        let target2: Vec<u32> = (1012..1028).collect();
        let (acc2, next2) = glimmer_verify_greedy(&d2, &target2);
        assert_eq!(acc2, 15);
        assert_eq!(next2, 1027);
        win.observe(d2.len(), acc2);
        sam.observe_outcome(d2.len(), acc2);
        assert!(win.is_wide());
        sam.feed_token(next1);
        sam.feed_slice(&d2);

        // Third burst: widened window = 15 -> proposes [1028..1043], but target diverges at index 6!
        let k3 = win.current_window(GLIMMER_DFLASH_NUM_PROPOSALS);
        assert_eq!(k3, 15);
        let d3 = sam
            .propose_after(next2, k3)
            .expect("expected second widened 15-token burst");
        assert_eq!(d3.len(), 15);
        let mut target3: Vec<u32> = (1028..1044).collect();
        target3[6] = 7777; // Divergence on edited identifier -> partial accept (6/15)!
        let (acc3, next3) = glimmer_verify_greedy(&d3, &target3);
        assert_eq!(acc3, 6);
        assert_eq!(next3, 7777);
        win.observe(d3.len(), acc3);
        sam.observe_outcome(d3.len(), acc3);
        // Partial accept immediately resets window back to 7!
        assert!(!win.is_wide());
        assert_eq!(win.current_window(GLIMMER_DFLASH_NUM_PROPOSALS), 7);
        sam.feed_token(next2);
        sam.feed_slice(&d3[..acc3]);

        // Phase 3: Novel token `7777` has no suffix match -> 0 drafts proposed (T=1 solo).
        assert_eq!(sam.propose_after(next3, win.current_window(15)), None);
    }

    #[test]
    fn glimmer_verify_context_copy_exact_greedy_and_stochastic_lossless() {
        let vocab = 16usize;
        // Construct 6 rows of target logits (for k=5 drafts + 1 bonus slot).
        let mut logits = vec![-2.0f32; 6 * vocab];
        let winners = [3u32, 7, 11, 2, 14, 9];
        for (row, &w) in winners.iter().enumerate() {
            logits[row * vocab + w as usize] = 4.5;
            logits[row * vocab + ((w as usize + 1) % vocab)] = 3.8;
            logits[row * vocab + ((w as usize + 2) % vocab)] = 3.1;
        }

        // 1. Greedy verification (temp == 0.0): exact match across full accept, partial, and 0-accept.
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
        };
        let mut rng_g = Rng64::new(1);
        assert_eq!(
            glimmer_verify_context_copy_exact(&[3, 7, 11, 2, 14], &logits, vocab, vocab, greedy, &mut rng_g),
            (5, 9)
        );
        assert_eq!(
            glimmer_verify_context_copy_exact(&[3, 7, 99, 2, 14], &logits, vocab, vocab, greedy, &mut rng_g),
            (2, 11)
        );
        assert_eq!(
            glimmer_verify_context_copy_exact(&[0, 7, 11, 2, 14], &logits, vocab, vocab, greedy, &mut rng_g),
            (0, 3)
        );

        // 2. Stochastic verification (temp > 0): coupled-seed exact bit-equivalence with standalone T=1!
        let stoch = SamplingParams {
            temperature: 0.85,
            top_p: 0.95,
        };
        for seed in 1..=25u64 {
            let mut rng_spec = Rng64::new(seed);
            let mut rng_solo = Rng64::new(seed);
            let drafts = [3u32, 7, 11, 2, 14];
            let (n_acc, next_tok) = glimmer_verify_context_copy_exact(
                &drafts,
                &logits,
                vocab,
                vocab,
                stoch,
                &mut rng_spec,
            );
            let mut emitted_spec = drafts[..n_acc].to_vec();
            emitted_spec.push(next_tok);

            let mut emitted_solo = Vec::with_capacity(emitted_spec.len());
            for j in 0..emitted_spec.len() {
                let row = &logits[j * vocab..(j + 1) * vocab];
                emitted_solo.push(sample_from_logits(row, stoch, &mut rng_solo));
            }
            assert_eq!(
                emitted_spec, emitted_solo,
                "Stochastic ContextCopyOnly verification must match standalone T=1 identically (seed={seed})"
            );
        }

        // 3. Monte Carlo distribution check: verify 0.000-KLD lossless marginal distribution on row 0
        //    regardless of what deterministic draft token is proposed!
        let row0 = &logits[..vocab];
        let expected_p = compute_probs_top_p(row0, stoch);
        let trials = 40_000usize;
        let mut counts = vec![0usize; vocab];
        let mut rng_mc = Rng64::new(1337);
        for _ in 0..trials {
            // Propose token 4 (the 2nd-highest probability token, NOT the mode) to stress both accept & reject!
            let (n_acc, next_tok) = glimmer_verify_context_copy_exact(
                &[4],
                &logits[..2 * vocab],
                vocab,
                vocab,
                stoch,
                &mut rng_mc,
            );
            let emitted = if n_acc == 1 { 4 } else { next_tok };
            counts[emitted as usize] += 1;
        }
        let mut l1_err = 0.0f64;
        for (i, &ep) in expected_p.iter().enumerate() {
            let emp = counts[i] as f64 / trials as f64;
            l1_err += (emp - ep as f64).abs();
        }
        let tv_dist = 0.5 * l1_err;
        assert!(
            tv_dist < 0.015,
            "Stochastic ContextCopyOnly TV distance too large: {tv_dist:.4}"
        );
    }

    #[test]
    fn glimmer_ane_plan_and_bucket_gating() {
        for &b in &[128usize, 256, 512] {
            assert!(is_ane_prefill_bucket(b), "bucket {b} should enable ANE");
        }
        for &b in &[0usize, 1, 16, 64, 127, 173, 255, 384, 511, 513] {
            assert!(!is_ane_prefill_bucket(b), "non-bucket {b} must skip ANE");
        }

        // Real Muse Glimmer 1.5-30B dimensions: H = 6656, I = 19968
        for &pct in &[15usize, 30, 37, 42, 50, 60] {
            let p = plan_glimmer_ane_mlp(6656, 19968, pct)
                .unwrap_or_else(|| panic!("expected valid ANE plan for split_pct={pct}"));
            assert_eq!(p.n_k_gu, 4);
            assert_eq!(p.k_t_gu, 1792);
            assert_eq!(p.n_k_dn, 6);
            assert_eq!(p.k_t_dn, 3328);
            assert_eq!(p.gpu_up_rows + p.n_n_up * p.n_t_gu, 19968);
            assert_eq!(p.gpu_gate_rows + p.n_n_gate * p.n_t_gu, 19968);
            assert_eq!(p.gpu_down_rows + p.n_n_dn * p.n_t_dn, 6656);
            assert_eq!(p.gpu_up_rows % 64, 0);
            assert_eq!(p.gpu_gate_rows % 64, 0);
            assert_eq!(p.gpu_down_rows % 64, 0);
            assert!(p.n_t_gu * p.k_t_gu * 2 <= 16 * 1024 * 1024);
            assert!(p.n_t_dn * p.k_t_dn * 2 <= 20 * 1024 * 1024);
        }
    }

    #[test]
    fn glimmer_ane_hybrid_mlp_prefill_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let Ok(rt) = crate::ane::AneRuntime::new() else {
            return;
        };
        ctx.compile_library(GLIMMER_SHADER_SOURCES, None)
            .expect("compile GLIMMER_SHADER_SOURCES including ane_bridge");
        let bridge = crate::ane::AneBridgePipelines::from_context(&ctx)
            .expect("resolve AneBridgePipelines from Glimmer shader library");
        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();

        let b = 128usize;
        let hidden = 512usize;
        let inter = 1024usize;
        let plan = plan_glimmer_ane_mlp(hidden, inter, 37).expect("plan for 512x1024");
        assert_eq!(plan.gpu_up_rows + plan.n_n_up * plan.n_t_gu, inter);
        assert_eq!(plan.gpu_down_rows + plan.n_n_dn * plan.n_t_dn, hidden);
        assert!(plan.gpu_up_rows > 0 && plan.n_n_up > 0 && plan.gpu_down_rows > 0);

        let mut seed = 0x5EED_A11E_u64;
        let mut next_u32 = || -> u32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let x_bf16: Vec<u16> = (0..b * hidden)
            .map(|_| {
                let u = (next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
                f32_to_bf16_rne((u * 2.0 - 1.0) * 0.5)
            })
            .collect();
        let mut make_ggml_matrix = |dtype: GgmlType, rows: usize, cols: usize| -> Vec<u8> {
            let bb = dtype.block_bytes();
            let n_sb = cols / 256;
            let mut raw = vec![0u8; rows * n_sb * bb];
            for bi in 0..(rows * n_sb) {
                let blk = &mut raw[bi * bb..(bi + 1) * bb];
                for byte in blk.iter_mut() {
                    *byte = (next_u32() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.001 * (1.0 + (next_u32() % 4) as f32 * 0.25))
                    .to_bits();
                let dmin_bits = f16::from_f32(0.0005 * (1.0 + (next_u32() % 3) as f32 * 0.25))
                    .to_bits();
                match dtype {
                    GgmlType::Q4_K => {
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                        blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
                    }
                    GgmlType::IQ2_S => {
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    }
                    other => panic!("unexpected dtype {other:?}"),
                }
            }
            raw
        };
        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();

        let pso_swiglu = ctx.pipeline("glimmer_swiglu").unwrap();
        let mut gu_pool = crate::ane::AneTilePool::new(rt);
        let mut dn_pool = crate::ane::AneTilePool::new(rt);
        let n_tiles_gu = (plan.n_n_up + plan.n_n_gate) * plan.n_k_gu;
        let n_tiles_dn = plan.n_n_dn * plan.n_k_dn;
        gu_pool
            .prepare(&ctx.device, b, plan.k_t_gu, plan.n_t_gu, plan.n_k_gu, n_tiles_gu)
            .unwrap();
        dn_pool
            .prepare(&ctx.device, b, plan.k_t_dn, plan.n_t_dn, plan.n_k_dn, n_tiles_dn)
            .unwrap();

        for dtype in [GgmlType::Q4_K, GgmlType::IQ2_S] {
            let w_gate = MtlBuffer::from_slice(
                &ctx.device,
                &make_ggml_matrix(dtype, inter, hidden),
            )
            .unwrap();
            let w_up = MtlBuffer::from_slice(
                &ctx.device,
                &make_ggml_matrix(dtype, inter, hidden),
            )
            .unwrap();
            let w_down = MtlBuffer::from_slice(
                &ctx.device,
                &make_ggml_matrix(dtype, hidden, inter),
            )
            .unwrap();

            let gate_ref = MtlBuffer::alloc(&ctx.device, b * inter * 2).unwrap();
            let up_ref = MtlBuffer::alloc(&ctx.device, b * inter * 2).unwrap();
            let mid_ref = MtlBuffer::alloc(&ctx.device, b * inter * 2).unwrap();
            let down_ref = MtlBuffer::alloc(&ctx.device, b * hidden * 2).unwrap();

            let gate_hyb = MtlBuffer::alloc(&ctx.device, b * inter * 2).unwrap();
            let up_hyb = MtlBuffer::alloc(&ctx.device, b * inter * 2).unwrap();
            let mid_hyb = MtlBuffer::alloc(&ctx.device, b * inter * 2).unwrap();
            let down_hyb = MtlBuffer::alloc(&ctx.device, b * hidden * 2).unwrap();

            let pso_gemm = if dtype == GgmlType::Q4_K {
                ctx.pipeline("q4k_gemm_prefill").unwrap()
            } else {
                ctx.pipeline("iq_iq2s_gemm_prefill").unwrap()
            };
            let dispatch_gemm = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
                                 x_b: &MtlBuffer,
                                 w_b: &MtlBuffer,
                                 y_b: &MtlBuffer,
                                 m: usize,
                                 n: usize,
                                 y_stride: usize| {
                let p = Q4kGemvParams {
                    m: m as u32,
                    n: n as u32,
                    b: b as u32,
                    out_f32: 0,
                    logit_scale: 0.0,
                    softcap: 0.0,
                    pad0: y_stride as u32,
                    pad1: 0,
                };
                if dtype == GgmlType::Q4_K {
                    MetalContext::dispatch_2d(
                        enc,
                        &pso_gemm,
                        &[(x_b.raw(), 0), (w_b.raw(), 0), (y_b.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                } else {
                    MetalContext::dispatch_2d(
                        enc,
                        &pso_gemm,
                        &[
                            (x_b.raw(), 0),
                            (w_b.raw(), 0),
                            (y_b.raw(), 0),
                            (iq_tables.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            };

            let sw_p = GlimmerSwiGluParams {
                t: b as u32,
                inter: inter as u32,
                gate_stride: inter as u32,
                up_stride: inter as u32,
            };

            // 1. Pure Metal GPU reference MLP
            {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                dispatch_gemm(&enc, &x_buf, &w_gate, &gate_ref, inter, hidden, 0);
                dispatch_gemm(&enc, &x_buf, &w_up, &up_ref, inter, hidden, 0);
                MetalContext::barrier_all(&enc);
                MetalContext::dispatch_2d(
                    &enc,
                    &pso_swiglu,
                    &[(gate_ref.raw(), 0), (up_ref.raw(), 0), (mid_ref.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&sw_p))],
                    (inter.div_ceil(256), b, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(&enc);
                dispatch_gemm(&enc, &mid_ref, &w_down, &down_ref, hidden, inter, 0);
                enc.endEncoding();
                cb.commit();
                ctx.wait_cb(&cb);
            }

            // 2. Hybrid Concurrent GPU || ANE MLP (exact Glimmer flow with strided GPU + ANE!)
            {
                // Stage 1: prep gate+up ANE inputs/weights
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                for ki in 0..plan.n_k_gu {
                    bridge.encode_bf16_to_fp16_tile(
                        &enc,
                        &x_buf,
                        0,
                        gu_pool.x_surfs()[ki].mtl_buf(),
                        b,
                        hidden,
                        ki * plan.k_t_gu,
                        plan.k_t_gu,
                    );
                }
                for ni in 0..plan.n_n_up {
                    for ki in 0..plan.n_k_gu {
                        bridge
                            .encode_dequant_ggml_tile(
                                &enc,
                                dtype,
                                &w_up,
                                0,
                                Some(&iq_tables),
                                gu_pool.w_surfs()[ni * plan.n_k_gu + ki].mtl_buf(),
                                inter,
                                hidden,
                                plan.gpu_up_rows + ni * plan.n_t_gu,
                                ki * plan.k_t_gu,
                                plan.n_t_gu,
                                plan.k_t_gu,
                            )
                            .unwrap();
                    }
                }
                enc.endEncoding();
                cb.commit();
                ctx.wait_cb(&cb);

                // Stage 2: concurrent gate+up GPU || ANE
                std::thread::scope(|s| {
                    let h = s.spawn(|| gu_pool.eval_tiles(n_tiles_gu));
                    let cb_g = ctx.new_command_buffer();
                    let enc_g = MetalContext::new_concurrent_encoder(&cb_g);
                    dispatch_gemm(
                        &enc_g,
                        &x_buf,
                        &w_gate,
                        &gate_hyb,
                        plan.gpu_gate_rows,
                        hidden,
                        inter,
                    );
                    dispatch_gemm(
                        &enc_g,
                        &x_buf,
                        &w_up,
                        &up_hyb,
                        plan.gpu_up_rows,
                        hidden,
                        inter,
                    );
                    enc_g.endEncoding();
                    cb_g.commit();
                    ctx.wait_cb(&cb_g);
                    h.join().unwrap().unwrap();
                });

                // Stage 3: accum gate+up -> SwiGLU -> prep down ANE inputs/weights (1 CB!)
                let cb2 = ctx.new_command_buffer();
                let enc2 = MetalContext::new_concurrent_encoder(&cb2);
                for ni in 0..plan.n_n_up {
                    let base = ni * plan.n_k_gu;
                    let refs: Vec<&MtlBuffer> = (0..plan.n_k_gu)
                        .map(|ki| gu_pool.y_surfs()[base + ki].mtl_buf())
                        .collect();
                    bridge
                        .encode_accum_fp16_k_tiles_to_bf16(
                            &enc2,
                            &refs,
                            None,
                            &up_hyb,
                            0,
                            b,
                            inter,
                            plan.gpu_up_rows + ni * plan.n_t_gu,
                            plan.n_t_gu,
                            plan.n_t_gu,
                            false,
                        )
                        .unwrap();
                }
                MetalContext::barrier_all(&enc2);
                MetalContext::dispatch_2d(
                    &enc2,
                    &pso_swiglu,
                    &[(gate_hyb.raw(), 0), (up_hyb.raw(), 0), (mid_hyb.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&sw_p))],
                    (inter.div_ceil(256), b, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(&enc2);
                for ki in 0..plan.n_k_dn {
                    bridge.encode_bf16_to_fp16_tile(
                        &enc2,
                        &mid_hyb,
                        0,
                        dn_pool.x_surfs()[ki].mtl_buf(),
                        b,
                        inter,
                        ki * plan.k_t_dn,
                        plan.k_t_dn,
                    );
                }
                for ni in 0..plan.n_n_dn {
                    for ki in 0..plan.n_k_dn {
                        bridge
                            .encode_dequant_ggml_tile(
                                &enc2,
                                dtype,
                                &w_down,
                                0,
                                Some(&iq_tables),
                                dn_pool.w_surfs()[ni * plan.n_k_dn + ki].mtl_buf(),
                                hidden,
                                inter,
                                plan.gpu_down_rows + ni * plan.n_t_dn,
                                ki * plan.k_t_dn,
                                plan.n_t_dn,
                                plan.k_t_dn,
                            )
                            .unwrap();
                    }
                }
                enc2.endEncoding();
                cb2.commit();
                ctx.wait_cb(&cb2);

                // Stage 4: concurrent down GPU || ANE
                std::thread::scope(|s| {
                    let h = s.spawn(|| dn_pool.eval_tiles(n_tiles_dn));
                    let cb_g = ctx.new_command_buffer();
                    let enc_g = MetalContext::new_concurrent_encoder(&cb_g);
                    dispatch_gemm(
                        &enc_g,
                        &mid_hyb,
                        &w_down,
                        &down_hyb,
                        plan.gpu_down_rows,
                        inter,
                        hidden,
                    );
                    enc_g.endEncoding();
                    cb_g.commit();
                    ctx.wait_cb(&cb_g);
                    h.join().unwrap().unwrap();
                });

                // Stage 5: accum down
                let cb3 = ctx.new_command_buffer();
                let enc3 = MetalContext::new_concurrent_encoder(&cb3);
                for ni in 0..plan.n_n_dn {
                    let base = ni * plan.n_k_dn;
                    let refs: Vec<&MtlBuffer> = (0..plan.n_k_dn)
                        .map(|ki| dn_pool.y_surfs()[base + ki].mtl_buf())
                        .collect();
                    bridge
                        .encode_accum_fp16_k_tiles_to_bf16(
                            &enc3,
                            &refs,
                            None,
                            &down_hyb,
                            0,
                            b,
                            hidden,
                            plan.gpu_down_rows + ni * plan.n_t_dn,
                            plan.n_t_dn,
                            plan.n_t_dn,
                            false,
                        )
                        .unwrap();
                }
                enc3.endEncoding();
                cb3.commit();
                ctx.wait_cb(&cb3);
            }

            let got = down_hyb.as_slice::<u16>(b * hidden);
            let exp = down_ref.as_slice::<u16>(b * hidden);
            let mut sum_sq_err = 0.0f64;
            let mut sum_sq_ref = 0.0f64;
            for (idx, (&g_u16, &e_u16)) in got.iter().zip(exp.iter()).enumerate() {
                let g = bf16_to_f32(g_u16);
                let e = bf16_to_f32(e_u16);
                assert!(
                    g.is_finite() && e.is_finite(),
                    "non-finite output for {dtype:?} at idx={idx}: got={g} exp={e}"
                );
                let d = (g - e) as f64;
                sum_sq_err += d * d;
                sum_sq_ref += (e as f64) * (e as f64);
            }
            let rel_rmse = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
            eprintln!(
                "[test glimmer_ane_hybrid_mlp_prefill_parity] {dtype:?}: rel_rmse={rel_rmse:.6}"
            );
            assert!(
                rel_rmse < 5e-3,
                "Hybrid GPU || ANE MLP parity failed for {dtype:?}: rel_rmse={rel_rmse:.6}"
            );
        }

        gu_pool.release_scratch();
        dn_pool.release_scratch();
        assert_eq!(gu_pool.scratch_bytes(), 0);
        assert_eq!(dn_pool.scratch_bytes(), 0);
    }

    #[test]
    fn glimmer_quant_prefill_bm64_gpu_parity() {
        assert!(!use_quant_prefill_bm64(16));
        assert!(!use_quant_prefill_bm64(47));
        assert!(use_quant_prefill_bm64(48));
        assert!(use_quant_prefill_bm64(65));
        assert!(use_quant_prefill_bm64(128));

        let mut ctx = MetalContext::new().expect("Metal device required");
        ctx.compile_library(GLIMMER_SHADER_SOURCES, None)
            .expect("compile GLIMMER_SHADER_SOURCES");
        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        ctx.register_resident(&[&iq_tables]);

        let mut rng = Rng64::new(0x5249_BEEF_2026_1229);
        let next_byte = |r: &mut Rng64| -> u8 { (r.next_u64() >> 40) as u8 };

        // Test non-multiple-of-64 and multiple-of-64 T and non-multiple-of-64/32 M!
        let shapes: &[(usize, usize, usize)] = &[
            (65, 83, 512),  // non-multiple-of-64 T, non-multiple-of-32/64 M
            (128, 96, 512), // multiple-of-64 T, non-multiple-of-64 M
            (48, 130, 512), // threshold T=48, non-multiple-of-64 M
        ];

        let dtypes = [
            GgmlType::Q4_K,
            GgmlType::IQ2_S,
            GgmlType::IQ3_S,
            GgmlType::IQ2_XXS,
            GgmlType::IQ4_XS,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
        ];

        for &(b, m, n) in shapes {
            let x_bf16: Vec<u16> = (0..b * n)
                .map(|_| f32_to_bf16_rne((rng.next_f32() + rng.next_f32() - 1.0) * 0.4))
                .collect();
            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();

            for &dtype in &dtypes {
                let blk_b = dtype.block_bytes();
                let n_blks = (n / 256) * m;
                let mut raw = vec![0u8; n_blks * blk_b];
                for bi in 0..n_blks {
                    let blk = &mut raw[bi * blk_b..(bi + 1) * blk_b];
                    for byte in blk.iter_mut() {
                        *byte = next_byte(&mut rng);
                    }
                    let d_val = 0.004 + rng.next_f32() * 0.012;
                    let dmin_val = d_val * 15.5;
                    let d_bytes = f16::from_f32(d_val).to_le_bytes();
                    let dmin_bytes = f16::from_f32(dmin_val).to_le_bytes();
                    match dtype {
                        GgmlType::Q4_K | GgmlType::Q5_K => {
                            blk[0..2].copy_from_slice(&d_bytes);
                            blk[2..4].copy_from_slice(&dmin_bytes);
                        }
                        GgmlType::Q6_K => {
                            blk[208..210].copy_from_slice(&d_bytes);
                        }
                        _ => {
                            blk[0..2].copy_from_slice(&d_bytes);
                        }
                    }
                }
                let row_b = dtype.row_bytes(n);
                let mut w_f32 = vec![0.0f32; m * n];
                for row in 0..m {
                    dequant_row_f32(
                        dtype,
                        &raw[row * row_b..(row + 1) * row_b],
                        &mut w_f32[row * n..(row + 1) * n],
                    )
                    .unwrap();
                }

                let w_buf = MtlBuffer::from_slice(&ctx.device, &raw).unwrap();
                let y_ref_gpu = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
                let y_bm64_gpu = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();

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

                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                if dtype == GgmlType::Q4_K {
                    let pso_ref = ctx.pipeline("q4k_gemm_prefill").unwrap();
                    let pso_64 = ctx.pipeline("q4k_gemm_prefill_bm64").unwrap();
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_ref,
                        &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_ref_gpu.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_64,
                        &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_bm64_gpu.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p))],
                        (m.div_ceil(32), b.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                } else {
                    let prefix = iq_kernel_prefix(dtype).unwrap();
                    let pso_ref = ctx.pipeline(&format!("iq_{prefix}_gemm_prefill")).unwrap();
                    let pso_64 = ctx
                        .pipeline(&format!("iq_{prefix}_gemm_prefill_bm64"))
                        .unwrap();
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_ref,
                        &[
                            (x_buf.raw(), 0),
                            (w_buf.raw(), 0),
                            (y_ref_gpu.raw(), 0),
                            (iq_tables.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(64), b.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_64,
                        &[
                            (x_buf.raw(), 0),
                            (w_buf.raw(), 0),
                            (y_bm64_gpu.raw(), 0),
                            (iq_tables.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&p))],
                        (m.div_ceil(32), b.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

                // 1. Verify exact 0-ULP bit-for-bit equality against BM=32, BN=64
                let got_ref = y_ref_gpu.as_slice::<u16>(b * m);
                let got_64 = y_bm64_gpu.as_slice::<u16>(b * m);
                assert_eq!(
                    got_64, got_ref,
                    "{dtype:?} BM=64,BN=32 diverged from BM=32,BN=64 at B={b}, M={m}, N={n}"
                );

                // 2. Also verify against CPU FP32 reference on the first shape
                if b == 65 && m == 83 {
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for bi in 0..b {
                        for row in 0..m {
                            let mut acc = 0.0f32;
                            for col in 0..n {
                                acc += bf16_to_f32(x_bf16[bi * n + col]) * w_f32[row * n + col];
                            }
                            let g = bf16_to_f32(got_64[bi * m + row]) as f64;
                            let r = acc as f64;
                            num += (g - r) * (g - r);
                            den += r * r;
                        }
                    }
                    let rel_l2 = (num / den.max(1e-12)).sqrt();
                    assert!(
                        rel_l2 < 3e-3,
                        "{dtype:?} BM=64,BN=32 vs CPU rel_l2={rel_l2:.6} >= 3e-3"
                    );
                }
            }
        }
    }

    #[test]
    fn glimmer_dflash_conv_res_rmsnorm_gpu_parity() {
        let mut ctx = MetalContext::new().expect("Metal device required");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let pso_conv = ctx.pipeline("glimmer_dflash_conv").unwrap();
        let pso_rms = ctx.pipeline("glimmer_rmsnorm").unwrap();
        let pso_fused = ctx.pipeline("glimmer_dflash_conv_res_rmsnorm").unwrap();

        let mut rng = Rng64::new(0x0046_DF1A_5400_2026);
        let eps = 1e-5f32;

        // Test BOTH:
        //  1) Production fast path (L=16, H=6656, GS=16, G=416, taps=2 -> 128-bit uint4 cached)
        //  2) General scalar fallback (L=7, H=200, GS=10, G=20, taps=2 -> GS % 8 != 0)
        for &(l, h, gs, taps) in &[(16usize, 6656usize, 16usize, 2usize), (7, 200, 10, 2)] {
            let g = h / gs;
            let proj_dim = 2 * taps * g;

            let x_bf16: Vec<u16> = (0..l * h)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.75))
                .collect();
            let proj_bf16: Vec<u16> = (0..l * proj_dim)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.2))
                .collect();
            let base_w: Vec<f32> = (0..taps * h)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let hidden_init: Vec<u16> = (0..l * h)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.25))
                .collect();
            let w_next: Vec<f32> = (0..h).map(|_| 0.5 + rng.next_f32()).collect();

            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
            let proj_buf = MtlBuffer::from_slice(&ctx.device, &proj_bf16).unwrap();
            let bw_buf = MtlBuffer::from_slice(&ctx.device, &base_w).unwrap();
            let wn_buf = MtlBuffer::from_slice(&ctx.device, &w_next).unwrap();

            let hidden_ref = MtlBuffer::from_slice(&ctx.device, &hidden_init).unwrap();
            let xnorm_ref = MtlBuffer::alloc(&ctx.device, l * h * 2).unwrap();
            let hidden_fused = MtlBuffer::from_slice(&ctx.device, &hidden_init).unwrap();
            let xnorm_fused = MtlBuffer::alloc(&ctx.device, l * h * 2).unwrap();

            let conv_p = GlimmerDFlashConvParams {
                l: l as u32,
                h: h as u32,
                g: g as u32,
                gs: gs as u32,
                taps: taps as u32,
                side: 1,
                has_residual: 1,
                pad: 0,
            };
            let rms_p = GlimmerRmsNormParams {
                t: l as u32,
                d: h as u32,
                has_weight: 1,
                eps,
            };
            let fused_p = GlimmerDFlashConvRmsNormParams {
                l: l as u32,
                h: h as u32,
                g: g as u32,
                gs: gs as u32,
                taps: taps as u32,
                side: 1,
                has_residual: 1,
                has_weight: 1,
                eps,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            // Reference: unfused conv(side=1, has_residual=1) -> rmsnorm
            MetalContext::dispatch_2d(
                &enc,
                pso_conv,
                &[
                    (x_buf.raw(), 0),
                    (proj_buf.raw(), 0),
                    (bw_buf.raw(), 0),
                    (hidden_ref.raw(), 0),
                    (hidden_ref.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&conv_p))],
                (h.div_ceil(256), l, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_rms,
                &[
                    (hidden_ref.raw(), 0),
                    (wn_buf.raw(), 0),
                    (xnorm_ref.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&rms_p))],
                (l, 1, 1),
                (256, 1, 1),
            );
            // Fused kernel: single dispatch, zero inter-kernel barrier
            MetalContext::dispatch_1d(
                &enc,
                pso_fused,
                &[
                    (x_buf.raw(), 0),
                    (proj_buf.raw(), 0),
                    (bw_buf.raw(), 0),
                    (hidden_fused.raw(), 0),
                    (wn_buf.raw(), 0),
                    (xnorm_fused.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&fused_p))],
                (l, 1, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            let h_ref = hidden_ref.as_slice::<u16>(l * h);
            let h_fus = hidden_fused.as_slice::<u16>(l * h);
            let n_ref = xnorm_ref.as_slice::<u16>(l * h);
            let n_fus = xnorm_fused.as_slice::<u16>(l * h);

            let max_diff_slice = |a: &[u16], b: &[u16]| -> f32 {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| (bf16_to_f32(x) - bf16_to_f32(y)).abs())
                    .fold(0.0f32, f32::max)
            };
            let h_diff = max_diff_slice(h_ref, h_fus);
            let n_diff = max_diff_slice(n_ref, n_fus);
            assert!(
                h_diff <= 1e-4,
                "fused hidden diverged at L={l}, H={h}, GS={gs}: max_diff={h_diff}"
            );
            assert!(
                n_diff <= 1e-4,
                "fused x_norm diverged at L={l}, H={h}, GS={gs}: max_diff={n_diff}"
            );
            if h == 6656 && gs == 16 {
                assert_eq!(h_fus, h_ref, "fast path hidden must be 0-ULP bit-exact");
                assert_eq!(n_fus, n_ref, "fast path x_norm must be 0-ULP bit-exact");
            }
        }
    }

    #[test]
    fn glimmer_gqa_swa_ring4_direct_l1_gpu_parity() {
        // 1. Verify probe/env gating (`GLIMMER_SWA_RING4=0/1` overrides probe; structural guards hold)
        assert!(!use_glimmer_swa_ring4_direct_l1_with(
            None,
            false,
            GlimmerKvQuant::Q8,
            2048,
            32,
            2,
            1,
            2048
        ));
        assert!(use_glimmer_swa_ring4_direct_l1_with(
            None,
            true,
            GlimmerKvQuant::Q8,
            2048,
            32,
            2,
            1,
            2048
        ));
        // Explicit env override beats probe decision
        assert!(use_glimmer_swa_ring4_direct_l1_with(
            Some(true),
            false,
            GlimmerKvQuant::Q8,
            2048,
            32,
            2,
            16,
            2048
        ));
        assert!(!use_glimmer_swa_ring4_direct_l1_with(
            Some(false),
            true,
            GlimmerKvQuant::Q8,
            2048,
            32,
            2,
            16,
            2048
        ));
        // Must NOT trigger for global attention (window == 0), TQ4/K8V4 KV, or prefill T > 16
        assert!(!use_glimmer_swa_ring4_direct_l1_with(
            Some(true),
            true,
            GlimmerKvQuant::Q8,
            0,
            32,
            2,
            1,
            2048
        ));
        assert!(!use_glimmer_swa_ring4_direct_l1_with(
            Some(true),
            true,
            GlimmerKvQuant::Tq4,
            2048,
            32,
            2,
            1,
            2048
        ));
        assert!(!use_glimmer_swa_ring4_direct_l1_with(
            Some(true),
            true,
            GlimmerKvQuant::K8V4,
            2048,
            32,
            2,
            1,
            2048
        ));
        assert!(!use_glimmer_swa_ring4_direct_l1_with(
            Some(true),
            true,
            GlimmerKvQuant::Q8,
            2048,
            32,
            2,
            32,
            2048
        ));

        // 1b. Verify 4-pair alternating selection rule (>=5% faster in >=3/4 pairs + parity)
        let (sel, wins, _, _) = should_select_swa_ring4_from_pairs(
            true,
            &[(100.0, 90.0), (100.0, 94.0), (100.0, 95.0), (100.0, 98.0)],
        );
        assert!(sel && wins == 3, "3/4 wins >= 5% faster should select ring4");

        let (sel_2of4, wins_2of4, _, _) = should_select_swa_ring4_from_pairs(
            true,
            &[(100.0, 90.0), (100.0, 92.0), (100.0, 96.0), (100.0, 97.0)],
        );
        assert!(!sel_2of4 && wins_2of4 == 2, "2/4 wins must NOT select ring4");

        let (sel_fail_parity, _, _, _) = should_select_swa_ring4_from_pairs(
            false,
            &[(100.0, 50.0), (100.0, 50.0), (100.0, 50.0), (100.0, 50.0)],
        );
        assert!(!sel_fail_parity, "failed parity must NEVER select ring4");

        // 2. Run glimmer_gqa_swa_ring4_direct_l1 directly on GPU (including M1 Pro!) vs 1pass MMA
        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let pso_1pass = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();
        let pso_ring4 = ctx.pipeline("glimmer_gqa_swa_ring4_direct_l1").unwrap();

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut rng = Rng64::new(0x0027_5AA4_D1EC_7101);

        // Cover: T=1 tiny (3 keys, exercises empty SG slices), T=1 full SWA,
        //        T=8 circular ring wrap past k_cap=2560, T=16 verify, and T=6 SWA tree verify
        let cases: &[(usize, usize, usize, u32, bool)] = &[
            (1, 2, 2560, 2048, false),
            (1, 2047, 2560, 2048, false),
            (8, 2555, 2560, 2048, false),
            (16, 3000, 2560, 2048, false),
            (6, 2558, 2560, 2048, true),
        ];

        for &(t_len, pos0, k_cap, window, is_tree) in cases {
            let q_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.4))
                .collect();
            let g_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.5))
                .collect();
            let k_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|_| ((rng.next_u64() % 251) as i32 - 125) as i8)
                .collect();
            let v_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|_| ((rng.next_u64() % 251) as i32 - 125) as i8)
                .collect();
            let k_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.015).to_bits())
                .collect();
            let v_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.015).to_bits())
                .collect();

            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_bf16).unwrap();
            let kq_buf = MtlBuffer::from_slice(&ctx.device, &k_q).unwrap();
            let ks_buf = MtlBuffer::from_slice(&ctx.device, &k_s).unwrap();
            let vq_buf = MtlBuffer::from_slice(&ctx.device, &v_q).unwrap();
            let vs_buf = MtlBuffer::from_slice(&ctx.device, &v_s).unwrap();
            let out_1pass = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_ring4 = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();

            let (is_tree_u32, tree_depths, tree_anc_mask) = if is_tree {
                let spec = GlimmerTreeSpec::from_parents_and_depths(
                    &[-1, 0, 1, 0, 3, 2],
                    &[0, 1, 2, 1, 2, 3],
                );
                (1u32, spec.tree_depths, spec.tree_anc_mask)
            } else {
                (0u32, [0u32; 4], [0u32; 8])
            };

            let p = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: k_cap as u32,
                window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: is_tree_u32,
                pad1: 0,
                pad2: 0,
                tree_depths,
                tree_anc_mask,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_1pass,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_1pass.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&p))],
                (1, n_kv, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_ring4,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_ring4.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&p))],
                (4, n_kv, t_len),
                (32, 4, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            let got_1p = out_1pass.as_slice::<u16>(t_len * n_q * d);
            let got_r4 = out_ring4.as_slice::<u16>(t_len * n_q * d);
            let mut max_diff = 0.0f32;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&a, &b) in got_1p.iter().zip(got_r4.iter()) {
                let fa = bf16_to_f32(a);
                let fb = bf16_to_f32(b);
                assert!(fa.is_finite() && fb.is_finite());
                max_diff = max_diff.max((fa - fb).abs());
                num += ((fa - fb) as f64).powi(2);
                den += (fa as f64).powi(2);
            }
            let rel_l2 = (num / den.max(1e-12)).sqrt();
            eprintln!(
                "[swa_ring4_direct_l1] T={t_len} pos0={pos0} tree={is_tree}: max_diff={max_diff:.6} rel_l2={rel_l2:.3e}"
            );
            assert!(
                rel_l2 < 3e-3,
                "glimmer_gqa_swa_ring4_direct_l1 rel_l2 diverged (T={t_len}, pos0={pos0}, tree={is_tree}): max_diff={max_diff:.6} rel_l2={rel_l2:.3e}"
            );
            if pos0 >= 64 {
                assert!(
                    max_diff < 1e-3,
                    "glimmer_gqa_swa_ring4_direct_l1 max_diff >= 1e-3 (T={t_len}, pos0={pos0}, tree={is_tree}): max_diff={max_diff:.6}"
                );
            } else {
                // At 3 keys, output magnitudes reach ~0.5..1.5 where 1 BF16 ULP = 2^-8 = 0.00390625;
                // verify FP32 ring4 matches exact CPU FP32 reference even tighter than FP16 MMA 1pass!
                let mut cpu_max_diff = 0.0f32;
                for q_h in 0..n_q {
                    let kv_h = q_h / 16;
                    let mut scores = Vec::with_capacity(pos0 + 1);
                    let mut m_max = f32::NEG_INFINITY;
                    for k in 0..=pos0 {
                        let slot = k % k_cap;
                        let mut dot = 0.0f32;
                        for dim in 0..d {
                            let qv = bf16_to_f32(q_bf16[q_h * d + dim]);
                            let ks = f16::from_bits(k_s[(kv_h * k_cap + slot) * 4 + (dim / 32)])
                                .to_f32();
                            let kv = k_q[(kv_h * k_cap + slot) * d + dim] as f32 * ks;
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        m_max = m_max.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - m_max).exp()).collect();
                    let l_sum: f32 = exps.iter().sum();
                    for dim in 0..d {
                        let mut o = 0.0f32;
                        for (k, &p_w) in exps.iter().enumerate() {
                            let slot = k % k_cap;
                            let vs = f16::from_bits(v_s[(kv_h * k_cap + slot) * 4 + (dim / 32)])
                                .to_f32();
                            let vv = v_q[(kv_h * k_cap + slot) * d + dim] as f32 * vs;
                            o += p_w * vv;
                        }
                        let g = bf16_to_f32(g_bf16[q_h * d + dim]);
                        let sig = 1.0f32 / (1.0f32 + (-g).exp());
                        let expected = bf16_to_f32(f32_to_bf16_rne((o / l_sum) * sig));
                        let got = bf16_to_f32(got_r4[q_h * d + dim]);
                        cpu_max_diff = cpu_max_diff.max((got - expected).abs());
                    }
                }
                eprintln!(
                    "[swa_ring4_direct_l1] T={t_len} pos0={pos0} vs CPU FP32 ref: cpu_max_diff={cpu_max_diff:.6}"
                );
                assert!(
                    cpu_max_diff < 1e-3,
                    "glimmer_gqa_swa_ring4_direct_l1 vs CPU FP32 ref failed at pos0={pos0}: cpu_max_diff={cpu_max_diff:.6}"
                );
            }
        }
    }

    #[test]
    fn glimmer_skip_draft_layer_active_mapping_and_ring_sizing() {
        // 1. Env string parser semantics
        assert_eq!(parse_glimmer_skip_draft_layer_str("", 5), None);
        assert_eq!(parse_glimmer_skip_draft_layer_str("0", 5), None);
        assert_eq!(parse_glimmer_skip_draft_layer_str("false", 5), None);
        assert_eq!(parse_glimmer_skip_draft_layer_str("off", 5), None);
        assert_eq!(parse_glimmer_skip_draft_layer_str("1", 5), Some(1));
        assert_eq!(parse_glimmer_skip_draft_layer_str("true", 5), Some(1));
        assert_eq!(parse_glimmer_skip_draft_layer_str("D1", 5), Some(1));
        assert_eq!(parse_glimmer_skip_draft_layer_str("2", 5), Some(2));
        assert_eq!(parse_glimmer_skip_draft_layer_str("blk.3", 5), Some(3));
        assert_eq!(parse_glimmer_skip_draft_layer_str("4", 5), Some(4));
        assert_eq!(parse_glimmer_skip_draft_layer_str("5", 5), None);

        // 2. Active-layer mapping
        assert_eq!(resolve_dflash_active_layers(5, None), vec![0, 1, 2, 3, 4]);
        assert_eq!(resolve_dflash_active_layers(5, Some(1)), vec![0, 2, 3, 4]);
        assert_eq!(resolve_dflash_active_layers(5, Some(3)), vec![0, 1, 2, 4]);
        assert_eq!(resolve_dflash_active_layers(5, Some(9)), vec![0, 1, 2, 3, 4]);

        // 3. Real Metal ring-buffer allocation sizing: 5L (`skip=None`) vs 4L (`skip=Some(1)`)
        let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device required");
        let layout_5l = GlimmerDFlashRingLayout::glimmer_default(None);
        let layout_4l = GlimmerDFlashRingLayout::glimmer_default(Some(1));

        let ring_5l = GlimmerDFlashRingState::new_for_layout(&device, &layout_5l, 128).unwrap();
        let ring_4l = GlimmerDFlashRingState::new_for_layout(&device, &layout_4l, 128).unwrap();

        assert_eq!(ring_5l.active_layers, vec![0, 1, 2, 3, 4]);
        assert_eq!(ring_4l.active_layers, vec![0, 2, 3, 4]);
        assert_eq!(ring_5l.ring_k.len(), 5);
        assert_eq!(ring_5l.ring_v.len(), 5);
        assert_eq!(ring_4l.ring_k.len(), 4);
        assert_eq!(ring_4l.ring_v.len(), 4);

        // Exact 20.0% smaller KV ring & context-append KV scratch
        assert_eq!(ring_4l.kv_ring_bytes() * 5, ring_5l.kv_ring_bytes() * 4);
        assert_eq!(ring_4l.ctx_kv_bytes() * 5, ring_5l.ctx_kv_bytes() * 4);
        let saved_ring_bytes = ring_5l.resident_bytes() - ring_4l.resident_bytes();
        let expected_per_layer =
            (8 * (2048 - 16) * 128 * 2 * 2) + (128 * 8 * 128 * 2 * 2);
        assert_eq!(saved_ring_bytes, expected_per_layer);
    }

    #[test]
    fn glimmer_selector_int8_cache_footprint_and_top16_recall() {
        let rank = 256usize;
        let mut pred_cache = Int8RowCache::new(rank);
        let mut succ_cache = Int8RowCache::new(rank);

        // 1. Capacity & memory footprint check: 8,192 INT8 rows (2x BF16's 4,096) in ~2.07 MiB/table
        assert_eq!(pred_cache.capacity(), 8192);
        assert_eq!(pred_cache.row_payload_bytes(), 260); // 256 B i8 + 4 B f32 scale vs 512 B BF16
        assert!(
            pred_cache.byte_size() < 2_250_000,
            "Int8RowCache exceeded L2/L3 budget: {} B",
            pred_cache.byte_size()
        );

        // 2. Deterministic synthetic Gaussian-like CandidateSelector vectors (R=256)
        let mut seed = 0x5EED_C0DE_1234_5678u64;
        let mut next_gauss = || -> f32 {
            // Sum of 6 uniforms (Irwin-Hall approximation to N(0, 0.5))
            let mut sum = 0.0f32;
            for _ in 0..6 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                sum += u - 0.5;
            }
            sum * 0.45
        };

        let n_tokens = 256usize;
        let mut pred_bf16 = vec![vec![0u16; rank]; n_tokens];
        let mut succ_bf16 = vec![vec![0u16; rank]; n_tokens];
        for t in 0..n_tokens {
            for r in 0..rank {
                pred_bf16[t][r] = f32_to_bf16_rne(next_gauss());
                succ_bf16[t][r] = f32_to_bf16_rne(next_gauss());
            }
            pred_cache.insert_bf16(t as u32, &pred_bf16[t]);
            succ_cache.insert_bf16(t as u32, &succ_bf16[t]);
        }

        // Verify all 256 inserted rows hit cleanly in the 2-way set-associative cache
        for t in 0..n_tokens {
            assert!(pred_cache.contains(t as u32));
            assert!(succ_cache.contains(t as u32));
        }

        // 3. Evaluate 120 query slots x 64 candidates: compare top-16 recall & top-1 match vs BF16 ref
        let n_queries = 120usize;
        let n_cands = 64usize;
        let top_k = 16usize;
        let mut total_top16_overlap = 0usize;
        let mut top1_matches = 0usize;

        for q_idx in 0..n_queries {
            let pid = (q_idx * 7) % n_tokens;
            let mut hp_bf16 = vec![0u16; rank];
            for r in 0..rank {
                hp_bf16[r] = f32_to_bf16_rne(next_gauss());
            }

            // BF16 reference scaled query
            let mut scaled_bf16 = vec![0.0f32; rank];
            for r in 0..rank {
                let prod = bf16_to_f32(pred_bf16[pid][r]) * bf16_to_f32(hp_bf16[r]);
                scaled_bf16[r] = bf16_to_f32(f32_to_bf16_rne(prod));
            }

            // INT8 cached scaled query
            let (pq, pscale) = pred_cache.get(pid as u32).unwrap();
            let mut scaled_int8 = vec![0.0f32; rank];
            for r in 0..rank {
                scaled_int8[r] = (pq[r] as f32 * pscale) * bf16_to_f32(hp_bf16[r]);
            }

            let mut ref_scores: Vec<(usize, f32)> = Vec::with_capacity(n_cands);
            let mut int8_scores: Vec<(usize, f32)> = Vec::with_capacity(n_cands);

            for c in 0..n_cands {
                let sid = (q_idx * 13 + c * 3) % n_tokens;
                // Add realistic unary logit spread alongside bilinear score
                let unary = next_gauss() * 1.5;

                let mut dot_ref = 0.0f32;
                for r in 0..rank {
                    dot_ref = scaled_bf16[r].mul_add(bf16_to_f32(succ_bf16[sid][r]), dot_ref);
                }
                let (sq, sscale) = succ_cache.get(sid as u32).unwrap();
                let dot_q8 = selector_int8_dot_f32(&scaled_int8, sq, sscale);

                ref_scores.push((c, unary + dot_ref));
                int8_scores.push((c, unary + dot_q8));
            }

            ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            int8_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

            if ref_scores[0].0 == int8_scores[0].0 {
                top1_matches += 1;
            }
            let ref_top16: HashSet<usize> = ref_scores[..top_k].iter().map(|&(c, _)| c).collect();
            let overlap = int8_scores[..top_k]
                .iter()
                .filter(|&&(c, _)| ref_top16.contains(&c))
                .count();
            total_top16_overlap += overlap;
        }

        let top16_recall =
            (total_top16_overlap as f64) / ((n_queries * top_k) as f64);
        let top1_acc = (top1_matches as f64) / (n_queries as f64);
        assert!(
            top16_recall >= 0.98,
            "INT8 selector top-16 recall below 98%: {:.2}%",
            top16_recall * 100.0
        );
        assert!(
            top1_acc >= 0.98,
            "INT8 selector top-1 match below 98%: {:.2}%",
            top1_acc * 100.0
        );
    }

    #[test]
    fn glimmer_think_gear_transitions_and_burst() {
        let mut gear = ThinkGearTracker::with_enabled(ThinkGearProfile::Glimmer, true);
        assert_eq!(gear.max_verify_width(), 16);
        assert_eq!(gear.max_draft_k(), 15);

        // Enter Muse Glimmer reasoning channel (`to=self`)
        assert!(!gear.observe_text("<|start|>assistant to=self<|message|>"));
        assert_eq!(gear.max_verify_width(), 12);

        // Low acceptance tightens verify width to 8 -> 5 (`k = 7 -> 4`)
        gear.observe_acceptance(11, 1);
        assert_eq!(gear.max_verify_width(), 8);
        gear.observe_acceptance(7, 0);
        assert_eq!(gear.max_verify_width(), 5);
        assert_eq!(gear.max_draft_k(), 4);

        // Transition to user channel (`to=user`) immediately bursts to full verify width 16 (`k = 15`)
        assert!(gear.observe_text("<|eom|><|start|>assistant to=user<|message|>"));
        assert_eq!(gear.max_verify_width(), 16);
        assert_eq!(gear.max_draft_k(), 15);
        assert!(gear.is_bursting());

        // High acceptance post-burst sustains full width 16 (`k = 15`)
        for _ in 0..5 {
            gear.observe_acceptance(15, 13);
        }
        assert!(!gear.is_bursting());
        assert_eq!(gear.max_verify_width(), 16);
        assert_eq!(gear.max_draft_k(), 15);
    }

    #[test]
    fn glimmer_swa_ring4_runtime_probe_gpu_test() {
        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let res = probe_glimmer_swa_ring4_direct_l1(&ctx);
        assert!(
            res.failed_reason.is_none(),
            "SWA ring4 probe unexpectedly failed: {:?}",
            res
        );
        assert!(
            res.parity_passed,
            "SWA ring4 probe parity failed: rel_l2={:.3e}, max_diff={:.3e}",
            res.rel_l2, res.max_diff
        );
        assert!(res.rel_l2 < 1e-3, "rel_l2 too high: {}", res.rel_l2);
        assert!(res.max_diff < 5e-3, "max_diff too high: {}", res.max_diff);
        assert_eq!(res.total_pairs, 4);
        assert!(res.wins <= 4);
        assert!(res.onepass_median_us > 0.0 && res.onepass_median_us.is_finite());
        assert!(res.ring4_median_us > 0.0 && res.ring4_median_us.is_finite());

        // Verify process-cached OnceLock returns deterministic cached decision on repeated calls
        let c1 = cached_glimmer_swa_ring4_probe(&ctx);
        let c2 = cached_glimmer_swa_ring4_probe(&ctx);
        assert_eq!(c1.selected, c2.selected);
        assert_eq!(c1.wins, c2.wins);
        assert!(c1.parity_passed);
    }

    #[test]
    fn glimmer_k8v4_kv_memory_and_attention_parity() {
        // 1. Env & CLI parsing
        assert_eq!(GlimmerKvQuant::from_str("q8"), Some(GlimmerKvQuant::Q8));
        assert_eq!(GlimmerKvQuant::from_str("k8v4"), Some(GlimmerKvQuant::K8V4));
        assert_eq!(GlimmerKvQuant::from_str("K8_V4"), Some(GlimmerKvQuant::K8V4));
        assert_eq!(GlimmerKvQuant::from_str("tq4"), Some(GlimmerKvQuant::Tq4));
        assert_eq!(GlimmerKvQuant::from_str("unknown"), None);
        assert_eq!(
            parse_glimmer_kv_quant_env(Some("k8v4"), Some("tq4")),
            GlimmerKvQuant::K8V4
        );
        assert_eq!(
            parse_glimmer_kv_quant_env(None, Some("k8_v4")),
            GlimmerKvQuant::K8V4
        );
        assert_eq!(parse_glimmer_kv_quant_env(None, None), GlimmerKvQuant::Q8);

        // 2. Exact KV memory byte savings: 208 B/head/tok vs 272 B (Q8, -23.53%) and 512 B (BF16, 2.46x smaller)
        let mut ctx = MetalContext::new().expect("MetalContext");
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let (kq_b, ks_b, vq_b, vs_b) = GlimmerKvLayer::row_byte_strides(d, GlimmerKvQuant::K8V4);
        assert_eq!((kq_b, ks_b, vq_b, vs_b), (128, 8, 64, 8));
        assert_eq!(kq_b + ks_b + vq_b + vs_b, 208);

        let kv_q8_layer = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            false,
            GLIMMER_DEFAULT_SLIDING_WINDOW,
            4096,
            GlimmerKvQuant::Q8,
        )
        .unwrap();
        let kv_k8v4_layer = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            false,
            GLIMMER_DEFAULT_SLIDING_WINDOW,
            4096,
            GlimmerKvQuant::K8V4,
        )
        .unwrap();
        assert_eq!(kv_k8v4_layer.resident_bytes(), n_kv * 4096 * 208);
        assert_eq!(kv_q8_layer.resident_bytes(), n_kv * 4096 * 272);
        let savings_vs_q8 =
            1.0 - (kv_k8v4_layer.resident_bytes() as f64) / (kv_q8_layer.resident_bytes() as f64);
        assert!(
            (savings_vs_q8 - (64.0 / 272.0)).abs() < 1e-6,
            "K8V4 savings vs Q8 must be exact 23.53%, got {:.4}%",
            savings_vs_q8 * 100.0
        );

        // 3. GPU write + 1pass + Split-K p1+p2 parity vs Q8 & CPU FP32 reference!
        let pso_qk_q8 = ctx.pipeline("glimmer_qk_norm_rope_kv_write").unwrap();
        let pso_qk_k8v4 = ctx.pipeline("glimmer_kv_write_k8v4").unwrap();
        let pso_attn_q8 = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();
        let pso_attn_k8v4_1p = ctx.pipeline("glimmer_gqa_attn_gated_k8v4_1pass").unwrap();
        let pso_attn_k8v4_p1 = ctx.pipeline("glimmer_gqa_attn_gated_k8v4_p1").unwrap();
        let pso_attn_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();

        let q_norm: Vec<f32> = (0..d).map(|i| 0.90 + 0.0015 * i as f32).collect();
        let k_norm: Vec<f32> = (0..d).map(|i| 1.05 - 0.0015 * i as f32).collect();
        let q_norm_buf = MtlBuffer::from_slice(&ctx.device, &q_norm).unwrap();
        let k_norm_buf = MtlBuffer::from_slice(&ctx.device, &k_norm).unwrap();

        let scale = 1.0f32 / (d as f32).sqrt();
        let mut rng = Rng64::new(0x4B38_5634_2080_CAFEu64);
        let mut rand_bf16 = |n: usize, amp: f32| -> Vec<u16> {
            (0..n)
                .map(|i| {
                    let base = ((i as f32) * 0.017).sin() * 0.10;
                    f32_to_bf16_rne(base + (rng.next_f32() * 2.0 - 1.0) * amp)
                })
                .collect()
        };

        // Test both local SWA (with ring wrap) and global full causal attention, T=1 and T=8
        let cases: &[(usize, usize, usize, u32)] = &[
            (1, 255, 512, 0),
            (8, 260, 512, 256),
            (4, 510, 512, 256),
        ];

        for &(t_len, pos0, k_cap, window) in cases {
            let total_toks = pos0 + t_len;
            let q_all = rand_bf16(total_toks * n_q * d, 0.45);
            let k_all = rand_bf16(total_toks * n_kv * d, 0.45);
            let v_all = rand_bf16(total_toks * n_kv * d, 0.45);
            let g_cur = rand_bf16(t_len * n_q * d, 1.1);

            let q_in_q8 = MtlBuffer::from_slice(&ctx.device, &q_all).unwrap();
            let q_in_k8v4 = MtlBuffer::from_slice(&ctx.device, &q_all).unwrap();
            let k_in_buf = MtlBuffer::from_slice(&ctx.device, &k_all).unwrap();
            let v_in_buf = MtlBuffer::from_slice(&ctx.device, &v_all).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_cur).unwrap();

            let kv_q8 = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                window > 0,
                if window > 0 { k_cap - GLIMMER_MAX_PREFILL_CHUNK.min(k_cap / 2) } else { 2048 },
                k_cap,
                GlimmerKvQuant::Q8,
            )
            .unwrap();
            let kv_k8v4 = GlimmerKvLayer::new_with_quant(
                &ctx.device,
                n_kv,
                d,
                window > 0,
                if window > 0 { k_cap - GLIMMER_MAX_PREFILL_CHUNK.min(k_cap / 2) } else { 2048 },
                k_cap,
                GlimmerKvQuant::K8V4,
            )
            .unwrap();
            let eff_k_cap = kv_k8v4.k_cap;
            let eff_window = if window > 0 { window.min(eff_k_cap as u32) } else { 0 };

            let out_q8 = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_k8v4_1p = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_k8v4_sp = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let splits = 4u32;
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();

            let qk_p = GlimmerQkRopeKvParams {
                t: total_toks as u32,
                pos0: 0,
                k_cap: eff_k_cap as u32,
                window: eff_window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                q_row_stride: (n_q * d) as u32,
                k_row_stride: (n_kv * d) as u32,
                v_row_stride: (n_kv * d) as u32,
                rope_mode: if eff_window > 0 { 1 } else { 0 },
                eps: GLIMMER_DEFAULT_RMS_EPS,
                neg_log2_step: -0.29580576,
                tree_depths: [0; 4],
                is_tree: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let attn_p = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: eff_k_cap as u32,
                window: eff_window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: 0,
                pad1: 0,
                pad2: 0,
                tree_depths: [0; 4],
                tree_anc_mask: [0; 8],
            };
            let mut attn_sp_p = attn_p;
            attn_sp_p.splits = splits;

            let q_cur_byte_off = pos0 * n_q * d * 2;
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_qk_q8,
                &[
                    (q_in_q8.raw(), 0),
                    (k_in_buf.raw(), 0),
                    (v_in_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q_in_q8.raw(), 0),
                    (kv_q8.k_q.raw(), 0),
                    (kv_q8.k_s.raw(), 0),
                    (kv_q8.v_q.raw(), 0),
                    (kv_q8.v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk_p))],
                (n_q + 2 * n_kv, total_toks, 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_qk_k8v4,
                &[
                    (q_in_k8v4.raw(), 0),
                    (k_in_buf.raw(), 0),
                    (v_in_buf.raw(), 0),
                    (q_norm_buf.raw(), 0),
                    (k_norm_buf.raw(), 0),
                    (q_in_k8v4.raw(), 0),
                    (kv_k8v4.k_q.raw(), 0),
                    (kv_k8v4.k_s.raw(), 0),
                    (kv_k8v4.v_q.raw(), 0),
                    (kv_k8v4.v_s.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&qk_p))],
                (n_q + 2 * n_kv, total_toks, 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_q8,
                &[
                    (q_in_q8.raw(), q_cur_byte_off),
                    (kv_q8.k_q.raw(), 0),
                    (kv_q8.k_s.raw(), 0),
                    (kv_q8.v_q.raw(), 0),
                    (kv_q8.v_s.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_q8.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn_p))],
                (1, n_kv, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_k8v4_1p,
                &[
                    (q_in_k8v4.raw(), q_cur_byte_off),
                    (kv_k8v4.k_q.raw(), 0),
                    (kv_k8v4.k_s.raw(), 0),
                    (kv_k8v4.v_q.raw(), 0),
                    (kv_k8v4.v_s.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_k8v4_1p.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&attn_p))],
                (1, n_kv, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_k8v4_p1,
                &[
                    (q_in_k8v4.raw(), q_cur_byte_off),
                    (kv_k8v4.k_q.raw(), 0),
                    (kv_k8v4.k_s.raw(), 0),
                    (kv_k8v4.v_q.raw(), 0),
                    (kv_k8v4.v_s.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_k8v4_sp.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&attn_sp_p))],
                (1, n_kv, t_len * splits as usize),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_p2,
                &[
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_k8v4_sp.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&attn_sp_p))],
                (1, n_q, t_len),
                (32, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            // Verify K buffers of K8V4 are 100% bit-identical to Q8!
            assert_eq!(
                kv_k8v4.k_q.as_slice::<u8>(kv_k8v4.k_q.len()),
                kv_q8.k_q.as_slice::<u8>(kv_q8.k_q.len()),
                "K8V4 keys must be bit-identical to Q8_0"
            );
            assert_eq!(
                kv_k8v4.k_s.as_slice::<u8>(kv_k8v4.k_s.len()),
                kv_q8.k_s.as_slice::<u8>(kv_q8.k_s.len()),
                "K8V4 key scales must be bit-identical to Q8_0"
            );

            let o_q8 = out_q8.as_slice::<u16>(t_len * n_q * d);
            let o_1p = out_k8v4_1p.as_slice::<u16>(t_len * n_q * d);
            let o_sp = out_k8v4_sp.as_slice::<u16>(t_len * n_q * d);

            let cosine = |a: &[u16], b: &[u16]| -> f64 {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&ua, &ub) in a.iter().zip(b.iter()) {
                    let fa = bf16_to_f32(ua) as f64;
                    let fb = bf16_to_f32(ub) as f64;
                    assert!(fa.is_finite() && fb.is_finite(), "NaN/Inf in K8V4 output");
                    dot += fa * fb;
                    na += fa * fa;
                    nb += fb * fb;
                }
                dot / (na.sqrt() * nb.sqrt()).max(1e-12)
            };

            let cos_1p = cosine(o_q8, o_1p);
            let cos_sp = cosine(o_q8, o_sp);
            let cos_1p_vs_sp = cosine(o_1p, o_sp);
            assert!(
                cos_1p >= 0.996,
                "K8V4 1pass vs Q8 cosine too low for T={t_len}, pos0={pos0}, w={eff_window}: {cos_1p:.6}"
            );
            assert!(
                cos_sp >= 0.996,
                "K8V4 p1+p2 vs Q8 cosine too low for T={t_len}, pos0={pos0}, w={eff_window}: {cos_sp:.6}"
            );
            assert!(
                cos_1p_vs_sp >= 0.9999,
                "K8V4 1pass vs Split-K mismatch for T={t_len}, pos0={pos0}, w={eff_window}: {cos_1p_vs_sp:.6}"
            );
        }

        // 4. Verify `glimmer_compact_kv_tree_k8v4` compacts non-sequential winning branch bit-exactly
        let pso_compact_k8v4 = ctx.pipeline("glimmer_compact_kv_tree_k8v4").unwrap();
        let k_cap = 32usize;
        let pos0 = 4usize;
        let kv_tree = GlimmerKvLayer::new_with_quant(
            &ctx.device,
            n_kv,
            d,
            false,
            2048,
            k_cap,
            GlimmerKvQuant::K8V4,
        )
        .unwrap();
        // Fill unique deterministic bytes per (head, slot)
        {
            let kq = kv_tree.k_q.as_mut_slice::<u8>(n_kv * k_cap * 128);
            let ks = kv_tree.k_s.as_mut_slice::<u8>(n_kv * k_cap * 8);
            let vq = kv_tree.v_q.as_mut_slice::<u8>(n_kv * k_cap * 64);
            let vs = kv_tree.v_s.as_mut_slice::<u8>(n_kv * k_cap * 8);
            for h in 0..n_kv {
                for s in 0..k_cap {
                    for i in 0..128 {
                        kq[(h * k_cap + s) * 128 + i] = ((h * 37 + s * 13 + i) & 0xFF) as u8;
                    }
                    for i in 0..64 {
                        vq[(h * k_cap + s) * 64 + i] = ((h * 53 + s * 19 + i + 7) & 0xFF) as u8;
                    }
                    for i in 0..8 {
                        ks[(h * k_cap + s) * 8 + i] = ((h * 11 + s * 5 + i) & 0xFF) as u8;
                        vs[(h * k_cap + s) * 8 + i] = ((h * 29 + s * 7 + i + 3) & 0xFF) as u8;
                    }
                }
            }
        }
        let orig_kq = kv_tree.k_q.as_slice::<u8>(n_kv * k_cap * 128).to_vec();
        let orig_ks = kv_tree.k_s.as_slice::<u8>(n_kv * k_cap * 8).to_vec();
        let orig_vq = kv_tree.v_q.as_slice::<u8>(n_kv * k_cap * 64).to_vec();
        let orig_vs = kv_tree.v_s.as_slice::<u8>(n_kv * k_cap * 8).to_vec();

        let win_path: [u8; 4] = [0, 3, 5, 7];
        let cp = GlimmerCompactKvTreeParams {
            pos0: pos0 as u32,
            k_cap: k_cap as u32,
            window: 0,
            num_kv_heads: n_kv as u32,
            keep: win_path.len() as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            win_nodes: pack_u8_16(&win_path),
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_1d(
            &enc,
            pso_compact_k8v4,
            &[
                (kv_tree.k_q.raw(), 0),
                (kv_tree.k_s.raw(), 0),
                (kv_tree.v_q.raw(), 0),
                (kv_tree.v_s.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&cp))],
            (n_kv, 1, 1),
            (32, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none());

        let got_kq = kv_tree.k_q.as_slice::<u8>(n_kv * k_cap * 128);
        let got_ks = kv_tree.k_s.as_slice::<u8>(n_kv * k_cap * 8);
        let got_vq = kv_tree.v_q.as_slice::<u8>(n_kv * k_cap * 64);
        let got_vs = kv_tree.v_s.as_slice::<u8>(n_kv * k_cap * 8);
        for h in 0..n_kv {
            for (d_idx, &src_node) in win_path.iter().enumerate() {
                let dst_s = pos0 + d_idx;
                let src_s = pos0 + src_node as usize;
                assert_eq!(
                    &got_kq[(h * k_cap + dst_s) * 128..(h * k_cap + dst_s + 1) * 128],
                    &orig_kq[(h * k_cap + src_s) * 128..(h * k_cap + src_s + 1) * 128]
                );
                assert_eq!(
                    &got_ks[(h * k_cap + dst_s) * 8..(h * k_cap + dst_s + 1) * 8],
                    &orig_ks[(h * k_cap + src_s) * 8..(h * k_cap + src_s + 1) * 8]
                );
                assert_eq!(
                    &got_vq[(h * k_cap + dst_s) * 64..(h * k_cap + dst_s + 1) * 64],
                    &orig_vq[(h * k_cap + src_s) * 64..(h * k_cap + src_s + 1) * 64]
                );
                assert_eq!(
                    &got_vs[(h * k_cap + dst_s) * 8..(h * k_cap + dst_s + 1) * 8],
                    &orig_vs[(h * k_cap + src_s) * 8..(h * k_cap + src_s + 1) * 8]
                );
            }
        }
    }

    #[test]
    fn glimmer_bulk_copy_trigger_sizing_and_rollback_tests() {
        // 1. Off-by-default & env parsing
        assert!(!parse_glimmer_bulk_copy_env(None, None));
        assert!(parse_glimmer_bulk_copy_env(Some("1"), None));
        assert!(parse_glimmer_bulk_copy_env(None, Some("true")));
        assert!(!parse_glimmer_bulk_copy_env(Some("0"), Some("1")));
        if std::env::var_os("GLIMMER_BULK_COPY").is_none()
            && std::env::var_os("PEWTER_BULK_COPY").is_none()
        {
            let cfg = GlimmerConfig::for_model(PathBuf::from("nonexistent.gguf"));
            assert!(!cfg.bulk_copy, "bulk_copy must be opt-in (off by default)");
        }

        // 2. Trigger threshold (3 consecutive full blocks) + min_pos gating + chunk sizing (64 vs 128)
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(false, 5, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, 256),
            None
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 2, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, 256),
            None
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2050, GLIMMER_BULK_COPY_MIN_POS, 128, 256),
            None
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2051, GLIMMER_BULK_COPY_MIN_POS, 15, 256),
            None
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2051, GLIMMER_BULK_COPY_MIN_POS, 128, 256),
            Some(128)
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2051, GLIMMER_BULK_COPY_MIN_POS, 100, 256),
            Some(64)
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2051, GLIMMER_BULK_COPY_MIN_POS, 128, 70),
            Some(64)
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2051, GLIMMER_BULK_COPY_MIN_POS, 45, 256),
            Some(40)
        );
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 2051, GLIMMER_BULK_COPY_MIN_POS, 16, 256),
            Some(16)
        );
        // Custom min_pos for tests works cleanly
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 128, 64, 128, 128),
            Some(128)
        );

        // 3. Exact mid-chunk mismatch rollback (greedy multi-batch 8-row early exit)
        let drafts: Vec<u32> = (10..74).collect(); // 64 drafts
        let pre_pos = 2100usize;
        // Suppose mismatch occurs at draft index 19 (batch 2, row 3: expects 29, target predicts 999)
        let mut batches_eval = 0usize;
        let mut verdict = None;
        for row_start in (0..drafts.len() + 1).step_by(8) {
            batches_eval += 1;
            let batch_rows = 8usize.min(drafts.len() + 1 - row_start);
            let mut argmax = Vec::with_capacity(batch_rows);
            for r in 0..batch_rows {
                let g = row_start + r;
                if g == 19 {
                    argmax.push(999);
                } else if g < drafts.len() {
                    argmax.push(drafts[g]);
                } else {
                    argmax.push(777);
                }
            }
            if let BulkCopyBatchVerdict::Done {
                n_accepted,
                next_tok,
            } = verify_bulk_copy_batch_greedy(&drafts, row_start, &argmax)
            {
                verdict = Some((n_accepted, next_tok));
                break;
            }
        }
        assert_eq!(batches_eval, 3, "must early-exit on batch 2 (rows 16..24)");
        assert_eq!(verdict, Some((19, 999)));
        let keep = 19 + 1;
        assert_eq!(pre_pos + keep, 2120, "exact rollback pos after mid-chunk mismatch");

        // 4. Full 64-draft accept + bonus token across 9 batches (65 rows)
        let mut full_verdict = None;
        for row_start in (0..drafts.len() + 1).step_by(8) {
            let batch_rows = 8usize.min(drafts.len() + 1 - row_start);
            let mut argmax = Vec::with_capacity(batch_rows);
            for r in 0..batch_rows {
                let g = row_start + r;
                argmax.push(if g < drafts.len() { drafts[g] } else { 888 });
            }
            if let BulkCopyBatchVerdict::Done {
                n_accepted,
                next_tok,
            } = verify_bulk_copy_batch_greedy(&drafts, row_start, &argmax)
            {
                full_verdict = Some((n_accepted, next_tok));
                break;
            }
        }
        assert_eq!(full_verdict, Some((64, 888)));

        // 5. Sampled exact verification mid-chunk mismatch (identical distribution to 1-by-1 sampling)
        let vocab = 16usize;
        let drafts_s: Vec<u32> = vec![3, 5, 7, 9, 11, 13, 2, 4, 6, 8];
        let mut logits_all = vec![-20.0f32; (drafts_s.len() + 1) * vocab];
        for (i, &d_tok) in drafts_s.iter().enumerate() {
            // Make rows 0..4 deterministic on d_tok, row 4 deterministic on token 1 (mismatch!)
            let winner = if i == 4 { 1usize } else { d_tok as usize };
            logits_all[i * vocab + winner] = 20.0;
        }
        logits_all[drafts_s.len() * vocab + 15] = 20.0;
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
        };
        let mut rng = Rng64::new(0xB01C_C097);
        let v_batch0 = verify_bulk_copy_batch_exact(
            &drafts_s,
            0,
            8,
            &logits_all[..8 * vocab],
            vocab,
            vocab,
            params,
            &mut rng,
        );
        assert_eq!(
            v_batch0,
            BulkCopyBatchVerdict::Done {
                n_accepted: 4,
                next_tok: 1
            }
        );
    }

    #[test]
    fn glimmer_r2_kvshare_splits_and_gpu_parity() {
        // 1. Pure dispatch gating & Split-K sizing
        assert!(!use_glimmer_r2_kvshare_with(false, GlimmerKvQuant::Q8, 32, 2, 4));
        assert!(!use_glimmer_r2_kvshare_with(true, GlimmerKvQuant::Q8, 32, 2, 1));
        assert!(!use_glimmer_r2_kvshare_with(true, GlimmerKvQuant::K8V4, 32, 2, 4));
        assert!(!use_glimmer_r2_kvshare_with(true, GlimmerKvQuant::Q8, 16, 2, 4));
        assert!(use_glimmer_r2_kvshare_with(true, GlimmerKvQuant::Q8, 32, 2, 2));
        assert!(use_glimmer_r2_kvshare_with(true, GlimmerKvQuant::Q8, 32, 2, 16));
        assert_eq!(choose_glimmer_r2_splits(1, 4096), 1);
        assert_eq!(choose_glimmer_r2_splits(4, 128), 1);
        assert!(choose_glimmer_r2_splits(4, 2048) >= 4);
        assert!(choose_glimmer_r2_splits(16, 8192) >= 4);
        assert_eq!(choose_glimmer_r2_splits(64, 8192), 1);

        // 2. GPU numerical parity: R=2 KV-sharing (splits=1 direct + splits=4 + p2) vs 1pass
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let pso_ref = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();
        let pso_r2_p1 = ctx.pipeline("glimmer_gqa_attn_gated_r2_p1").unwrap();
        let pso_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut rng = Rng64::new(0x5232_4B56_5348_0001u64);

        let k_cap = 512usize;
        let k_q: Vec<i8> = (0..n_kv * k_cap * d)
            .map(|i| {
                let trend = ((i % d) as f32 * 0.15).sin() * 40.0;
                (trend + (rng.next_f32() * 2.0 - 1.0) * 70.0)
                    .round()
                    .clamp(-125.0, 125.0) as i8
            })
            .collect();
        let v_q: Vec<i8> = (0..n_kv * k_cap * d)
            .map(|i| {
                let trend = ((i % d) as f32 * 0.11).cos() * 48.0;
                (trend + (rng.next_f32() * 2.0 - 1.0) * 60.0)
                    .round()
                    .clamp(-125.0, 125.0) as i8
            })
            .collect();
        let k_s: Vec<u16> = (0..n_kv * k_cap * 4)
            .map(|_| f16::from_f32(0.008 + rng.next_f32() * 0.010).to_bits())
            .collect();
        let v_s: Vec<u16> = (0..n_kv * k_cap * 4)
            .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.006).to_bits())
            .collect();

        let kq_buf = MtlBuffer::from_slice(&ctx.device, &k_q).unwrap();
        let ks_buf = MtlBuffer::from_slice(&ctx.device, &k_s).unwrap();
        let vq_buf = MtlBuffer::from_slice(&ctx.device, &v_q).unwrap();
        let vs_buf = MtlBuffer::from_slice(&ctx.device, &v_s).unwrap();

        let tree_spec = GlimmerTreeSpec::from_parents_and_depths(
            &[-1, 0, 1, 0, 3, 1],
            &[0, 1, 2, 1, 2, 2],
        );
        // (t_len, pos0, window, is_tree)
        let cases: &[(usize, usize, u32, bool)] = &[
            (2, 260, 0, false),
            (3, 260, 0, false),
            (8, 260, 0, false),
            (5, 510, 256, false),
            (6, 300, 256, true),
        ];

        for &(t_len, pos0, window, is_tree) in cases {
            let q_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|i| {
                    let trend = ((i % d) as f32 * 0.15).sin() * 0.55;
                    f32_to_bf16_rne(trend + (rng.next_f32() * 2.0 - 1.0) * 0.85)
                })
                .collect();
            let g_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.2))
                .collect();
            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_bf16).unwrap();
            let out_ref = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_r2_1 = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();
            let out_r2_sp = MtlBuffer::alloc(&ctx.device, t_len * n_q * d * 2).unwrap();

            let splits = 4usize;
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits * 4).unwrap();

            let ap = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: k_cap as u32,
                window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: u32::from(is_tree),
                pad1: 0,
                pad2: 0,
                tree_depths: if is_tree { tree_spec.tree_depths } else { [0; 4] },
                tree_anc_mask: if is_tree { tree_spec.tree_anc_mask } else { [0; 8] },
            };
            let mut ap_sp = ap;
            ap_sp.splits = splits as u32;
            let q_pairs = t_len.div_ceil(2);

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_ref,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_ref.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&ap))],
                (1, n_kv, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_r2_p1,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_r2_1.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&ap))],
                (1, n_kv, q_pairs),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_r2_p1,
                &[
                    (q_buf.raw(), 0),
                    (kq_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vq_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_r2_sp.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&ap_sp))],
                (1, n_kv, q_pairs * splits),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_p2,
                &[
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                    (g_buf.raw(), 0),
                    (out_r2_sp.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&ap_sp))],
                (1, n_q, t_len),
                (32, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in R=2 test: {:?}", cb.error());

            let n_elem = t_len * n_q * d;
            let ref_u = out_ref.as_slice::<u16>(n_elem);
            for (tag, got_u) in [
                ("splits=1", out_r2_1.as_slice::<u16>(n_elem)),
                ("splits=4+p2", out_r2_sp.as_slice::<u16>(n_elem)),
            ] {
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                let mut max_diff = 0.0f32;
                for i in 0..n_elem {
                    let a = bf16_to_f32(ref_u[i]);
                    let b = bf16_to_f32(got_u[i]);
                    assert!(a.is_finite() && b.is_finite(), "Non-finite in R=2 {tag}");
                    let diff = (a - b).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    sum_sq_err += (diff as f64) * (diff as f64);
                    sum_sq_ref += (a as f64) * (a as f64);
                }
                let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                assert!(
                    rel_l2 < 1e-3 && max_diff < 5e-3,
                    "R=2 KV-share ({tag}) mismatch for T={t_len}, w={window}, tree={is_tree}: rel_l2={rel_l2:.3e}, max_diff={max_diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn glimmer_round_cost_table_winsorized_and_epoch_moved_isolation() {
        // 1. WinsorRing5 exact 1..5 estimator + outlier immunity
        let mut ring = WinsorRing5::default();
        assert!(ring.is_empty());
        assert_eq!(ring.estimate(), None);
        ring.push(100.0);
        assert!((ring.estimate().unwrap() - 100.0).abs() < 1e-9);
        ring.push(102.0);
        assert!((ring.estimate().unwrap() - 101.0).abs() < 1e-9);
        ring.push(98.0);
        assert!((ring.estimate().unwrap() - 100.0).abs() < 1e-9);
        ring.push(5000.0); // huge preemption spike!
        // Sorted = [98, 100, 102, 5000] -> inner mean = 101.0 (completely ignores 5000!)
        assert!((ring.estimate().unwrap() - 101.0).abs() < 1e-9);
        ring.push(101.0);
        // Sorted = [98, 100, 101, 102, 5000] -> 20%-winsorized = (200 + 101 + 204)/5 = 101.0!
        assert!((ring.estimate().unwrap() - 101.0).abs() < 1e-9);
        // Push low dip (1.0) overwriting 100.0 -> [1, 98, 101, 102, 5000] -> (196 + 101 + 204)/5 = 100.2
        ring.push(1.0);
        assert!((ring.estimate().unwrap() - 100.2).abs() < 1e-9);

        // 2. `epoch_moved` isolation drops the exact post-prefill/eviction tail observation
        let mut tbl = GlimmerRoundCostTable::new(false);
        assert!(!tbl.is_epoch_moved());
        tbl.mark_epoch_moved();
        assert!(tbl.is_epoch_moved());
        assert_eq!(tbl.epoch(), 1);
        // First observation right after prefill has a huge async tail spike (8,500 ms) -> MUST be dropped!
        assert!(!tbl.observe_round(8, Some(65.0), 8500.0, Some(4.0)));
        assert!(!tbl.is_epoch_moved());
        assert_eq!(tbl.dropped_observations, 1);
        assert_eq!(tbl.recorded_observations, 0);
        assert_eq!(tbl.sample_count(8), 0);

        // Next valid decode round IS recorded cleanly
        assert!(tbl.observe_round(8, Some(60.0), 210.0, Some(3.5)));
        assert_eq!(tbl.recorded_observations, 1);
        assert_eq!(tbl.sample_count(8), 1);
        assert!((tbl.draft_cost_ms() - 60.0).abs() < 1e-6);
        assert!((tbl.append_cost_ms() - 3.5).abs() < 1e-6);

        // 3. Monotonicity invariant even when noisy wider bucket reports slightly smaller latency
        assert!(tbl.observe_round(4, None, 190.0, None));
        assert!(tbl.observe_round(5, None, 175.0, None)); // noisy inversion!
        for w in 1..GLIMMER_MAX_VERIFY_T {
            assert!(
                tbl.verify_cost_ms(w) <= tbl.verify_cost_ms(w + 1) + 1e-9,
                "verify_cost_ms must be non-decreasing at w={w}: {} > {}",
                tbl.verify_cost_ms(w),
                tbl.verify_cost_ms(w + 1)
            );
        }
        assert!(tbl.round_cost_ms(2) > tbl.round_cost_ms(1));
    }

    #[test]
    fn glimmer_roofline_tree_monotonicity_and_zero_kld_validity() {
        // Construct a valid 16-node branching DFlash-2 tree:
        //   spine: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 (high -> decaying probs)
        //   branches off root 0 and node 1 (medium -> low-EV leaves)
        let make_tree = |scale_p: f32| -> GlimmerDraftTree {
            let parents: Vec<i32> = vec![
                -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 10, 1, 12, 2, 3,
            ];
            let depths: Vec<u8> = vec![
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 2, 3, 3, 4,
            ];
            let tokens: Vec<u32> = (100..116).collect();
            let raw_steps: [f32; 16] = [
                1.0, 0.92, 0.88, 0.84, 0.78, 0.72, 0.60, 0.45, 0.30, 0.20,
                0.35, 0.55, 0.28, 0.40, 0.18, 0.12,
            ];
            let mut step_probs = vec![1.0f32; 16];
            let mut cum_probs = vec![1.0f32; 16];
            for i in 1..16 {
                step_probs[i] = (raw_steps[i] * scale_p).clamp(0.0, 1.0);
                cum_probs[i] = cum_probs[parents[i] as usize] * step_probs[i];
            }
            let t = GlimmerDraftTree {
                tokens,
                parents,
                depths,
                cum_probs,
                step_probs,
            };
            t.validate_invariants().expect("initial synthetic tree valid");
            t
        };

        let cost_tbl = GlimmerRoundCostTable::new(false);
        let tree_base = make_tree(1.0);

        // 1. Monotonicity in confidence calibration `cal`: higher `cal` => non-decreasing m*
        let mut prev_m = 0usize;
        for &cal in &[0.45f64, 0.60, 0.80, 1.00, 1.20] {
            let m = choose_roofline_glimmer_tree_m(&tree_base, 16, cal, &cost_tbl);
            assert!(
                m >= prev_m,
                "roofline tree width must be monotonic in cal: cal={cal}, m={m} < prev={prev_m}"
            );
            prev_m = m;
        }
        assert!(prev_m >= 5, "high-confidence tree should keep >= 5 nodes, got {prev_m}");

        // 2. Low-confidence tree aborts cleanly to standalone T=1 (`m* = 1`)
        let tree_low = make_tree(0.15);
        assert_eq!(
            choose_roofline_glimmer_tree_m(&tree_low, 16, 1.0, &cost_tbl),
            1,
            "very low confidence tree must abort to T=1"
        );

        // 3. Monotonicity in wider-tier verify cost: making m=9..16 much slower prunes leaves <= 8
        let mut cost_steep = GlimmerRoundCostTable::new(false);
        for w in 9..=16 {
            for _ in 0..5 {
                cost_steep.observe_round(w, Some(60.0), 900.0, Some(4.0));
            }
        }
        let m_normal = choose_roofline_glimmer_tree_m(&tree_base, 16, 1.0, &cost_tbl);
        let m_steep = choose_roofline_glimmer_tree_m(&tree_base, 16, 1.0, &cost_steep);
        assert!(
            m_steep <= m_normal && m_steep <= 8,
            "steep tier-3 cost must prune tree to <= 8 (normal={m_normal}, steep={m_steep})"
        );

        // 4. Chain selector monotonicity
        let chain_p = [0.90f32, 0.85, 0.80, 0.70, 0.55, 0.35, 0.15, 0.05];
        let k_low = choose_roofline_glimmer_k(&chain_p, 8, 0.50, &cost_tbl);
        let k_mid = choose_roofline_glimmer_k(&chain_p, 8, 0.85, &cost_tbl);
        let k_hi = choose_roofline_glimmer_k(&chain_p, 8, 1.15, &cost_tbl);
        assert!(k_low <= k_mid && k_mid <= k_hi, "chain k must be monotonic: {k_low} <= {k_mid} <= {k_hi}");
        assert_eq!(choose_roofline_glimmer_k(&[0.10, 0.10, 0.10], 3, 1.0, &cost_tbl), 0);

        // 5. Pruned tree satisfies all invariants AND produces 0.000-KLD lossless verification!
        let mut pruned = make_tree(1.0);
        let m_kept = prune_draft_tree_roofline(&mut pruned, 16, 1.0, &cost_steep);
        assert!(m_kept >= 2 && m_kept <= 8);
        assert_eq!(pruned.len(), m_kept);
        pruned
            .validate_invariants()
            .expect("roofline-pruned tree must remain parent-closed & topologically valid");

        // Monte Carlo 0.000-KLD check at root row 0 over a small vocab = 128
        let vocab = 128usize;
        let mut logits_all = vec![-3.0f32; m_kept * vocab];
        for r in 0..m_kept {
            logits_all[r * vocab + 101] = 2.6;
            logits_all[r * vocab + 110] = 2.1;
            logits_all[r * vocab + 5] = 1.8;
            logits_all[r * vocab + 7] = 1.2;
        }
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
        };
        let expected_p = compute_probs_top_p(&logits_all[..vocab], params);
        let trials = 20_000usize;
        let mut counts = vec![0usize; vocab];
        let mut rng = Rng64::new(0x7200_F11E_0000_C1D0u64);
        for _ in 0..trials {
            let (emitted, _wpath) = glimmer_verify_tree_speculative_exact(
                &pruned.tokens,
                &pruned.parents,
                &logits_all,
                vocab,
                vocab,
                params,
                &mut rng,
            );
            counts[emitted[0] as usize] += 1;
        }
        let tv: f64 = 0.5
            * expected_p
                .iter()
                .enumerate()
                .map(|(i, &p)| ((counts[i] as f64 / trials as f64) - p as f64).abs())
                .sum::<f64>();
        assert!(
            tv < 0.015,
            "Roofline-pruned tree verification TV distance too large: {tv:.4}"
        );
    }

    #[test]
    fn glimmer_verify_b24_and_partial_tile_trim_gpu_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(
            &[
                ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
                ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
            ],
            None,
        )
        .expect("compile q4k_gemv + iq_gemv");

        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        let m = 128usize;
        let n = 512usize;
        let n_sb = n / 256;
        let mut rng = Rng64::new(0xB240_711E_7814_0001u64);

        let make_q4k = |rng: &mut Rng64| -> Vec<u8> {
            let mut raw = vec![0u8; m * n_sb * 144];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw[bi * 144..(bi + 1) * 144];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.003).to_bits();
                let dm_bits = f16::from_f32(0.001 + rng.next_f32() * 0.002).to_bits();
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
            }
            raw
        };
        let make_q6k = |rng: &mut Rng64| -> Vec<u8> {
            let mut raw = vec![0u8; m * n_sb * 210];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw[bi * 210..(bi + 1) * 210];
                for byte in blk[0..192].iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                for s in blk[192..208].iter_mut() {
                    *s = ((rng.next_u64() % 31) as i8 - 15) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.003).to_bits();
                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            raw
        };

        let w_q4k_a = MtlBuffer::from_slice(&ctx.device, &make_q4k(&mut rng)).unwrap();
        let w_q4k_b = MtlBuffer::from_slice(&ctx.device, &make_q4k(&mut rng)).unwrap();
        let w_q6k = MtlBuffer::from_slice(&ctx.device, &make_q6k(&mut rng)).unwrap();

        let max_b = 100usize;
        let x_bf16: Vec<u16> = (0..max_b * n)
            .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.6))
            .collect();
        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();

        // 1. Specialized B=2, 3, 4 Q4_K GEMV / SwiGLU / LM Head must be 0-ULP bit-exact with t24!
        let pso_g24 = ctx.pipeline("q4k_gemv_t24").unwrap();
        let pso_sw24 = ctx.pipeline("q4k_swiglu_pair_t24").unwrap();
        let pso_lm24 = ctx.pipeline("q4k_lm_head_t24").unwrap();
        for b in [2usize, 3, 4] {
            let pso_g = ctx.pipeline(&format!("q4k_gemv_t{b}")).unwrap();
            let pso_sw = ctx.pipeline(&format!("q4k_swiglu_pair_t{b}")).unwrap();
            let pso_lm = ctx.pipeline(&format!("q4k_lm_head_t{b}")).unwrap();

            let y_ref = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let y_sp = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let sw_ref = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let sw_sp = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let lm_ref = MtlBuffer::alloc(&ctx.device, b * m * 4).unwrap();
            let lm_sp = MtlBuffer::alloc(&ctx.device, b * m * 4).unwrap();

            let p_gemv = Q4kGemvParams {
                m: m as u32,
                n: n as u32,
                b: b as u32,
                out_f32: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let p_lm = Q4kGemvParams {
                out_f32: 1,
                logit_scale: 0.25,
                softcap: 20.0,
                ..p_gemv
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_g24,
                &[(x_buf.raw(), 0), (w_q4k_a.raw(), 0), (y_ref.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_gemv))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_g,
                &[(x_buf.raw(), 0), (w_q4k_a.raw(), 0), (y_sp.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_gemv))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_sw24,
                &[
                    (x_buf.raw(), 0),
                    (w_q4k_a.raw(), 0),
                    (w_q4k_b.raw(), 0),
                    (sw_ref.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_gemv))],
                (m.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_sw,
                &[
                    (x_buf.raw(), 0),
                    (w_q4k_a.raw(), 0),
                    (w_q4k_b.raw(), 0),
                    (sw_sp.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_gemv))],
                (m.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_lm24,
                &[(x_buf.raw(), 0), (w_q4k_a.raw(), 0), (lm_ref.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_lm))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_lm,
                &[(x_buf.raw(), 0), (w_q4k_a.raw(), 0), (lm_sp.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_lm))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in B={b} test: {:?}", cb.error());

            assert_eq!(
                y_sp.as_slice::<u16>(b * m),
                y_ref.as_slice::<u16>(b * m),
                "q4k_gemv_t{b} must be 0-ULP bit-exact with t24"
            );
            assert_eq!(
                sw_sp.as_slice::<u16>(b * m),
                sw_ref.as_slice::<u16>(b * m),
                "q4k_swiglu_pair_t{b} must be 0-ULP bit-exact with t24"
            );
            assert_eq!(
                lm_sp.as_slice::<u32>(b * m),
                lm_ref.as_slice::<u32>(b * m),
                "q4k_lm_head_t{b} must be 0-ULP bit-exact with t24"
            );
        }

        // 2. Dedicated B<=8 IQ smallb & lm_head_batch_b8 must be 0-ULP bit-exact with smallb / batch!
        {
            let b = 6usize;
            let p_g = Q4kGemvParams {
                m: m as u32,
                n: n as u32,
                b: b as u32,
                out_f32: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let p_l = Q4kGemvParams {
                out_f32: 1,
                logit_scale: 0.25,
                softcap: 20.0,
                ..p_g
            };
            let y_ref = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let y_b8 = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let l_ref = MtlBuffer::alloc(&ctx.device, b * m * 4).unwrap();
            let l_b8 = MtlBuffer::alloc(&ctx.device, b * m * 4).unwrap();
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("iq_q6k_gemv_smallb").unwrap(),
                &[
                    (x_buf.raw(), 0),
                    (w_q6k.raw(), 0),
                    (y_ref.raw(), 0),
                    (iq_tables.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_g))],
                (m.div_ceil(64), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("iq_q6k_gemv_smallb_b8").unwrap(),
                &[
                    (x_buf.raw(), 0),
                    (w_q6k.raw(), 0),
                    (y_b8.raw(), 0),
                    (iq_tables.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_g))],
                (m.div_ceil(64), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("iq_q6k_lm_head_batch").unwrap(),
                &[
                    (x_buf.raw(), 0),
                    (w_q6k.raw(), 0),
                    (l_ref.raw(), 0),
                    (iq_tables.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_l))],
                (m.div_ceil(64), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("iq_q6k_lm_head_batch_b8").unwrap(),
                &[
                    (x_buf.raw(), 0),
                    (w_q6k.raw(), 0),
                    (l_b8.raw(), 0),
                    (iq_tables.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_l))],
                (m.div_ceil(64), 1, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in IQ b8 test: {:?}", cb.error());
            assert_eq!(y_b8.as_slice::<u16>(b * m), y_ref.as_slice::<u16>(b * m));
            assert_eq!(l_b8.as_slice::<u32>(b * m), l_ref.as_slice::<u32>(b * m));
        }

        // 3. Partial prefill tile trimming (`pad1 = 1` vs `pad1 = 0`) is 0-ULP bit-exact!
        let trim_cases: &[(&str, bool, usize, usize, usize)] = &[
            ("q4k_gemm_prefill", false, 19, 64, 32),
            ("q4k_gemm_prefill", false, 37, 64, 32),
            ("q4k_gemm_prefill_bm64", false, 70, 32, 64),
            ("q4k_gemm_prefill_bm64", false, 100, 32, 64),
            ("iq_q6k_gemm_prefill", true, 19, 64, 32),
            ("iq_q6k_gemm_prefill", true, 37, 64, 32),
            ("iq_q6k_gemm_prefill_bm64", true, 70, 32, 64),
            ("iq_q6k_gemm_prefill_bm64", true, 100, 32, 64),
        ];
        for &(kname, is_iq, b, bn, bm) in trim_cases {
            let pso = ctx.pipeline(kname).unwrap();
            let y_untrim = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let y_trim = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
            let p_off = Q4kGemvParams {
                m: m as u32,
                n: n as u32,
                b: b as u32,
                out_f32: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let p_on = Q4kGemvParams { pad1: 1, ..p_off };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            if is_iq {
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (w_q6k.raw(), 0),
                        (y_untrim.raw(), 0),
                        (iq_tables.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&p_off))],
                    (m.div_ceil(bn), b.div_ceil(bm), 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (w_q6k.raw(), 0),
                        (y_trim.raw(), 0),
                        (iq_tables.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&p_on))],
                    (m.div_ceil(bn), b.div_ceil(bm), 1),
                    (128, 1, 1),
                );
            } else {
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[(x_buf.raw(), 0), (w_q4k_a.raw(), 0), (y_untrim.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&p_off))],
                    (m.div_ceil(bn), b.div_ceil(bm), 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[(x_buf.raw(), 0), (w_q4k_a.raw(), 0), (y_trim.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&p_on))],
                    (m.div_ceil(bn), b.div_ceil(bm), 1),
                    (128, 1, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in {kname} trim test: {:?}", cb.error());
            assert_eq!(
                y_trim.as_slice::<u16>(b * m),
                y_untrim.as_slice::<u16>(b * m),
                "{kname} (B={b}) partial tile trim must be 0-ULP bit-exact!"
            );
        }
    }

    #[test]
    fn glimmer_cauchy_lm_head_bounds_and_exact_argmax_parity() {
        // 1. Upward FP16 rounding invariant: never underestimates!
        for &v in &[0.0f32, 1e-7, 1e-4, 0.33333334, 1.0004883, 17.12345, 255.99, 65500.0] {
            let bits = f32_to_f16_round_up(v);
            let back = f16::from_bits(bits).to_f32();
            assert!(
                back >= v,
                "f32_to_f16_round_up underestimated {v}: got {back} (bits=0x{bits:04x})"
            );
        }

        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(
            &[
                ("glimmer", include_str!("../shaders/glimmer.metal")),
                ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
                ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
            ],
            None,
        )
        .expect("compile shaders for Cauchy LM head test");

        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        let vocab = 2048usize;
        let hidden = 512usize;
        let n_blocks = hidden / 256;
        let seed_rows = 256usize;
        let mut rng = Rng64::new(0xCA0C_4710_0000_BEEFu64);

        // Build synthetic Q4_K and Q6_K matrices with varying norms and a planted winner in Phase 2
        let mut raw_q4k = vec![0u8; vocab * n_blocks * 144];
        for r in 0..vocab {
            let row_amp = if r == 1777 { 0.012f32 } else { 0.002f32 };
            for b in 0..n_blocks {
                let blk = &mut raw_q4k[(r * n_blocks + b) * 144..(r * n_blocks + b + 1) * 144];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(row_amp * (0.8 + rng.next_f32() * 0.4)).to_bits();
                let dm_bits = f16::from_f32(0.0005 + rng.next_f32() * 0.001).to_bits();
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
            }
        }
        let mut raw_q6k = vec![0u8; vocab * n_blocks * 210];
        for r in 0..vocab {
            let row_amp = if r == 1555 { 0.012f32 } else { 0.002f32 };
            for b in 0..n_blocks {
                let blk = &mut raw_q6k[(r * n_blocks + b) * 210..(r * n_blocks + b + 1) * 210];
                for byte in blk[0..192].iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                for s in blk[192..208].iter_mut() {
                    *s = ((rng.next_u64() % 31) as i8 - 15) as u8;
                }
                let d_bits = f16::from_f32(row_amp * (0.8 + rng.next_f32() * 0.4)).to_bits();
                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
        }

        // Two test inputs: (a) mixed signed activations, (b) all-negative activations
        let x_mixed_bf16: Vec<u16> = (0..hidden)
            .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.2))
            .collect();
        let x_neg_bf16: Vec<u16> = (0..hidden)
            .map(|_| f32_to_bf16_rne(-0.5 - rng.next_f32() * 0.5))
            .collect();

        for (dtype, raw) in [(GgmlType::Q4_K, &raw_q4k), (GgmlType::Q6_K, &raw_q6k)] {
            let seg_norms =
                compute_row_segment_l2_norms_f16(dtype, raw, vocab, hidden).unwrap();
            assert_eq!(seg_norms.len(), vocab * GLIMMER_CAUCHY_SEGS);

            // 2. CPU upper-bound soundness check on all rows: exact_dot <= cauchy_ub ALWAYS!
            let row_bytes = dtype.checked_row_bytes(hidden).unwrap();
            let x_f32: Vec<f32> = x_mixed_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
            let mut row_f32 = vec![0.0f32; hidden];
            for r in 0..vocab {
                dequant_row_f32(dtype, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row_f32)
                    .unwrap();
                let (exact, ub) = verify_cauchy_upper_bound_f32(
                    &row_f32,
                    &x_f32,
                    &seg_norms[r * GLIMMER_CAUCHY_SEGS..(r + 1) * GLIMMER_CAUCHY_SEGS],
                    n_blocks,
                );
                assert!(
                    exact <= ub,
                    "Cauchy upper bound violated for {dtype:?} row={r}: exact={exact} > ub={ub}"
                );
            }

            // 3. GPU Two-Phase exact 0-ULP argmax parity vs dense lm_head_t1
            let w_buf = MtlBuffer::from_slice(&ctx.device, raw).unwrap();
            let seg_buf = MtlBuffer::from_slice(&ctx.device, &seg_norms).unwrap();
            let x_seg_buf = MtlBuffer::alloc(&ctx.device, GLIMMER_CAUCHY_SEGS * 4).unwrap();
            let tau_buf = MtlBuffer::alloc(&ctx.device, 4).unwrap();
            let logits_dense = MtlBuffer::alloc(&ctx.device, vocab * 4).unwrap();
            let logits_cauchy = MtlBuffer::alloc(&ctx.device, vocab * 4).unwrap();
            let parts = vocab.div_ceil(8192);
            let am_val = MtlBuffer::alloc(&ctx.device, parts * 4).unwrap();
            let am_idx = MtlBuffer::alloc(&ctx.device, parts * 4).unwrap();
            let am_dense = MtlBuffer::alloc(&ctx.device, 4).unwrap();
            let am_cauchy = MtlBuffer::alloc(&ctx.device, 4).unwrap();

            for x_vec in [&x_mixed_bf16, &x_neg_bf16] {
                let x_buf = MtlBuffer::from_slice(&ctx.device, x_vec).unwrap();
                let lm_p = Q4kGemvParams {
                    m: vocab as u32,
                    n: hidden as u32,
                    b: 1,
                    out_f32: 1,
                    logit_scale: 0.25,
                    softcap: 20.0,
                    pad0: 0,
                    pad1: 0,
                };
                let cp = GlimmerCauchyLmHeadParams {
                    m: vocab as u32,
                    n: hidden as u32,
                    seed_rows: seed_rows as u32,
                    n_segs: GLIMMER_CAUCHY_SEGS as u32,
                    logit_scale: 0.25,
                    softcap: 20.0,
                    safety_mult: GLIMMER_CAUCHY_SAFETY_MULT,
                    safety_add: GLIMMER_CAUCHY_SAFETY_ADD,
                };
                let arg_p = GlimmerArgmaxParams {
                    b: 1,
                    vocab_stride: vocab as u32,
                    valid_vocab: vocab as u32,
                    parts: parts as u32,
                };

                let (p1_name, p2_name, rows_tg) = if dtype == GgmlType::Q4_K {
                    (
                        "glimmer_cauchy_lm_head_q4k_p1",
                        "glimmer_cauchy_lm_head_q4k_p2",
                        8usize,
                    )
                } else {
                    (
                        "glimmer_cauchy_lm_head_q6k_p1",
                        "glimmer_cauchy_lm_head_q6k_p2",
                        4usize,
                    )
                };

                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                // Dense reference
                if dtype == GgmlType::Q4_K {
                    MetalContext::dispatch_1d(
                        &enc,
                        ctx.pipeline("q4k_lm_head_t1").unwrap(),
                        &[(x_buf.raw(), 0), (w_buf.raw(), 0), (logits_dense.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&lm_p))],
                        (vocab.div_ceil(16), 1, 1),
                        (64, 1, 1),
                    );
                } else {
                    MetalContext::dispatch_1d(
                        &enc,
                        ctx.pipeline("iq_q6k_lm_head_t1").unwrap(),
                        &[
                            (x_buf.raw(), 0),
                            (w_buf.raw(), 0),
                            (logits_dense.raw(), 0),
                            (iq_tables.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&lm_p))],
                        (vocab.div_ceil(16), 1, 1),
                        (64, 1, 1),
                    );
                }
                MetalContext::dispatch_2d(
                    &enc,
                    ctx.pipeline("glimmer_argmax_p1").unwrap(),
                    &[
                        (logits_dense.raw(), 0),
                        (am_val.raw(), 0),
                        (am_idx.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&arg_p))],
                    (parts, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("glimmer_argmax_p2").unwrap(),
                    &[(am_val.raw(), 0), (am_idx.raw(), 0), (am_dense.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&arg_p))],
                    (1, 1, 1),
                    (32, 1, 1),
                );

                // Two-Phase Cauchy-Schwarz pruned lm_head
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("glimmer_cauchy_x_norms").unwrap(),
                    &[(x_buf.raw(), 0), (x_seg_buf.raw(), 0), (tau_buf.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&cp))],
                    (1, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline(p1_name).unwrap(),
                    &[
                        (x_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (logits_cauchy.raw(), 0),
                        (tau_buf.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&cp))],
                    (seed_rows.div_ceil(rows_tg), 1, 1),
                    (64, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline(p2_name).unwrap(),
                    &[
                        (x_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (seg_buf.raw(), 0),
                        (x_seg_buf.raw(), 0),
                        (tau_buf.raw(), 0),
                        (logits_cauchy.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&cp))],
                    ((vocab - seed_rows).div_ceil(rows_tg), 1, 1),
                    (64, 1, 1),
                );
                MetalContext::dispatch_2d(
                    &enc,
                    ctx.pipeline("glimmer_argmax_p1").unwrap(),
                    &[
                        (logits_cauchy.raw(), 0),
                        (am_val.raw(), 0),
                        (am_idx.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&arg_p))],
                    (parts, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("glimmer_argmax_p2").unwrap(),
                    &[(am_val.raw(), 0), (am_idx.raw(), 0), (am_cauchy.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&arg_p))],
                    (1, 1, 1),
                    (32, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none(), "Metal error in Cauchy {dtype:?}: {:?}", cb.error());

                let id_dense = am_dense.as_slice::<u32>(1)[0];
                let id_cauchy = am_cauchy.as_slice::<u32>(1)[0];
                assert_eq!(
                    id_cauchy, id_dense,
                    "Cauchy-Schwarz {dtype:?} argmax must match dense lm_head_t1 exactly!"
                );
                let ld = logits_dense.as_slice::<f32>(vocab)[id_dense as usize];
                let lc = logits_cauchy.as_slice::<f32>(vocab)[id_cauchy as usize];
                assert!(
                    (ld - lc).abs() < 1e-5,
                    "Winning logit mismatch for {dtype:?}: dense={ld}, cauchy={lc}"
                );
            }
        }
    }

    #[test]
    fn glimmer_ora_iq_opt_and_q4k_reg_reuse_gpu_parity() {
        // 1. Pure suffix & kernel-selector routing checks
        assert_eq!(
            select_q4k_mma_kernel(["a", "b", "c", "d"]),
            if glimmer_ora_iq_opt_enabled() && glimmer_q4k_reg_reuse_enabled() {
                "d"
            } else if glimmer_q4k_reg_reuse_enabled() {
                "c"
            } else if glimmer_ora_iq_opt_enabled() {
                "b"
            } else {
                "a"
            }
        );

        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(
            &[
                ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
                ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
            ],
            None,
        )
        .expect("compile q4k_gemv + iq_gemv");

        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        let m = 128usize;
        let n = 512usize;
        let n_sb = n / 256;
        let mut rng = Rng64::new(0xA20A_0104_4B33_0001u64);

        let make_blocks = |blk_bytes: usize, d_off: usize, dm_off: Option<usize>, rng: &mut Rng64| -> Vec<u8> {
            let mut raw = vec![0u8; m * n_sb * blk_bytes];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw[bi * blk_bytes..(bi + 1) * blk_bytes];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.004).to_bits();
                blk[d_off..d_off + 2].copy_from_slice(&d_bits.to_le_bytes());
                if let Some(dmo) = dm_off {
                    let dm_bits = f16::from_f32(0.001 + rng.next_f32() * 0.002).to_bits();
                    blk[dmo..dmo + 2].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            raw
        };

        let w_q4k = MtlBuffer::from_slice(&ctx.device, &make_blocks(144, 0, Some(2), &mut rng)).unwrap();
        let w_q5k = MtlBuffer::from_slice(&ctx.device, &make_blocks(176, 0, Some(2), &mut rng)).unwrap();
        let w_q6k = MtlBuffer::from_slice(&ctx.device, &make_blocks(210, 208, None, &mut rng)).unwrap();
        let w_iq4xs = MtlBuffer::from_slice(&ctx.device, &make_blocks(136, 0, None, &mut rng)).unwrap();
        let w_iq3xxs = MtlBuffer::from_slice(&ctx.device, &make_blocks(98, 0, None, &mut rng)).unwrap();
        let w_iq3s = MtlBuffer::from_slice(&ctx.device, &make_blocks(110, 0, None, &mut rng)).unwrap();
        let w_iq2xs = MtlBuffer::from_slice(&ctx.device, &make_blocks(74, 0, None, &mut rng)).unwrap();
        let w_iq2s = MtlBuffer::from_slice(&ctx.device, &make_blocks(82, 0, None, &mut rng)).unwrap();

        let max_b = 70usize;
        let x_bf16: Vec<u16> = (0..max_b * n)
            .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.6))
            .collect();
        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();

        // 2. Q4_K header/nibble register reuse + UZU 0x5400 high-nibble: 0-ULP bit-exact across ALL 4 variants!
        let q4k_suffixes = ["_ora", "_regreuse", "_ora_regreuse"];
        let q4k_cases: &[(&str, usize, bool, (usize, usize, usize), (usize, usize, usize))] = &[
            ("q4k_gemv_smallb_b8", 6, false, (m.div_ceil(16), 1, 1), (32, 1, 1)),
            ("q4k_gemv_smallb", 12, false, (m.div_ceil(32), 1, 1), (32, 1, 1)),
            ("q4k_gemm_prefill", 37, false, (m.div_ceil(64), 37usize.div_ceil(32), 1), (128, 1, 1)),
            ("q4k_gemm_prefill_bm64", 70, false, (m.div_ceil(32), 70usize.div_ceil(64), 1), (128, 1, 1)),
            ("q4k_lm_head_batch_b8", 6, true, (m.div_ceil(32), 1, 1), (32, 1, 1)),
            ("q4k_lm_head_batch", 12, true, (m.div_ceil(32), 1, 1), (32, 1, 1)),
        ];
        for &(base_name, b, is_lm, grid, tg) in q4k_cases {
            let elem_bytes = if is_lm { 4 } else { 2 };
            let y_base = MtlBuffer::alloc(&ctx.device, b * m * elem_bytes).unwrap();
            let y_vars: Vec<MtlBuffer> = q4k_suffixes
                .iter()
                .map(|_| MtlBuffer::alloc(&ctx.device, b * m * elem_bytes).unwrap())
                .collect();
            let p = Q4kGemvParams {
                m: m as u32,
                n: n as u32,
                b: b as u32,
                out_f32: u32::from(is_lm),
                logit_scale: if is_lm { 0.25 } else { 0.0 },
                softcap: if is_lm { 20.0 } else { 0.0 },
                pad0: 0,
                pad1: u32::from(b > 16),
            };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            let pso_base = ctx.pipeline(base_name).unwrap();
            if grid.1 > 1 {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_base,
                    &[(x_buf.raw(), 0), (w_q4k.raw(), 0), (y_base.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&p))],
                    grid,
                    tg,
                );
            } else {
                MetalContext::dispatch_1d(
                    &enc,
                    pso_base,
                    &[(x_buf.raw(), 0), (w_q4k.raw(), 0), (y_base.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&p))],
                    grid,
                    tg,
                );
            }
            for (suf, y_var) in q4k_suffixes.iter().zip(y_vars.iter()) {
                let pso_v = ctx.pipeline(&format!("{base_name}{suf}")).unwrap();
                if grid.1 > 1 {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_v,
                        &[(x_buf.raw(), 0), (w_q4k.raw(), 0), (y_var.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p))],
                        grid,
                        tg,
                    );
                } else {
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_v,
                        &[(x_buf.raw(), 0), (w_q4k.raw(), 0), (y_var.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p))],
                        grid,
                        tg,
                    );
                }
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in {base_name}: {:?}", cb.error());

            for (suf, y_var) in q4k_suffixes.iter().zip(y_vars.iter()) {
                if is_lm {
                    assert_eq!(
                        y_var.as_slice::<u32>(b * m),
                        y_base.as_slice::<u32>(b * m),
                        "{base_name}{suf} must be 0-ULP bit-exact with {base_name}"
                    );
                } else {
                    assert_eq!(
                        y_var.as_slice::<u16>(b * m),
                        y_base.as_slice::<u16>(b * m),
                        "{base_name}{suf} must be 0-ULP bit-exact with {base_name}"
                    );
                }
            }
        }

        // Q4_K shortlist 0-ULP bit-exact across all 4 variants
        {
            let b = 12usize;
            let tile_ids: Vec<u32> = vec![0, 2, 3, 5, 6, 7];
            let m_active = tile_ids.len();
            let tiles_buf = MtlBuffer::from_slice(&ctx.device, &tile_ids).unwrap();
            let sl_p = Q4kShortlistParams {
                b: b as u32,
                n: n as u32,
                m_active: m_active as u32,
                valid_vocab: m as u32,
                logit_scale: 0.25,
                softcap: 20.0,
                pad0: 0,
                pad1: 0,
            };
            let out_elems = b * m_active * 16;
            let y_base = MtlBuffer::alloc(&ctx.device, out_elems * 4).unwrap();
            let y_vars: Vec<MtlBuffer> = q4k_suffixes
                .iter()
                .map(|_| MtlBuffer::alloc(&ctx.device, out_elems * 4).unwrap())
                .collect();
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("q4k_lm_head_shortlist").unwrap(),
                &[
                    (x_buf.raw(), 0),
                    (w_q4k.raw(), 0),
                    (tiles_buf.raw(), 0),
                    (y_base.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&sl_p))],
                ((m_active * 16).div_ceil(32), 1, 1),
                (32, 1, 1),
            );
            for (suf, y_var) in q4k_suffixes.iter().zip(y_vars.iter()) {
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline(&format!("q4k_lm_head_shortlist{suf}")).unwrap(),
                    &[
                        (x_buf.raw(), 0),
                        (w_q4k.raw(), 0),
                        (tiles_buf.raw(), 0),
                        (y_var.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&sl_p))],
                    ((m_active * 16).div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in q4k_lm_head_shortlist: {:?}", cb.error());
            for (suf, y_var) in q4k_suffixes.iter().zip(y_vars.iter()) {
                assert_eq!(
                    y_var.as_slice::<u32>(out_elems),
                    y_base.as_slice::<u32>(out_elems),
                    "q4k_lm_head_shortlist{suf} must be 0-ULP bit-exact"
                );
            }
        }

        // 3. IQ4_XS register-only LUT (T=1, T=4, T=4_xt, lm_head_t1, smallb_b8, smallb, prefill, bm64): 0-ULP bit-exact!
        {
            let xt_buf = MtlBuffer::alloc(&ctx.device, n * 8).unwrap();
            let k_u32 = n as u32;
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("iq_transpose_x4").unwrap(),
                &[(x_buf.raw(), 0), (xt_buf.raw(), 0)],
                &[(2, bytemuck::bytes_of(&k_u32))],
                (n.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none());

            let iq4xs_cases: &[(&str, usize, bool, bool, (usize, usize, usize), (usize, usize, usize))] = &[
                ("iq_iq4xs_gemv_t1", 1, false, false, (m.div_ceil(16), 1, 1), (64, 1, 1)),
                ("iq_iq4xs_gemv_t4", 4, false, false, (m.div_ceil(8), 1, 1), (64, 1, 1)),
                ("iq_iq4xs_gemv_t4_xt", 4, false, true, (m.div_ceil(8), 1, 1), (64, 1, 1)),
                ("iq_iq4xs_lm_head_t1", 1, true, false, (m.div_ceil(16), 1, 1), (64, 1, 1)),
                ("iq_iq4xs_gemv_smallb_b8", 6, false, false, (m.div_ceil(64), 1, 1), (128, 1, 1)),
                ("iq_iq4xs_gemv_smallb", 12, false, false, (m.div_ceil(64), 1, 1), (128, 1, 1)),
                ("iq_iq4xs_gemm_prefill", 37, false, false, (m.div_ceil(64), 37usize.div_ceil(32), 1), (128, 1, 1)),
                ("iq_iq4xs_gemm_prefill_bm64", 70, false, false, (m.div_ceil(32), 70usize.div_ceil(64), 1), (128, 1, 1)),
            ];
            for &(base_name, b, is_lm, use_xt, grid, tg) in iq4xs_cases {
                let elem_bytes = if is_lm { 4 } else { 2 };
                let y_ref = MtlBuffer::alloc(&ctx.device, b * m * elem_bytes).unwrap();
                let y_ora = MtlBuffer::alloc(&ctx.device, b * m * elem_bytes).unwrap();
                let p = Q4kGemvParams {
                    m: m as u32,
                    n: n as u32,
                    b: b as u32,
                    out_f32: u32::from(is_lm),
                    logit_scale: if is_lm { 0.25 } else { 0.0 },
                    softcap: if is_lm { 20.0 } else { 0.0 },
                    pad0: 0,
                    pad1: u32::from(b > 16),
                };
                let x_in = if use_xt { xt_buf.raw() } else { x_buf.raw() };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                for (name, out) in [
                    (base_name.to_string(), &y_ref),
                    (format!("{base_name}_ora"), &y_ora),
                ] {
                    let pso = ctx.pipeline(&name).unwrap();
                    let bufs = [
                        (x_in, 0),
                        (w_iq4xs.raw(), 0),
                        (out.raw(), 0),
                        (iq_tables.raw(), 0),
                    ];
                    if grid.1 > 1 {
                        MetalContext::dispatch_2d(
                            &enc,
                            pso,
                            &bufs,
                            &[(4, bytemuck::bytes_of(&p))],
                            grid,
                            tg,
                        );
                    } else {
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &bufs,
                            &[(4, bytemuck::bytes_of(&p))],
                            grid,
                            tg,
                        );
                    }
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none(), "Metal error in {base_name}_ora: {:?}", cb.error());
                if is_lm {
                    // Under `-ffast-math`, `as_type<half2>(...) - 1152.0h` can contract with
                    // downstream FP32 FMA by a few f32 ULPs (~2e-6); verify tight FP32 parity.
                    let got = y_ora.as_slice::<f32>(b * m);
                    let exp = y_ref.as_slice::<f32>(b * m);
                    let max_abs = got
                        .iter()
                        .zip(exp.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_abs <= 1e-5,
                        "{base_name}_ora register-LUT f32 max_abs={max_abs:.3e} > 1e-5"
                    );
                } else {
                    assert_eq!(
                        y_ora.as_slice::<u16>(b * m),
                        y_ref.as_slice::<u16>(b * m),
                        "{base_name}_ora register-LUT must be 0-ULP bit-exact"
                    );
                }
            }
        }

        // 4. Q5_K & Q6_K UZU 0x5400/0x6400 unpack (0-ULP bit-exact) + IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
        //    3-op 0x6400 FP16-magic scaled unpack + odd_scale (tight FP16 parity)
        let iq_formats: &[(&str, &MtlBuffer, usize, usize, bool)] = &[
            ("q5k", &w_q5k, 64, 128, true),
            ("q6k", &w_q6k, 64, 128, true),
            ("iq2xs", &w_iq2xs, 32, 32, false),
            ("iq2s", &w_iq2s, 64, 128, false),
            ("iq3xxs", &w_iq3xxs, 64, 128, false),
            ("iq3s", &w_iq3s, 64, 128, false),
        ];
        for &(prefix, w_buf, sb_rows, sb_tgs, expect_exact) in iq_formats {
            let sub_cases: &[(&str, usize, (usize, usize, usize), (usize, usize, usize))] = &[
                ("gemv_smallb_b8", 6, (m.div_ceil(sb_rows), 1, 1), (sb_tgs, 1, 1)),
                ("gemv_smallb", 12, (m.div_ceil(sb_rows), 1, 1), (sb_tgs, 1, 1)),
                ("gemm_prefill", 37, (m.div_ceil(64), 37usize.div_ceil(32), 1), (128, 1, 1)),
            ];
            for &(op, b, grid, tg) in sub_cases {
                let y_ref = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
                let y_ora = MtlBuffer::alloc(&ctx.device, b * m * 2).unwrap();
                let p = Q4kGemvParams {
                    m: m as u32,
                    n: n as u32,
                    b: b as u32,
                    out_f32: 0,
                    logit_scale: 0.0,
                    softcap: 0.0,
                    pad0: 0,
                    pad1: u32::from(b > 16),
                };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                for (name, out) in [
                    (format!("iq_{prefix}_{op}"), &y_ref),
                    (format!("iq_{prefix}_{op}_ora"), &y_ora),
                ] {
                    let pso = ctx.pipeline(&name).unwrap();
                    let bufs = [
                        (x_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (out.raw(), 0),
                        (iq_tables.raw(), 0),
                    ];
                    if grid.1 > 1 {
                        MetalContext::dispatch_2d(
                            &enc,
                            pso,
                            &bufs,
                            &[(4, bytemuck::bytes_of(&p))],
                            grid,
                            tg,
                        );
                    } else {
                        MetalContext::dispatch_1d(
                            &enc,
                            pso,
                            &bufs,
                            &[(4, bytemuck::bytes_of(&p))],
                            grid,
                            tg,
                        );
                    }
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none(), "Metal error in iq_{prefix}_{op}_ora: {:?}", cb.error());

                let ref_u = y_ref.as_slice::<u16>(b * m);
                let ora_u = y_ora.as_slice::<u16>(b * m);
                if expect_exact {
                    assert_eq!(
                        ora_u, ref_u,
                        "iq_{prefix}_{op}_ora must be 0-ULP bit-exact with baseline"
                    );
                } else {
                    let mut sum_sq_err = 0.0f64;
                    let mut sum_sq_ref = 0.0f64;
                    let mut max_diff = 0.0f32;
                    let mut max_bf16_ulp = 0u32;
                    for i in 0..(b * m) {
                        let a = bf16_to_f32(ref_u[i]);
                        let c = bf16_to_f32(ora_u[i]);
                        assert!(a.is_finite() && c.is_finite(), "Non-finite in iq_{prefix}_{op}_ora");
                        let d = (a - c).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                        if ref_u[i] != ora_u[i] {
                            let ulp = if (ref_u[i] ^ ora_u[i]) & 0x8000 == 0 {
                                ref_u[i].abs_diff(ora_u[i]) as u32
                            } else {
                                ((ref_u[i] & 0x7FFF) as u32) + ((ora_u[i] & 0x7FFF) as u32)
                            };
                            if ulp > max_bf16_ulp {
                                max_bf16_ulp = ulp;
                            }
                        }
                        sum_sq_err += (d as f64) * (d as f64);
                        sum_sq_ref += (a as f64) * (a as f64);
                    }
                    assert!(sum_sq_ref > 1e-6, "Zero reference output in iq_{prefix}_{op}");
                    let rel_l2 = (sum_sq_err / sum_sq_ref).sqrt();
                    let ref_rms = (sum_sq_ref / (b * m) as f64).sqrt() as f32;
                    let max_rel_rms = max_diff / ref_rms.max(1.0);
                    assert!(
                        rel_l2 < 2e-3 && max_rel_rms < 2.5e-2,
                        "iq_{prefix}_{op}_ora parity mismatch: rel_l2={rel_l2:.3e}, max_diff={max_diff:.3e}, ref_rms={ref_rms:.3e}, max_rel_rms={max_rel_rms:.3e}, max_bf16_ulp={max_bf16_ulp}"
                    );
                }
            }
        }
    }

    #[test]
    fn glimmer_swa_half_splitk_and_lloydmax_lmq_parity() {
        // 1. Pure SWA half Split-K selection checks (39 SWA layers halved & <= 16; 13 global untouched)
        assert_eq!(choose_glimmer_attn_splits_for_layer(1, 2048, false, true), 12);
        assert_eq!(choose_glimmer_attn_splits_for_layer(1, 2048, true, false), 12);
        assert_eq!(choose_glimmer_attn_splits_for_layer(1, 2048, true, true), 6);
        assert_eq!(choose_glimmer_attn_splits_for_layer(1, 16_384, true, true), 14);
        assert_eq!(choose_glimmer_r2_splits_for_layer(4, 2048, false, true), 8);
        assert_eq!(choose_glimmer_r2_splits_for_layer(4, 2048, true, false), 8);
        assert_eq!(choose_glimmer_r2_splits_for_layer(4, 2048, true, true), 4);
        assert_eq!(choose_glimmer_r2_splits_for_layer(8, 2048, true, true), 3);
        assert_eq!(choose_glimmer_r2_splits_for_layer(16, 2048, true, true), 2);
        assert_eq!(choose_glimmer_r2_splits_for_layer(4, 256, true, true), 1);

        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        let mut rng = Rng64::new(0xE3B3_57A0_1107_0002u64);

        // 2. GPU SWA half Split-K + `s_qs` TG SRAM scale offload parity across Q8 & K8V4 attention
        {
            let n_q = 32usize;
            let n_kv = 2usize;
            let d = 128usize;
            let scale = 1.0f32 / (d as f32).sqrt();
            let k_cap = 2560usize;
            let window = 2048u32;
            let pos0 = 2040usize;
            let t_len = 6usize;

            let q_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|i| {
                    let trend = ((i % d) as f32 * 0.13).sin() * 0.55;
                    f32_to_bf16_rne(trend + (rng.next_f32() * 2.0 - 1.0) * 0.85)
                })
                .collect();
            let g_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.2))
                .collect();
            let k_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|i| {
                    let trend = ((i % d) as f32 * 0.13).sin() * 42.0;
                    (trend + (rng.next_f32() * 2.0 - 1.0) * 70.0)
                        .round()
                        .clamp(-125.0, 125.0) as i8
                })
                .collect();
            let v_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|i| {
                    let trend = ((i % d) as f32 * 0.09).cos() * 48.0;
                    (trend + (rng.next_f32() * 2.0 - 1.0) * 60.0)
                        .round()
                        .clamp(-125.0, 125.0) as i8
                })
                .collect();
            let v_q4: Vec<u8> = (0..n_kv * k_cap * (d / 2))
                .map(|_| (rng.next_u64() & 0xFF) as u8)
                .collect();
            let k_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.008 + rng.next_f32() * 0.010).to_bits())
                .collect();
            let v_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.006).to_bits())
                .collect();

            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_bf16).unwrap();
            let kq_buf = MtlBuffer::from_slice(&ctx.device, &k_q).unwrap();
            let ks_buf = MtlBuffer::from_slice(&ctx.device, &k_s).unwrap();
            let vq_buf = MtlBuffer::from_slice(&ctx.device, &v_q).unwrap();
            let vq4_buf = MtlBuffer::from_slice(&ctx.device, &v_q4).unwrap();
            let vs_buf = MtlBuffer::from_slice(&ctx.device, &v_s).unwrap();

            let n_elem = t_len * n_q * d;
            let out_r2_full = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_r2_half = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_1p_reg = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_1p_sqs = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_k8v4_reg = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_k8v4_sqs = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_p1_full = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();
            let out_p1_half = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();

            let max_sp = 12usize;
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_len * max_sp * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_len * max_sp * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_len * max_sp * 4).unwrap();

            let base_ap = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: k_cap as u32,
                window,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: 0,
                pad1: 0,
                pad2: 0,
                tree_depths: [0; 4],
                tree_anc_mask: [0; 8],
            };
            let ap_r2_full = GlimmerGqaAttnParams { splits: 6, pad1: 1, ..base_ap };
            let ap_r2_half = GlimmerGqaAttnParams { splits: 3, pad1: 0, ..base_ap };
            let ap_1p_reg = GlimmerGqaAttnParams { splits: 1, pad1: 1, ..base_ap };
            let ap_1p_sqs = GlimmerGqaAttnParams { splits: 1, pad1: 0, ..base_ap };
            let ap_p1_full = GlimmerGqaAttnParams { t: 1, splits: 12, pad1: 1, ..base_ap };
            let ap_p1_half = GlimmerGqaAttnParams { t: 1, splits: 6, pad1: 0, ..base_ap };
            let q_pairs = t_len.div_ceil(2);

            let pso_r2_p1 = ctx.pipeline("glimmer_gqa_attn_gated_r2_p1").unwrap();
            let pso_p1 = ctx.pipeline("glimmer_gqa_attn_gated_p1").unwrap();
            let pso_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();
            let pso_1p = ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap();
            let pso_k8v4_1p = ctx.pipeline("glimmer_gqa_attn_gated_k8v4_1pass").unwrap();

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            // R=2 full splits (6, reg qs) vs half splits (3, s_qs)
            for (ap, out) in [(ap_r2_full, &out_r2_full), (ap_r2_half, &out_r2_half)] {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_r2_p1,
                    &[
                        (q_buf.raw(), 0),
                        (kq_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vq_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&ap))],
                    (1, n_kv, q_pairs * ap.splits as usize),
                    (32, 4, 1),
                );
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&ap))],
                    (1, n_q, t_len),
                    (32, 1, 1),
                );
            }
            // p1 T=1 full splits (12, reg qs) vs half splits (6, s_qs)
            for (ap, out) in [(ap_p1_full, &out_p1_full), (ap_p1_half, &out_p1_half)] {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p1,
                    &[
                        (q_buf.raw(), 0),
                        (kq_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vq_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&ap))],
                    (1, n_kv, ap.splits as usize),
                    (32, 4, 1),
                );
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&ap))],
                    (1, n_q, 1),
                    (32, 1, 1),
                );
            }
            // 1pass Q8 and K8V4: s_qs (pad1=0) vs reg qs (pad1=1) must be 0-ULP bit-exact!
            for (ap, out) in [(ap_1p_reg, &out_1p_reg), (ap_1p_sqs, &out_1p_sqs)] {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_1p,
                    &[
                        (q_buf.raw(), 0),
                        (kq_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vq_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&ap))],
                    (1, n_kv, t_len),
                    (32, 4, 1),
                );
            }
            for (ap, out) in [(ap_1p_reg, &out_k8v4_reg), (ap_1p_sqs, &out_k8v4_sqs)] {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_k8v4_1p,
                    &[
                        (q_buf.raw(), 0),
                        (kq_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vq4_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&ap))],
                    (1, n_kv, t_len),
                    (32, 4, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in SWA half Split-K test: {:?}", cb.error());

            // 1pass s_qs vs reg qs: 0-ULP bit-exact!
            assert_eq!(
                out_1p_sqs.as_slice::<u16>(n_elem),
                out_1p_reg.as_slice::<u16>(n_elem),
                "glimmer_gqa_attn_gated_1pass s_qs offload must be 0-ULP bit-exact"
            );
            assert_eq!(
                out_k8v4_sqs.as_slice::<u16>(n_elem),
                out_k8v4_reg.as_slice::<u16>(n_elem),
                "glimmer_gqa_attn_gated_k8v4_1pass s_qs offload must be 0-ULP bit-exact"
            );

            // R=2 and p1 full splits vs SWA half splits: exact Split-K parity
            for (tag, a_u, b_u) in [
                (
                    "r2_p1_half_vs_full",
                    out_r2_full.as_slice::<u16>(n_elem),
                    out_r2_half.as_slice::<u16>(n_elem),
                ),
                (
                    "p1_t1_half_vs_full",
                    out_p1_full.as_slice::<u16>(n_q * d),
                    out_p1_half.as_slice::<u16>(n_q * d),
                ),
            ] {
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                let mut max_diff = 0.0f32;
                for (&au, &bu) in a_u.iter().zip(b_u.iter()) {
                    let a = bf16_to_f32(au);
                    let b = bf16_to_f32(bu);
                    assert!(a.is_finite() && b.is_finite(), "Non-finite in {tag}");
                    let diff = (a - b).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    sum_sq_err += (diff as f64) * (diff as f64);
                    sum_sq_ref += (a as f64) * (a as f64);
                }
                let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                assert!(
                    rel_l2 < 1e-3 && max_diff < 5e-3,
                    "SWA half Split-K ({tag}) mismatch: rel_l2={rel_l2:.3e}, max_diff={max_diff:.3e}"
                );
            }
        }

        // 3. 2-bit Gaussian Lloyd-Max GPU quantization cosine similarity (> 0.92) & GPU matvec accuracy
        {
            let m = 128usize;
            let n = 512usize;
            let n_grp = n / 32;
            let n_sb = n / 256;

            // Box-Muller Gaussian weights W ~ N(0, 0.04^2)
            let mut w_f32 = vec![0.0f32; m * n];
            for chunk in w_f32.chunks_exact_mut(2) {
                let u1 = rng.next_f32().clamp(1e-6, 1.0 - 1e-6);
                let u2 = rng.next_f32();
                let r = (-2.0 * u1.ln()).sqrt() * 0.04;
                let theta = std::f32::consts::TAU * u2;
                chunk[0] = r * theta.cos();
                chunk[1] = r * theta.sin();
            }
            let w_f32_buf = MtlBuffer::from_slice(&ctx.device, &w_f32).unwrap();
            let qc_buf = MtlBuffer::alloc(&ctx.device, m * n_grp * 8).unwrap();
            let sc_buf = MtlBuffer::alloc(&ctx.device, m * n_grp * 2).unwrap();

            // Also verify direct Q4_K and IQ4_XS startup GPU quantizers
            let mut raw_q4k = vec![0u8; m * n_sb * 144];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw_q4k[bi * 144..(bi + 1) * 144];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.003).to_bits();
                let dm_bits = f16::from_f32(0.001 + rng.next_f32() * 0.002).to_bits();
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
            }
            let w_q4k_buf = MtlBuffer::from_slice(&ctx.device, &raw_q4k).unwrap();
            let qc_q4k = MtlBuffer::alloc(&ctx.device, m * n_grp * 8).unwrap();
            let sc_q4k = MtlBuffer::alloc(&ctx.device, m * n_grp * 2).unwrap();

            let mut raw_iq4xs = vec![0u8; m * n_sb * 136];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw_iq4xs[bi * 136..(bi + 1) * 136];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.003).to_bits();
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            }
            let w_iq4xs_buf = MtlBuffer::from_slice(&ctx.device, &raw_iq4xs).unwrap();
            let qc_iq4xs = MtlBuffer::alloc(&ctx.device, m * n_grp * 8).unwrap();
            let sc_iq4xs = MtlBuffer::alloc(&ctx.device, m * n_grp * 2).unwrap();

            let qp_f32 = GlimmerLmq2Params {
                m: m as u32,
                n: n as u32,
                b: 0,
                fmt: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            let qp_iq4xs = GlimmerLmq2Params {
                fmt: glimmer_idx_fmt_for_dtype(GgmlType::IQ4_XS).unwrap(),
                ..qp_f32
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                ctx.pipeline("glimmer_lmq2_quantize_f32").unwrap(),
                &[(w_f32_buf.raw(), 0), (qc_buf.raw(), 0), (sc_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&qp_f32))],
                (m, n_sb, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                ctx.pipeline("glimmer_lmq2_quantize_q4k").unwrap(),
                &[(w_q4k_buf.raw(), 0), (qc_q4k.raw(), 0), (sc_q4k.raw(), 0)],
                &[(3, bytemuck::bytes_of(&qp_f32))],
                (m, n_sb, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                ctx.pipeline("glimmer_lmq2_quantize_iq").unwrap(),
                &[
                    (w_iq4xs_buf.raw(), 0),
                    (iq_tables.raw(), 0),
                    (qc_iq4xs.raw(), 0),
                    (sc_iq4xs.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&qp_iq4xs))],
                (m, n_sb, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in lmq2 quantizers: {:?}", cb.error());

            let dequant_lmq2 = |qc_u32: &[u32], sc_u16: &[u16]| -> Vec<f32> {
                const CENTS: [f32; 4] = [-107.0 / 128.0, -32.0 / 128.0, 32.0 / 128.0, 107.0 / 128.0];
                let mut out = vec![0.0f32; m * n];
                for g in 0..(m * n_grp) {
                    let s = f16::from_bits(sc_u16[g]).to_f32();
                    let w_lo = qc_u32[g * 2];
                    let w_hi = qc_u32[g * 2 + 1];
                    for i in 0..16 {
                        let c0 = ((w_lo >> (i * 2)) & 3) as usize;
                        let c1 = ((w_hi >> (i * 2)) & 3) as usize;
                        out[g * 32 + i] = s * CENTS[c0];
                        out[g * 32 + 16 + i] = s * CENTS[c1];
                    }
                }
                out
            };
            let cosine_sim = |a: &[f32], b: &[f32]| -> f64 {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                dot / (na.sqrt() * nb.sqrt()).max(1e-12)
            };

            // Weight cosine similarity > 0.92 for FP32, Q4_K, and IQ4_XS!
            let w_deq = dequant_lmq2(qc_buf.as_slice::<u32>(m * n_grp * 2), sc_buf.as_slice::<u16>(m * n_grp));
            let cos_f32 = cosine_sim(&w_f32, &w_deq);
            assert!(
                cos_f32 > 0.92,
                "2-bit Lloyd-Max FP32 weight cosine similarity too low: {cos_f32:.4} (expected > 0.92)"
            );

            let mut w_q4k_ref = vec![0.0f32; m * n];
            let q4k_row_b = n_sb * 144;
            for r in 0..m {
                dequant_row_f32(
                    GgmlType::Q4_K,
                    &raw_q4k[r * q4k_row_b..(r + 1) * q4k_row_b],
                    &mut w_q4k_ref[r * n..(r + 1) * n],
                )
                .unwrap();
            }
            let w_q4k_deq = dequant_lmq2(
                qc_q4k.as_slice::<u32>(m * n_grp * 2),
                sc_q4k.as_slice::<u16>(m * n_grp),
            );
            let cos_q4k = cosine_sim(&w_q4k_ref, &w_q4k_deq);
            assert!(
                cos_q4k > 0.92,
                "2-bit Lloyd-Max Q4_K weight cosine similarity too low: {cos_q4k:.4} (expected > 0.92)"
            );

            let mut w_iq4xs_ref = vec![0.0f32; m * n];
            let iq4xs_row_b = n_sb * 136;
            for r in 0..m {
                dequant_row_f32(
                    GgmlType::IQ4_XS,
                    &raw_iq4xs[r * iq4xs_row_b..(r + 1) * iq4xs_row_b],
                    &mut w_iq4xs_ref[r * n..(r + 1) * n],
                )
                .unwrap();
            }
            let w_iq4xs_deq = dequant_lmq2(
                qc_iq4xs.as_slice::<u32>(m * n_grp * 2),
                sc_iq4xs.as_slice::<u16>(m * n_grp),
            );
            let cos_iq4xs = cosine_sim(&w_iq4xs_ref, &w_iq4xs_deq);
            assert!(
                cos_iq4xs > 0.92,
                "2-bit Lloyd-Max IQ4_XS weight cosine similarity too low: {cos_iq4xs:.4} (expected > 0.92)"
            );

            // GPU matvec accuracy (`glimmer_lmq2_lm_head_batch`) for BOTH B=6 (<=8) and B=12 (>8)
            for b in [6usize, 12] {
                let x_bf16: Vec<u16> = (0..b * n)
                    .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.8))
                    .collect();
                let x_f32: Vec<f32> = x_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
                let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
                let out_raw = MtlBuffer::alloc(&ctx.device, b * m * 4).unwrap();
                let out_post = MtlBuffer::alloc(&ctx.device, b * m * 4).unwrap();

                let p_raw = GlimmerLmq2Params {
                    m: m as u32,
                    n: n as u32,
                    b: b as u32,
                    fmt: 0,
                    logit_scale: 0.0,
                    softcap: 0.0,
                    pad0: 0,
                    pad1: 0,
                };
                let p_post = GlimmerLmq2Params {
                    logit_scale: 0.25,
                    softcap: 20.0,
                    ..p_raw
                };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                let pso_lmq = ctx.pipeline("glimmer_lmq2_lm_head_batch").unwrap();
                MetalContext::dispatch_1d(
                    &enc,
                    pso_lmq,
                    &[
                        (x_buf.raw(), 0),
                        (qc_buf.raw(), 0),
                        (sc_buf.raw(), 0),
                        (out_raw.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&p_raw))],
                    (m.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_lmq,
                    &[
                        (x_buf.raw(), 0),
                        (qc_buf.raw(), 0),
                        (sc_buf.raw(), 0),
                        (out_post.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&p_post))],
                    (m.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                assert!(cb.error().is_none(), "Metal error in lmq2_lm_head_batch B={b}: {:?}", cb.error());

                let got_raw = out_raw.as_slice::<f32>(b * m);
                let got_post = out_post.as_slice::<f32>(b * m);
                for row_b in 0..b {
                    let xr = &x_f32[row_b * n..(row_b + 1) * n];
                    let mut ref_deq = vec![0.0f32; m];
                    let mut ref_fp32 = vec![0.0f32; m];
                    for r in 0..m {
                        let mut acc_deq = 0.0f32;
                        let mut acc_f32 = 0.0f32;
                        for c in 0..n {
                            acc_deq += w_deq[r * n + c] * xr[c];
                            acc_f32 += w_f32[r * n + c] * xr[c];
                        }
                        ref_deq[r] = acc_deq;
                        ref_fp32[r] = acc_f32;
                    }
                    let got_r = &got_raw[row_b * m..(row_b + 1) * m];
                    let got_p = &got_post[row_b * m..(row_b + 1) * m];
                    let mut sum_sq_err = 0.0f64;
                    let mut sum_sq_ref = 0.0f64;
                    let mut max_diff = 0.0f32;
                    for r in 0..m {
                        assert!(got_r[r].is_finite() && got_p[r].is_finite());
                        let d = (got_r[r] - ref_deq[r]).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                        sum_sq_err += (d as f64) * (d as f64);
                        sum_sq_ref += (ref_deq[r] as f64) * (ref_deq[r] as f64);
                        let expected_post = 20.0 * ((ref_deq[r] * 0.25) / 20.0).clamp(-20.0, 20.0).tanh();
                        assert!(
                            (got_p[r] - expected_post).abs() < 2e-2,
                            "lmq2 post-op mismatch B={b} row={row_b} col={r}: got={}, exp={}",
                            got_p[r],
                            expected_post
                        );
                    }
                    let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                    assert!(
                        rel_l2 < 5e-3 && max_diff < 5e-2,
                        "lmq2 GPU matvec vs dequant ref mismatch B={b} row={row_b}: rel_l2={rel_l2:.3e}, max_diff={max_diff:.3e}"
                    );
                    let matvec_cos = cosine_sim(&ref_fp32, got_r);
                    assert!(
                        matvec_cos > 0.90,
                        "lmq2 GPU matvec vs FP32 ref cosine too low B={b} row={row_b}: {matvec_cos:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn glimmer_wave1_batch_c_metal31_and_metal40_compile() {
        use objc2_metal::MTLLanguageVersion;

        let Ok(mut ctx_default) = MetalContext::new() else {
            return;
        };
        let sources: &[(&str, &str)] = &[
            ("glimmer", include_str!("../shaders/glimmer.metal")),
            ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
            ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
        ];
        let required_kernels = [
            "glimmer_bsa_update_k_summary",
            "glimmer_bsa_score_blocks",
            "glimmer_bsa_topk_blocks",
            "glimmer_attn_global_bsa_splitk_part",
            "glimmer_attn_global_bsa_splitk_part_tq4",
            "glimmer_gqa_attn_gated_1pass_vu8",
            "glimmer_gqa_attn_gated_1pass_vu16",
            "glimmer_gqa_attn_gated_p1_vu8",
            "glimmer_gqa_attn_gated_p1_vu16",
            "iq_fd_probe",
            "iq_iq4xs_gemv_t1_fd",
            "iq_q5k_gemv_t1_fd",
            "iq_q6k_gemv_t1_fd",
            "iq_iq4xs_lm_head_t1_fd",
            "iq_q5k_lm_head_t1_fd",
            "iq_q6k_lm_head_t1_fd",
            "q4k_down_swiglu_t1",
        ];

        // 1. Active language version (Metal 4.0 on macOS 26+ / Metal 3.1 otherwise)
        ctx_default
            .compile_library(sources, None)
            .expect("Wave 1 Batch C shaders must compile cleanly on active Metal version");
        for k in required_kernels {
            assert!(
                ctx_default.pipeline(k).is_ok(),
                "Missing kernel '{k}' under active Metal version"
            );
        }

        // 2. Explicit Metal 3.1 compilation verification
        let mut ctx31 = MetalContext::new().expect("MetalContext::new");
        ctx31.lang_version = MTLLanguageVersion::Version3_1;
        ctx31.lang_version_str = "3.1";
        ctx31
            .compile_library(sources, None)
            .expect("Wave 1 Batch C shaders must compile cleanly under Metal 3.1");
        for k in required_kernels {
            assert!(
                ctx31.pipeline(k).is_ok(),
                "Missing kernel '{k}' under Metal 3.1"
            );
        }

        // 3. Explicit 0-warning check (`NSError == nil`) under BOTH Metal 3.1 and Metal 4.0
        //    (Objective-C `newLibraryWithSource:options:error:` populates `*error` with
        //    `MTLLibraryErrorCompileWarning` even when compilation succeeds!).
        for (ver_name, lang_ver) in [
            ("metal3.1", MTLLanguageVersion::Version3_1),
            ("metal4.0", MTLLanguageVersion::Version4_0),
        ] {
            if lang_ver == MTLLanguageVersion::Version4_0
                && ctx_default.lang_version != MTLLanguageVersion::Version4_0
            {
                continue;
            }
            let opts = objc2_metal::MTLCompileOptions::new();
            opts.setMathMode(objc2_metal::MTLMathMode::Fast);
            opts.setLanguageVersion(lang_ver);
            for &(label, src) in sources {
                let ns_src = objc2_foundation::NSString::from_str(src);
                let mut err: *mut objc2_foundation::NSError = std::ptr::null_mut();
                let lib: Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLLibrary>>> =
                    unsafe {
                        objc2::msg_send![
                            &*ctx_default.device,
                            newLibraryWithSource: &*ns_src,
                            options: Some(&*opts),
                            error: &mut err
                        ]
                    };
                assert!(
                    lib.is_some(),
                    "Shader '{label}' failed to compile under {ver_name}"
                );
                if !err.is_null() {
                    let msg = unsafe { (&*err).localizedDescription().to_string() };
                    panic!(
                        "Shader '{label}' emitted Metal compiler warnings under {ver_name}:\n{msg}"
                    );
                }
            }
        }
    }

    #[test]
    fn glimmer_bsa_gpu_summary_topk_and_sparse_attn_parity() {
        // 1. Pure activation gating checks
        assert!(!use_glimmer_block_sparse(false, 0, 4096, 1));
        assert!(!use_glimmer_block_sparse(true, 2048, 4096, 1));
        assert!(!use_glimmer_block_sparse(true, 0, 3200, 1));
        assert!(!use_glimmer_block_sparse(true, 0, 4096, 17));
        assert!(use_glimmer_block_sparse(true, 0, 3201, 1));
        assert!(use_glimmer_block_sparse(true, 0, 4096, 16));

        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("glimmer", include_str!("../shaders/glimmer.metal"))], None)
            .expect("compile glimmer.metal");

        let n_q = 32usize;
        let n_kv = 2usize;
        let d = 128usize;
        let seq_len = 4096usize;
        let n_blocks = seq_len / BSA_BLOCK_SIZE; // 64
        let sink_blocks = BSA_SINK_BLOCKS; // 2
        let top_k_blocks = BSA_TOP_K_BLOCKS; // 32
        let local_start = n_blocks - BSA_LOCAL_BLOCKS; // 48
        let n_middle = local_start - sink_blocks; // 46
        let total_sel = sink_blocks + top_k_blocks + BSA_LOCAL_BLOCKS; // 50
        let scale = 1.0f32 / (d as f32).sqrt();
        let needle_blocks: [usize; 4] = [7, 19, 33, 42];

        let mut rng = Rng64::new(0xB5A0_4920_4096_0001u64);

        // Construct Q (T=1) and K/V across 4096 tokens where needle blocks [7, 19, 33, 42],
        // sink [0, 1], and local [48..64) align strongly with Q while other middle blocks are
        // negatively aligned / weak so softmax mass concentrates on needle+sink+local.
        let mut q_dir = vec![vec![0.0f32; d]; n_kv];
        for h in 0..n_kv {
            for c in 0..d {
                q_dir[h][c] = if ((c + h * 17) % 4) < 2 { 1.0 } else { -1.0 };
            }
        }
        let mut q_bf16 = vec![0u16; n_q * d];
        for h in 0..n_kv {
            for r in 0..16 {
                let qh = h * 16 + r;
                for c in 0..d {
                    let v = q_dir[h][c] * 1.15 + (rng.next_f32() * 2.0 - 1.0) * 0.08;
                    q_bf16[qh * d + c] = f32_to_bf16_rne(v);
                }
            }
        }
        let gate_bf16: Vec<u16> = (0..n_q * d)
            .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.1))
            .collect();

        let mut k_f32 = vec![0.0f32; n_kv * seq_len * d];
        let mut k_fp16 = vec![0u16; n_kv * seq_len * d];
        let mut k_q8 = vec![0i8; n_kv * seq_len * d];
        let mut k_s8 = vec![0u16; n_kv * seq_len * 4];
        let mut v_q8 = vec![0i8; n_kv * seq_len * d];
        let mut v_q4 = vec![0u8; n_kv * seq_len * (d / 2)];
        let mut v_s8 = vec![0u16; n_kv * seq_len * 4];
        let mut v_s4 = vec![0u16; n_kv * seq_len * 4];

        for h in 0..n_kv {
            for pos in 0..seq_len {
                let blk = pos / BSA_BLOCK_SIZE;
                let is_needle = needle_blocks.contains(&blk);
                let is_sink_or_local = blk < sink_blocks || blk >= local_start;
                let align = if is_needle {
                    1.25f32
                } else if is_sink_or_local {
                    0.55f32
                } else {
                    -0.35f32
                };
                let mut krow = [0.0f32; 128];
                let mut vrow = [0.0f32; 128];
                for c in 0..d {
                    let kv = q_dir[h][c] * align + (rng.next_f32() * 2.0 - 1.0) * 0.12;
                    krow[c] = kv;
                    k_f32[(h * seq_len + pos) * d + c] = kv;
                    k_fp16[(h * seq_len + pos) * d + c] = f16::from_f32(kv).to_bits();
                    vrow[c] = ((blk as f32 * 0.23 + c as f32 * 0.11).sin()) * 0.7
                        + (rng.next_f32() * 2.0 - 1.0) * 0.15;
                }
                for grp in 0..4 {
                    let mut kamax = 0.0f32;
                    let mut vamax = 0.0f32;
                    for j in 0..32 {
                        kamax = kamax.max(krow[grp * 32 + j].abs());
                        vamax = vamax.max(vrow[grp * 32 + j].abs());
                    }
                    let ks = f16::from_f32(kamax / 127.0);
                    let vs8 = f16::from_f32(vamax / 127.0);
                    let vs4 = f16::from_f32(vamax / 7.0);
                    k_s8[(h * seq_len + pos) * 4 + grp] = ks.to_bits();
                    v_s8[(h * seq_len + pos) * 4 + grp] = vs8.to_bits();
                    v_s4[(h * seq_len + pos) * 4 + grp] = vs4.to_bits();
                    let iks = if ks.to_f32() > 0.0 { 1.0 / ks.to_f32() } else { 0.0 };
                    let ivs8 = if vs8.to_f32() > 0.0 { 1.0 / vs8.to_f32() } else { 0.0 };
                    let ivs4 = if vs4.to_f32() > 0.0 { 1.0 / vs4.to_f32() } else { 0.0 };
                    for j in 0..32 {
                        let c = grp * 32 + j;
                        k_q8[(h * seq_len + pos) * d + c] =
                            (krow[c] * iks).round().clamp(-127.0, 127.0) as i8;
                        v_q8[(h * seq_len + pos) * d + c] =
                            (vrow[c] * ivs8).round().clamp(-127.0, 127.0) as i8;
                    }
                    for j in (0..32).step_by(2) {
                        let c0 = grp * 32 + j;
                        let q0 = (vrow[c0] * ivs4).round().clamp(-7.0, 7.0) as i32 & 0x0F;
                        let q1 = (vrow[c0 + 1] * ivs4).round().clamp(-7.0, 7.0) as i32 & 0x0F;
                        v_q4[(h * seq_len + pos) * (d / 2) + (c0 / 2)] = (q0 | (q1 << 4)) as u8;
                    }
                }
            }
        }

        // Also build TQ4 KV buffers via GPU `glimmer_qk_norm_rope_kv_write_tq4`? Simpler: write
        // directly in Rust matching `glimmer_tq4_sign` + `glimmer_fwht_64_scaled` so we test TQ4 too!
        let tq4_sign = |g: u32| -> f32 {
            let mut h = g.wrapping_mul(0x9E3779B9).wrapping_add(0x7F4A7C15);
            h ^= h >> 16;
            h = h.wrapping_mul(0x85EBCA6B);
            h ^= h >> 13;
            if (h & 1) != 0 { 1.0 } else { -1.0 }
        };
        let fwht64 = |v: &mut [f32; 64]| {
            let mut step = 1usize;
            while step < 64 {
                for i in (0..64).step_by(step * 2) {
                    for j in 0..step {
                        let a = v[i + j];
                        let b = v[i + j + step];
                        v[i + j] = a + b;
                        v[i + j + step] = a - b;
                    }
                }
                step *= 2;
            }
            for x in v.iter_mut() {
                *x *= 0.125;
            }
        };
        let tq4_quant = |w: f32| -> u8 {
            let a = w.abs();
            let mag = u32::from(a >= 0.2582217)
                + u32::from(a >= 0.5224037)
                + u32::from(a >= 0.7995498)
                + u32::from(a >= 1.0992858)
                + u32::from(a >= 1.4371388)
                + u32::from(a >= 1.8435318)
                + u32::from(a >= 2.4008034);
            (if w >= 0.0 { 8 + mag } else { 7 - mag }) as u8
        };
        let mut k_tq4 = vec![0u8; n_kv * seq_len * 64];
        let mut k_ts4 = vec![0u16; n_kv * seq_len * 2];
        let mut v_tq4 = vec![0u8; n_kv * seq_len * 64];
        let mut v_ts4 = vec![0u16; n_kv * seq_len * 2];
        for h in 0..n_kv {
            for pos in 0..seq_len {
                let slot = h * seq_len + pos;
                for blk64 in 0..2 {
                    let mut kb = [0.0f32; 64];
                    let mut vb = [0.0f32; 64];
                    let mut kss = 0.0f32;
                    let mut vss = 0.0f32;
                    for j in 0..64 {
                        let c = blk64 * 64 + j;
                        let kv = k_f32[slot * d + c];
                        let vv = (v_q8[slot * d + c] as f32)
                            * f16::from_bits(v_s8[slot * 4 + (c / 32)]).to_f32();
                        kb[j] = kv;
                        vb[j] = vv;
                        kss += kv * kv;
                        vss += vv * vv;
                    }
                    let ks = f16::from_f32((kss / 64.0).sqrt() + 1e-8);
                    let vs = f16::from_f32((vss / 64.0).sqrt() + 1e-8);
                    k_ts4[slot * 2 + blk64] = ks.to_bits();
                    v_ts4[slot * 2 + blk64] = vs.to_bits();
                    let iks = 1.0 / ks.to_f32().max(1e-6);
                    let ivs = 1.0 / vs.to_f32().max(1e-6);
                    for j in 0..64 {
                        let g = (blk64 * 64 + j) as u32;
                        let sg = tq4_sign(g);
                        kb[j] = kb[j] * iks * sg;
                        vb[j] = vb[j] * ivs * sg;
                    }
                    fwht64(&mut kb);
                    fwht64(&mut vb);
                    for l in 0..32 {
                        let kc0 = tq4_quant(kb[l * 2]);
                        let kc1 = tq4_quant(kb[l * 2 + 1]);
                        let vc0 = tq4_quant(vb[l * 2]);
                        let vc1 = tq4_quant(vb[l * 2 + 1]);
                        k_tq4[slot * 64 + blk64 * 32 + l] = kc0 | (kc1 << 4);
                        v_tq4[slot * 64 + blk64 * 32 + l] = vc0 | (vc1 << 4);
                    }
                }
            }
        }

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
        let g_buf = MtlBuffer::from_slice(&ctx.device, &gate_bf16).unwrap();
        let kq8_buf = MtlBuffer::from_slice(&ctx.device, &k_q8).unwrap();
        let ks8_buf = MtlBuffer::from_slice(&ctx.device, &k_s8).unwrap();
        let kfp16_buf = MtlBuffer::from_slice(&ctx.device, &k_fp16).unwrap();
        let vq8_buf = MtlBuffer::from_slice(&ctx.device, &v_q8).unwrap();
        let vs8_buf = MtlBuffer::from_slice(&ctx.device, &v_s8).unwrap();
        let vq4_buf = MtlBuffer::from_slice(&ctx.device, &v_q4).unwrap();
        let vs4_buf = MtlBuffer::from_slice(&ctx.device, &v_s4).unwrap();
        let ktq4_buf = MtlBuffer::from_slice(&ctx.device, &k_tq4).unwrap();
        let kts4_buf = MtlBuffer::from_slice(&ctx.device, &k_ts4).unwrap();
        let vtq4_buf = MtlBuffer::from_slice(&ctx.device, &v_tq4).unwrap();
        let vts4_buf = MtlBuffer::from_slice(&ctx.device, &v_ts4).unwrap();

        let blk_k_q8 = MtlBuffer::alloc(&ctx.device, n_blocks * n_kv * d * 2).unwrap();
        let blk_k_fp16 = MtlBuffer::alloc(&ctx.device, n_blocks * n_kv * d * 2).unwrap();
        let blk_k_tq4 = MtlBuffer::alloc(&ctx.device, n_blocks * n_kv * d * 2).unwrap();
        let bsa_scores = MtlBuffer::alloc(&ctx.device, n_kv * n_blocks * 4).unwrap();
        let bsa_selected = MtlBuffer::alloc(&ctx.device, n_kv * total_sel * 4).unwrap();

        let splits = 8u32;
        let part_o = MtlBuffer::alloc(&ctx.device, n_q * splits as usize * d * 4).unwrap();
        let part_m = MtlBuffer::alloc(&ctx.device, n_q * splits as usize * 4).unwrap();
        let part_l = MtlBuffer::alloc(&ctx.device, n_q * splits as usize * 4).unwrap();
        let out_full_q8 = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();
        let out_bsa_q8 = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();
        let out_full_k8v4 = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();
        let out_bsa_k8v4 = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();
        let out_full_tq4 = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();
        let out_bsa_tq4 = MtlBuffer::alloc(&ctx.device, n_q * d * 2).unwrap();

        let sum_q8_p = GlimmerBsaSummaryParams {
            blk_start: 0,
            n_blocks: n_blocks as u32,
            k_cap: seq_len as u32,
            num_kv_heads: n_kv as u32,
            kv_fmt: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let sum_tq4_p = GlimmerBsaSummaryParams { kv_fmt: 1, ..sum_q8_p };
        let sum_fp16_p = GlimmerBsaSummaryParams { kv_fmt: 2, ..sum_q8_p };

        let sel_p = GlimmerBsaSelectParams {
            t: 1,
            num_q_heads: n_q as u32,
            num_kv_heads: n_kv as u32,
            n_blocks: n_blocks as u32,
            sink_blocks: sink_blocks as u32,
            top_k_blocks: top_k_blocks as u32,
            local_start_block: local_start as u32,
            score_stride: n_blocks as u32,
            sel_stride: total_sel as u32,
            scale,
            pad0: 0,
            pad1: 0,
        };
        let full_ap = GlimmerGqaAttnParams {
            t: 1,
            pos0: (seq_len - 1) as u32,
            k_cap: seq_len as u32,
            window: 0,
            num_q_heads: n_q as u32,
            num_kv_heads: n_kv as u32,
            splits: 1,
            has_gate: 1,
            scale,
            is_tree: 0,
            pad1: 0,
            pad2: 0,
            tree_depths: [0; 4],
            tree_anc_mask: [0; 8],
        };
        let p2_ap = GlimmerGqaAttnParams { splits, ..full_ap };
        let bsa_q8_p = GlimmerBsaAttnParams {
            t: 1,
            pos0: (seq_len - 1) as u32,
            k_cap: seq_len as u32,
            num_q_heads: n_q as u32,
            num_kv_heads: n_kv as u32,
            splits,
            has_gate: 1,
            total_sel: total_sel as u32,
            kv_fmt: 0,
            is_tree: 0,
            scale,
            use_sqs: 1,
            tree_depths: [0; 4],
            tree_anc_mask: [0; 8],
        };
        let bsa_k8v4_p = GlimmerBsaAttnParams { kv_fmt: 1, ..bsa_q8_p };

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        let pso_sum = ctx.pipeline("glimmer_bsa_update_k_summary").unwrap();
        let pso_score = ctx.pipeline("glimmer_bsa_score_blocks").unwrap();
        let pso_topk = ctx.pipeline("glimmer_bsa_topk_blocks").unwrap();
        let pso_bsa = ctx.pipeline("glimmer_attn_global_bsa_splitk_part").unwrap();
        let pso_bsa_tq4 = ctx.pipeline("glimmer_attn_global_bsa_splitk_part_tq4").unwrap();
        let pso_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();

        // (a) Centroid summaries for Q8, FP16, TQ4
        MetalContext::dispatch_2d(
            &enc,
            pso_sum,
            &[(kq8_buf.raw(), 0), (ks8_buf.raw(), 0), (blk_k_q8.raw(), 0)],
            &[(3, bytemuck::bytes_of(&sum_q8_p))],
            (n_blocks, n_kv, 1),
            (32, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_sum,
            &[(kfp16_buf.raw(), 0), (ks8_buf.raw(), 0), (blk_k_fp16.raw(), 0)],
            &[(3, bytemuck::bytes_of(&sum_fp16_p))],
            (n_blocks, n_kv, 1),
            (32, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_sum,
            &[(ktq4_buf.raw(), 0), (kts4_buf.raw(), 0), (blk_k_tq4.raw(), 0)],
            &[(3, bytemuck::bytes_of(&sum_tq4_p))],
            (n_blocks, n_kv, 1),
            (32, 1, 1),
        );

        // (b) Block scoring + top-K selection
        MetalContext::dispatch_2d(
            &enc,
            pso_score,
            &[(q_buf.raw(), 0), (blk_k_q8.raw(), 0), (bsa_scores.raw(), 0)],
            &[(3, bytemuck::bytes_of(&sel_p))],
            (n_middle, n_kv, 1),
            (32, 4, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_topk,
            &[(bsa_scores.raw(), 0), (bsa_selected.raw(), 0)],
            &[(2, bytemuck::bytes_of(&sel_p))],
            (1, n_kv, 1),
            (256, 1, 1),
        );

        // (c) Sparse vs Full Attention: Q8, K8V4, TQ4
        MetalContext::dispatch_3d(
            &enc,
            ctx.pipeline("glimmer_gqa_attn_gated_1pass").unwrap(),
            &[
                (q_buf.raw(), 0),
                (kq8_buf.raw(), 0),
                (ks8_buf.raw(), 0),
                (vq8_buf.raw(), 0),
                (vs8_buf.raw(), 0),
                (g_buf.raw(), 0),
                (out_full_q8.raw(), 0),
            ],
            &[(7, bytemuck::bytes_of(&full_ap))],
            (1, n_kv, 1),
            (32, 4, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_bsa,
            &[
                (q_buf.raw(), 0),
                (kq8_buf.raw(), 0),
                (ks8_buf.raw(), 0),
                (vq8_buf.raw(), 0),
                (vs8_buf.raw(), 0),
                (g_buf.raw(), 0),
                (bsa_selected.raw(), 0),
                (out_bsa_q8.raw(), 0),
                (part_o.raw(), 0),
                (part_m.raw(), 0),
                (part_l.raw(), 0),
            ],
            &[(11, bytemuck::bytes_of(&bsa_q8_p))],
            (1, n_kv, splits as usize),
            (32, 4, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_p2,
            &[
                (part_o.raw(), 0),
                (part_m.raw(), 0),
                (part_l.raw(), 0),
                (g_buf.raw(), 0),
                (out_bsa_q8.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&p2_ap))],
            (1, n_q, 1),
            (32, 1, 1),
        );

        // K8V4
        MetalContext::dispatch_3d(
            &enc,
            ctx.pipeline("glimmer_gqa_attn_gated_k8v4_1pass").unwrap(),
            &[
                (q_buf.raw(), 0),
                (kq8_buf.raw(), 0),
                (ks8_buf.raw(), 0),
                (vq4_buf.raw(), 0),
                (vs4_buf.raw(), 0),
                (g_buf.raw(), 0),
                (out_full_k8v4.raw(), 0),
            ],
            &[(7, bytemuck::bytes_of(&full_ap))],
            (1, n_kv, 1),
            (32, 4, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_bsa,
            &[
                (q_buf.raw(), 0),
                (kq8_buf.raw(), 0),
                (ks8_buf.raw(), 0),
                (vq4_buf.raw(), 0),
                (vs4_buf.raw(), 0),
                (g_buf.raw(), 0),
                (bsa_selected.raw(), 0),
                (out_bsa_k8v4.raw(), 0),
                (part_o.raw(), 0),
                (part_m.raw(), 0),
                (part_l.raw(), 0),
            ],
            &[(11, bytemuck::bytes_of(&bsa_k8v4_p))],
            (1, n_kv, splits as usize),
            (32, 4, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_p2,
            &[
                (part_o.raw(), 0),
                (part_m.raw(), 0),
                (part_l.raw(), 0),
                (g_buf.raw(), 0),
                (out_bsa_k8v4.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&p2_ap))],
            (1, n_q, 1),
            (32, 1, 1),
        );

        // TQ4
        MetalContext::dispatch_3d(
            &enc,
            ctx.pipeline("glimmer_gqa_attn_gated_tq4_1pass").unwrap(),
            &[
                (q_buf.raw(), 0),
                (ktq4_buf.raw(), 0),
                (kts4_buf.raw(), 0),
                (vtq4_buf.raw(), 0),
                (vts4_buf.raw(), 0),
                (g_buf.raw(), 0),
                (out_full_tq4.raw(), 0),
            ],
            &[(7, bytemuck::bytes_of(&full_ap))],
            (1, n_kv, 1),
            (32, 8, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_bsa_tq4,
            &[
                (q_buf.raw(), 0),
                (ktq4_buf.raw(), 0),
                (kts4_buf.raw(), 0),
                (vtq4_buf.raw(), 0),
                (vts4_buf.raw(), 0),
                (g_buf.raw(), 0),
                (bsa_selected.raw(), 0),
                (out_bsa_tq4.raw(), 0),
                (part_o.raw(), 0),
                (part_m.raw(), 0),
                (part_l.raw(), 0),
            ],
            &[(11, bytemuck::bytes_of(&bsa_q8_p))],
            (1, n_kv, splits as usize),
            (32, 8, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_p2,
            &[
                (part_o.raw(), 0),
                (part_m.raw(), 0),
                (part_l.raw(), 0),
                (g_buf.raw(), 0),
                (out_bsa_tq4.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&p2_ap))],
            (1, n_q, 1),
            (32, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none(), "Metal error in BSA test: {:?}", cb.error());

        // Verify (a): centroid summary accuracy for Q8, FP16, and TQ4
        let got_q8 = blk_k_q8.as_slice::<u16>(n_blocks * n_kv * d);
        let got_fp16 = blk_k_fp16.as_slice::<u16>(n_blocks * n_kv * d);
        let got_tq4 = blk_k_tq4.as_slice::<u16>(n_blocks * n_kv * d);
        let mut max_err_q8 = 0.0f32;
        let mut max_err_fp16 = 0.0f32;
        let mut tq4_dot = 0.0f64;
        let mut tq4_na = 0.0f64;
        let mut tq4_nb = 0.0f64;
        for blk in 0..n_blocks {
            for h in 0..n_kv {
                for c in 0..d {
                    let mut sum_f = 0.0f64;
                    let mut sum_q8 = 0.0f64;
                    for t in 0..BSA_BLOCK_SIZE {
                        let pos = blk * BSA_BLOCK_SIZE + t;
                        sum_f += k_f32[(h * seq_len + pos) * d + c] as f64;
                        let dq = (k_q8[(h * seq_len + pos) * d + c] as f32)
                            * f16::from_bits(k_s8[(h * seq_len + pos) * 4 + (c / 32)]).to_f32();
                        sum_q8 += dq as f64;
                    }
                    let ref_f = (sum_f / BSA_BLOCK_SIZE as f64) as f32;
                    let ref_q8 = (sum_q8 / BSA_BLOCK_SIZE as f64) as f32;
                    let idx = (blk * n_kv + h) * d + c;
                    max_err_q8 = max_err_q8.max((f16::from_bits(got_q8[idx]).to_f32() - ref_q8).abs());
                    max_err_fp16 = max_err_fp16.max((f16::from_bits(got_fp16[idx]).to_f32() - ref_f).abs());
                    let gtq = f16::from_bits(got_tq4[idx]).to_f32() as f64;
                    tq4_dot += gtq * (ref_f as f64);
                    tq4_na += gtq * gtq;
                    tq4_nb += (ref_f as f64) * (ref_f as f64);
                }
            }
        }
        assert!(max_err_q8 < 5e-3, "BSA Q8 centroid max err too high: {max_err_q8}");
        assert!(max_err_fp16 < 5e-3, "BSA FP16 centroid max err too high: {max_err_fp16}");
        let tq4_cos = tq4_dot / (tq4_na.sqrt() * tq4_nb.sqrt()).max(1e-12);
        assert!(tq4_cos > 0.99, "BSA TQ4 centroid cosine too low: {tq4_cos:.5}");

        // Verify (b): top-K selection picks ALL injected needle blocks and emits sorted [sink, top_k, local]
        let sel = bsa_selected.as_slice::<u32>(n_kv * total_sel);
        for h in 0..n_kv {
            let row = &sel[h * total_sel..(h + 1) * total_sel];
            assert_eq!(row[0], 0);
            assert_eq!(row[1], 1);
            for w in row.windows(2) {
                assert!(w[0] < w[1], "selected_blocks not strictly sorted for kv_h={h}: {:?}", row);
            }
            for &nb in &needle_blocks {
                assert!(
                    row.contains(&(nb as u32)),
                    "BSA top-K missed injected needle block {nb} for kv_h={h}: {:?}",
                    row
                );
            }
            for i in 0..BSA_LOCAL_BLOCKS {
                assert_eq!(row[sink_blocks + top_k_blocks + i], (local_start + i) as u32);
            }
        }

        // Verify (c): sparse attention matches full attention (cos > 0.999) for Q8, K8V4, and TQ4!
        let bf16_cos = |a: &[u16], b: &[u16]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&au, &bu) in a.iter().zip(b.iter()) {
                let x = bf16_to_f32(au) as f64;
                let y = bf16_to_f32(bu) as f64;
                assert!(x.is_finite() && y.is_finite());
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };
        let cos_q8 = bf16_cos(
            out_full_q8.as_slice::<u16>(n_q * d),
            out_bsa_q8.as_slice::<u16>(n_q * d),
        );
        let cos_k8v4 = bf16_cos(
            out_full_k8v4.as_slice::<u16>(n_q * d),
            out_bsa_k8v4.as_slice::<u16>(n_q * d),
        );
        let cos_tq4 = bf16_cos(
            out_full_tq4.as_slice::<u16>(n_q * d),
            out_bsa_tq4.as_slice::<u16>(n_q * d),
        );
        assert!(cos_q8 > 0.999, "BSA Q8 sparse vs full cos={cos_q8:.6} (expected > 0.999)");
        assert!(cos_k8v4 > 0.999, "BSA K8V4 sparse vs full cos={cos_k8v4:.6} (expected > 0.999)");
        assert!(cos_tq4 > 0.999, "BSA TQ4 sparse vs full cos={cos_tq4:.6} (expected > 0.999)");
    }

    #[test]
    fn glimmer_fd_gemv_probe_quartic_and_t1_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("iq_gemv", include_str!("../shaders/iq_gemv.metal"))], None)
            .expect("compile iq_gemv.metal");

        // 1. Hardware subnormal + quartic probe (1,040 elements) must pass bit-exactly!
        assert!(
            probe_iq_field_denormal(&ctx),
            "iq_fd_probe must pass on Apple Silicon GPU (all 1,024 FP16 subnormals + 16 IQ4_NL codes)"
        );

        let iq_tables = MtlBuffer::from_slice(&ctx.device, &build_iq_tables_gpu_bytes()).unwrap();
        let mut rng = Rng64::new(0xFD00_9FBC_6AB0_32FCu64);
        let m = 64usize;
        let n = 1024usize;
        let n_sb = n / 256;

        let x_bf16: Vec<u16> = (0..n)
            .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.9))
            .collect();
        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();

        let p_gemv = Q4kGemvParams {
            m: m as u32,
            n: n as u32,
            b: 1,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
        };
        let p_lm = Q4kGemvParams {
            out_f32: 1,
            logit_scale: 0.25,
            softcap: 20.0,
            ..p_gemv
        };

        // Test IQ4_XS (136 B), Q5_K (176 B), and Q6_K (210 B)
        let specs: [(&str, usize, usize); 3] = [
            ("iq4xs", 136, 0),
            ("q5k", 176, 0),
            ("q6k", 210, 208),
        ];
        for (prefix, blk_bytes, d_off) in specs {
            let mut raw = vec![0u8; m * n_sb * blk_bytes];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw[bi * blk_bytes..(bi + 1) * blk_bytes];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.004).to_bits();
                blk[d_off..d_off + 2].copy_from_slice(&d_bits.to_le_bytes());
                if prefix == "q5k" {
                    let dm_bits = f16::from_f32(0.001 + rng.next_f32() * 0.003).to_bits();
                    blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                }
            }
            let w_buf = MtlBuffer::from_slice(&ctx.device, &raw).unwrap();
            let y_base = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();
            let y_fd = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();
            let l_base = MtlBuffer::alloc(&ctx.device, m * 4).unwrap();
            let l_fd = MtlBuffer::alloc(&ctx.device, m * 4).unwrap();

            let pso_base = ctx.pipeline(&format!("iq_{prefix}_gemv_t1")).unwrap();
            let pso_fd = ctx.pipeline(&format!("iq_{prefix}_gemv_t1_fd")).unwrap();
            let pso_lm_base = ctx.pipeline(&format!("iq_{prefix}_lm_head_t1")).unwrap();
            let pso_lm_fd = ctx.pipeline(&format!("iq_{prefix}_lm_head_t1_fd")).unwrap();

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            for (pso, out, params) in [
                (pso_base, &y_base, &p_gemv),
                (pso_fd, &y_fd, &p_gemv),
                (pso_lm_base, &l_base, &p_lm),
                (pso_lm_fd, &l_fd, &p_lm),
            ] {
                MetalContext::dispatch_1d(
                    &enc,
                    pso,
                    &[
                        (x_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (out.raw(), 0),
                        (iq_tables.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(params))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in fd_gemv {prefix}: {:?}", cb.error());

            // Check BF16 GEMV parity (0-ULP or < 1e-4)
            let yb = y_base.as_slice::<u16>(m);
            let yf = y_fd.as_slice::<u16>(m);
            let mut max_bf_diff = 0.0f32;
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for i in 0..m {
                let a = bf16_to_f32(yb[i]);
                let b = bf16_to_f32(yf[i]);
                assert!(a.is_finite() && b.is_finite());
                let diff = (a - b).abs();
                max_bf_diff = max_bf_diff.max(diff);
                sq_err += (diff as f64) * (diff as f64);
                sq_ref += (a as f64) * (a as f64);
            }
            let rel_l2_bf = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_l2_bf < 1e-4 && max_bf_diff < 1e-4,
                "iq_{prefix}_gemv_t1_fd BF16 mismatch: rel_l2={rel_l2_bf:.3e}, max_diff={max_bf_diff:.3e}"
            );

            // Check FP32 LM-head parity (< 1e-4)
            let lb = l_base.as_slice::<f32>(m);
            let lf = l_fd.as_slice::<f32>(m);
            let mut max_f32_diff = 0.0f32;
            let mut sq_err_l = 0.0f64;
            let mut sq_ref_l = 0.0f64;
            for i in 0..m {
                assert!(lb[i].is_finite() && lf[i].is_finite());
                let diff = (lb[i] - lf[i]).abs();
                max_f32_diff = max_f32_diff.max(diff);
                sq_err_l += (diff as f64) * (diff as f64);
                sq_ref_l += (lb[i] as f64) * (lb[i] as f64);
            }
            let rel_l2_f32 = (sq_err_l / sq_ref_l.max(1e-12)).sqrt();
            assert!(
                rel_l2_f32 < 1e-4 && max_f32_diff < 1e-4,
                "iq_{prefix}_lm_head_t1_fd FP32 mismatch: rel_l2={rel_l2_f32:.3e}, max_diff={max_f32_diff:.3e}"
            );
        }
    }

    #[test]
    fn glimmer_v_unroll_and_fused_down_swiglu_gpu_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(
            &[
                ("glimmer", include_str!("../shaders/glimmer.metal")),
                ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
            ],
            None,
        )
        .expect("compile glimmer.metal + q4k_gemv.metal");

        let mut rng = Rng64::new(0x9F31_034C_157F_8BDEu64);

        // 1. Decode Attention Strided V-Load Unroll (`vu8` & `vu16`) parity on 1pass and Split-K p1
        {
            let n_q = 32usize;
            let n_kv = 2usize;
            let d = 128usize;
            let scale = 1.0f32 / (d as f32).sqrt();
            let k_cap = 512usize;
            let pos0 = 400usize;
            let t_len = 4usize;

            let q_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 0.9))
                .collect();
            let g_bf16: Vec<u16> = (0..t_len * n_q * d)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.1))
                .collect();
            let k_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|_| ((rng.next_f32() * 2.0 - 1.0) * 115.0).round() as i8)
                .collect();
            let v_q: Vec<i8> = (0..n_kv * k_cap * d)
                .map(|_| ((rng.next_f32() * 2.0 - 1.0) * 115.0).round() as i8)
                .collect();
            let k_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.006 + rng.next_f32() * 0.008).to_bits())
                .collect();
            let v_s: Vec<u16> = (0..n_kv * k_cap * 4)
                .map(|_| f16::from_f32(0.005 + rng.next_f32() * 0.007).to_bits())
                .collect();

            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_bf16).unwrap();
            let kq_buf = MtlBuffer::from_slice(&ctx.device, &k_q).unwrap();
            let ks_buf = MtlBuffer::from_slice(&ctx.device, &k_s).unwrap();
            let vq_buf = MtlBuffer::from_slice(&ctx.device, &v_q).unwrap();
            let vs_buf = MtlBuffer::from_slice(&ctx.device, &v_s).unwrap();

            let n_elem = t_len * n_q * d;
            let out_1p_ref = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_1p_vu8 = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_1p_vu16 = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_p1_ref = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_p1_vu8 = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();
            let out_p1_vu16 = MtlBuffer::alloc(&ctx.device, n_elem * 2).unwrap();

            let splits = 4u32;
            let part_o = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * d * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, n_q * t_len * splits as usize * 4).unwrap();

            let ap_1p = GlimmerGqaAttnParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: k_cap as u32,
                window: 0,
                num_q_heads: n_q as u32,
                num_kv_heads: n_kv as u32,
                splits: 1,
                has_gate: 1,
                scale,
                is_tree: 0,
                pad1: 0,
                pad2: 0,
                tree_depths: [0; 4],
                tree_anc_mask: [0; 8],
            };
            let ap_p1 = GlimmerGqaAttnParams { splits, ..ap_1p };
            let pso_p2 = ctx.pipeline("glimmer_gqa_attn_gated_p2").unwrap();

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            for (kname, out) in [
                ("glimmer_gqa_attn_gated_1pass", &out_1p_ref),
                ("glimmer_gqa_attn_gated_1pass_vu8", &out_1p_vu8),
                ("glimmer_gqa_attn_gated_1pass_vu16", &out_1p_vu16),
            ] {
                MetalContext::dispatch_3d(
                    &enc,
                    ctx.pipeline(kname).unwrap(),
                    &[
                        (q_buf.raw(), 0),
                        (kq_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vq_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&ap_1p))],
                    (1, n_kv, t_len),
                    (32, 4, 1),
                );
            }
            for (kname, out) in [
                ("glimmer_gqa_attn_gated_p1", &out_p1_ref),
                ("glimmer_gqa_attn_gated_p1_vu8", &out_p1_vu8),
                ("glimmer_gqa_attn_gated_p1_vu16", &out_p1_vu16),
            ] {
                MetalContext::dispatch_3d(
                    &enc,
                    ctx.pipeline(kname).unwrap(),
                    &[
                        (q_buf.raw(), 0),
                        (kq_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vq_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&ap_p1))],
                    (1, n_kv, t_len * splits as usize),
                    (32, 4, 1),
                );
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (g_buf.raw(), 0),
                        (out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&ap_p1))],
                    (1, n_q, t_len),
                    (32, 1, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in V-unroll test: {:?}", cb.error());

            for (tag, ref_buf, got_buf) in [
                ("1pass_vu8", &out_1p_ref, &out_1p_vu8),
                ("1pass_vu16", &out_1p_ref, &out_1p_vu16),
                ("p1_vu8", &out_p1_ref, &out_p1_vu8),
                ("p1_vu16", &out_p1_ref, &out_p1_vu16),
            ] {
                let a = ref_buf.as_slice::<u16>(n_elem);
                let b = got_buf.as_slice::<u16>(n_elem);
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                for (&au, &bu) in a.iter().zip(b.iter()) {
                    let fa = bf16_to_f32(au);
                    let fb = bf16_to_f32(bu);
                    assert!(fa.is_finite() && fb.is_finite());
                    let df = (fa - fb) as f64;
                    sq_err += df * df;
                    sq_ref += (fa as f64) * (fa as f64);
                }
                let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
                assert!(rel_l2 < 1e-4, "V-unroll {tag} rel_l2={rel_l2:.3e}");
            }
        }

        // 2. Fused Decode `q4k_down_swiglu_t1` vs separate `glimmer_swiglu` + `q4k_gemv_t1`: 0-ULP BF16!
        {
            let m = 256usize;
            let n = 1024usize;
            let n_sb = n / 256;
            let g_bf16: Vec<u16> = (0..n)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 2.0))
                .collect();
            let u_bf16: Vec<u16> = (0..n)
                .map(|_| f32_to_bf16_rne((rng.next_f32() * 2.0 - 1.0) * 1.5))
                .collect();
            let mut raw_q4k = vec![0u8; m * n_sb * 144];
            for bi in 0..(m * n_sb) {
                let blk = &mut raw_q4k[bi * 144..(bi + 1) * 144];
                for byte in blk.iter_mut() {
                    *byte = (rng.next_u64() & 0xFF) as u8;
                }
                let d_bits = f16::from_f32(0.002 + rng.next_f32() * 0.003).to_bits();
                let dm_bits = f16::from_f32(0.001 + rng.next_f32() * 0.002).to_bits();
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
            }

            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_bf16).unwrap();
            let u_buf = MtlBuffer::from_slice(&ctx.device, &u_bf16).unwrap();
            let mid_buf = MtlBuffer::alloc(&ctx.device, n * 2).unwrap();
            let w_buf = MtlBuffer::from_slice(&ctx.device, &raw_q4k).unwrap();
            let y_ref = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();
            let y_fused = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();

            let sw_p = GlimmerSwiGluParams {
                t: 1,
                inter: n as u32,
                gate_stride: n as u32,
                up_stride: n as u32,
            };
            let gp = Q4kGemvParams {
                m: m as u32,
                n: n as u32,
                b: 1,
                out_f32: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                ctx.pipeline("glimmer_swiglu").unwrap(),
                &[(g_buf.raw(), 0), (u_buf.raw(), 0), (mid_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&sw_p))],
                (n.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("q4k_gemv_t1").unwrap(),
                &[(mid_buf.raw(), 0), (w_buf.raw(), 0), (y_ref.raw(), 0)],
                &[(3, bytemuck::bytes_of(&gp))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                ctx.pipeline("q4k_down_swiglu_t1").unwrap(),
                &[
                    (g_buf.raw(), 0),
                    (u_buf.raw(), 0),
                    (w_buf.raw(), 0),
                    (y_fused.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&gp))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error in q4k_down_swiglu_t1: {:?}", cb.error());

            assert_eq!(
                y_fused.as_slice::<u16>(m),
                y_ref.as_slice::<u16>(m),
                "q4k_down_swiglu_t1 must be 0-ULP bit-exact BF16 with separate glimmer_swiglu + q4k_gemv_t1"
            );
        }
    }

    #[test]
    fn glimmer_bulk_copy_think_budget_guard_clamps_and_falls_back() {
        // 1. No active think budget -> full 128-token bulk-copy untouched
        let b_unclamped = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 200, true, 0, None);
        assert_eq!(b_unclamped, 128);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_unclamped),
            Some(128)
        );

        // 2. Active thinking_answer_room = 100 while in_thinking = true:
        //    - remaining = 260 -> headroom = 260 - 101 = 159 -> raw 128 allowed (leaves 131 > 100)
        let b_wide = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 260, true, 100, None);
        assert_eq!(b_wide, 128);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_wide),
            Some(128)
        );

        //    - remaining = 180 -> headroom = 79 -> clamped from 128 to 64 (leaves >= 115 > 100)
        let b_mid = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 180, true, 100, None);
        assert_eq!(b_mid, 79);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_mid),
            Some(64)
        );

        //    - remaining = 140 -> headroom = 39 -> clamped to 32 (8-aligned, 32+1=33, leaves 107 > 100)
        let b_tight = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 140, true, 100, None);
        assert_eq!(b_tight, 39);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_tight),
            Some(32)
        );

        //    - remaining = 115 -> headroom = 14 < GLIMMER_BULK_COPY_MIN_SPAN (16) -> fallback to None!
        let b_low = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 115, true, 100, None);
        assert_eq!(b_low, 14);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_low),
            None
        );

        //    - remaining = 100 (exhausted!) -> headroom = 0 -> fallback to None!
        let b_zero = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 100, true, 100, None);
        assert_eq!(b_zero, 0);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_zero),
            None
        );

        // 3. Active think cap (e.g. think leash cap): clamps to cap_rem - 1 and falls back once < 16
        let b_cap25 = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 500, true, 0, Some(25));
        assert_eq!(b_cap25, 24);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_cap25),
            Some(24)
        );
        let b_cap16 = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 500, true, 0, Some(16));
        assert_eq!(b_cap16, 15);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_cap16),
            None
        );

        // 4. Once out of `<think>` (in_thinking == false, answer phase), full bulk-copy resumes!
        let b_answer = clamp_glimmer_bulk_copy_budget_for_think_guard(128, 115, false, 100, Some(0));
        assert_eq!(b_answer, 128);
        assert_eq!(
            choose_glimmer_bulk_copy_chunk(true, 3, 3000, GLIMMER_BULK_COPY_MIN_POS, 128, b_answer),
            Some(128)
        );
    }
}
