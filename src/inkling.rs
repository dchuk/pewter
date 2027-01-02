//! Native Apple Silicon Rust + Metal 4.0 / 3.1 + Hybrid `GPU || ANE` inference engine
//! for **Inkling-2-Mini** (`general.architecture == "inkling2_loop"`), targeting
//! `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf` (8.98 GB).
//!
//! Architecture highlights (exact parity with `llama.cpp` `inkling2.cpp` + `inkling2-loop.cpp`):
//! - **Looped 24-physical / 48-logical-slot MoE Transformer (`H=2304`, `24Q/8KV`, `D=128`, `128E/top-8`, `I=1152`)**:
//!   - `6` prelude layers (`blk.0..6`) + `3 × 12` core looped passes (`blk.6..18`) + `6` tail layers (`blk.18..24`).
//!   - Every 6th physical layer (`phys % 6 == 5`) is full global attention with log-scale `tau(pos)` and
//!     input-dependent dynamic per-head short-conv taps; all other layers are SWA `1024`.
//!   - Block Attention Residuals (`attn_res`, `block_size=6`) mixing weightlessly RMS-normalized block states.
//!   - Cross-pass rank-64 loop controller (`loop_msg_query` + `ctrl_down`/`ctrl_gain`/`ctrl_forget`) on passes `1..3`.
//!   - Causal short convolutions (`l_cache=4`) on `K`, `V`, `attn_post`, and `ffn_post`.
//!   - NoPE GQA with L2-norm `qk_clip`/`rel_clip`, learned relative-position bias (`rel_len=16`, `extent=1024`),
//!     per-query learned attention sink, and sigmoid-gated output (`attn_gate`).
//!   - MoE (`128` experts, `top-8`, sigmoid router + `exp_probs_b` + `scale=8.0`) with SiTU activation
//!     (`beta=4.0, linear_beta=25.0`) and mixed-quant `Q2_0`/`IQ4_NL`/`IQ1_S`/`IQ1_M`/`IQ2_*`.
//!   - Softcapped LM head (`softcap=30.0`, `vocab_unpadded=200058`).
//! - **Zero-RAM SSD-Streamed BF16 `token_embd` (`0.93 GB` -> `0 B` GPU RAM)** via `F_NOCACHE` `pread` + 2-way cache.
//! - **Hybrid `GPU || ANE` Prefill (`PEWTER_ANE_PREFILL=1`) with 3× Middle-Loop Weight Reuse**:
//!   - Offloads single-tile `attn_gate [3072, 2304]` (`14.15 MB` FP16, fits M1 Pro's 32 MB ANE SRAM with 0 K-split)
//!     to ANE concurrently while GPU computes `Q/K/V/R/Sink/Convs/Clips`.
//!   - On middle layers `phys ∈ 6..18`, `pass == 0` dequantizes `attn_gate` once into persistent per-layer
//!     `IOSurface`s (`12 × 14.15 MB = 170 MB` ephemeral scratch, freed after prefill); passes `1` and `2`
//!     reuse the dequantized FP16 weights with **zero GPU dequantization overhead**.
//! - **Zero-RAM `ContextCopyOnly` Speculation** (`ContextCopyWindow` `7->15` + `SuffixAutomatonDrafter`) with
//!   exact KV + 48-slot conv-history verification commit.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
};
use serde_json::{Value as JsonValue, json};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizerSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};
use tokio::sync::mpsc;

use crate::ane::{
    AneBridgePipelines, AneMatmulProgram, AneRequest, AneRuntime, AneSurface,
    ane_prefill_enabled_from_env,
};
use crate::gguf::{
    GgmlType, GgufFile, GgufSsdReader, GgufTensorInfo, MappedMetalSlice,
    build_iq_tables_gpu_bytes, dequant_row_f32,
};
use crate::grammar::{JsonGrammarState, ResponseFormatSpec, select_constrained_token};
use crate::metal::{MetalContext, MtlBuffer};
use crate::pack::f32_to_bf16_rne;
use crate::prompt_lookup::{
    ContextCopyWindow, GlobalSamCache, MAX_PROMPT_LOOKUP_DRAFT, SuffixAutomatonDrafter,
};
use crate::sampling::{
    Rng64, SamplingParams, compute_probs_top_p, sample_categorical, sample_from_logits,
};
use crate::server::{GenChunk, GenRequest, InferenceBackend, TokenLogprob, compute_token_logprob};
use crate::sysmon::{self, SysMonitor};
use crate::telemetry::{EngineConfigInfo, TelemetryStore};
use half::f16;

// =============================================================================
// Public Constants & Model Discovery
// =============================================================================

/// Default model identifier reported by `/v1/models` and telemetry.
pub const INKLING_MODEL_ID: &str = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO";

/// Default maximum context length for global KV layers.
pub const INKLING_DEFAULT_MAX_SEQ: usize = 8192;

/// Default prefill chunk size.
pub const INKLING_DEFAULT_PREFILL_CHUNK: usize = 512;

/// Maximum speculative verify block size (`1` anchor + `15` draft proposals).
const INKLING_MAX_VERIFY_T: usize = 16;

/// Maximum Split-K partitions for long-context decode attention.
const INKLING_MAX_ATTN_SPLITS: usize = 16;

/// Token tile widths for grouped MoE Apple7 MMA prefill GEMM (`32x32` fallback + `64x32` for `cnt >= 48`).
const INKLING_MOE_GROUP_BT: usize = 32;
const INKLING_MOE_GROUP_BT_64: usize = 64;

/// Token batch threshold for `BM=64, BN=32` prefill MMA tiling (falls back to `32x32` when `< 48`).
const INKLING_MMA_64X32_THRESHOLD: usize = 48;

/// Returns `true` when BF16 prefill activation storage is enabled (`t_len > 8`).
/// Set `INKLING_PREFILL_FP32=1` to opt out for instant FP32 A/B verification.
fn inkling_prefill_bf16_enabled() -> bool {
    match std::env::var("INKLING_PREFILL_FP32") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => true,
    }
}

/// Returns `true` when stacked 4-in-1 cross-pass loop controller dispatch is enabled
/// (`INKLING_STACK_LOOP_CTRL`, default `true` ON; set `=0` to revert to 4 separate dispatches).
fn inkling_stack_loop_ctrl_enabled() -> bool {
    match std::env::var("INKLING_STACK_LOOP_CTRL") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
        Err(_) => true,
    }
}

/// Returns `true` when Apple7 128-slot `uint64_t` SIMD-ballot MoE expert deduplication is enabled
/// (`INKLING_SIMD_BALLOT_DEDUP`, opt-in default `false` on Apple7 M1 Pro; set `=1` to enable).
fn inkling_simd_ballot_dedup_enabled() -> bool {
    match std::env::var("INKLING_SIMD_BALLOT_DEDUP") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Returns `true` when MoE + short-conv + attn-res decode fusion is enabled
/// (`INKLING_MOE_FUSE`, default `true` ON; set `=0` to disable for paired A/B).
fn inkling_moe_fuse_enabled() -> bool {
    match std::env::var("INKLING_MOE_FUSE") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
        Err(_) => true,
    }
}

/// Returns `true` when GGUF DSpark companion drafting is enabled
/// (`INKLING_DSPARK`, opt-in default `false` on Apple7 M1 Pro `IQ2_S` where 128E top-8 verify
/// bandwidth exceeds DSpark acceptance; set `INKLING_DSPARK=1` on higher-bit quants or M3-M5 Max/Ultra).
fn inkling_dspark_env_enabled() -> bool {
    match std::env::var("INKLING_DSPARK") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Returns `true` when SWA Split-K partitions are halved on Inkling's 40 SWA visits (`w=1024`)
/// vs its 8 global visits (`INKLING_SWA_HALF_SPLITK`, default `false` opt-in on Apple7 M1 Pro
/// after `-0.08%` solo A/B at `pp512`).
fn inkling_swa_half_splitk_enabled() -> bool {
    match std::env::var("INKLING_SWA_HALF_SPLITK") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Compute Split-K partition count for Inkling decode/verify attention.
/// When `swa_half_splitk` is enabled, halves partitions on the 40 SWA visits (`w=1024`),
/// cutting Split-K launch & reduce overhead while preserving 0-ULP online-softmax parity.
#[inline]
pub fn inkling_compute_attn_splits(
    t_len: usize,
    eff_keys: usize,
    is_swa: bool,
    swa_half_splitk: bool,
) -> usize {
    if t_len > 16 {
        return 1;
    }
    if is_swa && swa_half_splitk {
        if eff_keys > 512 {
            (eff_keys / 256).clamp(2, INKLING_MAX_ATTN_SPLITS / 2)
        } else {
            1
        }
    } else if eff_keys > 256 {
        (eff_keys / 128).clamp(2, INKLING_MAX_ATTN_SPLITS)
    } else {
        1
    }
}

/// Returns `true` when register-only IQ4_NL/IQ4_XS + `uzu` `0x54005400u` high-nibble +
/// `ora-vllm` `0x6400` FP16-magic IQ2/Q4K kernels are enabled (`INKLING_ORA_IQ_OPT`,
/// default `true` ON; set `=0` to revert to LUT-based kernels for paired A/B).
fn inkling_ora_iq_opt_enabled() -> bool {
    match std::env::var("INKLING_ORA_IQ_OPT") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
        Err(_) => true,
    }
}

/// Returns `true` when load-time planar Split-`Q8_0` repacking (`[all int8][all fp16 scales]`,
/// 0 extra bytes, 100% coalesced 16-byte `uint4` loads) is enabled (`INKLING_SPLIT_Q8`,
/// default `false` opt-in on Apple7 M1 Pro after `-3.66%` prefill / `+0.72%` decode A/B).
fn inkling_split_q8_enabled() -> bool {
    match std::env::var("INKLING_SPLIT_Q8") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Returns `true` when cooperative 128-thread atomic histogram MoE grouping
/// (`ink_moe_build_groups_atomic`, `Niko1221/Strata` `090b3ba`) is enabled
/// (`INKLING_ATOMIC_MOE_GROUPS`, opt-in default `false` on Apple7 M1 Pro after `-1.11%` prefill /
/// `-0.86%` decode A/B; set `=1` to enable).
fn inkling_atomic_moe_groups_enabled() -> bool {
    match std::env::var("INKLING_ATOMIC_MOE_GROUPS") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Returns `true` when inverted single-pass multi-query attention residual mixing
/// (`ink_attn_res_mix_sp` / `ink_attn_res_mix_bf16_sp`, `Niko1221/Strata` `090b3ba`) is enabled
/// (`INKLING_SINGLEPASS_ATTNRES`, opt-in default `false` on Apple7 M1 Pro after `-2.77%` prefill /
/// `-2.83%` decode static register pressure A/B; set `=1` on Apple9+ Dynamic Caching GPUs).
fn inkling_singlepass_attnres_enabled() -> bool {
    match std::env::var("INKLING_SINGLEPASS_ATTNRES") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Returns `true` when M-invariant `T = 2..=8` verify-window GEMV kernels
/// (`ink_q8_0_gemv_bf16_m1order`, `ink_q8_0_split_gemv_bf16_m1order`, `ink_bf16_gemv_f32_m1order`,
/// `Niko1221/Strata` `3d6b9c7`) are enabled (`INKLING_VERIFY_M1_ORDER`, default `true` ON;
/// set `=0` to revert to legacy `T = 2..=8` dispatch for paired A/B).
fn inkling_verify_m1_order_enabled() -> bool {
    match std::env::var("INKLING_VERIFY_M1_ORDER") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
        Err(_) => true,
    }
}

/// Values-preserving planar Split-`Q8_0` repack (`Kryzern/ember-engine`):
/// converts each row of `k / 32` interleaved 34-byte GGUF `Q8_0` blocks (`[f16 d, i8[32]]`)
/// into `[all k int8 quants][all k/32 f16 scales]` (**0 extra bytes**).
/// Requires `k % 256 == 0` so every row, quant plane, and scale plane is 16-byte aligned.
pub fn repack_q8_0_to_split(src: &[u8], rows: usize, k: usize) -> Result<Vec<u8>> {
    if !k.is_multiple_of(256) {
        bail!("repack_q8_0_to_split requires k % 256 == 0, got {k}");
    }
    let n_blk = k / 32;
    let row_bytes = n_blk * 34;
    let total_bytes = rows * row_bytes;
    if src.len() < total_bytes {
        bail!(
            "repack_q8_0_to_split src too small: {} < {total_bytes}",
            src.len()
        );
    }
    let mut dst = vec![0u8; total_bytes];
    for r in 0..rows {
        let s_row = &src[r * row_bytes..(r + 1) * row_bytes];
        let d_row = &mut dst[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..n_blk {
            let blk = &s_row[b * 34..(b + 1) * 34];
            d_row[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
            d_row[k + b * 2..k + (b + 1) * 2].copy_from_slice(&blk[0..2]);
        }
    }
    Ok(dst)
}

/// KV cache storage precision mode for `Inkling-2-Mini` (`INKLING_KV_QUANT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingKvQuantMode {
    /// Default FP16 KV cache (unchanged baseline).
    Fp16,
    /// Opt-in 128K hybrid KV (`INKLING_KV_QUANT=q4_hybrid`):
    /// 8 full-attention visits stored as split `Q4_0` (72 B/head = 576 B/pos -> 1.125 GiB @ 128K)
    /// and 40 SWA visits (`w=1024`) stored as `Q8` (128 B int8 + 2 B FP16 scale/head).
    Q4Hybrid,
}

/// Parse `INKLING_KV_QUANT` from environment (default `Fp16`; `"q4_hybrid"` enables 128K hybrid KV).
pub fn inkling_kv_quant_mode_from_env() -> InklingKvQuantMode {
    match std::env::var("INKLING_KV_QUANT") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "q4_hybrid" | "q4-hybrid" | "q4_0_hybrid" | "hybrid" => InklingKvQuantMode::Q4Hybrid,
            _ => InklingKvQuantMode::Fp16,
        },
        Err(_) => InklingKvQuantMode::Fp16,
    }
}

/// Compute total `(global_kv_bytes, swa_kv_bytes)` across all logical slots for `max_seq` and `mode`.
pub fn inkling_kv_footprint_bytes(
    hp: &InklingHyperParams,
    max_seq: usize,
    mode: InklingKvQuantMode,
) -> (usize, usize) {
    let sched = hp.execution_schedule();
    let n_swa = sched.iter().filter(|&&(_, phys, _)| hp.is_swa_phys[phys]).count();
    let n_global = sched.len().saturating_sub(n_swa);
    let swa_cap = hp.swa_window + INKLING_DEFAULT_PREFILL_CHUNK;
    match mode {
        InklingKvQuantMode::Fp16 => {
            let global_b = n_global * max_seq * hp.kv_dim * 2 * 2;
            let swa_b = n_swa * swa_cap * hp.kv_dim * 2 * 2;
            (global_b, swa_b)
        }
        InklingKvQuantMode::Q4Hybrid => {
            // Global: 72 B/head ([64 B packed nibbles][8 B = 4 half scales]) x 2 (K + V)
            let global_b = n_global * max_seq * hp.n_head_kv * 72 * 2;
            // SWA: 128 B int8 + 2 B half scale per head x 2 (K + V)
            let swa_b = n_swa * swa_cap * hp.n_head_kv * (hp.head_dim + 2) * 2;
            (global_b, swa_b)
        }
    }
}

/// Returns `true` when 5-layer `IQ4_NL` DFlash-2 companion drafting is enabled
/// (`INKLING_DFLASH2`, opt-in default `false` until live M1 Pro paired A/B proves a win).
fn inkling_dflash2_env_enabled() -> bool {
    match std::env::var("INKLING_DFLASH2") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}

/// Collision-density gate for Apple7 zero-barrier 128-slot `uint64_t` SIMD-ballot MoE dedup
/// (`KyaniteLabs/SandRunes` PR #502): `2 <= T < 32`, `top_k * T <= 128`, `2 * top_k * T >= n_expert`.
#[inline]
pub fn inkling_should_use_simd_ballot_dedup(
    t_len: usize,
    k_used: usize,
    n_expert: usize,
) -> bool {
    let total_slots = t_len.saturating_mul(k_used);
    (2..32).contains(&t_len)
        && total_slots > 0
        && total_slots <= 128
        && total_slots.saturating_mul(2) >= n_expert
}

/// Stack 4 `[gate_rank, 2*H]` F32 `ctrl_down` matrices into one contiguous `[4, gate_rank, 2*H]`
/// buffer, and 4 `(gain, forget)` `[H, gate_rank]` F32 pairs into `[4, 2, H, gate_rank]`.
pub fn stack_loop_ctrl_weights_f32(
    downs: [&[f32]; 4],
    gains: [&[f32]; 4],
    forgets: [&[f32]; 4],
    hidden: usize,
    gate_rank: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let down_elems = gate_rank * 2 * hidden;
    let fg_elems = hidden * gate_rank;
    let mut down_stacked = Vec::with_capacity(4 * down_elems);
    let mut fg_stacked = Vec::with_capacity(8 * fg_elems);
    for j in 0..4 {
        if downs[j].len() != down_elems {
            bail!(
                "ctrl_down[{j}] len {} != expected {down_elems}",
                downs[j].len()
            );
        }
        if gains[j].len() != fg_elems {
            bail!(
                "ctrl_gain[{j}] len {} != expected {fg_elems}",
                gains[j].len()
            );
        }
        if forgets[j].len() != fg_elems {
            bail!(
                "ctrl_forget[{j}] len {} != expected {fg_elems}",
                forgets[j].len()
            );
        }
        down_stacked.extend_from_slice(downs[j]);
        fg_stacked.extend_from_slice(gains[j]);
        fg_stacked.extend_from_slice(forgets[j]);
    }
    Ok((down_stacked, fg_stacked))
}

/// Quantize a contiguous FP32 row (`src.len() % 32 == 0`) into GGML `Q8_0` blocks (34 bytes per 32 elems).
pub fn quantize_f32_row_to_q8_0(src: &[f32], dst: &mut [u8]) -> Result<()> {
    if !src.len().is_multiple_of(32) {
        bail!("quantize_f32_row_to_q8_0 requires len % 32 == 0, got {}", src.len());
    }
    let n_blks = src.len() / 32;
    let need_bytes = n_blks * 34;
    if dst.len() < need_bytes {
        bail!(
            "quantize_f32_row_to_q8_0 dst too small: {} < {need_bytes}",
            dst.len()
        );
    }
    for b in 0..n_blks {
        let chunk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0f32;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let out = &mut dst[b * 34..(b + 1) * 34];
        out[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for i in 0..32 {
            let q = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            out[2 + i] = q as u8;
        }
    }
    Ok(())
}

/// Role of a tensor inside a `dspark-*.gguf` companion file (`general.architecture == "dflash"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSparkTensorRole {
    LayerCtxMix(usize),
    LayerCtxNorm(usize),
    LayerAttnNorm(usize),
    LayerFfnNorm(usize),
    LayerAttnQNorm(usize),
    LayerAttnKNorm(usize),
    LayerAttnKCtxNorm(usize),
    LayerAttnQ(usize),
    LayerAttnK(usize),
    LayerAttnV(usize),
    LayerAttnKCtx(usize),
    LayerAttnVCtx(usize),
    LayerAttnOutput(usize),
    LayerFfnGate(usize),
    LayerFfnUp(usize),
    LayerFfnDown(usize),
    MarkovCtxMix,
    MarkovCtxNorm,
    MarkovW1,
    MarkovW2,
    MarkovW2Bias,
    JointProjWeight,
    JointProjBias,
    MaskEmbd,
    OutputNorm,
    TokenEmbdNorm,
}

/// Parse a tensor name from a DSpark GGUF (`dspark-*.gguf`, `DeeStiz/quench` PR #246 layout).
pub fn parse_dspark_tensor_role(name: &str) -> Option<DSparkTensorRole> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let (idx_s, suf) = rest.split_once('.')?;
        let layer: usize = idx_s.parse().ok()?;
        return match suf {
            "ctx_mix.weight" => Some(DSparkTensorRole::LayerCtxMix(layer)),
            "ctx_norm.weight" => Some(DSparkTensorRole::LayerCtxNorm(layer)),
            "attn_norm.weight" => Some(DSparkTensorRole::LayerAttnNorm(layer)),
            "ffn_norm.weight" => Some(DSparkTensorRole::LayerFfnNorm(layer)),
            "attn_q_norm.weight" => Some(DSparkTensorRole::LayerAttnQNorm(layer)),
            "attn_k_norm.weight" => Some(DSparkTensorRole::LayerAttnKNorm(layer)),
            "attn_k_ctx_norm.weight" => Some(DSparkTensorRole::LayerAttnKCtxNorm(layer)),
            "attn_q.weight" => Some(DSparkTensorRole::LayerAttnQ(layer)),
            "attn_k.weight" => Some(DSparkTensorRole::LayerAttnK(layer)),
            "attn_v.weight" => Some(DSparkTensorRole::LayerAttnV(layer)),
            "attn_k_ctx.weight" => Some(DSparkTensorRole::LayerAttnKCtx(layer)),
            "attn_v_ctx.weight" => Some(DSparkTensorRole::LayerAttnVCtx(layer)),
            "attn_output.weight" => Some(DSparkTensorRole::LayerAttnOutput(layer)),
            "ffn_gate.weight" => Some(DSparkTensorRole::LayerFfnGate(layer)),
            "ffn_up.weight" => Some(DSparkTensorRole::LayerFfnUp(layer)),
            "ffn_down.weight" => Some(DSparkTensorRole::LayerFfnDown(layer)),
            _ => None,
        };
    }
    match name {
        "markov_ctx_mix.weight" => Some(DSparkTensorRole::MarkovCtxMix),
        "markov_ctx_norm.weight" => Some(DSparkTensorRole::MarkovCtxNorm),
        "markov_w1.weight" => Some(DSparkTensorRole::MarkovW1),
        "markov_w2.weight" => Some(DSparkTensorRole::MarkovW2),
        "markov_w2.bias" => Some(DSparkTensorRole::MarkovW2Bias),
        "joint_proj.weight" => Some(DSparkTensorRole::JointProjWeight),
        "joint_proj.bias" => Some(DSparkTensorRole::JointProjBias),
        "mask_embd.weight" => Some(DSparkTensorRole::MaskEmbd),
        "output_norm.weight" => Some(DSparkTensorRole::OutputNorm),
        "token_embd_norm.weight" => Some(DSparkTensorRole::TokenEmbdNorm),
        _ => None,
    }
}

/// Auto-discover a companion `dspark-*.gguf` beside `model_path` (or inside `companions/`),
/// honoring `INKLING_DSPARK_PATH` if explicitly set. Prefers `-Q8_0.gguf` over `-BF16.gguf`.
pub fn discover_dspark_companion_path(model_path: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("INKLING_DSPARK_PATH") {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let parent = model_path.parent()?;
    let search_dirs = [parent.to_path_buf(), parent.join("companions")];
    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in &search_dirs {
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let lower = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower.starts_with("dspark") && lower.ends_with(".gguf") {
                candidates.push(p);
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by_key(|p| {
        let lower = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rank = if lower.contains("q8_0") {
            0usize
        } else if lower.contains("bf16") {
            1usize
        } else {
            2usize
        };
        (rank, lower)
    });
    candidates.into_iter().next()
}

/// Role of a tensor inside a 5-layer `dflash2-Inkling-2-Mini-IQ4_NL.gguf` companion file
/// (`Kryzern/ember-engine/src/spec/dflash2_impl.cuh`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2TensorRole {
    FcWeight,
    HiddenNorm,
    OutputNorm,
    TokenEmbdNorm,
    SelectorHiddenProj,
    SelectorPredCodebook,
    SelectorSuccCodebook,
    LayerAttnNorm(usize),
    LayerFfnNorm(usize),
    LayerAttnQ(usize),
    LayerAttnK(usize),
    LayerAttnV(usize),
    LayerAttnO(usize),
    LayerAttnQNorm(usize),
    LayerAttnKNorm(usize),
    LayerMlpGate(usize),
    LayerMlpUp(usize),
    LayerMlpDown(usize),
    LayerAttnConvProj(usize),
    LayerAttnConvBase(usize),
    LayerMlpConvProj(usize),
    LayerMlpConvBase(usize),
}

/// Parse a tensor name from a DFlash-2 GGUF (`dflash2-Inkling-2-Mini-IQ4_NL.gguf`,
/// `Kryzern/ember-engine` layout).
pub fn parse_dflash2_tensor_role(name: &str) -> Option<DFlash2TensorRole> {
    if let Some(rest) = name.strip_prefix("layers.") {
        let (idx_s, suf) = rest.split_once('.')?;
        let layer: usize = idx_s.parse().ok()?;
        return match suf {
            "input_layernorm.weight" => Some(DFlash2TensorRole::LayerAttnNorm(layer)),
            "post_attention_layernorm.weight" => Some(DFlash2TensorRole::LayerFfnNorm(layer)),
            "self_attn.q_proj.weight" => Some(DFlash2TensorRole::LayerAttnQ(layer)),
            "self_attn.k_proj.weight" => Some(DFlash2TensorRole::LayerAttnK(layer)),
            "self_attn.v_proj.weight" => Some(DFlash2TensorRole::LayerAttnV(layer)),
            "self_attn.o_proj.weight" => Some(DFlash2TensorRole::LayerAttnO(layer)),
            "self_attn.q_norm.weight" => Some(DFlash2TensorRole::LayerAttnQNorm(layer)),
            "self_attn.k_norm.weight" => Some(DFlash2TensorRole::LayerAttnKNorm(layer)),
            "mlp.gate_proj.weight" => Some(DFlash2TensorRole::LayerMlpGate(layer)),
            "mlp.up_proj.weight" => Some(DFlash2TensorRole::LayerMlpUp(layer)),
            "mlp.down_proj.weight" => Some(DFlash2TensorRole::LayerMlpDown(layer)),
            "attention_conv.kernel_projection.weight" => Some(DFlash2TensorRole::LayerAttnConvProj(layer)),
            "attention_conv.base_kernel" => Some(DFlash2TensorRole::LayerAttnConvBase(layer)),
            "mlp_conv.kernel_projection.weight" => Some(DFlash2TensorRole::LayerMlpConvProj(layer)),
            "mlp_conv.base_kernel" => Some(DFlash2TensorRole::LayerMlpConvBase(layer)),
            _ => None,
        };
    }
    match name {
        "fc.weight" => Some(DFlash2TensorRole::FcWeight),
        "hidden_norm.weight" => Some(DFlash2TensorRole::HiddenNorm),
        "norm.weight" => Some(DFlash2TensorRole::OutputNorm),
        "token_embd_norm.weight" => Some(DFlash2TensorRole::TokenEmbdNorm),
        "candidate_selector.hidden_projection.weight" => Some(DFlash2TensorRole::SelectorHiddenProj),
        "candidate_selector.predecessor_codebook" => Some(DFlash2TensorRole::SelectorPredCodebook),
        "candidate_selector.successor_codebook" => Some(DFlash2TensorRole::SelectorSuccCodebook),
        _ => None,
    }
}

/// Detect whether a set of GGUF tensor names matches the 5-layer Inkling-2-Mini DFlash-2
/// drafter architecture (`Kryzern/ember-engine`'s `"fc.weight"` + CandidateSelector signature).
pub fn is_dflash2_tensor_names<S: AsRef<str>>(names: &[S]) -> bool {
    let mut has_fc = false;
    let mut has_hnorm = false;
    let mut has_sel = false;
    for n in names {
        match n.as_ref() {
            "fc.weight" => has_fc = true,
            "hidden_norm.weight" => has_hnorm = true,
            "candidate_selector.hidden_projection.weight" => has_sel = true,
            _ => {}
        }
    }
    has_fc && has_hnorm && has_sel
}

/// Detect whether an open GGUF file is a 5-layer Inkling-2-Mini DFlash-2 drafter
/// (matching `Kryzern/ember-engine`'s `"fc.weight"` + CandidateSelector signature).
pub fn is_dflash2_gguf(gguf: &GgufFile) -> bool {
    is_dflash2_tensor_names(&gguf.tensor_order)
}

/// Auto-discover a companion `dflash2-*.gguf` beside `model_path` (or inside `companions/`
/// or the shared HuggingFace Hub cache for `Kryzern/ember-engine`), honoring
/// `INKLING_DFLASH2_PATH` if explicitly set. Prefers `IQ4_NL` over `Q8_0`.
pub fn discover_dflash2_companion_path(model_path: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("INKLING_DFLASH2_PATH") {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(parent) = model_path.parent() {
        search_dirs.push(parent.to_path_buf());
        search_dirs.push(parent.join("companions"));
    }
    for root in hf_hub_roots() {
        let snaps = root.join("models--Kryzern--ember-engine").join("snapshots");
        if let Ok(entries) = fs::read_dir(&snaps) {
            let mut snap_dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            snap_dirs.sort();
            for snap in snap_dirs.into_iter().rev() {
                search_dirs.push(snap);
            }
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in &search_dirs {
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let lower = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower.starts_with("dflash2") && lower.ends_with(".gguf") {
                candidates.push(p);
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by_key(|p| {
        let lower = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rank = if lower.contains("iq4_nl") {
            0usize
        } else if lower.contains("q8_0") {
            1usize
        } else {
            2usize
        };
        (rank, lower)
    });
    candidates.into_iter().next()
}

/// Throughput-maximizing adaptive DSpark verify draft count `k` in `1..=max_drafts`
/// (`DeeStiz/quench` `qd_dspark_choose_rows`: calibrated acceptance vs linear MoE verify cost).
pub fn dspark_choose_verify_drafts(slot_conf: &[f32], max_drafts: usize) -> usize {
    let cap = max_drafts.min(slot_conf.len());
    if cap <= 2 {
        return cap;
    }
    if let Ok(raw) = std::env::var("INKLING_DSPARK_FIXED_DRAFTS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            return n.clamp(1, cap);
        }
    }
    let mut best_k = 2usize;
    let mut best_rate = f32::NEG_INFINITY;
    let mut prod = 1.0f32;
    let mut expected_toks = 1.0f32;
    for k in 1..=cap {
        let p_slot = (slot_conf[k - 1].clamp(0.0, 1.0) * 0.95).clamp(0.0, 1.0);
        prod *= p_slot;
        expected_toks += prod;
        if k >= 2 {
            // Verify batch has `R = k + 1` rows; measured MoE verify cost slope ~0.12 per extra row.
            let rel_cost = 1.0f32 + 0.12f32 * ((k - 2) as f32);
            let rate = expected_toks / rel_cost;
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
    }
    best_k
}

/// Default shortlist vocabulary size for self-speculative `lm_head` amortization (`koshibatRL/dram-per-token`).
const INKLING_DEFAULT_SHORTLIST_K: usize = 4096;

/// Default mini-burst length (`K`) for short-vocab self-speculative `lm_head` amortization.
const INKLING_DEFAULT_SHORT_SPEC_K: usize = 4;

/// Maximum mini-burst length supported by `short_spec_h` and batched full-vocab `lm_head` verification.
const INKLING_MAX_SHORT_SPEC_K: usize = 8;

/// Returns `true` when short-vocab self-speculative `lm_head` amortization is enabled
/// (default `false` / opt-in via `INKLING_SHORT_SPEC=1`: on 48-layer looped Inkling-2-Mini,
/// `output.weight` is ~2% of step time while a 4K shortlist misses ~30–40% of tokens and
/// discards full trunk passes; keep opt-in for narrow-vocab workloads).
fn inkling_short_spec_enabled() -> bool {
    match std::env::var("INKLING_SHORT_SPEC") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Number of draft steps per short-vocab self-speculative mini-burst (`INKLING_SHORT_SPEC_K`, default `4`, max `8`).
fn inkling_short_spec_k() -> usize {
    std::env::var("INKLING_SHORT_SPEC_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(INKLING_DEFAULT_SHORT_SPEC_K)
        .clamp(1, INKLING_MAX_SHORT_SPEC_K)
}

/// Effective shortlist row count (`INKLING_LM_SHORTLIST_K`, default `4096`).
fn inkling_shortlist_k(vocab_unpadded: usize) -> usize {
    let raw = std::env::var("INKLING_LM_SHORTLIST_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(INKLING_DEFAULT_SHORTLIST_K);
    let min_k = 64.min(vocab_unpadded);
    raw.clamp(min_k, vocab_unpadded)
}

/// Build a deduplicated, sorted compact shortlist of `k_short` high-frequency token IDs:
/// leading `o200k_base` BPE merge order IDs (`0..~4080`) + mandatory special/control IDs
/// (`eos_id`, `eot_id`, think/text/tool/end_message tags), all `< vocab_unpadded`.
fn build_shortlist_ids(vocab_unpadded: usize, k_short: usize, special_ids: &[u32]) -> Vec<u32> {
    let target = k_short.min(vocab_unpadded);
    if target == 0 {
        return Vec::new();
    }
    let mut specials: Vec<u32> = special_ids
        .iter()
        .copied()
        .filter(|&id| (id as usize) < vocab_unpadded)
        .collect();
    specials.sort_unstable();
    specials.dedup();
    if specials.len() > target {
        specials.truncate(target);
    }

    let n_base = target.saturating_sub(specials.len());
    let mut out = Vec::with_capacity(target);
    for id in 0..vocab_unpadded as u32 {
        if out.len() >= n_base {
            break;
        }
        if specials.binary_search(&id).is_err() {
            out.push(id);
        }
    }
    out.extend_from_slice(&specials);
    out.sort_unstable();
    out.dedup();
    out
}

/// Embedded 2-way hot-token cache geometry for SSD-streamed BF16 `token_embd.weight`.
const EMBED_CACHE_SETS: usize = 256; // 512 rows (~2.3 MiB for H=2304 BF16)
const EMBED_CACHE_WAYS: usize = 2;
const EMPTY_CACHE_TAG: u32 = u32::MAX;

/// Exact GPT-4o / o200k_base pre-tokenization regex (`llama-vocab.cpp::LLAMA_VOCAB_PRE_TYPE_GPT4O`).
const INKLING_O200K_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Embedded Metal shaders compiled into the Inkling-2 library.
const INKLING_SHADER_SOURCES: &[(&str, &str)] = &[
    ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
    ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
    ("ane_bridge", crate::ane::ANE_BRIDGE_SHADER_SOURCE),
    ("inkling", include_str!("../shaders/inkling.metal")),
];

/// Returns `true` if `path` is a GGUF file whose `general.architecture` is `"inkling2_loop"` or `"inkling2"`.
pub fn is_inkling_gguf(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return false;
    }
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    matches!(
        gguf.get_str("general.architecture"),
        Some("inkling2_loop" | "inkling2")
    )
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

/// Auto-discover `Inkling-2-Mini*.gguf` in the shared HuggingFace Hub cache.
pub fn default_inkling_gguf_path() -> Option<PathBuf> {
    const REPO_DIRS: &[&str] = &[
        "models--ISTA-DASLab--Inkling-2-Mini-GSQ-RCO-GGUF",
        "models--ISTA-DASLab--Inkling-2-Mini-GGUF",
    ];
    for root in hf_hub_roots() {
        for repo in REPO_DIRS {
            let snaps = root.join(repo).join("snapshots");
            let Ok(entries) = fs::read_dir(&snaps) else {
                continue;
            };
            let mut snap_dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            snap_dirs.sort();
            for snap in snap_dirs.into_iter().rev() {
                let preferred = snap.join("Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf");
                if preferred.is_file() {
                    return Some(preferred);
                }
                if let Ok(files) = fs::read_dir(&snap) {
                    for f in files.flatten() {
                        let p = f.path();
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if name.ends_with(".gguf")
                            && !name.starts_with("dspark")
                            && !name.starts_with("dflash")
                            && is_inkling_gguf(&p)
                        {
                            return Some(p);
                        }
                    }
                }
            }
        }
    }
    None
}

fn default_inkling_shader_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/pewter/shaders-inkling"))
}

/// Configuration for loading and running `Inkling-2-Mini`.
#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub model_path: PathBuf,
    pub max_seq: usize,
    pub context_copy_only: bool,
    pub reasoning_effort: String,
    pub quiet: bool,
}

impl InklingConfig {
    pub fn for_model(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            max_seq: INKLING_DEFAULT_MAX_SEQ,
            context_copy_only: true,
            reasoning_effort: String::new(),
            quiet: false,
        }
    }
}

// =============================================================================
// Embedded GGUF BPE Tokenizer & Inkling-2 Chat Template
// =============================================================================

/// Self-contained GPT-2/o200k byte-level BPE tokenizer loaded directly from GGUF KV metadata
/// (zero external `tokenizer.json` file required!).
pub struct InklingTokenizer {
    tokenizer: Tokenizer,
    pub eos_id: u32,
    pub eot_id: u32,
    pub pad_id: u32,
    pub thinking_start_id: Option<u32>,
    pub text_start_id: Option<u32>,
    pub end_msg_id: Option<u32>,
    pub model_msg_id: Option<u32>,
    pub invoke_tool_json_id: Option<u32>,
    pub invoke_tool_text_id: Option<u32>,
    pub xml_start_id: Option<u32>,
}

impl InklingTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .read_string_array("tokenizer.ggml.tokens")
            .context("Failed reading tokenizer.ggml.tokens from Inkling GGUF")?;
        let merges_raw = gguf
            .read_string_array("tokenizer.ggml.merges")
            .context("Failed reading tokenizer.ggml.merges from Inkling GGUF")?;
        let token_types = gguf
            .read_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|_| vec![1i32; tokens.len()]);

        let mut vocab: Vocab = Vocab::with_capacity(tokens.len());
        let mut special_tokens: Vec<(u32, String)> = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            let ttype = token_types.get(i).copied().unwrap_or(1);
            vocab.insert(tok.clone(), id);
            if ttype == 3 {
                special_tokens.push((id, tok.clone()));
            }
        }

        let mut merges: Vec<(String, String)> = Vec::with_capacity(merges_raw.len());
        for m in &merges_raw {
            if let Some((a, b)) = m.split_once(' ') {
                merges.push((a.to_string(), b.to_string()));
            }
        }

        // Exact `inkling2` setting from llama.cpp (`llama-vocab.cpp:3016-3020`):
        // `pre_type = GPT4O`, `clean_spaces = false`, `ignore_merges = true`.
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(true)
            .build()
            .map_err(|e| anyhow!("Failed to construct Inkling BPE model: {e}"))?;

        let mut tokenizer = Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(INKLING_O200K_REGEX.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow!("Failed to compile Inkling o200k pre-tokenizer regex: {e}"))?;
        let byte_level_pre = ByteLevelPreTokenizer::new(false, false, false);
        tokenizer.with_pre_tokenizer(Some(PreTokenizerSequence::new(vec![
            split.into(),
            byte_level_pre.into(),
        ])));
        tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));

        // Register all control/special tokens so inline tags like `<|message_user|>` encode as single IDs.
        let added: Vec<AddedToken> = special_tokens
            .iter()
            .map(|(_, s)| AddedToken::from(s.clone(), true))
            .collect();
        if !added.is_empty() {
            tokenizer.add_special_tokens(&added);
        }

        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .or_else(|| tokenizer.token_to_id("<|content_model_end_sampling|>"))
            .unwrap_or(200_006);
        let eot_id = gguf
            .get_u32("tokenizer.ggml.eot_token_id")
            .unwrap_or(eos_id);
        let pad_id = gguf
            .get_u32("tokenizer.ggml.padding_token_id")
            .unwrap_or(199_999);

        let thinking_start_id = tokenizer.token_to_id("<|content_thinking|>");
        let text_start_id = tokenizer.token_to_id("<|content_text|>");
        let end_msg_id = tokenizer.token_to_id("<|end_message|>");
        let model_msg_id = tokenizer.token_to_id("<|message_model|>");
        let invoke_tool_json_id = tokenizer.token_to_id("<|content_invoke_tool_json|>");
        let invoke_tool_text_id = tokenizer.token_to_id("<|content_invoke_tool_text|>");
        let xml_start_id = tokenizer.token_to_id("<|content_xml|>");

        Ok(Self {
            tokenizer,
            eos_id,
            eot_id,
            pad_id,
            thinking_start_id,
            text_start_id,
            end_msg_id,
            model_msg_id,
            invoke_tool_json_id,
            invoke_tool_text_id,
            xml_start_id,
        })
    }

    /// Collect mandatory special/control token IDs for the self-speculative `lm_head` shortlist.
    pub fn special_shortlist_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.eos_id, self.eot_id, self.pad_id];
        for opt in [
            self.thinking_start_id,
            self.text_start_id,
            self.end_msg_id,
            self.model_msg_id,
            self.invoke_tool_json_id,
            self.invoke_tool_text_id,
            self.xml_start_id,
        ] {
            if let Some(id) = opt {
                ids.push(id);
            }
        }
        ids
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("InklingTokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special)
            .map_err(|e| anyhow!("InklingTokenizer decode failed: {e}"))
    }

    pub fn decode_token_piece(&self, id: u32) -> Option<String> {
        self.tokenizer.decode(&[id], false).ok()
    }

    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_id || id == self.eot_id
    }

    /// Map an optional reasoning effort label (`"none"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`)
    /// + `enable_thinking` flag to the canonical Inkling-2 effort number string (`"0"`, `"0.2"`, `"0.7"`, `"0.9"`, `"0.99"`).
    pub fn resolve_effort_str(effort: Option<&str>, enable_thinking: bool) -> &'static str {
        if let Some(raw) = effort {
            match raw.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "disabled" | "0" | "0.0" => return "0",
                "minimal" | "min" | "0.1" => return "0.1",
                "low" | "0.2" => return "0.2",
                "medium" | "med" | "moderate" | "0.7" => return "0.7",
                "high" | "0.9" => return "0.9",
                "xhigh" | "max" | "0.99" => return "0.99",
                _ => {}
            }
        }
        if enable_thinking { "0.7" } else { "0" }
    }

    /// Format `(role, content)` chat messages matching Inkling-2's official GGUF `tokenizer.chat_template`.
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        effort: &str,
        tools: Option<&[JsonValue]>,
    ) -> String {
        let mut out = String::new();
        if let Some(ts) = tools
            && !ts.is_empty()
        {
            let specs: Vec<JsonValue> = ts
                .iter()
                .map(|t| {
                    let fn_obj = t.get("function").unwrap_or(t);
                    json!({
                        "description": fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                        "name": fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                        "parameters": fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({})),
                        "type": t.get("type").and_then(|v| v.as_str()).unwrap_or("function"),
                    })
                })
                .collect();
            out.push_str("<|message_system|>tool_declare<|content_xml|>");
            out.push_str(&serde_json::to_string(&specs).unwrap_or_else(|_| "[]".to_string()));
            out.push_str("<|end_message|>");
        }

        let mut effort_emitted = false;
        let emit_effort = |dst: &mut String| {
            dst.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            dst.push_str(effort);
            dst.push_str("<|end_message|>");
        };

        for (role, content) in messages {
            if !effort_emitted && role != "system" {
                emit_effort(&mut out);
                effort_emitted = true;
            }
            let rtok = match role.as_str() {
                "user" => "<|message_user|>",
                "assistant" => "<|message_model|>",
                "system" | "developer" => "<|message_system|>",
                "tool" => "<|message_tool|>",
                _ => "<|message_user|>",
            };
            out.push_str(rtok);
            out.push_str("<|content_text|>");
            out.push_str(content);
            out.push_str("<|end_message|>");
            if role == "assistant" {
                out.push_str("<|content_model_end_sampling|>");
            }
        }
        if !effort_emitted {
            emit_effort(&mut out);
        }
        out
    }

    /// Format OpenAI JSON messages using Inkling-2's official template structure.
    pub fn apply_chat_template_json(
        &self,
        messages: &[JsonValue],
        effort: &str,
        tools: Option<&[JsonValue]>,
    ) -> String {
        let pairs: Vec<(String, String)> = messages
            .iter()
            .map(|m| {
                let role = m
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = match m.get("content") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(JsonValue::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => String::new(),
                };
                (role, content)
            })
            .collect();
        self.apply_chat_template(&pairs, effort, tools)
    }
}

/// Incremental UTF-8 + Inkling-2 channel decoder (`<|content_thinking|>` -> `<think>...</think>`,
/// `<|content_invoke_tool_json|>` -> `<tool_call>...</tool_call>`).
pub struct InklingStreamDecoder {
    show_thinking: bool,
    in_thinking: bool,
    in_tool_json: bool,
    pending_ids: Vec<u32>,
    emitted_utf8_len: usize,
}

impl InklingStreamDecoder {
    pub fn new(show_thinking: bool) -> Self {
        Self {
            show_thinking,
            in_thinking: false,
            in_tool_json: false,
            pending_ids: Vec::new(),
            emitted_utf8_len: 0,
        }
    }

    pub fn push_token(&mut self, tok: &InklingTokenizer, tid: u32) -> String {
        if tok.is_eos(tid) || Some(tid) == tok.model_msg_id {
            return String::new();
        }
        if Some(tid) == tok.thinking_start_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            self.in_thinking = true;
            return if self.show_thinking {
                "<think>\n".to_string()
            } else {
                String::new()
            };
        }
        if Some(tid) == tok.text_start_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            let prefix = if self.in_thinking && self.show_thinking {
                "\n</think>\n"
            } else {
                ""
            };
            self.in_thinking = false;
            return prefix.to_string();
        }
        if Some(tid) == tok.invoke_tool_json_id || Some(tid) == tok.invoke_tool_text_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            let mut out = String::new();
            if self.in_thinking {
                self.in_thinking = false;
                if self.show_thinking {
                    out.push_str("\n</think>\n");
                }
            }
            self.in_tool_json = true;
            out.push_str("<tool_call>");
            return out;
        }
        if Some(tid) == tok.end_msg_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            if self.in_thinking {
                self.in_thinking = false;
                return if self.show_thinking {
                    "\n</think>\n".to_string()
                } else {
                    String::new()
                };
            }
            if self.in_tool_json {
                self.in_tool_json = false;
                return "</tool_call>\n".to_string();
            }
            return String::new();
        }

        if self.in_thinking && !self.show_thinking {
            return String::new();
        }

        self.pending_ids.push(tid);
        let decoded = tok.decode(&self.pending_ids, true).unwrap_or_default();
        if decoded.ends_with('\u{FFFD}') {
            return String::new();
        }
        let delta = if decoded.len() >= self.emitted_utf8_len {
            decoded[self.emitted_utf8_len..].to_string()
        } else {
            decoded.clone()
        };
        self.emitted_utf8_len = decoded.len();
        if self.pending_ids.len() > 64 {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
        }
        delta
    }
}

// =============================================================================
// Inkling Grammar + Tools Interop (`jundot/omlx` PR #6996)
// =============================================================================

/// Control token IDs used by [`InklingGrammarGuard`] to navigate Inkling-2 channels and tool escapes.
#[derive(Debug, Clone, Copy)]
pub struct InklingGrammarControlIds {
    pub eos_id: u32,
    pub eot_id: u32,
    pub model_msg_id: Option<u32>,
    pub thinking_start_id: Option<u32>,
    pub text_start_id: Option<u32>,
    pub end_msg_id: Option<u32>,
    pub invoke_tool_json_id: Option<u32>,
    pub invoke_tool_text_id: Option<u32>,
}

impl InklingGrammarControlIds {
    pub fn from_tokenizer(tok: &InklingTokenizer) -> Self {
        Self {
            eos_id: tok.eos_id,
            eot_id: tok.eot_id,
            model_msg_id: tok.model_msg_id,
            thinking_start_id: tok.thinking_start_id,
            text_start_id: tok.text_start_id,
            end_msg_id: tok.end_msg_id,
            invoke_tool_json_id: tok.invoke_tool_json_id,
            invoke_tool_text_id: tok.invoke_tool_text_id,
        }
    }

    #[inline]
    fn is_tool_invoke_token(&self, id: u32) -> bool {
        Some(id) == self.invoke_tool_json_id || Some(id) == self.invoke_tool_text_id
    }

    #[inline]
    fn eos_slice(&self) -> [u32; 2] {
        [self.eos_id, self.eot_id]
    }
}

/// Phase of [`InklingGrammarGuard`] coordinating Inkling-2 channels, JSON grammar, and tool escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingGrammarPhase {
    /// Awaiting `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, or a tool opener.
    PendingChannel,
    /// Inside `<|content_thinking|>...<|end_message|>` (unconstrained until budget or channel close).
    InThinkingChannel,
    /// Matched a non-empty strict prefix of `<tool>` / `<tool_call>` before `{` when `has_tools == true`.
    MatchingToolPrefix,
    /// Actively constraining output tokens via [`JsonGrammarState`].
    ConstrainingJson,
    /// Grammar masking automatically bypassed because `has_tools == true` and the model opened a tool block.
    BypassedForTools,
}

/// Inkling-2 structured JSON grammar guard with automatic tool-call escape (`jundot/omlx` PR #6996).
///
/// Wraps [`JsonGrammarState`] so Inkling's native channel tokens (`<|message_model|>`,
/// `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`) pass cleanly, and automatically
/// bypasses JSON grammar masking whenever `has_tools == true` and the model opens a `<tool>`,
/// `<tool_call>`, `<|content_invoke_tool_json|>`, or `<|content_invoke_tool_text|>` block.
#[derive(Debug, Clone)]
pub struct InklingGrammarGuard {
    json: JsonGrammarState,
    ctrl: InklingGrammarControlIds,
    phase: InklingGrammarPhase,
    has_tools: bool,
    allow_thinking: bool,
    max_think_chars: usize,
    think_chars: usize,
    json_started: bool,
    tool_prefix_buf: String,
}

impl InklingGrammarGuard {
    pub fn new(
        spec: &ResponseFormatSpec,
        ctrl: InklingGrammarControlIds,
        has_tools: bool,
        allow_thinking: bool,
        max_think_chars: usize,
    ) -> Self {
        Self {
            json: JsonGrammarState::new_with_thinking(spec, allow_thinking, max_think_chars),
            ctrl,
            phase: InklingGrammarPhase::PendingChannel,
            has_tools,
            allow_thinking,
            max_think_chars,
            think_chars: 0,
            json_started: false,
            tool_prefix_buf: String::new(),
        }
    }

    #[inline]
    pub fn phase(&self) -> InklingGrammarPhase {
        self.phase
    }

    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.phase == InklingGrammarPhase::BypassedForTools
    }

    #[inline]
    pub fn is_json_complete(&self) -> bool {
        self.phase == InklingGrammarPhase::ConstrainingJson && self.json.is_complete()
    }

    #[inline]
    fn argmax_id(logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    #[inline]
    fn text_opens_tool_block(trimmed: &str) -> bool {
        trimmed.starts_with("<tool>")
            || trimmed.starts_with("<tool ")
            || trimmed.starts_with("<tool_call>")
            || trimmed.starts_with("<tool_call ")
            || trimmed.contains("<tool>")
            || trimmed.contains("<tool_call>")
            || trimmed.contains("<|content_invoke_tool_json|>")
            || trimmed.contains("<|content_invoke_tool_text|>")
    }

    #[inline]
    fn text_is_tool_open_prefix(trimmed: &str) -> bool {
        !trimmed.is_empty()
            && ("<tool>".starts_with(trimmed) || "<tool_call>".starts_with(trimmed))
    }

    /// Select the next token ID from full-vocab `logits`, advancing the grammar + tool-escape state.
    pub fn select_token<F>(
        &mut self,
        logits: &[f32],
        sampling: SamplingParams,
        rng: &mut Rng64,
        mut decode_piece: F,
    ) -> u32
    where
        F: FnMut(u32) -> Option<String>,
    {
        if self.phase == InklingGrammarPhase::BypassedForTools {
            return sample_from_logits(logits, sampling, rng) as u32;
        }

        let top_id = if sampling.temperature <= 0.0 {
            Self::argmax_id(logits)
        } else {
            sample_from_logits(logits, sampling, rng) as u32
        };

        // Handle Inkling channel headers & tool-call escapes before JSON starts.
        match self.phase {
            InklingGrammarPhase::PendingChannel => {
                if Some(top_id) == self.ctrl.model_msg_id {
                    return top_id;
                }
                if self.allow_thinking && Some(top_id) == self.ctrl.thinking_start_id {
                    self.phase = InklingGrammarPhase::InThinkingChannel;
                    self.think_chars = 0;
                    return top_id;
                }
                if Some(top_id) == self.ctrl.text_start_id {
                    self.phase = InklingGrammarPhase::ConstrainingJson;
                    // Inside `<|content_text|>`, switch JsonGrammarState to strict root JSON
                    // (thinking already closed in Inkling's dedicated channel).
                    if self.json.is_in_thinking() {
                        if let Some(after_think) = self.json.try_advance_str("</think>") {
                            self.json = after_think;
                        }
                    }
                    return top_id;
                }
                if self.has_tools && self.ctrl.is_tool_invoke_token(top_id) {
                    self.phase = InklingGrammarPhase::BypassedForTools;
                    return top_id;
                }
                if self.has_tools
                    && let Some(piece) = decode_piece(top_id)
                {
                    let trimmed = piece.trim_start();
                    if Self::text_opens_tool_block(trimmed) {
                        self.phase = InklingGrammarPhase::BypassedForTools;
                        return top_id;
                    }
                    if Self::text_is_tool_open_prefix(trimmed) {
                        self.tool_prefix_buf = trimmed.to_string();
                        self.phase = InklingGrammarPhase::MatchingToolPrefix;
                        return top_id;
                    }
                }
                // Model skipped explicit `<|content_text|>` (e.g., raw prompt or direct JSON):
                // transition into `ConstrainingJson` and constrain this token!
                self.phase = InklingGrammarPhase::ConstrainingJson;
            }
            InklingGrammarPhase::InThinkingChannel => {
                if self.has_tools && self.ctrl.is_tool_invoke_token(top_id) {
                    self.phase = InklingGrammarPhase::BypassedForTools;
                    return top_id;
                }
                if Some(top_id) == self.ctrl.end_msg_id {
                    self.phase = InklingGrammarPhase::PendingChannel;
                    return top_id;
                }
                if Some(top_id) == self.ctrl.text_start_id {
                    self.phase = InklingGrammarPhase::ConstrainingJson;
                    if self.json.is_in_thinking() {
                        if let Some(after_think) = self.json.try_advance_str("</think>") {
                            self.json = after_think;
                        }
                    }
                    return top_id;
                }
                if self.max_think_chars > 0 && self.think_chars >= self.max_think_chars {
                    if let Some(end_id) = self.ctrl.end_msg_id {
                        self.phase = InklingGrammarPhase::PendingChannel;
                        return end_id;
                    }
                    if let Some(txt_id) = self.ctrl.text_start_id {
                        self.phase = InklingGrammarPhase::ConstrainingJson;
                        if self.json.is_in_thinking() {
                            if let Some(after_think) = self.json.try_advance_str("</think>") {
                                self.json = after_think;
                            }
                        }
                        return txt_id;
                    }
                }
                if let Some(piece) = decode_piece(top_id) {
                    self.think_chars = self.think_chars.saturating_add(piece.chars().count());
                }
                return top_id;
            }
            InklingGrammarPhase::MatchingToolPrefix => {
                if self.ctrl.is_tool_invoke_token(top_id) {
                    self.tool_prefix_buf.clear();
                    self.phase = InklingGrammarPhase::BypassedForTools;
                    return top_id;
                }
                if let Some(piece) = decode_piece(top_id) {
                    let combined = format!("{}{}", self.tool_prefix_buf, piece);
                    let trimmed = combined.trim_start();
                    if Self::text_opens_tool_block(trimmed) {
                        self.tool_prefix_buf.clear();
                        self.phase = InklingGrammarPhase::BypassedForTools;
                        return top_id;
                    }
                    if Self::text_is_tool_open_prefix(trimmed) {
                        self.tool_prefix_buf = trimmed.to_string();
                        return top_id;
                    }
                }
                // Prefix diverged from `<tool>` / `<tool_call>`: fall back to strict JSON grammar.
                self.tool_prefix_buf.clear();
                self.phase = InklingGrammarPhase::ConstrainingJson;
            }
            InklingGrammarPhase::ConstrainingJson => {
                if !self.json_started {
                    if Some(top_id) == self.ctrl.model_msg_id || Some(top_id) == self.ctrl.text_start_id {
                        return top_id;
                    }
                    if self.has_tools && self.ctrl.is_tool_invoke_token(top_id) {
                        self.phase = InklingGrammarPhase::BypassedForTools;
                        return top_id;
                    }
                    if self.has_tools
                        && let Some(piece) = decode_piece(top_id)
                    {
                        let trimmed = piece.trim_start();
                        if Self::text_opens_tool_block(trimmed) {
                            self.phase = InklingGrammarPhase::BypassedForTools;
                            return top_id;
                        }
                        if Self::text_is_tool_open_prefix(trimmed) {
                            self.tool_prefix_buf = trimmed.to_string();
                            self.phase = InklingGrammarPhase::MatchingToolPrefix;
                            return top_id;
                        }
                    }
                }
            }
            InklingGrammarPhase::BypassedForTools => unreachable!(),
        }

        // Now in `ConstrainingJson`: enforce strict JSON / JSON-Schema via `select_constrained_token`.
        let eos_ids = self.ctrl.eos_slice();
        if self.json.is_complete() {
            if Some(top_id) == self.ctrl.end_msg_id {
                return top_id;
            }
            return self.ctrl.eos_id;
        }

        let ctrl = self.ctrl;
        if let Some((tok, next_st)) = select_constrained_token(&self.json, logits, &eos_ids, |id| {
            // Never feed Inkling special control tags as raw JSON bytes.
            if Some(id) == ctrl.model_msg_id
                || Some(id) == ctrl.thinking_start_id
                || Some(id) == ctrl.text_start_id
                || Some(id) == ctrl.end_msg_id
                || ctrl.is_tool_invoke_token(id)
            {
                return None;
            }
            decode_piece(id)
        }) {
            if let Some(ns) = next_st {
                if let Some(piece) = decode_piece(tok)
                    && piece.contains('{')
                {
                    self.json_started = true;
                }
                self.json = ns;
            }
            tok
        } else {
            self.ctrl.eos_id
        }
    }
}

// =============================================================================
// Zero-RAM SSD-Streamed BF16 `token_embd.weight` Cache
// =============================================================================

struct InklingEmbedCache {
    tensor: GgufTensorInfo,
    hidden: usize,
    vocab_size: usize,
    tags: Vec<u32>,
    victim: Vec<u8>,
    data: Vec<u16>,
    hits: u64,
    misses: u64,
}

impl InklingEmbedCache {
    fn new(tensor: GgufTensorInfo) -> Result<Self> {
        if !tensor.dtype.supports_row_dequant() {
            bail!("Unsupported dtype {:?} for token_embd.weight", tensor.dtype);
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

    fn gather_bf16(&mut self, ssd: &GgufSsdReader, tokens: &[u32], dst: &mut [u16]) -> Result<()> {
        let h = self.hidden;
        if dst.len() < tokens.len() * h {
            bail!(
                "InklingEmbedCache::gather_bf16 dst len {} < {}",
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
// Hyperparameters & Shader Parameter Structs
// =============================================================================

#[derive(Debug, Clone)]
pub struct InklingHyperParams {
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub n_slots: usize,
    pub gate_rank: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub swa_window: usize,
    pub is_swa_phys: Vec<bool>,
    pub l_cache: usize,
    pub attn_res_block_size: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm_eps: f32,
    pub final_logit_softcapping: f32,
}

impl InklingHyperParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("inkling2_loop");
        let k = |suf: &str| format!("{arch}.{suf}");

        let n_phys = gguf.get_u32(&k("block_count")).unwrap_or(24) as usize;
        let core_start = gguf.get_u32(&k("loop.start")).unwrap_or(6) as usize;
        let core_end = gguf.get_u32(&k("loop.end")).unwrap_or(18) as usize;
        let n_passes = gguf.get_u32(&k("loop.count")).unwrap_or(3) as usize;
        let gate_rank = gguf.get_u32(&k("loop.gate_rank")).unwrap_or(64) as usize;
        let n_slots = if arch == "inkling2_loop" {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };

        let hidden = gguf.get_u32(&k("embedding_length")).unwrap_or(2304) as usize;
        let n_head = gguf
            .get_u32_array(&k("attention.head_count"))
            .and_then(|v| v.first().copied())
            .or_else(|| gguf.get_u32(&k("attention.head_count")))
            .unwrap_or(24) as usize;
        let n_head_kv = gguf
            .get_u32_array(&k("attention.head_count_kv"))
            .and_then(|v| v.first().copied())
            .or_else(|| gguf.get_u32(&k("attention.head_count_kv")))
            .unwrap_or(8) as usize;
        let head_dim = gguf.get_u32(&k("attention.key_length")).unwrap_or(128) as usize;
        let n_expert = gguf.get_u32(&k("expert_count")).unwrap_or(128) as usize;
        let n_expert_used = gguf.get_u32(&k("expert_used_count")).unwrap_or(8) as usize;
        let n_ff_exp = gguf
            .get_u32(&k("expert_feed_forward_length"))
            .or_else(|| gguf.get_u32(&k("feed_forward_length")))
            .unwrap_or(1152) as usize;

        let vocab_padded = gguf.get_u32(&k("vocab_size")).unwrap_or(201_024) as usize;
        let vocab_unpadded = gguf
            .get_u32(&k("vocab_size_unpadded"))
            .unwrap_or(200_058) as usize;

        let rms_eps = gguf
            .get_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let qk_clip = gguf.get_f32(&k("attention.qk_clip")).unwrap_or(22.627_417);
        let rel_len = gguf.get_u32(&k("attention.relative_length")).unwrap_or(16) as usize;
        let rel_extent = gguf
            .get_u32(&k("attention.relative_extent"))
            .unwrap_or(1024) as usize;
        let rel_clip = gguf.get_f32(&k("attention.relative_clip")).unwrap_or(8.0);
        let log_scale_floor = gguf
            .get_u32(&k("attention.log_scale_floor"))
            .unwrap_or(8192) as usize;
        let log_scale_alpha = gguf
            .get_f32(&k("attention.log_scale_alpha"))
            .unwrap_or(0.1);
        let swa_window = gguf
            .get_u32(&k("attention.sliding_window"))
            .unwrap_or(1024) as usize;
        let is_swa_phys = gguf
            .get_bool_array(&k("attention.sliding_window_pattern"))
            .unwrap_or_else(|| (0..n_phys).map(|i| i % 6 != 5).collect());
        let l_cache = gguf.get_u32(&k("shortconv.l_cache")).unwrap_or(4) as usize;
        let attn_res_block_size = gguf.get_u32(&k("attn_res.block_size")).unwrap_or(6) as usize;
        let situ_beta = gguf.get_f32(&k("activation.situ_beta")).unwrap_or(4.0);
        let situ_linear_beta = gguf
            .get_f32(&k("activation.situ_linear_beta"))
            .unwrap_or(25.0);
        let expert_weights_scale = gguf.get_f32(&k("expert_weights_scale")).unwrap_or(8.0);
        let final_logit_softcapping = gguf.get_f32(&k("final_logit_softcapping")).unwrap_or(30.0);

        if is_swa_phys.len() != n_phys {
            bail!(
                "inkling2: sliding_window_pattern len {} != block_count {n_phys}",
                is_swa_phys.len()
            );
        }

        Ok(Self {
            n_phys,
            core_start,
            core_end,
            n_passes,
            n_slots,
            gate_rank,
            hidden,
            n_head,
            n_head_kv,
            head_dim,
            q_dim: n_head * head_dim,
            kv_dim: n_head_kv * head_dim,
            n_expert,
            n_expert_used,
            n_ff_exp,
            vocab_padded,
            vocab_unpadded,
            rms_eps,
            qk_clip,
            rel_len,
            rel_extent,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            swa_window,
            is_swa_phys,
            l_cache,
            attn_res_block_size,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            expert_weights_norm_eps: 1e-20,
            final_logit_softcapping,
        })
    }

    /// Execution schedule of `(visit_slot, phys_layer, pass_idx)`.
    pub fn execution_schedule(&self) -> Vec<(usize, usize, usize)> {
        let mut sched = Vec::with_capacity(self.n_slots);
        let mut slot = 0usize;
        for ip in 0..self.core_start {
            sched.push((slot, ip, 0));
            slot += 1;
        }
        for pass in 0..self.n_passes {
            for ip in self.core_start..self.core_end {
                sched.push((slot, ip, pass));
                slot += 1;
            }
        }
        for ip in self.core_end..self.n_phys {
            sched.push((slot, ip, 0));
            slot += 1;
        }
        debug_assert_eq!(slot, self.n_slots);
        sched
    }
}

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
struct InkNormParams {
    t: u32,
    h: u32,
    eps: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMixParams {
    t: u32,
    h: u32,
    n_blocks: u32,
    n_queries: u32,
    inv_sqrt_h: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkLoopCtrlParams {
    t: u32,
    h: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkShortConvParams {
    t: u32,
    c: u32,
    head_dim: u32,
    has_dynamic: u32,
    inv_sqrt_n: f32,
    add_res: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkQkClipParams {
    t: u32,
    n_heads: u32,
    head_dim: u32,
    has_scale: u32,
    threshold: f32,
    apply_tau: u32,
    pos_start: u32,
    k_cap: u32,
    is_swa: u32,
    write_kv: u32,
    log_floor_inv: f32,
    log_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkVNormParams {
    t: u32,
    n_head_kv: u32,
    head_dim: u32,
    eps: f32,
    pos_start: u32,
    k_cap: u32,
    is_swa: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkAttnParams {
    t: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    pos_start: u32,
    k_cap: u32,
    is_swa: u32,
    swa_window: u32,
    rel_len: u32,
    rel_extent: u32,
    n_splits: u32,
    scale: f32,
    gate_is_fp16: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMatParams {
    m: u32,
    k: u32,
    t: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkRouterParams {
    t: u32,
    n_expert: u32,
    k_used: u32,
    weight_scale: f32,
    norm_eps: f32,
    has_bias: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMoeParams {
    t: u32,
    k: u32,
    n_out: u32,
    k_used: u32,
    n_expert: u32,
    situ_beta: f32,
    situ_lb: f32,
    act_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkGroupBuildParams {
    total_slots: u32,
    n_expert: u32,
    tile_bt: u32,
    k_used: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkArgmaxParams {
    vocab_unpadded: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkShortlistLmParams {
    k_short: u32,
    h: u32,
    softcap: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkLmBatchParams {
    m: u32,
    k: u32,
    b: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkArgmaxBatchParams {
    vocab_unpadded: u32,
    n_rows: u32,
    row_stride: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkLoopCtrlStackParams {
    t: u32,
    h: u32,
    gate_rank: u32,
    ctrl_base: u32,
    n_ctrl: u32,
    shared_cur: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMoeFusedPostParams {
    t: u32,
    k: u32,
    n_out: u32,
    k_used: u32,
    n_expert: u32,
    inv_sqrt_n: f32,
    add_res: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsTapParams {
    t: u32,
    h: u32,
    tap_idx: u32,
    num_taps: u32,
    src_bf16: u32,
    row_idx: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsMixParams {
    rows: u32,
    h: u32,
    row_off: u32,
    eps: f32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsBlockParams {
    h: u32,
    b: u32,
    eps: f32,
    has_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsRopeParams {
    rows: u32,
    start_pos: u32,
    cap: u32,
    n_heads: u32,
    n_kv: u32,
    is_ring: u32,
    eps: f32,
    theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsAttnParams {
    b: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    prefix_len: u32,
    cap: u32,
    is_ring: u32,
    window: u32,
    n_splits: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsMarkovCtxParams {
    h: u32,
    rank: u32,
    count: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsMarkovStepParams {
    step: u32,
    rank: u32,
    n_blks_row: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkDsMarkovVocabParams {
    v: u32,
    step: u32,
    softcap: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkD2ConvParams {
    b: u32,
    h: u32,
    side: u32,
    add_to_out: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkD2TopkParams {
    k: u32,
    n_vocab: u32,
    row_stride: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkD2SelectorParams {
    k: u32,
    rank: u32,
    anchor_tok: u32,
    use_sampling: u32,
    temperature: f32,
    min_p: f32,
    unary_softcap: f32,
    pad0: u32,
    seed: u64,
    pad1: u64,
}

// =============================================================================
// Physical Layer Weight Layout (Zero-Copy Mapped per Physical Layer)
// =============================================================================

#[derive(Clone, Copy)]
struct InklingTensorLoc {
    off: usize,
    dtype: GgmlType,
}

struct InklingLoopWeights {
    msg_query: InklingTensorLoc,
    ctrl_down: [InklingTensorLoc; 4],
    ctrl_gain: [InklingTensorLoc; 4],
    ctrl_forget: [InklingTensorLoc; 4],
    /// Stacked `[4, gate_rank, 2*H]` F32 buffer (allocated when `INKLING_STACK_LOOP_CTRL=1`).
    ctrl_down_stacked: Option<MtlBuffer>,
    /// Stacked `[4, 2, H, gate_rank]` F32 buffer (`[gain, forget]` per controller).
    ctrl_fg_stacked: Option<MtlBuffer>,
}

struct InklingPhysLayer {
    slice: MappedMetalSlice,
    is_swa: bool,
    attn_q: InklingTensorLoc,
    attn_k: InklingTensorLoc,
    attn_v: InklingTensorLoc,
    attn_output: InklingTensorLoc,
    attn_gate: InklingTensorLoc,
    attn_q_clip: InklingTensorLoc,
    attn_sink_proj: InklingTensorLoc,
    attn_rel: InklingTensorLoc,
    attn_rel_bias: InklingTensorLoc,
    attn_rel_clip: InklingTensorLoc,
    attn_k_conv: InklingTensorLoc,
    attn_v_conv: InklingTensorLoc,
    attn_post_conv: InklingTensorLoc,
    ffn_post_conv: InklingTensorLoc,
    // SWA vs Full-attention input norms & dynamic conv projections
    attn_norm: Option<InklingTensorLoc>,
    attn_q_inp_norm: Option<InklingTensorLoc>,
    attn_k_inp_norm: Option<InklingTensorLoc>,
    attn_v_inp_norm: Option<InklingTensorLoc>,
    attn_k_conv_proj: Option<InklingTensorLoc>,
    attn_v_conv_proj: Option<InklingTensorLoc>,
    // Attention residual queries
    attn_res_query: Option<InklingTensorLoc>,
    ffn_res_query: InklingTensorLoc,
    // MoE
    ffn_norm: InklingTensorLoc,
    ffn_gate_inp: InklingTensorLoc,
    exp_probs_b: Option<InklingTensorLoc>,
    ffn_gate_up_exps: InklingTensorLoc,
    ffn_down_exps: InklingTensorLoc,
    // Cross-pass loop controls (only for core_start..core_end)
    loop_w: Option<InklingLoopWeights>,
    /// Load-time planar Split-`Q8_0` repacked buffers keyed by `loc.off` (`INKLING_SPLIT_Q8=1`).
    split_q8: HashMap<usize, MtlBuffer>,
}

// =============================================================================
// Hybrid `GPU || ANE` Prefill Engine with 3x Middle-Loop Weight Reuse
// =============================================================================

fn is_ane_prefill_bucket(t_len: usize) -> bool {
    matches!(t_len, 128 | 256 | 512)
}

struct InklingAneScratch {
    b: usize,
    x_gate: AneSurface,
    y_gate: AneSurface,
    w_scratch: AneSurface,
    loop_w_gate: Vec<AneSurface>, // 12 persistent middle-layer IOSurfaces for 3x reuse!
    req_scratch: AneRequest,
    req_loop: Vec<AneRequest>,
    loop_populated: Vec<bool>,
}

struct InklingAnePrefill {
    rt: AneRuntime,
    bridge: AneBridgePipelines,
    n_middle: usize,
    k_dim: usize, // 2304
    n_dim: usize, // 3072
    programs: HashMap<usize, AneMatmulProgram>,
    scratch: Option<InklingAneScratch>,
}

impl InklingAnePrefill {
    fn try_new(ctx: &MetalContext, hp: &InklingHyperParams) -> Option<Self> {
        if !ane_prefill_enabled_from_env() {
            return None;
        }
        let rt = AneRuntime::new().ok()?;
        let bridge = AneBridgePipelines::from_context(ctx).ok()?;
        Some(Self {
            rt,
            bridge,
            n_middle: hp.core_end - hp.core_start,
            k_dim: hp.hidden,
            n_dim: hp.q_dim,
            programs: HashMap::new(),
            scratch: None,
        })
    }

    fn ensure_bucket(&mut self, device: &ProtocolObject<dyn MTLDevice>, b: usize) -> Result<()> {
        if !self.programs.contains_key(&b) {
            let prog = AneMatmulProgram::compile(&self.rt, b, self.k_dim, self.n_dim)?;
            self.programs.insert(b, prog);
        }
        let need_alloc = self.scratch.as_ref().is_none_or(|s| s.b != b);
        if need_alloc {
            self.scratch = None;
            let x_bytes = b * self.k_dim * 2;
            let w_bytes = self.n_dim * self.k_dim * 2;
            let y_bytes = b * self.n_dim * 2;

            let x_gate = AneSurface::new(device, x_bytes)?;
            let y_gate = AneSurface::new(device, y_bytes)?;
            let w_scratch = AneSurface::new(device, w_bytes)?;
            let req_scratch = AneRequest::new(&self.rt, &x_gate, &w_scratch, &y_gate)?;

            let mut loop_w_gate = Vec::with_capacity(self.n_middle);
            let mut req_loop = Vec::with_capacity(self.n_middle);
            for _ in 0..self.n_middle {
                let ws = AneSurface::new(device, w_bytes)?;
                let req = AneRequest::new(&self.rt, &x_gate, &ws, &y_gate)?;
                loop_w_gate.push(ws);
                req_loop.push(req);
            }

            self.scratch = Some(InklingAneScratch {
                b,
                x_gate,
                y_gate,
                w_scratch,
                loop_w_gate,
                req_scratch,
                req_loop,
                loop_populated: vec![false; self.n_middle],
            });
        } else if let Some(sc) = self.scratch.as_mut() {
            sc.loop_populated.fill(false);
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.scratch = None;
    }

    #[allow(dead_code)]
    fn scratch_bytes(&self) -> usize {
        let Some(sc) = &self.scratch else {
            return 0;
        };
        let mut total = sc.x_gate.aligned_bytes()
            + sc.y_gate.aligned_bytes()
            + sc.w_scratch.aligned_bytes();
        for w in &sc.loop_w_gate {
            total += w.aligned_bytes();
        }
        total
    }
}

// =============================================================================
// Per-Slot KV Cache + Short-Conv State + Scratch Buffers
// =============================================================================

struct InklingSlotState {
    is_swa: bool,
    kv_mode: InklingKvQuantMode,
    k_cap: usize,
    k_cache: MtlBuffer,          // FP16 [k_cap, kv_dim] OR Q4_0 [k_cap, n_head_kv, 72B] OR Q8 [k_cap, kv_dim] i8
    v_cache: MtlBuffer,          // FP16 [k_cap, kv_dim] OR Q4_0 [k_cap, n_head_kv, 72B] OR Q8 [k_cap, kv_dim] i8
    k_scales: Option<MtlBuffer>, // SWA Q8 per-head FP16 scales [k_cap, n_head_kv]
    v_scales: Option<MtlBuffer>, // SWA Q8 per-head FP16 scales [k_cap, n_head_kv]
    // Persistent 3-slot F32 short-conv histories (chronological: [0]=t-3, [1]=t-2, [2]=t-1)
    k_hist: MtlBuffer,         // [3, kv_dim]
    v_hist: MtlBuffer,         // [3, kv_dim]
    attn_post_hist: MtlBuffer, // [3, hidden]
    ffn_post_hist: MtlBuffer,  // [3, hidden]
}

impl InklingSlotState {
    fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        is_swa: bool,
        max_seq: usize,
        kv_mode: InklingKvQuantMode,
    ) -> Result<Self> {
        let k_cap = if is_swa {
            hp.swa_window + INKLING_DEFAULT_PREFILL_CHUNK
        } else {
            max_seq
        };
        let (kv_bytes, scale_bytes) = match (kv_mode, is_swa) {
            (InklingKvQuantMode::Fp16, _) => (k_cap * hp.kv_dim * 2, 0usize),
            (InklingKvQuantMode::Q4Hybrid, false) => (k_cap * hp.n_head_kv * 72, 0usize),
            (InklingKvQuantMode::Q4Hybrid, true) => (k_cap * hp.kv_dim, k_cap * hp.n_head_kv * 2),
        };
        let hist_kv_bytes = (hp.l_cache - 1) * hp.kv_dim * 4;
        let hist_h_bytes = (hp.l_cache - 1) * hp.hidden * 4;

        let k_scales = if scale_bytes > 0 {
            Some(MtlBuffer::alloc(device, scale_bytes)?)
        } else {
            None
        };
        let v_scales = if scale_bytes > 0 {
            Some(MtlBuffer::alloc(device, scale_bytes)?)
        } else {
            None
        };

        let s = Self {
            is_swa,
            kv_mode,
            k_cap,
            k_cache: MtlBuffer::alloc(device, kv_bytes)?,
            v_cache: MtlBuffer::alloc(device, kv_bytes)?,
            k_scales,
            v_scales,
            k_hist: MtlBuffer::alloc(device, hist_kv_bytes)?,
            v_hist: MtlBuffer::alloc(device, hist_kv_bytes)?,
            attn_post_hist: MtlBuffer::alloc(device, hist_h_bytes)?,
            ffn_post_hist: MtlBuffer::alloc(device, hist_h_bytes)?,
        };
        s.zero_hists(hp);
        Ok(s)
    }

    fn zero_hists(&self, hp: &InklingHyperParams) {
        let kv_n = (hp.l_cache - 1) * hp.kv_dim;
        let h_n = (hp.l_cache - 1) * hp.hidden;
        self.k_hist.as_mut_slice::<f32>(kv_n).fill(0.0);
        self.v_hist.as_mut_slice::<f32>(kv_n).fill(0.0);
        self.attn_post_hist.as_mut_slice::<f32>(h_n).fill(0.0);
        self.ffn_post_hist.as_mut_slice::<f32>(h_n).fill(0.0);
    }

    fn kv_bytes(&self) -> usize {
        self.k_cache.len()
            + self.v_cache.len()
            + self.k_scales.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.v_scales.as_ref().map(|b| b.len()).unwrap_or(0)
    }

    fn hist_bytes(&self) -> usize {
        self.k_hist.len() + self.v_hist.len() + self.attn_post_hist.len() + self.ffn_post_hist.len()
    }
}

struct InklingScratch {
    max_t: usize,
    act_elem_bytes: usize,       // 2 (BF16 prefill activations) or 4 (FP32 decode / opt-out)
    emb_bf16: MtlBuffer,         // [T, H] BF16
    cur: MtlBuffer,              // [T, H] F32 or BF16
    prelude: MtlBuffer,          // [T, H] F32 or BF16
    norm_blocks: MtlBuffer,      // [6, T, H] F32 or BF16 (completed block states, normalized)
    bank_norm_blocks: MtlBuffer, // [4, T, H] F32 or BF16 (previous pass bank normalized blocks)
    bank_out: MtlBuffer,         // [T, H] F32 or BF16 (previous pass output)
    messages: MtlBuffer,         // [4, T, H] F32 or BF16 (Q, K, V, FFN cross-pass messages)
    mixed: MtlBuffer,            // [3, T, H] F32 or BF16 (attn_res outputs)
    ctrl_cat: MtlBuffer,         // [3, T, 2*H] F32 or BF16
    ctrl_mid: MtlBuffer,         // [3, T, gate_rank] F32 or BF16
    ctrl_gain: MtlBuffer,        // [3, T, H] F32 or BF16
    ctrl_forget: MtlBuffer,      // [3, T, H] F32 or BF16
    inp_qkv_f32: MtlBuffer,      // [3, T, H] F32 or BF16 (contiguous Q/K/V loop-ctrl outputs)
    inp_q_bf16: MtlBuffer,       // [T, H] BF16
    inp_k_bf16: MtlBuffer,       // [T, H] BF16
    inp_v_bf16: MtlBuffer,       // [T, H] BF16
    q_bf16: MtlBuffer,           // [T, q_dim] BF16
    q_f32: MtlBuffer,            // [T, q_dim] F32
    k_bf16: MtlBuffer,           // [T, kv_dim] BF16
    k_conv_f32: MtlBuffer,       // [T, kv_dim] F32
    v_bf16: MtlBuffer,           // [T, kv_dim] BF16
    v_conv_f32: MtlBuffer,       // [T, kv_dim] F32
    k_dyn_f32: MtlBuffer,        // [T, l_cache * n_head_kv] F32
    v_dyn_f32: MtlBuffer,        // [T, l_cache * n_head_kv] F32
    r_f32: MtlBuffer,            // [T, n_head * rel_len] F32
    sinks_f32: MtlBuffer,        // [T, n_head] F32
    gate_bf16: MtlBuffer,        // [T, q_dim] BF16
    attn_gated_bf16: MtlBuffer,  // [T, q_dim] BF16
    attn_o_bf16: MtlBuffer,      // [T, H] BF16
    ffn_inp: MtlBuffer,          // [T, H] F32 or BF16
    ffn_norm_bf16: MtlBuffer,    // [T, H] BF16
    router_logits: MtlBuffer,    // [T, n_expert] F32
    topk_ids: MtlBuffer,         // [T, k_used] u32
    topk_w: MtlBuffer,           // [T, k_used] F32
    moe_h: MtlBuffer,            // [T, k_used, n_ff_exp] F32 or BF16
    moe_out: MtlBuffer,          // [T, H] F32 or BF16
    // Grouped prefill MoE & SIMD-ballot dedup buffers
    grp_sorted_slots: MtlBuffer, // [T * k_used] u32
    grp_sorted_toks: MtlBuffer,  // [T * k_used] u32
    grp_tile_expert: MtlBuffer,  // [max_tiles] u32
    grp_tile_start: MtlBuffer,   // [max_tiles] u32
    grp_tile_count: MtlBuffer,   // [max_tiles] u32
    grp_meta: MtlBuffer,         // [4] u32
    moe_y_slot: MtlBuffer,       // [T * k_used, H] F32 or BF16
    // Split-K attention buffers (for decode/verify T <= 16)
    part_o: MtlBuffer,  // [16, n_head, MAX_SPLITS, 128] F32
    part_ml: MtlBuffer, // [16, n_head, MAX_SPLITS, 2] F32
    // Transposed X buffer for iq_*_gemv_t2..4_xt
    xt_buf: MtlBuffer, // [4 * max(H, q_dim)] FP16
    // Short-vocab self-speculative lm_head batch hidden states `[MAX_SHORT_SPEC_K, H]` BF16 (36 KB)
    short_spec_h: MtlBuffer,
    // LM head logits & argmax
    logits: MtlBuffer,    // [MAX_VERIFY_T, vocab_padded] F32
    argmax_id: MtlBuffer, // [MAX_VERIFY_T] u32
}

impl InklingScratch {
    fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        max_t: usize,
        bf16_act: bool,
    ) -> Result<Self> {
        let h = hp.hidden;
        let qd = hp.q_dim;
        let kvd = hp.kv_dim;
        let total_slots = max_t * hp.n_expert_used;
        let max_tiles = hp.n_expert + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let logit_rows = INKLING_MAX_VERIFY_T;
        let eb = if bf16_act && max_t > INKLING_MAX_VERIFY_T {
            2usize
        } else {
            4usize
        };

        Ok(Self {
            max_t,
            act_elem_bytes: eb,
            emb_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            cur: MtlBuffer::alloc(device, max_t * h * eb)?,
            prelude: MtlBuffer::alloc(device, max_t * h * eb)?,
            norm_blocks: MtlBuffer::alloc(device, 6 * max_t * h * eb)?,
            bank_norm_blocks: MtlBuffer::alloc(device, 4 * max_t * h * eb)?,
            bank_out: MtlBuffer::alloc(device, max_t * h * eb)?,
            messages: MtlBuffer::alloc(device, 4 * max_t * h * eb)?,
            mixed: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            ctrl_cat: MtlBuffer::alloc(device, 3 * max_t * 2 * h * eb)?,
            ctrl_mid: MtlBuffer::alloc(device, 3 * max_t * hp.gate_rank * eb)?,
            ctrl_gain: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            ctrl_forget: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            inp_qkv_f32: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            inp_q_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            inp_k_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            inp_v_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            q_bf16: MtlBuffer::alloc(device, max_t * qd * 2)?,
            q_f32: MtlBuffer::alloc(device, max_t * qd * 4)?,
            k_bf16: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            k_conv_f32: MtlBuffer::alloc(device, max_t * kvd * 4)?,
            v_bf16: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            v_conv_f32: MtlBuffer::alloc(device, max_t * kvd * 4)?,
            k_dyn_f32: MtlBuffer::alloc(device, max_t * hp.l_cache * hp.n_head_kv * 4)?,
            v_dyn_f32: MtlBuffer::alloc(device, max_t * hp.l_cache * hp.n_head_kv * 4)?,
            r_f32: MtlBuffer::alloc(device, max_t * hp.n_head * hp.rel_len * 4)?,
            sinks_f32: MtlBuffer::alloc(device, max_t * hp.n_head * 4)?,
            gate_bf16: MtlBuffer::alloc(device, max_t * qd * 2)?,
            attn_gated_bf16: MtlBuffer::alloc(device, max_t * qd * 2)?,
            attn_o_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            ffn_inp: MtlBuffer::alloc(device, max_t * h * eb)?,
            ffn_norm_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            router_logits: MtlBuffer::alloc(device, max_t * hp.n_expert * 4)?,
            topk_ids: MtlBuffer::alloc(device, total_slots * 4)?,
            topk_w: MtlBuffer::alloc(device, total_slots * 4)?,
            moe_h: MtlBuffer::alloc(device, total_slots * hp.n_ff_exp * eb)?,
            moe_out: MtlBuffer::alloc(device, max_t * h * eb)?,
            grp_sorted_slots: MtlBuffer::alloc(device, total_slots.max(1) * 4)?,
            grp_sorted_toks: MtlBuffer::alloc(device, total_slots.max(1) * 4)?,
            grp_tile_expert: MtlBuffer::alloc(device, max_tiles.max(1) * 4)?,
            grp_tile_start: MtlBuffer::alloc(device, max_tiles.max(1) * 4)?,
            grp_tile_count: MtlBuffer::alloc(device, max_tiles.max(1) * 4)?,
            grp_meta: MtlBuffer::alloc(device, 16)?,
            moe_y_slot: MtlBuffer::alloc(device, (if max_t >= 8 { total_slots * h } else { 64 }) * eb)?,
            part_o: MtlBuffer::alloc(
                device,
                INKLING_MAX_VERIFY_T * hp.n_head * INKLING_MAX_ATTN_SPLITS * hp.head_dim * 4,
            )?,
            part_ml: MtlBuffer::alloc(
                device,
                INKLING_MAX_VERIFY_T * hp.n_head * INKLING_MAX_ATTN_SPLITS * 8,
            )?,
            xt_buf: MtlBuffer::alloc(device, 4 * qd.max(h) * 2)?,
            short_spec_h: MtlBuffer::alloc(device, INKLING_MAX_SHORT_SPEC_K * h * 2)?,
            logits: MtlBuffer::alloc(device, logit_rows * hp.vocab_padded * 4)?,
            argmax_id: MtlBuffer::alloc(device, INKLING_MAX_VERIFY_T * 4)?,
        })
    }

    fn total_bytes(&self) -> usize {
        self.emb_bf16.len()
            + self.cur.len()
            + self.prelude.len()
            + self.norm_blocks.len()
            + self.bank_norm_blocks.len()
            + self.bank_out.len()
            + self.messages.len()
            + self.mixed.len()
            + self.ctrl_cat.len()
            + self.ctrl_mid.len()
            + self.ctrl_gain.len()
            + self.ctrl_forget.len()
            + self.inp_qkv_f32.len()
            + self.inp_q_bf16.len()
            + self.inp_k_bf16.len()
            + self.inp_v_bf16.len()
            + self.q_bf16.len()
            + self.q_f32.len()
            + self.k_bf16.len()
            + self.k_conv_f32.len()
            + self.v_bf16.len()
            + self.v_conv_f32.len()
            + self.k_dyn_f32.len()
            + self.v_dyn_f32.len()
            + self.r_f32.len()
            + self.sinks_f32.len()
            + self.gate_bf16.len()
            + self.attn_gated_bf16.len()
            + self.attn_o_bf16.len()
            + self.ffn_inp.len()
            + self.ffn_norm_bf16.len()
            + self.router_logits.len()
            + self.topk_ids.len()
            + self.topk_w.len()
            + self.moe_h.len()
            + self.moe_out.len()
            + self.grp_sorted_slots.len()
            + self.grp_sorted_toks.len()
            + self.grp_tile_expert.len()
            + self.grp_tile_start.len()
            + self.grp_tile_count.len()
            + self.grp_meta.len()
            + self.moe_y_slot.len()
            + self.part_o.len()
            + self.part_ml.len()
            + self.xt_buf.len()
            + self.short_spec_h.len()
            + self.logits.len()
            + self.argmax_id.len()
    }
}

// =============================================================================
// GGUF DSpark Companion Drafter Weights & Runtime State (`DeeStiz/quench` PR #246)
// =============================================================================

/// Q8_0 tensor backing for DSpark: zero-copy offset into `slice` when native Q8_0,
/// or a converted Q8_0 `MtlBuffer` when loaded from a BF16 `dspark-*.gguf`.
enum DSparkQ8Tensor {
    Mapped(usize),
    Owned(MtlBuffer),
}

impl DSparkQ8Tensor {
    fn buf_and_off<'a>(&'a self, slice: &'a MappedMetalSlice) -> (&'a ProtocolObject<dyn MTLBuffer>, usize) {
        match self {
            Self::Mapped(off) => (slice.buf.raw(), *off),
            Self::Owned(buf) => (buf.raw(), 0),
        }
    }

    fn push_resident<'a>(&'a self, out: &mut Vec<&'a MtlBuffer>) {
        if let Self::Owned(b) = self {
            out.push(b);
        }
    }
}

struct DSparkLayerWeights {
    is_local: bool,
    alpha: [f32; 4],
    ctx_norm: MtlBuffer,
    attn_norm: MtlBuffer,
    ffn_norm: MtlBuffer,
    attn_q_norm: MtlBuffer,
    attn_k_norm: MtlBuffer,
    attn_k_ctx_norm: MtlBuffer,
    attn_q: DSparkQ8Tensor,
    attn_k: DSparkQ8Tensor,
    attn_v: DSparkQ8Tensor,
    attn_k_ctx: DSparkQ8Tensor,
    attn_v_ctx: DSparkQ8Tensor,
    attn_output: DSparkQ8Tensor,
    ffn_gate: DSparkQ8Tensor,
    ffn_up: DSparkQ8Tensor,
    ffn_down: DSparkQ8Tensor,
}

pub struct InklingDSparkWeights {
    pub path: PathBuf,
    pub num_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub rank: usize,
    pub window: usize,
    pub vocab_unpadded: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub softcap: f32,
    pub tap_ids: [usize; 4],
    markov_alpha: [f32; 4],
    slice: MappedMetalSlice,
    layers: Vec<DSparkLayerWeights>,
    mask_embd_bf16: MtlBuffer,
    output_norm_f32: MtlBuffer,
    markov_ctx_norm_f32: MtlBuffer,
    joint_proj_bias_f32: MtlBuffer,
    markov_w2_bias_f32: MtlBuffer,
    joint_proj_w: DSparkQ8Tensor,
    markov_w1: DSparkQ8Tensor,
    markov_w2: DSparkQ8Tensor,
    extra_bytes: usize,
}

impl InklingDSparkWeights {
    fn load(
        path: &Path,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        target_tok_norm: &[f32],
    ) -> Result<Self> {
        let gguf = GgufFile::open(path)
            .with_context(|| format!("Failed to open DSpark GGUF '{}'", path.display()))?;
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        if arch != "dflash" {
            bail!(
                "DSpark GGUF '{}' has architecture '{arch}', expected 'dflash'",
                path.display()
            );
        }

        let num_layers = gguf.get_u32("dflash.block_count").unwrap_or(3) as usize;
        let hidden = gguf.get_u32("dflash.embedding_length").unwrap_or(2304) as usize;
        let inter = gguf.get_u32("dflash.feed_forward_length").unwrap_or(9216) as usize;
        let n_heads = gguf.get_u32("dflash.attention.head_count").unwrap_or(24) as usize;
        let n_kv = gguf.get_u32("dflash.attention.head_count_kv").unwrap_or(8) as usize;
        let head_dim = gguf.get_u32("dflash.attention.key_length").unwrap_or(128) as usize;
        let block_size = gguf.get_u32("dflash.block_size").unwrap_or(8) as usize;
        let eps = gguf
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_theta = gguf.get_f32("dflash.rope.freq_base").unwrap_or(1_000_000.0);
        let softcap = gguf
            .get_f32("dflash.final_logit_softcapping")
            .unwrap_or(hp.final_logit_softcapping);
        let raw_win = gguf
            .get_u32("dflash.attention.sliding_window")
            .unwrap_or(1025) as usize;
        let window = raw_win.saturating_sub(1).max(1);
        let is_local = gguf
            .get_bool_array("dflash.attention.sliding_window_pattern")
            .unwrap_or_else(|| vec![true, false, true]);
        let taps_vec = gguf
            .get_u32_array("dflash.target_layers")
            .unwrap_or_else(|| vec![5, 23, 41, 48]);

        if hidden != hp.hidden {
            bail!(
                "DSpark hidden {} != Inkling hidden {}",
                hidden,
                hp.hidden
            );
        }
        if head_dim != 128 || block_size < 2 || block_size > 8 || taps_vec.len() != 4 {
            bail!(
                "Unsupported DSpark geometry: head_dim={head_dim} block_size={block_size} taps={taps_vec:?}"
            );
        }
        if is_local.len() != num_layers {
            bail!(
                "DSpark sliding_window_pattern len {} != num_layers {num_layers}",
                is_local.len()
            );
        }
        let tap_ids = [
            taps_vec[0] as usize,
            taps_vec[1] as usize,
            taps_vec[2] as usize,
            taps_vec[3] as usize,
        ];
        for &t in &tap_ids {
            if t > hp.n_slots {
                bail!("DSpark target_layer tap {t} > n_slots {}", hp.n_slots);
            }
        }

        // Verify companion matches target model via `token_embd_norm.weight` when present.
        if gguf.has_tensor("token_embd_norm.weight") {
            let ds_tok_norm = gguf.read_tensor_f32("token_embd_norm.weight")?;
            if ds_tok_norm.len() != target_tok_norm.len() {
                bail!(
                    "DSpark token_embd_norm len {} != target {}",
                    ds_tok_norm.len(),
                    target_tok_norm.len()
                );
            }
            let max_diff = ds_tok_norm
                .iter()
                .zip(target_tok_norm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if max_diff > 1e-2 {
                bail!(
                    "DSpark companion '{}' token_embd_norm differs from target (max_diff={max_diff:.4})",
                    path.display()
                );
            }
        }

        let w1_info = gguf.tensor("markov_w1.weight")?;
        let rank = w1_info.n_cols();
        let vocab_unpadded = w1_info.n_rows();
        if rank != 256 || vocab_unpadded != hp.vocab_unpadded {
            bail!(
                "DSpark markov_w1 shape [{rank}, {vocab_unpadded}] != expected [256, {}]",
                hp.vocab_unpadded
            );
        }

        // Validate every tensor name is recognized via `parse_dspark_tensor_role`.
        for name in &gguf.tensor_order {
            if parse_dspark_tensor_role(name).is_none() {
                bail!("Unexpected tensor '{name}' in DSpark GGUF '{}'", path.display());
            }
        }

        // Single zero-copy mmap across the entire DSpark tensor data payload!
        let mut min_off = u64::MAX;
        let mut max_end = 0u64;
        for name in &gguf.tensor_order {
            let t = gguf.tensor(name)?;
            min_off = min_off.min(t.offset);
            max_end = max_end.max(t.offset + t.n_bytes);
        }
        let span_bytes = (max_end - min_off) as usize;
        let slice = gguf.map_range_metal(gguf.data_start + min_off, span_bytes, device)?;
        let slice_inner = slice.inner_offset;
        let mut extra_bytes = 0usize;

        let load_q8 = |name: &str, extra: &mut usize| -> Result<DSparkQ8Tensor> {
            let t = gguf.tensor(name)?;
            if t.dtype == GgmlType::Q8_0 {
                return Ok(DSparkQ8Tensor::Mapped(
                    slice_inner + (t.offset - min_off) as usize,
                ));
            }
            // Fallback for BF16/F32 DSpark GGUFs: quantize rows to Q8_0 once at load time!
            let cols = t.n_cols();
            let rows = t.n_rows();
            let raw = gguf.read_tensor_bytes(name)?;
            let src_rb = t.dtype.row_bytes(cols);
            let dst_rb = GgmlType::Q8_0.row_bytes(cols);
            let mut q8_bytes = vec![0u8; rows * dst_rb];
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_row_f32(t.dtype, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_f32_row_to_q8_0(&row_f32, &mut q8_bytes[r * dst_rb..(r + 1) * dst_rb])?;
            }
            let buf = MtlBuffer::from_slice(device, &q8_bytes)?;
            *extra += buf.len();
            Ok(DSparkQ8Tensor::Owned(buf))
        };

        let load_f32_buf = |name: &str, extra: &mut usize| -> Result<MtlBuffer> {
            let vals = gguf.read_tensor_f32(name)?;
            let buf = MtlBuffer::from_slice(device, &vals)?;
            *extra += buf.len();
            Ok(buf)
        };

        let load_alpha = |name: &str| -> Result<[f32; 4]> {
            let vals = gguf.read_tensor_f32(name)?;
            if vals.len() != 4 {
                bail!("DSpark {name} len {} != 4", vals.len());
            }
            // Match `quench`: round each softmax weight to BF16 precision.
            let mut out = [0.0f32; 4];
            for i in 0..4 {
                let b = f32_to_bf16_rne(vals[i]);
                out[i] = f32::from_bits((b as u32) << 16);
            }
            Ok(out)
        };

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(DSparkLayerWeights {
                is_local: is_local[l],
                alpha: load_alpha(&format!("blk.{l}.ctx_mix.weight"))?,
                ctx_norm: load_f32_buf(&format!("blk.{l}.ctx_norm.weight"), &mut extra_bytes)?,
                attn_norm: load_f32_buf(&format!("blk.{l}.attn_norm.weight"), &mut extra_bytes)?,
                ffn_norm: load_f32_buf(&format!("blk.{l}.ffn_norm.weight"), &mut extra_bytes)?,
                attn_q_norm: load_f32_buf(&format!("blk.{l}.attn_q_norm.weight"), &mut extra_bytes)?,
                attn_k_norm: load_f32_buf(&format!("blk.{l}.attn_k_norm.weight"), &mut extra_bytes)?,
                attn_k_ctx_norm: load_f32_buf(&format!("blk.{l}.attn_k_ctx_norm.weight"), &mut extra_bytes)?,
                attn_q: load_q8(&format!("blk.{l}.attn_q.weight"), &mut extra_bytes)?,
                attn_k: load_q8(&format!("blk.{l}.attn_k.weight"), &mut extra_bytes)?,
                attn_v: load_q8(&format!("blk.{l}.attn_v.weight"), &mut extra_bytes)?,
                attn_k_ctx: load_q8(&format!("blk.{l}.attn_k_ctx.weight"), &mut extra_bytes)?,
                attn_v_ctx: load_q8(&format!("blk.{l}.attn_v_ctx.weight"), &mut extra_bytes)?,
                attn_output: load_q8(&format!("blk.{l}.attn_output.weight"), &mut extra_bytes)?,
                ffn_gate: load_q8(&format!("blk.{l}.ffn_gate.weight"), &mut extra_bytes)?,
                ffn_up: load_q8(&format!("blk.{l}.ffn_up.weight"), &mut extra_bytes)?,
                ffn_down: load_q8(&format!("blk.{l}.ffn_down.weight"), &mut extra_bytes)?,
            });
        }

        // Dequantize `mask_embd.weight` (`[hidden, block_size - 1]`) -> BF16 `[block_size - 1, hidden]`.
        let mask_info = gguf.tensor("mask_embd.weight")?;
        let mask_rows = mask_info.n_rows();
        let mask_raw = gguf.read_tensor_bytes("mask_embd.weight")?;
        let mask_src_rb = mask_info.dtype.row_bytes(hidden);
        let mut mask_bf16 = vec![0u16; (block_size - 1) * hidden];
        let mut tmp_f32 = vec![0.0f32; hidden];
        for r in 0..(block_size - 1) {
            let src_r = r.min(mask_rows.saturating_sub(1));
            dequant_row_f32(
                mask_info.dtype,
                &mask_raw[src_r * mask_src_rb..(src_r + 1) * mask_src_rb],
                &mut tmp_f32,
            )?;
            for c in 0..hidden {
                mask_bf16[r * hidden + c] = f32_to_bf16_rne(tmp_f32[c]);
            }
        }
        let mask_embd_bf16 = MtlBuffer::from_slice(device, &mask_bf16)?;
        extra_bytes += mask_embd_bf16.len();

        let markov_alpha = load_alpha("markov_ctx_mix.weight")?;
        let output_norm_f32 = load_f32_buf("output_norm.weight", &mut extra_bytes)?;
        let markov_ctx_norm_f32 = load_f32_buf("markov_ctx_norm.weight", &mut extra_bytes)?;
        let joint_proj_bias_f32 = load_f32_buf("joint_proj.bias", &mut extra_bytes)?;
        let markov_w2_bias_f32 = load_f32_buf("markov_w2.bias", &mut extra_bytes)?;
        let joint_proj_w = load_q8("joint_proj.weight", &mut extra_bytes)?;
        let markov_w1 = load_q8("markov_w1.weight", &mut extra_bytes)?;
        let markov_w2 = load_q8("markov_w2.weight", &mut extra_bytes)?;

        Ok(Self {
            path: path.to_path_buf(),
            num_layers,
            hidden,
            inter,
            n_heads,
            n_kv,
            head_dim,
            block_size,
            rank,
            window,
            vocab_unpadded,
            eps,
            rope_theta,
            softcap,
            tap_ids,
            markov_alpha,
            slice,
            layers,
            mask_embd_bf16,
            output_norm_f32,
            markov_ctx_norm_f32,
            joint_proj_bias_f32,
            markov_w2_bias_f32,
            joint_proj_w,
            markov_w1,
            markov_w2,
            extra_bytes,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.slice.byte_len + self.extra_bytes
    }

    fn push_resident<'a>(&'a self, out: &mut Vec<&'a MtlBuffer>) {
        out.push(&self.slice.buf);
        out.push(&self.mask_embd_bf16);
        out.push(&self.output_norm_f32);
        out.push(&self.markov_ctx_norm_f32);
        out.push(&self.joint_proj_bias_f32);
        out.push(&self.markov_w2_bias_f32);
        self.joint_proj_w.push_resident(out);
        self.markov_w1.push_resident(out);
        self.markov_w2.push_resident(out);
        for l in &self.layers {
            out.push(&l.ctx_norm);
            out.push(&l.attn_norm);
            out.push(&l.ffn_norm);
            out.push(&l.attn_q_norm);
            out.push(&l.attn_k_norm);
            out.push(&l.attn_k_ctx_norm);
            l.attn_q.push_resident(out);
            l.attn_k.push_resident(out);
            l.attn_v.push_resident(out);
            l.attn_k_ctx.push_resident(out);
            l.attn_v_ctx.push_resident(out);
            l.attn_output.push_resident(out);
            l.ffn_gate.push_resident(out);
            l.ffn_up.push_resident(out);
            l.ffn_down.push_resident(out);
        }
    }
}

struct InklingDSparkLayerKv {
    is_local: bool,
    cap: usize,
    k_cache: MtlBuffer, // BF16 [cap, n_kv, head_dim]
    v_cache: MtlBuffer, // BF16 [cap, n_kv, head_dim]
}

struct InklingDSparkState {
    seq_pos: usize,
    max_t: usize,
    layers: Vec<InklingDSparkLayerKv>,
    taps: MtlBuffer,        // [max_t, 4, H] BF16
    last_taps: MtlBuffer,   // [4, H] BF16
    ctx_mix: MtlBuffer,     // [max_t, H] BF16
    ctx_k: MtlBuffer,       // [max_t, kv_dim] BF16
    ctx_v: MtlBuffer,       // [max_t, kv_dim] BF16
    anchor_emb: MtlBuffer,  // [H] BF16
    blk_x: MtlBuffer,       // [B, H] BF16
    blk_res_a: MtlBuffer,   // [B, H] BF16
    blk_res_b: MtlBuffer,   // [B, H] BF16
    blk_norm: MtlBuffer,    // [B, H] BF16
    blk_q_raw: MtlBuffer,   // [B, q_dim] BF16
    blk_q_rot: MtlBuffer,   // [B, q_dim] BF16
    blk_k_raw: MtlBuffer,   // [B, kv_dim] BF16
    blk_k_blk: MtlBuffer,   // [B, kv_dim] BF16
    blk_v_blk: MtlBuffer,   // [B, kv_dim] BF16
    blk_attn: MtlBuffer,    // [B, q_dim] BF16
    blk_o: MtlBuffer,       // [B, H] BF16
    blk_mlp_gate: MtlBuffer,// [B, inter] BF16
    blk_mlp_up: MtlBuffer,  // [B, inter] BF16
    blk_mlp_out: MtlBuffer, // [B, inter] BF16
    pred_x: MtlBuffer,      // [B - 1, H] BF16
    f_rnn: MtlBuffer,       // [H] BF16
    markov_ctx: MtlBuffer,  // [B - 1, 3 * rank] F32
    state_a: MtlBuffer,     // [rank] BF16
    state_b: MtlBuffer,     // [rank] BF16
    latent: MtlBuffer,      // [rank] BF16
    greedy_p1: MtlBuffer,   // [256] float4 (4096 B)
    draft_ids: MtlBuffer,   // [B] u32
    slot_conf: MtlBuffer,   // [B - 1] F32
    attn_part_o: MtlBuffer, // [B, n_heads, MAX_ATTN_SPLITS, 128] F32
    attn_part_ml: MtlBuffer,// [B, n_heads, MAX_ATTN_SPLITS, 2] F32
}

impl InklingDSparkState {
    fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        ds: &InklingDSparkWeights,
        max_seq: usize,
    ) -> Result<Self> {
        let h = ds.hidden;
        let b = ds.block_size;
        let slots = b - 1;
        let qd = ds.n_heads * ds.head_dim;
        let kvd = ds.n_kv * ds.head_dim;
        let max_t = INKLING_MAX_VERIFY_T;

        let mut layers = Vec::with_capacity(ds.num_layers);
        for l in &ds.layers {
            let cap = if l.is_local { ds.window } else { max_seq };
            let bytes = cap * kvd * 2;
            layers.push(InklingDSparkLayerKv {
                is_local: l.is_local,
                cap,
                k_cache: MtlBuffer::alloc(device, bytes)?,
                v_cache: MtlBuffer::alloc(device, bytes)?,
            });
        }

        Ok(Self {
            seq_pos: 0,
            max_t,
            layers,
            taps: MtlBuffer::alloc(device, max_t * 4 * h * 2)?,
            last_taps: MtlBuffer::alloc(device, 4 * h * 2)?,
            ctx_mix: MtlBuffer::alloc(device, max_t * h * 2)?,
            ctx_k: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            ctx_v: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            anchor_emb: MtlBuffer::alloc(device, h * 2)?,
            blk_x: MtlBuffer::alloc(device, b * h * 2)?,
            blk_res_a: MtlBuffer::alloc(device, b * h * 2)?,
            blk_res_b: MtlBuffer::alloc(device, b * h * 2)?,
            blk_norm: MtlBuffer::alloc(device, b * h * 2)?,
            blk_q_raw: MtlBuffer::alloc(device, b * qd * 2)?,
            blk_q_rot: MtlBuffer::alloc(device, b * qd * 2)?,
            blk_k_raw: MtlBuffer::alloc(device, b * kvd * 2)?,
            blk_k_blk: MtlBuffer::alloc(device, b * kvd * 2)?,
            blk_v_blk: MtlBuffer::alloc(device, b * kvd * 2)?,
            blk_attn: MtlBuffer::alloc(device, b * qd * 2)?,
            blk_o: MtlBuffer::alloc(device, b * h * 2)?,
            blk_mlp_gate: MtlBuffer::alloc(device, b * ds.inter * 2)?,
            blk_mlp_up: MtlBuffer::alloc(device, b * ds.inter * 2)?,
            blk_mlp_out: MtlBuffer::alloc(device, b * ds.inter * 2)?,
            pred_x: MtlBuffer::alloc(device, slots * h * 2)?,
            f_rnn: MtlBuffer::alloc(device, h * 2)?,
            markov_ctx: MtlBuffer::alloc(device, slots * 3 * ds.rank * 4)?,
            state_a: MtlBuffer::alloc(device, ds.rank * 2)?,
            state_b: MtlBuffer::alloc(device, ds.rank * 2)?,
            latent: MtlBuffer::alloc(device, ds.rank * 2)?,
            greedy_p1: MtlBuffer::alloc(device, 256 * 16)?,
            draft_ids: MtlBuffer::alloc(device, b * 4)?,
            slot_conf: MtlBuffer::alloc(device, slots * 4)?,
            attn_part_o: MtlBuffer::alloc(
                device,
                b * ds.n_heads * INKLING_MAX_ATTN_SPLITS * ds.head_dim * 4,
            )?,
            attn_part_ml: MtlBuffer::alloc(
                device,
                b * ds.n_heads * INKLING_MAX_ATTN_SPLITS * 8,
            )?,
        })
    }

    fn ensure_max_t(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        ds: &InklingDSparkWeights,
        need_t: usize,
    ) -> Result<()> {
        if self.max_t < need_t {
            let h = ds.hidden;
            let kvd = ds.n_kv * ds.head_dim;
            self.taps = MtlBuffer::alloc(device, need_t * 4 * h * 2)?;
            self.ctx_mix = MtlBuffer::alloc(device, need_t * h * 2)?;
            self.ctx_k = MtlBuffer::alloc(device, need_t * kvd * 2)?;
            self.ctx_v = MtlBuffer::alloc(device, need_t * kvd * 2)?;
            self.max_t = need_t;
        }
        Ok(())
    }

    fn shrink_after_prefill(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        ds: &InklingDSparkWeights,
    ) -> Result<()> {
        if self.max_t > INKLING_MAX_VERIFY_T {
            let h = ds.hidden;
            let kvd = ds.n_kv * ds.head_dim;
            let t = INKLING_MAX_VERIFY_T;
            self.taps = MtlBuffer::alloc(device, t * 4 * h * 2)?;
            self.ctx_mix = MtlBuffer::alloc(device, t * h * 2)?;
            self.ctx_k = MtlBuffer::alloc(device, t * kvd * 2)?;
            self.ctx_v = MtlBuffer::alloc(device, t * kvd * 2)?;
            self.max_t = t;
        }
        Ok(())
    }

    fn total_bytes(&self) -> usize {
        let kv: usize = self
            .layers
            .iter()
            .map(|l| l.k_cache.len() + l.v_cache.len())
            .sum();
        kv + self.taps.len()
            + self.last_taps.len()
            + self.ctx_mix.len()
            + self.ctx_k.len()
            + self.ctx_v.len()
            + self.anchor_emb.len()
            + self.blk_x.len()
            + self.blk_res_a.len()
            + self.blk_res_b.len()
            + self.blk_norm.len()
            + self.blk_q_raw.len()
            + self.blk_q_rot.len()
            + self.blk_k_raw.len()
            + self.blk_k_blk.len()
            + self.blk_v_blk.len()
            + self.blk_attn.len()
            + self.blk_o.len()
            + self.blk_mlp_gate.len()
            + self.blk_mlp_up.len()
            + self.blk_mlp_out.len()
            + self.pred_x.len()
            + self.f_rnn.len()
            + self.markov_ctx.len()
            + self.state_a.len()
            + self.state_b.len()
            + self.latent.len()
            + self.greedy_p1.len()
            + self.draft_ids.len()
            + self.slot_conf.len()
            + self.attn_part_o.len()
            + self.attn_part_ml.len()
    }
}

// =============================================================================
// 5-Layer IQ4_NL DFlash-2 Drafter Weights & Runtime State (`Kryzern/ember-engine`)
// =============================================================================

/// Dense projection backing for DFlash-2 (`IQ4_NL` or `Q8_0`, with optional planar Split-`Q8_0`).
enum DFlash2MatTensor {
    Mapped {
        off: usize,
        dtype: GgmlType,
        split_q8: Option<MtlBuffer>,
    },
    OwnedQ8 {
        buf: MtlBuffer,
        is_split: bool,
    },
}

impl DFlash2MatTensor {
    fn resolve<'a>(
        &'a self,
        slice: &'a MappedMetalSlice,
    ) -> (&'a ProtocolObject<dyn MTLBuffer>, InklingTensorLoc, Option<&'a MtlBuffer>) {
        match self {
            Self::Mapped { off, dtype, split_q8 } => (
                slice.buf.raw(),
                InklingTensorLoc { off: *off, dtype: *dtype },
                split_q8.as_ref(),
            ),
            Self::OwnedQ8 { buf, is_split } => (
                buf.raw(),
                InklingTensorLoc { off: 0, dtype: GgmlType::Q8_0 },
                if *is_split { Some(buf) } else { None },
            ),
        }
    }

    fn push_resident<'a>(&'a self, out: &mut Vec<&'a MtlBuffer>) {
        match self {
            Self::Mapped { split_q8: Some(b), .. } => out.push(b),
            Self::OwnedQ8 { buf, .. } => out.push(buf),
            Self::Mapped { split_q8: None, .. } => {}
        }
    }
}

struct DFlash2LayerWeights {
    attn_norm: MtlBuffer,
    ffn_norm: MtlBuffer,
    q_norm: MtlBuffer,
    k_norm: MtlBuffer,
    q_proj: DFlash2MatTensor,
    k_proj: DFlash2MatTensor,
    v_proj: DFlash2MatTensor,
    o_proj: DFlash2MatTensor,
    mlp_gate: DFlash2MatTensor,
    mlp_up: DFlash2MatTensor,
    mlp_down: DFlash2MatTensor,
    attn_conv_proj: DFlash2MatTensor,
    attn_conv_base: MtlBuffer,
    mlp_conv_proj: DFlash2MatTensor,
    mlp_conv_base: MtlBuffer,
}

pub struct InklingDFlash2Weights {
    pub path: PathBuf,
    pub num_layers: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub rank: usize,
    pub window: usize,
    pub ring_cap: usize,
    pub mask_token_id: u32,
    pub vocab_unpadded: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub unary_softcap: f32,
    pub tap_ids: [usize; 4],
    slice: MappedMetalSlice,
    fc: DFlash2MatTensor,
    hidden_norm: MtlBuffer,
    output_norm: MtlBuffer,
    hidden_proj: DFlash2MatTensor,
    pred_codebook: DSparkQ8Tensor,
    succ_codebook: DSparkQ8Tensor,
    layers: Vec<DFlash2LayerWeights>,
    extra_bytes: usize,
}

impl InklingDFlash2Weights {
    fn load(
        path: &Path,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
    ) -> Result<Self> {
        let gguf = GgufFile::open(path)
            .with_context(|| format!("Failed to open DFlash-2 GGUF '{}'", path.display()))?;
        if !is_dflash2_gguf(&gguf) {
            bail!(
                "GGUF '{}' does not match DFlash-2 architecture (missing fc.weight / hidden_norm / candidate_selector)",
                path.display()
            );
        }

        // Validate every tensor name is recognized via `parse_dflash2_tensor_role`.
        let mut max_layer_seen = 0usize;
        let mut found_layer = false;
        for name in &gguf.tensor_order {
            match parse_dflash2_tensor_role(name) {
                Some(
                    DFlash2TensorRole::LayerAttnQ(l)
                    | DFlash2TensorRole::LayerAttnK(l)
                    | DFlash2TensorRole::LayerAttnV(l)
                    | DFlash2TensorRole::LayerAttnO(l)
                    | DFlash2TensorRole::LayerAttnNorm(l)
                    | DFlash2TensorRole::LayerFfnNorm(l)
                    | DFlash2TensorRole::LayerAttnQNorm(l)
                    | DFlash2TensorRole::LayerAttnKNorm(l)
                    | DFlash2TensorRole::LayerMlpGate(l)
                    | DFlash2TensorRole::LayerMlpUp(l)
                    | DFlash2TensorRole::LayerMlpDown(l)
                    | DFlash2TensorRole::LayerAttnConvProj(l)
                    | DFlash2TensorRole::LayerAttnConvBase(l)
                    | DFlash2TensorRole::LayerMlpConvProj(l)
                    | DFlash2TensorRole::LayerMlpConvBase(l),
                ) => {
                    found_layer = true;
                    max_layer_seen = max_layer_seen.max(l);
                }
                Some(_) => {}
                None => {
                    bail!(
                        "Unexpected tensor '{name}' in DFlash-2 GGUF '{}'",
                        path.display()
                    );
                }
            }
        }
        if !found_layer {
            bail!("No layer tensors found in DFlash-2 GGUF '{}'", path.display());
        }
        let num_layers = max_layer_seen + 1;

        let fc_info = gguf.tensor("fc.weight")?;
        let hidden = fc_info.n_rows();
        let fc_cols = fc_info.n_cols();
        if hidden != hp.hidden || fc_cols != 4 * hp.hidden {
            bail!(
                "DFlash-2 fc.weight shape [{fc_cols}, {hidden}] != expected [{}, {}]",
                4 * hp.hidden,
                hp.hidden
            );
        }

        let q0_info = gguf.tensor("layers.0.self_attn.q_proj.weight")?;
        let k0_info = gguf.tensor("layers.0.self_attn.k_proj.weight")?;
        let g0_info = gguf.tensor("layers.0.mlp.gate_proj.weight")?;
        let hp_info = gguf.tensor("candidate_selector.hidden_projection.weight")?;
        let pred_info = gguf.tensor("candidate_selector.predecessor_codebook")?;

        let head_dim = gguf.get_u32("dflash.attention.key_length").unwrap_or(128) as usize;
        let q_dim = q0_info.n_rows();
        let kv_dim = k0_info.n_rows();
        let n_heads = q_dim / head_dim;
        let n_kv = kv_dim / head_dim;
        let ffn = g0_info.n_rows();
        let rank = hp_info.n_rows();
        let cb_vocab = pred_info.n_rows();
        if head_dim != 128 || q_dim % head_dim != 0 || kv_dim % head_dim != 0 || rank != 256 {
            bail!(
                "Unsupported DFlash-2 geometry: q_dim={q_dim} kv_dim={kv_dim} head_dim={head_dim} rank={rank}"
            );
        }
        if cb_vocab < hp.vocab_unpadded {
            bail!(
                "DFlash-2 codebook vocab {cb_vocab} < target vocab_unpadded {}",
                hp.vocab_unpadded
            );
        }
        let vocab_unpadded = hp.vocab_unpadded;

        let block_size = gguf.get_u32("dflash.block_size").unwrap_or(8) as usize;
        let window = gguf
            .get_u32("dflash.attention.sliding_window")
            .unwrap_or(2048) as usize;
        let ring_cap = window + 32;
        let mask_token_id = gguf.get_u32("dflash.mask_token_id").unwrap_or(200_056);
        let eps = gguf
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_theta = gguf.get_f32("dflash.rope.freq_base").unwrap_or(10_000.0);
        let unary_softcap = gguf
            .get_f32("dflash.final_logit_softcapping")
            .unwrap_or(hp.final_logit_softcapping);
        let taps_vec = gguf
            .get_u32_array("dflash.target_layers")
            .unwrap_or_else(|| vec![5, 23, 41, 48]);
        if taps_vec.len() != 4 {
            bail!("DFlash-2 target_layers len {} != 4", taps_vec.len());
        }
        let tap_ids = [
            taps_vec[0] as usize,
            taps_vec[1] as usize,
            taps_vec[2] as usize,
            taps_vec[3] as usize,
        ];
        for &t in &tap_ids {
            if t > hp.n_slots {
                bail!("DFlash-2 tap {t} > n_slots {}", hp.n_slots);
            }
        }

        // Single zero-copy mmap across the entire DFlash-2 payload!
        let mut min_off = u64::MAX;
        let mut max_end = 0u64;
        for name in &gguf.tensor_order {
            let t = gguf.tensor(name)?;
            min_off = min_off.min(t.offset);
            max_end = max_end.max(t.offset + t.n_bytes);
        }
        let span_bytes = (max_end - min_off) as usize;
        let slice = gguf.map_range_metal(gguf.data_start + min_off, span_bytes, device)?;
        let slice_inner = slice.inner_offset;
        let split_q8_on = inkling_split_q8_enabled();
        let mut extra_bytes = 0usize;

        let load_mat = |name: &str, extra: &mut usize| -> Result<DFlash2MatTensor> {
            let t = gguf.tensor(name)?;
            let off = slice_inner + (t.offset - min_off) as usize;
            if t.dtype == GgmlType::IQ4_NL {
                return Ok(DFlash2MatTensor::Mapped {
                    off,
                    dtype: GgmlType::IQ4_NL,
                    split_q8: None,
                });
            }
            if t.dtype == GgmlType::Q8_0 {
                let split_q8 = if split_q8_on && t.n_cols().is_multiple_of(256) {
                    let raw = slice.buf.as_slice::<u8>(slice.buf.len());
                    let repacked = repack_q8_0_to_split(
                        &raw[off..off + t.n_bytes as usize],
                        t.n_rows(),
                        t.n_cols(),
                    )?;
                    let buf = MtlBuffer::from_slice(device, &repacked)?;
                    *extra += buf.len();
                    Some(buf)
                } else {
                    None
                };
                return Ok(DFlash2MatTensor::Mapped {
                    off,
                    dtype: GgmlType::Q8_0,
                    split_q8,
                });
            }
            // Fallback for BF16/F32 tensors: quantize rows to Q8_0 (or Split-Q8_0) once at load time.
            let cols = t.n_cols();
            let rows = t.n_rows();
            let raw = gguf.read_tensor_bytes(name)?;
            let src_rb = t.dtype.row_bytes(cols);
            let dst_rb = GgmlType::Q8_0.row_bytes(cols);
            let mut q8_bytes = vec![0u8; rows * dst_rb];
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_row_f32(t.dtype, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_f32_row_to_q8_0(&row_f32, &mut q8_bytes[r * dst_rb..(r + 1) * dst_rb])?;
            }
            let is_split = split_q8_on && cols.is_multiple_of(256);
            let payload = if is_split {
                repack_q8_0_to_split(&q8_bytes, rows, cols)?
            } else {
                q8_bytes
            };
            let buf = MtlBuffer::from_slice(device, &payload)?;
            *extra += buf.len();
            Ok(DFlash2MatTensor::OwnedQ8 { buf, is_split })
        };

        let load_raw_q8 = |name: &str, extra: &mut usize| -> Result<DSparkQ8Tensor> {
            let t = gguf.tensor(name)?;
            if t.dtype == GgmlType::Q8_0 {
                return Ok(DSparkQ8Tensor::Mapped(
                    slice_inner + (t.offset - min_off) as usize,
                ));
            }
            let cols = t.n_cols();
            let rows = t.n_rows();
            let raw = gguf.read_tensor_bytes(name)?;
            let src_rb = t.dtype.row_bytes(cols);
            let dst_rb = GgmlType::Q8_0.row_bytes(cols);
            let mut q8_bytes = vec![0u8; rows * dst_rb];
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_row_f32(t.dtype, &raw[r * src_rb..(r + 1) * src_rb], &mut row_f32)?;
                quantize_f32_row_to_q8_0(&row_f32, &mut q8_bytes[r * dst_rb..(r + 1) * dst_rb])?;
            }
            let buf = MtlBuffer::from_slice(device, &q8_bytes)?;
            *extra += buf.len();
            Ok(DSparkQ8Tensor::Owned(buf))
        };

        let load_f32_buf = |name: &str, extra: &mut usize| -> Result<MtlBuffer> {
            let vals = gguf.read_tensor_f32(name)?;
            let buf = MtlBuffer::from_slice(device, &vals)?;
            *extra += buf.len();
            Ok(buf)
        };

        let fc = load_mat("fc.weight", &mut extra_bytes)?;
        let hidden_norm = load_f32_buf("hidden_norm.weight", &mut extra_bytes)?;
        let output_norm = load_f32_buf("norm.weight", &mut extra_bytes)?;
        let hidden_proj =
            load_mat("candidate_selector.hidden_projection.weight", &mut extra_bytes)?;
        let pred_codebook =
            load_raw_q8("candidate_selector.predecessor_codebook", &mut extra_bytes)?;
        let succ_codebook =
            load_raw_q8("candidate_selector.successor_codebook", &mut extra_bytes)?;

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("layers.{l}");
            layers.push(DFlash2LayerWeights {
                attn_norm: load_f32_buf(&format!("{p}.input_layernorm.weight"), &mut extra_bytes)?,
                ffn_norm: load_f32_buf(
                    &format!("{p}.post_attention_layernorm.weight"),
                    &mut extra_bytes,
                )?,
                q_norm: load_f32_buf(&format!("{p}.self_attn.q_norm.weight"), &mut extra_bytes)?,
                k_norm: load_f32_buf(&format!("{p}.self_attn.k_norm.weight"), &mut extra_bytes)?,
                q_proj: load_mat(&format!("{p}.self_attn.q_proj.weight"), &mut extra_bytes)?,
                k_proj: load_mat(&format!("{p}.self_attn.k_proj.weight"), &mut extra_bytes)?,
                v_proj: load_mat(&format!("{p}.self_attn.v_proj.weight"), &mut extra_bytes)?,
                o_proj: load_mat(&format!("{p}.self_attn.o_proj.weight"), &mut extra_bytes)?,
                mlp_gate: load_mat(&format!("{p}.mlp.gate_proj.weight"), &mut extra_bytes)?,
                mlp_up: load_mat(&format!("{p}.mlp.up_proj.weight"), &mut extra_bytes)?,
                mlp_down: load_mat(&format!("{p}.mlp.down_proj.weight"), &mut extra_bytes)?,
                attn_conv_proj: load_mat(
                    &format!("{p}.attention_conv.kernel_projection.weight"),
                    &mut extra_bytes,
                )?,
                attn_conv_base: load_f32_buf(
                    &format!("{p}.attention_conv.base_kernel"),
                    &mut extra_bytes,
                )?,
                mlp_conv_proj: load_mat(
                    &format!("{p}.mlp_conv.kernel_projection.weight"),
                    &mut extra_bytes,
                )?,
                mlp_conv_base: load_f32_buf(
                    &format!("{p}.mlp_conv.base_kernel"),
                    &mut extra_bytes,
                )?,
            });
        }

        Ok(Self {
            path: path.to_path_buf(),
            num_layers,
            hidden,
            ffn,
            n_heads,
            n_kv,
            head_dim,
            block_size,
            rank,
            window,
            ring_cap,
            mask_token_id,
            vocab_unpadded,
            eps,
            rope_theta,
            unary_softcap,
            tap_ids,
            slice,
            fc,
            hidden_norm,
            output_norm,
            hidden_proj,
            pred_codebook,
            succ_codebook,
            layers,
            extra_bytes,
        })
    }

    fn weight_bytes(&self) -> usize {
        self.slice.byte_len + self.extra_bytes
    }

    fn push_resident<'a>(&'a self, out: &mut Vec<&'a MtlBuffer>) {
        out.push(&self.slice.buf);
        self.fc.push_resident(out);
        out.push(&self.hidden_norm);
        out.push(&self.output_norm);
        self.hidden_proj.push_resident(out);
        self.pred_codebook.push_resident(out);
        self.succ_codebook.push_resident(out);
        for l in &self.layers {
            out.push(&l.attn_norm);
            out.push(&l.ffn_norm);
            out.push(&l.q_norm);
            out.push(&l.k_norm);
            l.q_proj.push_resident(out);
            l.k_proj.push_resident(out);
            l.v_proj.push_resident(out);
            l.o_proj.push_resident(out);
            l.mlp_gate.push_resident(out);
            l.mlp_up.push_resident(out);
            l.mlp_down.push_resident(out);
            l.attn_conv_proj.push_resident(out);
            out.push(&l.attn_conv_base);
            l.mlp_conv_proj.push_resident(out);
            out.push(&l.mlp_conv_base);
        }
    }
}

struct InklingDFlash2State {
    seq_pos: usize,
    max_t: usize,
    layers: Vec<InklingDSparkLayerKv>,
    taps: MtlBuffer,          // [max_t, 4, H] BF16
    ctx_fc: MtlBuffer,        // [max_t, H] BF16
    ctx_norm: MtlBuffer,      // [max_t, H] BF16
    ctx_k: MtlBuffer,         // [max_t, kv_dim] BF16
    ctx_v: MtlBuffer,         // [max_t, kv_dim] BF16
    blk_h: MtlBuffer,         // [B, H] BF16
    blk_norm: MtlBuffer,      // [B, H] BF16
    blk_conv_coeff: MtlBuffer,// [B, 4 * (H/16)] BF16
    blk_conv_in: MtlBuffer,   // [B, H] BF16
    blk_q_raw: MtlBuffer,     // [B, q_dim] BF16
    blk_q_rot: MtlBuffer,     // [B, q_dim] BF16
    blk_k_raw: MtlBuffer,     // [B, kv_dim] BF16
    blk_k_blk: MtlBuffer,     // [B, kv_dim] BF16
    blk_v_blk: MtlBuffer,     // [B, kv_dim] BF16
    blk_attn: MtlBuffer,      // [B, q_dim] BF16
    blk_proj: MtlBuffer,      // [B, H] BF16
    blk_mlp_gate: MtlBuffer,  // [B, ffn] BF16
    blk_mlp_up: MtlBuffer,    // [B, ffn] BF16
    blk_mlp_out: MtlBuffer,   // [B, ffn] BF16
    final_h: MtlBuffer,       // [B, H] BF16
    h_proj: MtlBuffer,        // [K, rank] BF16
    s1_ids: MtlBuffer,        // [K, 128, 16] u32
    s1_vals: MtlBuffer,       // [K, 128, 16] f32
    s2_ids: MtlBuffer,        // [K, 16] u32
    s2_vals: MtlBuffer,       // [K, 16] f32
    out_drafts: MtlBuffer,    // [K] u32
    out_conf: MtlBuffer,      // [K] f32
    out_q_ids: MtlBuffer,     // [K, 16] u32
    out_q_probs: MtlBuffer,   // [K, 16] f32
    attn_part_o: MtlBuffer,   // [B, n_heads, MAX_SPLITS, 128] f32
    attn_part_ml: MtlBuffer,  // [B, n_heads, MAX_SPLITS, 2] f32
}

impl InklingDFlash2State {
    fn alloc(device: &ProtocolObject<dyn MTLDevice>, d2: &InklingDFlash2Weights) -> Result<Self> {
        let h = d2.hidden;
        let qd = d2.n_heads * d2.head_dim;
        let kvd = d2.n_kv * d2.head_dim;
        let b = d2.block_size;
        let slots = b - 1;
        let conv_out = 4 * (h / 16);
        let max_t = INKLING_MAX_VERIFY_T;

        let mut layers = Vec::with_capacity(d2.num_layers);
        for _ in 0..d2.num_layers {
            let cap = d2.ring_cap;
            layers.push(InklingDSparkLayerKv {
                is_local: true,
                cap,
                k_cache: MtlBuffer::alloc(device, cap * kvd * 2)?,
                v_cache: MtlBuffer::alloc(device, cap * kvd * 2)?,
            });
        }

        Ok(Self {
            seq_pos: 0,
            max_t,
            layers,
            taps: MtlBuffer::alloc(device, max_t * 4 * h * 2)?,
            ctx_fc: MtlBuffer::alloc(device, max_t * h * 2)?,
            ctx_norm: MtlBuffer::alloc(device, max_t * h * 2)?,
            ctx_k: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            ctx_v: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            blk_h: MtlBuffer::alloc(device, b * h * 2)?,
            blk_norm: MtlBuffer::alloc(device, b * h * 2)?,
            blk_conv_coeff: MtlBuffer::alloc(device, b * conv_out * 2)?,
            blk_conv_in: MtlBuffer::alloc(device, b * h * 2)?,
            blk_q_raw: MtlBuffer::alloc(device, b * qd * 2)?,
            blk_q_rot: MtlBuffer::alloc(device, b * qd * 2)?,
            blk_k_raw: MtlBuffer::alloc(device, b * kvd * 2)?,
            blk_k_blk: MtlBuffer::alloc(device, b * kvd * 2)?,
            blk_v_blk: MtlBuffer::alloc(device, b * kvd * 2)?,
            blk_attn: MtlBuffer::alloc(device, b * qd * 2)?,
            blk_proj: MtlBuffer::alloc(device, b * h * 2)?,
            blk_mlp_gate: MtlBuffer::alloc(device, b * d2.ffn * 2)?,
            blk_mlp_up: MtlBuffer::alloc(device, b * d2.ffn * 2)?,
            blk_mlp_out: MtlBuffer::alloc(device, b * d2.ffn * 2)?,
            final_h: MtlBuffer::alloc(device, b * h * 2)?,
            h_proj: MtlBuffer::alloc(device, slots * d2.rank * 2)?,
            s1_ids: MtlBuffer::alloc(device, slots * 128 * 16 * 4)?,
            s1_vals: MtlBuffer::alloc(device, slots * 128 * 16 * 4)?,
            s2_ids: MtlBuffer::alloc(device, slots * 16 * 4)?,
            s2_vals: MtlBuffer::alloc(device, slots * 16 * 4)?,
            out_drafts: MtlBuffer::alloc(device, slots * 4)?,
            out_conf: MtlBuffer::alloc(device, slots * 4)?,
            out_q_ids: MtlBuffer::alloc(device, slots * 16 * 4)?,
            out_q_probs: MtlBuffer::alloc(device, slots * 16 * 4)?,
            attn_part_o: MtlBuffer::alloc(
                device,
                b * d2.n_heads * INKLING_MAX_ATTN_SPLITS * d2.head_dim * 4,
            )?,
            attn_part_ml: MtlBuffer::alloc(
                device,
                b * d2.n_heads * INKLING_MAX_ATTN_SPLITS * 8,
            )?,
        })
    }

    fn ensure_max_t(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        d2: &InklingDFlash2Weights,
        need_t: usize,
    ) -> Result<()> {
        if self.max_t < need_t {
            let h = d2.hidden;
            let kvd = d2.n_kv * d2.head_dim;
            self.taps = MtlBuffer::alloc(device, need_t * 4 * h * 2)?;
            self.ctx_fc = MtlBuffer::alloc(device, need_t * h * 2)?;
            self.ctx_norm = MtlBuffer::alloc(device, need_t * h * 2)?;
            self.ctx_k = MtlBuffer::alloc(device, need_t * kvd * 2)?;
            self.ctx_v = MtlBuffer::alloc(device, need_t * kvd * 2)?;
            self.max_t = need_t;
        }
        Ok(())
    }

    fn shrink_after_prefill(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        d2: &InklingDFlash2Weights,
    ) -> Result<()> {
        if self.max_t > INKLING_MAX_VERIFY_T {
            let h = d2.hidden;
            let kvd = d2.n_kv * d2.head_dim;
            let t = INKLING_MAX_VERIFY_T;
            self.taps = MtlBuffer::alloc(device, t * 4 * h * 2)?;
            self.ctx_fc = MtlBuffer::alloc(device, t * h * 2)?;
            self.ctx_norm = MtlBuffer::alloc(device, t * h * 2)?;
            self.ctx_k = MtlBuffer::alloc(device, t * kvd * 2)?;
            self.ctx_v = MtlBuffer::alloc(device, t * kvd * 2)?;
            self.max_t = t;
        }
        Ok(())
    }

    fn total_bytes(&self) -> usize {
        let kv: usize = self
            .layers
            .iter()
            .map(|l| l.k_cache.len() + l.v_cache.len())
            .sum();
        kv + self.taps.len()
            + self.ctx_fc.len()
            + self.ctx_norm.len()
            + self.ctx_k.len()
            + self.ctx_v.len()
            + self.blk_h.len()
            + self.blk_norm.len()
            + self.blk_conv_coeff.len()
            + self.blk_conv_in.len()
            + self.blk_q_raw.len()
            + self.blk_q_rot.len()
            + self.blk_k_raw.len()
            + self.blk_k_blk.len()
            + self.blk_v_blk.len()
            + self.blk_attn.len()
            + self.blk_proj.len()
            + self.blk_mlp_gate.len()
            + self.blk_mlp_up.len()
            + self.blk_mlp_out.len()
            + self.final_h.len()
            + self.h_proj.len()
            + self.s1_ids.len()
            + self.s1_vals.len()
            + self.s2_ids.len()
            + self.s2_vals.len()
            + self.out_drafts.len()
            + self.out_conf.len()
            + self.out_q_ids.len()
            + self.out_q_probs.len()
            + self.attn_part_o.len()
            + self.attn_part_ml.len()
    }
}

/// Optional verify-mode raw conv-input capture for 100% bit-exact rollback of all 48 short-conv slots.
struct InklingVerifyConvBuf {
    k_raw: Vec<MtlBuffer>,         // [n_slots] each [MAX_VERIFY_T, kv_dim] F32
    v_raw: Vec<MtlBuffer>,         // [n_slots] each [MAX_VERIFY_T, kv_dim] F32
    attn_post_raw: Vec<MtlBuffer>, // [n_slots] each [MAX_VERIFY_T, hidden] F32
    ffn_post_raw: Vec<MtlBuffer>,  // [n_slots] each [MAX_VERIFY_T, hidden] F32
}

impl InklingVerifyConvBuf {
    fn alloc(device: &ProtocolObject<dyn MTLDevice>, hp: &InklingHyperParams) -> Result<Self> {
        let kv_b = INKLING_MAX_VERIFY_T * hp.kv_dim * 4;
        let h_b = INKLING_MAX_VERIFY_T * hp.hidden * 4;
        let mut k_raw = Vec::with_capacity(hp.n_slots);
        let mut v_raw = Vec::with_capacity(hp.n_slots);
        let mut attn_post_raw = Vec::with_capacity(hp.n_slots);
        let mut ffn_post_raw = Vec::with_capacity(hp.n_slots);
        for _ in 0..hp.n_slots {
            k_raw.push(MtlBuffer::alloc(device, kv_b)?);
            v_raw.push(MtlBuffer::alloc(device, kv_b)?);
            attn_post_raw.push(MtlBuffer::alloc(device, h_b)?);
            ffn_post_raw.push(MtlBuffer::alloc(device, h_b)?);
        }
        Ok(Self {
            k_raw,
            v_raw,
            attn_post_raw,
            ffn_post_raw,
        })
    }
}

/// Mutable inference state for `Inkling-2-Mini` (48 logical KV + short-conv slots + optional DSpark/DFlash-2 KV).
pub struct InklingState {
    pub max_seq: usize,
    pub seq_pos: usize,
    pub kv_mode: InklingKvQuantMode,
    slots: Vec<InklingSlotState>,
    scratch: InklingScratch,
    verify_conv: Option<InklingVerifyConvBuf>,
    dspark: Option<InklingDSparkState>,
    dflash2: Option<InklingDFlash2State>,
}

impl InklingState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        max_seq: usize,
    ) -> Result<Self> {
        Self::new_with_drafters(device, hp, max_seq, None, None)
    }

    fn new_with_drafters(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        max_seq: usize,
        dspark_w: Option<&InklingDSparkWeights>,
        dflash2_w: Option<&InklingDFlash2Weights>,
    ) -> Result<Self> {
        let kv_mode = inkling_kv_quant_mode_from_env();
        let sched = hp.execution_schedule();
        let mut slots = Vec::with_capacity(hp.n_slots);
        for &(_, phys, _) in &sched {
            slots.push(InklingSlotState::alloc(
                device,
                hp,
                hp.is_swa_phys[phys],
                max_seq,
                kv_mode,
            )?);
        }
        let scratch = InklingScratch::alloc(device, hp, INKLING_MAX_VERIFY_T, false)?;
        let dspark = match dspark_w {
            Some(ds) => Some(InklingDSparkState::alloc(device, ds, max_seq)?),
            None => None,
        };
        let dflash2 = match dflash2_w {
            Some(d2) => Some(InklingDFlash2State::alloc(device, d2)?),
            None => None,
        };
        Ok(Self {
            max_seq,
            seq_pos: 0,
            kv_mode,
            slots,
            scratch,
            verify_conv: None,
            dspark,
            dflash2,
        })
    }

    pub fn reset(&mut self, hp: &InklingHyperParams) {
        self.seq_pos = 0;
        for s in &self.slots {
            s.zero_hists(hp);
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.seq_pos = 0;
        }
        if let Some(d2) = self.dflash2.as_mut() {
            d2.seq_pos = 0;
        }
    }

    fn ensure_scratch(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        need_t: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let want_bf16_alloc = use_bf16_act && need_t > INKLING_MAX_VERIFY_T;
        if self.scratch.max_t < need_t || (!use_bf16_act && self.scratch.act_elem_bytes < 4) {
            let alloc_t = if !use_bf16_act && need_t <= INKLING_MAX_VERIFY_T {
                INKLING_MAX_VERIFY_T
            } else {
                need_t
            };
            self.scratch = InklingScratch::alloc(device, hp, alloc_t, want_bf16_alloc)?;
        }
        Ok(())
    }

    fn shrink_scratch_after_prefill(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        dspark_w: Option<&InklingDSparkWeights>,
        dflash2_w: Option<&InklingDFlash2Weights>,
    ) -> Result<()> {
        if self.scratch.max_t > INKLING_MAX_VERIFY_T || self.scratch.act_elem_bytes < 4 {
            self.scratch = InklingScratch::alloc(device, hp, INKLING_MAX_VERIFY_T, false)?;
        }
        if let (Some(ds_st), Some(ds_w)) = (self.dspark.as_mut(), dspark_w) {
            ds_st.shrink_after_prefill(device, ds_w)?;
        }
        if let (Some(d2_st), Some(d2_w)) = (self.dflash2.as_mut(), dflash2_w) {
            d2_st.shrink_after_prefill(device, d2_w)?;
        }
        Ok(())
    }

    fn ensure_verify_conv(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
    ) -> Result<()> {
        if self.verify_conv.is_none() {
            self.verify_conv = Some(InklingVerifyConvBuf::alloc(device, hp)?);
        }
        Ok(())
    }

    pub fn kv_bytes(&self) -> usize {
        let base: usize = self.slots.iter().map(|s| s.kv_bytes()).sum();
        let ds_kv: usize = self
            .dspark
            .as_ref()
            .map(|d| {
                d.layers
                    .iter()
                    .map(|l| l.k_cache.len() + l.v_cache.len())
                    .sum()
            })
            .unwrap_or(0);
        let d2_kv: usize = self
            .dflash2
            .as_ref()
            .map(|d| {
                d.layers
                    .iter()
                    .map(|l| l.k_cache.len() + l.v_cache.len())
                    .sum()
            })
            .unwrap_or(0);
        base + ds_kv + d2_kv
    }

    pub fn state_bytes(&self) -> usize {
        let kv: usize = self
            .slots
            .iter()
            .map(|s| s.kv_bytes() + s.hist_bytes())
            .sum();
        let ds_b = self.dspark.as_ref().map(|d| d.total_bytes()).unwrap_or(0);
        let d2_b = self.dflash2.as_ref().map(|d| d.total_bytes()).unwrap_or(0);
        kv + self.scratch.total_bytes() + ds_b + d2_b
    }
}

// =============================================================================
// Quant Kernel Dispatch Helpers
// =============================================================================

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

#[inline]
fn iq_t1_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::IQ2_XXS | GgmlType::Q6_K => (16, 64),
        GgmlType::IQ1_M => (32, 128),
        GgmlType::IQ2_S => (32, 256),
        _ => (16, 128),
    }
}

#[inline]
fn iq_t24_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::Q6_K => (8, 64),
        GgmlType::IQ2_S => (32, 256),
        _ => (16, 128),
    }
}

#[inline]
fn iq_smallb_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ1_M => (32, 32),
        _ => (64, 128),
    }
}

fn moe_gu_prefix_opt(dtype: GgmlType, ora_opt: bool) -> Result<&'static str> {
    match (dtype, ora_opt) {
        (GgmlType::IQ2_XXS, true) => Ok("iq2xxs_ora"),
        (GgmlType::IQ2_XXS, false) => Ok("iq2xxs"),
        (GgmlType::IQ2_XS, true) => Ok("iq2xs_ora"),
        (GgmlType::IQ2_XS, false) => Ok("iq2xs"),
        (GgmlType::IQ2_S, true) => Ok("iq2s_ora"),
        (GgmlType::IQ2_S, false) => Ok("iq2s"),
        (GgmlType::IQ1_S, _) => Ok("iq1s"),
        (GgmlType::IQ1_M, _) => Ok("iq1m"),
        (GgmlType::Q4_K, true) => Ok("q4k_ora"),
        (GgmlType::Q4_K, false) => Ok("q4k"),
        (GgmlType::Q5_K, _) => Ok("q5k"),
        (GgmlType::IQ4_XS, true) => Ok("iq4xs_ora"),
        (GgmlType::IQ4_XS, false) => Ok("iq4xs"),
        (GgmlType::Q6_K, _) => Ok("q6k"),
        (other, _) => bail!("Unsupported MoE gate_up dtype {other:?}"),
    }
}

fn moe_down_prefix_opt(dtype: GgmlType, ora_opt: bool) -> Result<&'static str> {
    match (dtype, ora_opt) {
        (GgmlType::Q2_0, _) => Ok("q2_0"),
        (GgmlType::IQ4_NL, true) => Ok("iq4nl_ora"),
        (GgmlType::IQ4_NL, false) => Ok("iq4nl"),
        (other, _) => bail!("Unsupported MoE down dtype {other:?}"),
    }
}

fn shortlist_lm_kernel_name(dtype: GgmlType) -> Option<&'static str> {
    shortlist_lm_kernel_name_opt(dtype, false, false)
}

fn shortlist_lm_kernel_name_opt(
    dtype: GgmlType,
    ora_opt: bool,
    split_q8: bool,
) -> Option<&'static str> {
    match (dtype, ora_opt, split_q8) {
        (GgmlType::IQ4_XS, true, _) => Some("ink_lm_head_shortlist_iq4xs_ora"),
        (GgmlType::IQ4_XS, false, _) => Some("ink_lm_head_shortlist_iq4xs"),
        (GgmlType::Q4_K, true, _) => Some("ink_lm_head_shortlist_q4k_ora"),
        (GgmlType::Q4_K, false, _) => Some("ink_lm_head_shortlist_q4k"),
        (GgmlType::Q5_K, _, _) => Some("ink_lm_head_shortlist_q5k"),
        (GgmlType::Q6_K, _, _) => Some("ink_lm_head_shortlist_q6k"),
        (GgmlType::Q8_0, _, true) => Some("ink_lm_head_shortlist_q8_0_split"),
        (GgmlType::Q8_0, _, false) => Some("ink_lm_head_shortlist_q8_0"),
        (GgmlType::IQ2_S, true, _) => Some("ink_lm_head_shortlist_iq2s_ora"),
        (GgmlType::IQ2_S, false, _) => Some("ink_lm_head_shortlist_iq2s"),
        (GgmlType::IQ2_XS, true, _) => Some("ink_lm_head_shortlist_iq2xs_ora"),
        (GgmlType::IQ2_XS, false, _) => Some("ink_lm_head_shortlist_iq2xs"),
        (GgmlType::IQ2_XXS, true, _) => Some("ink_lm_head_shortlist_iq2xxs_ora"),
        (GgmlType::IQ2_XXS, false, _) => Some("ink_lm_head_shortlist_iq2xxs"),
        (GgmlType::IQ1_M, _, _) => Some("ink_lm_head_shortlist_iq1m"),
        (GgmlType::IQ1_S, _, _) => Some("ink_lm_head_shortlist_iq1s"),
        _ => None,
    }
}

/// Optional short-vocab self-speculative `lm_head` amortization step configuration.
#[derive(Clone, Copy)]
enum ShortSpecStep {
    None,
    Draft {
        step_idx: usize,
        snapshot_conv: bool,
        run_shortlist: bool,
        verify_batch_m: usize,
    },
}

// =============================================================================
// InklingEngine: Zero-Copy Weight Mapping + Forward Execution
// =============================================================================

pub struct InklingEngine {
    pub ctx: MetalContext,
    pub hp: InklingHyperParams,
    ssd: GgufSsdReader,
    embed_cache: Mutex<InklingEmbedCache>,
    tok_norm: MappedMetalSlice,
    output_weight: MappedMetalSlice,
    output_weight_dtype: GgmlType,
    output_weight_split: Option<MtlBuffer>,
    output_norm: MappedMetalSlice,
    output_res_query: MappedMetalSlice,
    phys_layers: Vec<InklingPhysLayer>,
    iq_tables: MtlBuffer,
    shortlist_ids: MtlBuffer,
    shortlist_k: usize,
    ane: Mutex<Option<InklingAnePrefill>>,
    dspark: Option<InklingDSparkWeights>,
    dspark_status_note: String,
    dflash2: Option<InklingDFlash2Weights>,
    dflash2_status_note: String,
    mapped_bytes: usize,
    stacked_ctrl_bytes: usize,
    split_q8_bytes: usize,
}

impl InklingEngine {
    pub fn load(gguf_path: &Path) -> Result<(Self, GgufFile)> {
        let gguf = GgufFile::open(gguf_path)?;
        let hp = InklingHyperParams::from_gguf(&gguf)?;

        let mut ctx = MetalContext::new()?;
        let cache_dir = default_inkling_shader_cache_dir();
        ctx.compile_library(INKLING_SHADER_SOURCES, cache_dir.as_deref())?;

        let iq_bytes = build_iq_tables_gpu_bytes();
        let iq_tables = MtlBuffer::from_slice(&ctx.device, &iq_bytes)?;

        let ssd = GgufSsdReader::open_path(gguf_path, gguf.data_start)?;
        let emb_info = gguf.tensor("token_embd.weight")?.clone();
        let embed_cache = Mutex::new(InklingEmbedCache::new(emb_info)?);

        let map_single = |name: &str| -> Result<(MappedMetalSlice, GgmlType)> {
            let t = gguf.tensor(name)?;
            let slice = gguf.map_range_metal(
                gguf.data_start + t.offset,
                t.n_bytes as usize,
                &ctx.device,
            )?;
            Ok((slice, t.dtype))
        };

        let (tok_norm, _) = map_single("token_embd_norm.weight")?;
        let (output_weight, output_weight_dtype) = map_single("output.weight")?;
        let (output_norm, _) = map_single("output_norm.weight")?;
        let (output_res_query, _) = map_single("output_res_query.weight")?;

        let mut mapped_bytes = tok_norm.byte_len
            + output_weight.byte_len
            + output_norm.byte_len
            + output_res_query.byte_len;
        let mut stacked_ctrl_bytes = 0usize;
        let mut split_q8_bytes = 0usize;
        let stack_ctrl_on = inkling_stack_loop_ctrl_enabled();
        let split_q8_on = inkling_split_q8_enabled();

        let output_weight_split = if split_q8_on
            && output_weight_dtype == GgmlType::Q8_0
            && hp.hidden.is_multiple_of(256)
        {
            let out_t = gguf.tensor("output.weight")?;
            let raw = output_weight.buf.as_slice::<u8>(output_weight.buf.len());
            let src = &raw[output_weight.inner_offset
                ..output_weight.inner_offset + out_t.n_bytes as usize];
            let repacked = repack_q8_0_to_split(src, out_t.n_rows(), out_t.n_cols())?;
            let buf = MtlBuffer::from_slice(&ctx.device, &repacked)?;
            split_q8_bytes += buf.len();
            Some(buf)
        } else {
            None
        };

        // Zero-copy map each of the 24 physical layers as ONE contiguous Metal slice!
        let mut phys_layers = Vec::with_capacity(hp.n_phys);
        for i in 0..hp.n_phys {
            let prefix = format!("blk.{i}.");
            let mut min_off = u64::MAX;
            let mut max_end = 0u64;
            for name in &gguf.tensor_order {
                if name.starts_with(&prefix) {
                    let t = gguf.tensor(name)?;
                    min_off = min_off.min(t.offset);
                    max_end = max_end.max(t.offset + t.n_bytes);
                }
            }
            if min_off >= max_end {
                bail!("No tensors found for physical layer blk.{i}");
            }
            let span_bytes = (max_end - min_off) as usize;
            let slice = gguf.map_range_metal(gguf.data_start + min_off, span_bytes, &ctx.device)?;
            mapped_bytes += slice.byte_len;
            let slice_inner_off = slice.inner_offset;

            let loc = |suf: &str| -> Result<InklingTensorLoc> {
                let name = format!("blk.{i}.{suf}");
                let t = gguf.tensor(&name)?;
                Ok(InklingTensorLoc {
                    off: slice_inner_off + (t.offset - min_off) as usize,
                    dtype: t.dtype,
                })
            };
            let opt_loc = |suf: &str| -> Option<InklingTensorLoc> {
                let name = format!("blk.{i}.{suf}");
                let t = gguf.tensor(&name).ok()?;
                Some(InklingTensorLoc {
                    off: slice_inner_off + (t.offset - min_off) as usize,
                    dtype: t.dtype,
                })
            };

            let is_swa = hp.is_swa_phys[i];
            let loop_w = if i >= hp.core_start && i < hp.core_end {
                let ctrl_down = [
                    loc("loop_q_ctrl_down.weight")?,
                    loc("loop_k_ctrl_down.weight")?,
                    loc("loop_v_ctrl_down.weight")?,
                    loc("loop_ffn_ctrl_down.weight")?,
                ];
                let ctrl_gain = [
                    loc("loop_q_ctrl_gain.weight")?,
                    loc("loop_k_ctrl_gain.weight")?,
                    loc("loop_v_ctrl_gain.weight")?,
                    loc("loop_ffn_ctrl_gain.weight")?,
                ];
                let ctrl_forget = [
                    loc("loop_q_ctrl_forget.weight")?,
                    loc("loop_k_ctrl_forget.weight")?,
                    loc("loop_v_ctrl_forget.weight")?,
                    loc("loop_ffn_ctrl_forget.weight")?,
                ];
                let all_f32 = ctrl_down.iter().all(|t| t.dtype == GgmlType::F32)
                    && ctrl_gain.iter().all(|t| t.dtype == GgmlType::F32)
                    && ctrl_forget.iter().all(|t| t.dtype == GgmlType::F32);
                let (ctrl_down_stacked, ctrl_fg_stacked) = if stack_ctrl_on && all_f32 {
                    let raw = slice.buf.as_slice::<u8>(slice.buf.len());
                    let down_b = hp.gate_rank * 2 * hp.hidden * 4;
                    let fg_b = hp.hidden * hp.gate_rank * 4;
                    let as_f32 = |off: usize, bytes: usize| -> &[f32] {
                        bytemuck::cast_slice(&raw[off..off + bytes])
                    };
                    let (d_vec, fg_vec) = stack_loop_ctrl_weights_f32(
                        [
                            as_f32(ctrl_down[0].off, down_b),
                            as_f32(ctrl_down[1].off, down_b),
                            as_f32(ctrl_down[2].off, down_b),
                            as_f32(ctrl_down[3].off, down_b),
                        ],
                        [
                            as_f32(ctrl_gain[0].off, fg_b),
                            as_f32(ctrl_gain[1].off, fg_b),
                            as_f32(ctrl_gain[2].off, fg_b),
                            as_f32(ctrl_gain[3].off, fg_b),
                        ],
                        [
                            as_f32(ctrl_forget[0].off, fg_b),
                            as_f32(ctrl_forget[1].off, fg_b),
                            as_f32(ctrl_forget[2].off, fg_b),
                            as_f32(ctrl_forget[3].off, fg_b),
                        ],
                        hp.hidden,
                        hp.gate_rank,
                    )?;
                    let d_buf = MtlBuffer::from_slice(&ctx.device, &d_vec)?;
                    let fg_buf = MtlBuffer::from_slice(&ctx.device, &fg_vec)?;
                    stacked_ctrl_bytes += d_buf.len() + fg_buf.len();
                    (Some(d_buf), Some(fg_buf))
                } else {
                    (None, None)
                };
                Some(InklingLoopWeights {
                    msg_query: loc("loop_msg_query.weight")?,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                    ctrl_down_stacked,
                    ctrl_fg_stacked,
                })
            } else {
                None
            };

            let attn_q = loc("attn_q.weight")?;
            let attn_k = loc("attn_k.weight")?;
            let attn_v = loc("attn_v.weight")?;
            let attn_output = loc("attn_output.weight")?;
            let attn_gate = loc("attn_gate.weight")?;

            let mut split_q8: HashMap<usize, MtlBuffer> = HashMap::new();
            if split_q8_on {
                let raw = slice.buf.as_slice::<u8>(slice.buf.len());
                for (suf, t_loc) in [
                    ("attn_q.weight", attn_q),
                    ("attn_k.weight", attn_k),
                    ("attn_v.weight", attn_v),
                    ("attn_output.weight", attn_output),
                    ("attn_gate.weight", attn_gate),
                ] {
                    if t_loc.dtype == GgmlType::Q8_0 {
                        let name = format!("blk.{i}.{suf}");
                        let ti = gguf.tensor(&name)?;
                        if ti.n_cols().is_multiple_of(256) {
                            let src = &raw[t_loc.off..t_loc.off + ti.n_bytes as usize];
                            let repacked =
                                repack_q8_0_to_split(src, ti.n_rows(), ti.n_cols())?;
                            let buf = MtlBuffer::from_slice(&ctx.device, &repacked)?;
                            split_q8_bytes += buf.len();
                            split_q8.insert(t_loc.off, buf);
                        }
                    }
                }
            }

            phys_layers.push(InklingPhysLayer {
                slice,
                is_swa,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_gate,
                attn_q_clip: loc("attn_q_clip.weight")?,
                attn_sink_proj: loc("attn_sink_proj.weight")?,
                attn_rel: loc("attn_rel.weight")?,
                attn_rel_bias: loc("attn_rel_bias.weight")?,
                attn_rel_clip: loc("attn_rel_clip.weight")?,
                attn_k_conv: loc("attn_k_conv.weight")?,
                attn_v_conv: loc("attn_v_conv.weight")?,
                attn_post_conv: loc("attn_post_conv.weight")?,
                ffn_post_conv: loc("ffn_post_conv.weight")?,
                attn_norm: if is_swa { Some(loc("attn_norm.weight")?) } else { None },
                attn_q_inp_norm: if !is_swa { Some(loc("attn_q_inp_norm.weight")?) } else { None },
                attn_k_inp_norm: if !is_swa { Some(loc("attn_k_inp_norm.weight")?) } else { None },
                attn_v_inp_norm: if !is_swa { Some(loc("attn_v_inp_norm.weight")?) } else { None },
                attn_k_conv_proj: if !is_swa { Some(loc("attn_k_conv_proj.weight")?) } else { None },
                attn_v_conv_proj: if !is_swa { Some(loc("attn_v_conv_proj.weight")?) } else { None },
                attn_res_query: opt_loc("attn_res_query.weight"),
                ffn_res_query: loc("ffn_res_query.weight")?,
                ffn_norm: loc("ffn_norm.weight")?,
                ffn_gate_inp: loc("ffn_gate_inp.weight")?,
                exp_probs_b: opt_loc("exp_probs_b.bias"),
                ffn_gate_up_exps: loc("ffn_gate_up_exps.weight")?,
                ffn_down_exps: loc("ffn_down_exps.weight")?,
                loop_w,
                split_q8,
            });
        }

        // Auto-discover & load companion `dspark-*.gguf` (or report missing `dspark*` tensors cleanly).
        let embedded_dspark_count = gguf
            .tensor_order
            .iter()
            .filter(|n| n.to_ascii_lowercase().contains("dspark"))
            .count();
        let (dspark, dspark_status_note) = if !inkling_dspark_env_enabled() {
            (None, "disabled (INKLING_DSPARK=0)".to_string())
        } else if let Some(ds_path) = discover_dspark_companion_path(gguf_path) {
            let target_tok_norm = gguf.read_tensor_f32("token_embd_norm.weight")?;
            match InklingDSparkWeights::load(&ds_path, &ctx.device, &hp, &target_tok_norm) {
                Ok(ds_w) => {
                    let fname = ds_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("dspark.gguf");
                    let note = format!(
                        "{fname} ({}L, B={}, taps={:?}, {:.2} GB)",
                        ds_w.num_layers,
                        ds_w.block_size,
                        ds_w.tap_ids,
                        ds_w.weight_bytes() as f64 / 1e9
                    );
                    (Some(ds_w), note)
                }
                Err(e) => (None, format!("unavailable ({e})")),
            }
        } else if embedded_dspark_count > 0 {
            (
                None,
                format!(
                    "embedded dspark* tensors ({embedded_dspark_count}) without companion dspark-*.gguf"
                ),
            )
        } else {
            (
                None,
                "absent (no dspark* tensors in GGUF or companion dspark-*.gguf beside model)"
                    .to_string(),
            )
        };

        // Auto-discover & load 5-layer IQ4_NL `dflash2-*.gguf` companion (`INKLING_DFLASH2=1`).
        let (dflash2, dflash2_status_note) = if !inkling_dflash2_env_enabled() {
            (None, "disabled (INKLING_DFLASH2=0)".to_string())
        } else if let Some(d2_path) = discover_dflash2_companion_path(gguf_path) {
            match InklingDFlash2Weights::load(&d2_path, &ctx.device, &hp) {
                Ok(d2_w) => {
                    let fname = d2_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("dflash2.gguf");
                    let note = format!(
                        "{fname} ({}L, B={}, w={}, taps={:?}, {:.2} GB)",
                        d2_w.num_layers,
                        d2_w.block_size,
                        d2_w.window,
                        d2_w.tap_ids,
                        d2_w.weight_bytes() as f64 / 1e9
                    );
                    (Some(d2_w), note)
                }
                Err(e) => (None, format!("unavailable ({e})")),
            }
        } else {
            (
                None,
                "absent (no dflash2-*.gguf beside model or in HF cache Kryzern/ember-engine)"
                    .to_string(),
            )
        };

        // Build compact high-frequency shortlist (`0..~4080` + special IDs, sorted & deduped; 16 KB!)
        let mut init_specials: Vec<u32> = Vec::new();
        for key in [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.padding_token_id",
        ] {
            if let Some(id) = gguf.get_u32(key) {
                init_specials.push(id);
            }
        }
        let shortlist_vec = build_shortlist_ids(
            hp.vocab_unpadded,
            inkling_shortlist_k(hp.vocab_unpadded),
            &init_specials,
        );
        let shortlist_k = shortlist_vec.len();
        let shortlist_ids = MtlBuffer::from_slice(
            &ctx.device,
            if shortlist_vec.is_empty() {
                &[0u32]
            } else {
                shortlist_vec.as_slice()
            },
        )?;

        // Register mapped weights in MTLResidencySet for low-jitter Metal 3.1/4.0 decode!
        let mut res_bufs: Vec<&MtlBuffer> = Vec::with_capacity(phys_layers.len() * 3 + 48);
        res_bufs.push(&iq_tables);
        res_bufs.push(&shortlist_ids);
        res_bufs.push(&tok_norm.buf);
        res_bufs.push(&output_weight.buf);
        if let Some(ref ows) = output_weight_split {
            res_bufs.push(ows);
        }
        res_bufs.push(&output_norm.buf);
        res_bufs.push(&output_res_query.buf);
        for l in &phys_layers {
            res_bufs.push(&l.slice.buf);
            for sb in l.split_q8.values() {
                res_bufs.push(sb);
            }
            if let Some(ref lw) = l.loop_w {
                if let Some(ref d) = lw.ctrl_down_stacked {
                    res_bufs.push(d);
                }
                if let Some(ref fg) = lw.ctrl_fg_stacked {
                    res_bufs.push(fg);
                }
            }
        }
        if let Some(ref ds) = dspark {
            ds.push_resident(&mut res_bufs);
        }
        if let Some(ref d2) = dflash2 {
            d2.push_resident(&mut res_bufs);
        }
        ctx.register_resident(&res_bufs);

        let ane = Mutex::new(InklingAnePrefill::try_new(&ctx, &hp));

        Ok((
            Self {
                ctx,
                hp,
                ssd,
                embed_cache,
                tok_norm,
                output_weight,
                output_weight_dtype,
                output_weight_split,
                output_norm,
                output_res_query,
                phys_layers,
                iq_tables,
                shortlist_ids,
                shortlist_k,
                ane,
                dspark,
                dspark_status_note,
                dflash2,
                dflash2_status_note,
                mapped_bytes,
                stacked_ctrl_bytes,
                split_q8_bytes,
            },
            gguf,
        ))
    }

    /// Refresh the GPU shortlist IDs buffer (e.g. once [`InklingTokenizer`] special IDs are resolved).
    pub fn set_shortlist_ids(&mut self, ids: &[u32]) -> Result<()> {
        if ids.is_empty() {
            self.shortlist_k = 0;
            return Ok(());
        }
        let buf = MtlBuffer::from_slice(&self.ctx.device, ids)?;
        self.ctx.register_resident(&[&buf]);
        self.shortlist_ids = buf;
        self.shortlist_k = ids.len();
        Ok(())
    }

    #[inline]
    pub fn supports_short_spec(&self) -> bool {
        self.shortlist_k > 0
            && self.hp.hidden.is_multiple_of(256)
            && shortlist_lm_kernel_name(self.output_weight_dtype).is_some()
    }

    #[inline]
    pub fn shortlist_k(&self) -> usize {
        self.shortlist_k
    }

    pub fn ane_prefill_active(&self) -> bool {
        self.ane.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    pub fn dspark_active(&self) -> bool {
        self.dspark.is_some()
    }

    pub fn dspark_status_note(&self) -> &str {
        &self.dspark_status_note
    }

    pub fn dflash2_active(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn dflash2_status_note(&self) -> &str {
        &self.dflash2_status_note
    }

    pub fn drafter_active(&self) -> bool {
        self.dspark.is_some() || self.dflash2.is_some()
    }

    pub fn active_ram_bytes(&self, state: &InklingState) -> usize {
        let emb_c = self
            .embed_cache
            .lock()
            .map(|c| c.cache_bytes())
            .unwrap_or(0);
        let ds_w = self.dspark.as_ref().map(|d| d.weight_bytes()).unwrap_or(0);
        let d2_w = self.dflash2.as_ref().map(|d| d.weight_bytes()).unwrap_or(0);
        self.mapped_bytes
            + self.stacked_ctrl_bytes
            + self.split_q8_bytes
            + ds_w
            + d2_w
            + self.iq_tables.len()
            + self.shortlist_ids.len()
            + emb_c
            + state.state_bytes()
    }

    // -------------------------------------------------------------------------
    // Kernel Dispatch Helpers
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_proj(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        self.encode_quant_proj_split(enc, x_buf, x_off, w_buf, w_loc, None, y_buf, y_off, m, k, t_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_proj_split(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        split_q8: Option<&MtlBuffer>,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        if w_loc.dtype == GgmlType::IQ4_NL {
            let p = InkMatParams {
                m: m as u32,
                k: k as u32,
                t: t_len as u32,
                pad0: 0,
            };
            if t_len >= 8 {
                let pso = self.ctx.pipeline("ink_iq4nl_gemm_bf16")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline("ink_iq4nl_gemv_bf16")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(8), t_len, 1),
                    (128, 1, 1),
                );
            }
            return Ok(());
        }

        if w_loc.dtype == GgmlType::Q8_0 {
            let use_split = split_q8.is_some() && k.is_multiple_of(256);
            let (q8_buf, q8_off) = if let Some(sb) = split_q8.filter(|_| use_split) {
                (sb.raw(), 0usize)
            } else {
                (w_buf, w_loc.off)
            };
            let p = InkMatParams {
                m: m as u32,
                k: k as u32,
                t: t_len as u32,
                pad0: 0,
            };
            if t_len >= INKLING_MMA_64X32_THRESHOLD {
                let pso = self.ctx.pipeline(if use_split {
                    "ink_q8_0_split_gemm_bf16_64x32"
                } else {
                    "ink_q8_0_gemm_bf16_64x32"
                })?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (q8_buf, q8_off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else if (2..=8).contains(&t_len) && inkling_verify_m1_order_enabled() {
                let pso = self.ctx.pipeline(if use_split {
                    "ink_q8_0_split_gemv_bf16_m1order"
                } else {
                    "ink_q8_0_gemv_bf16_m1order"
                })?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (q8_buf, q8_off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
            } else if t_len >= 8 {
                let pso = self.ctx.pipeline(if use_split {
                    "ink_q8_0_split_gemm_bf16"
                } else {
                    "ink_q8_0_gemm_bf16"
                })?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (q8_buf, q8_off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline(if use_split {
                    "ink_q8_0_split_gemv_bf16"
                } else {
                    "ink_q8_0_gemv_bf16"
                })?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (q8_buf, q8_off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(8), t_len, 1),
                    (128, 1, 1),
                );
            }
            return Ok(());
        }

        let p = Q4kGemvParams {
            m: m as u32,
            n: k as u32,
            b: t_len as u32,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
        };
        if w_loc.dtype == GgmlType::Q4_K {
            let bufs = [(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)];
            if t_len == 1 {
                let pso = self.ctx.pipeline("q4k_gemv_t1")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            } else if t_len <= 4 {
                let pso = self.ctx.pipeline("q4k_gemv_t24")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            } else if t_len <= 8 {
                let pso = self.ctx.pipeline("q4k_gemv_smallb_b8")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (32, 1, 1),
                );
            } else if t_len <= 16 {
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
                    (m.div_ceil(64), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            }
            return Ok(());
        }

        let prefix = iq_kernel_prefix(w_loc.dtype)?;
        let bufs = [
            (x_buf, x_off),
            (w_buf, w_loc.off),
            (y_buf, y_off),
            (self.iq_tables.raw(), 0),
        ];
        if t_len == 1 {
            let (rows_tg, tgs) = iq_t1_rows_tgs(w_loc.dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemv_t1"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if (2..=4).contains(&t_len) {
            let (rows_tg, tgs) = iq_t24_rows_tgs(w_loc.dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemv_t{t_len}"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if t_len <= 16 {
            let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(w_loc.dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemv_smallb"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(sb_rows), 1, 1),
                (sb_tgs, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemm_prefill"))?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(64), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bf16_mat_f32(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        let p = InkMatParams {
            m: m as u32,
            k: k as u32,
            t: t_len as u32,
            pad0: 0,
        };
        if t_len >= INKLING_MMA_64X32_THRESHOLD {
            let pso = self.ctx.pipeline("ink_bf16_gemm_f32_64x32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(64), 1),
                (128, 1, 1),
            );
        } else if (2..=8).contains(&t_len) && inkling_verify_m1_order_enabled() {
            let pso = self.ctx.pipeline("ink_bf16_gemv_f32_m1order")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(4), 1, 1),
                (64, 1, 1),
            );
        } else if t_len >= 8 {
            let pso = self.ctx.pipeline("ink_bf16_gemm_f32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("ink_bf16_gemv_f32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(4), t_len, 1),
                (64, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_f32_mat_act_off(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        k: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let p = InkMatParams {
            m: m as u32,
            k: k as u32,
            t: t_len as u32,
            pad0: 0,
        };
        if use_bf16_act {
            if t_len >= INKLING_MMA_64X32_THRESHOLD {
                let pso = self.ctx.pipeline("ink_f32_gemm_bf16_to_bf16_64x32")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline("ink_f32_gemm_bf16_to_bf16")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            }
        } else if t_len >= INKLING_MMA_64X32_THRESHOLD {
            let pso = self.ctx.pipeline("ink_f32_gemm_f32_in_64x32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(64), 1),
                (128, 1, 1),
            );
        } else if t_len >= 8 {
            let pso = self.ctx.pipeline("ink_f32_gemm_f32_in")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("ink_f32_gemv_f32_in")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                &[(3, bytemuck::bytes_of(&p))],
                (m, t_len, 1),
                (32, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_f32_mat_act(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        self.encode_f32_mat_act_off(
            enc,
            x_buf,
            0,
            w_buf,
            w_loc,
            y_buf,
            0,
            m,
            k,
            t_len,
            use_bf16_act,
        )
    }

    /// Run Q, K, V cross-pass loop controllers concurrently.
    /// When `INKLING_STACK_LOOP_CTRL=1` (default), dispatches over the pre-stacked 4-in-1 weight
    /// buffers in 3 dispatches (`T < 8`, fusing gain+forget+apply!) or 4 dispatches (`T >= 8`)
    /// instead of 15 separate dispatches (0-ULP bit-exact!).
    #[allow(clippy::too_many_arguments)]
    fn encode_loop_control_qkv_parallel(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        loop_w: &InklingLoopWeights,
        cur_srcs: [(&ProtocolObject<dyn MTLBuffer>, usize); 3],
        shared_cur: bool,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let hp = &self.hp;
        let eb = if use_bf16_act { 2usize } else { 4usize };
        let tok_act_bytes = t_len * hp.hidden * eb;
        let cat_stride = 2 * tok_act_bytes;
        let mid_stride = t_len * hp.gate_rank * eb;

        if inkling_stack_loop_ctrl_enabled()
            && t_len < INKLING_MMA_64X32_THRESHOLD
            && let (Some(w_down4), Some(w_fg4)) = (
                loop_w.ctrl_down_stacked.as_ref(),
                loop_w.ctrl_fg_stacked.as_ref(),
            )
        {
            let sp = InkLoopCtrlStackParams {
                t: t_len as u32,
                h: hp.hidden as u32,
                gate_rank: hp.gate_rank as u32,
                ctrl_base: 0,
                n_ctrl: 3,
                shared_cur: u32::from(shared_cur),
                pad0: 0,
                pad1: 0,
            };
            let pso_cat = self.ctx.pipeline(if use_bf16_act {
                "ink_loop_ctrl_concat_norm_stacked_bf16"
            } else {
                "ink_loop_ctrl_concat_norm_stacked"
            })?;
            MetalContext::dispatch_2d(
                enc,
                pso_cat,
                &[cur_srcs[0], (sc.messages.raw(), 0), (sc.ctrl_cat.raw(), 0)],
                &[(3, bytemuck::bytes_of(&sp))],
                (t_len, 3, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            if !use_bf16_act && t_len < 8 {
                let pso_dn = self.ctx.pipeline("ink_loop_ctrl_down_stacked_gemv")?;
                MetalContext::dispatch_3d(
                    enc,
                    pso_dn,
                    &[(sc.ctrl_cat.raw(), 0), (w_down4.raw(), 0), (sc.ctrl_mid.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&sp))],
                    (hp.gate_rank, t_len, 3),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(enc);

                let pso_fga = self.ctx.pipeline("ink_loop_ctrl_fg_apply_stacked")?;
                MetalContext::dispatch_3d(
                    enc,
                    pso_fga,
                    &[
                        (sc.ctrl_mid.raw(), 0),
                        (w_fg4.raw(), 0),
                        cur_srcs[0],
                        (sc.messages.raw(), 0),
                        (sc.inp_qkv_f32.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&sp))],
                    (hp.hidden.div_ceil(2), t_len, 3),
                    (64, 1, 1),
                );
                MetalContext::barrier_all(enc);
            } else {
                let pso_dn = self.ctx.pipeline(if use_bf16_act {
                    "ink_loop_ctrl_down_stacked_gemm_bf16"
                } else {
                    "ink_loop_ctrl_down_stacked_gemm_f32"
                })?;
                MetalContext::dispatch_3d(
                    enc,
                    pso_dn,
                    &[(sc.ctrl_cat.raw(), 0), (w_down4.raw(), 0), (sc.ctrl_mid.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&sp))],
                    (hp.gate_rank.div_ceil(32), t_len.div_ceil(32), 3),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);

                let pso_fg = self.ctx.pipeline(if use_bf16_act {
                    "ink_loop_ctrl_fg_stacked_gemm_bf16"
                } else {
                    "ink_loop_ctrl_fg_stacked_gemm_f32"
                })?;
                MetalContext::dispatch_3d(
                    enc,
                    pso_fg,
                    &[
                        (sc.ctrl_mid.raw(), 0),
                        (w_fg4.raw(), 0),
                        (sc.ctrl_gain.raw(), 0),
                        (sc.ctrl_forget.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&sp))],
                    (hp.hidden.div_ceil(32), t_len.div_ceil(32), 6),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);

                let pso_app = self.ctx.pipeline(if use_bf16_act {
                    "ink_loop_ctrl_apply_stacked_bf16"
                } else {
                    "ink_loop_ctrl_apply_stacked_f32"
                })?;
                let total = t_len * hp.hidden;
                MetalContext::dispatch_2d(
                    enc,
                    pso_app,
                    &[
                        cur_srcs[0],
                        (sc.messages.raw(), 0),
                        (sc.ctrl_gain.raw(), 0),
                        (sc.ctrl_forget.raw(), 0),
                        (sc.inp_qkv_f32.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&sp))],
                    (total.div_ceil(256), 3, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(enc);
            }
            return Ok(());
        }

        let cp = InkLoopCtrlParams {
            t: t_len as u32,
            h: hp.hidden as u32,
            pad0: 0,
            pad1: 0,
        };
        let pso_cat = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_concat_norm_bf16"
        } else {
            "ink_loop_ctrl_concat_norm"
        })?;
        for j in 0..3 {
            MetalContext::dispatch_1d(
                enc,
                pso_cat,
                &[
                    cur_srcs[j],
                    (sc.messages.raw(), j * tok_act_bytes),
                    (sc.ctrl_cat.raw(), j * cat_stride),
                ],
                &[(3, bytemuck::bytes_of(&cp))],
                (t_len, 1, 1),
                (256, 1, 1),
            );
        }
        MetalContext::barrier_all(enc);

        for j in 0..3 {
            self.encode_f32_mat_act_off(
                enc,
                sc.ctrl_cat.raw(),
                j * cat_stride,
                w_buf,
                loop_w.ctrl_down[j],
                sc.ctrl_mid.raw(),
                j * mid_stride,
                hp.gate_rank,
                2 * hp.hidden,
                t_len,
                use_bf16_act,
            )?;
        }
        MetalContext::barrier_all(enc);

        for j in 0..3 {
            self.encode_f32_mat_act_off(
                enc,
                sc.ctrl_mid.raw(),
                j * mid_stride,
                w_buf,
                loop_w.ctrl_gain[j],
                sc.ctrl_gain.raw(),
                j * tok_act_bytes,
                hp.hidden,
                hp.gate_rank,
                t_len,
                use_bf16_act,
            )?;
            self.encode_f32_mat_act_off(
                enc,
                sc.ctrl_mid.raw(),
                j * mid_stride,
                w_buf,
                loop_w.ctrl_forget[j],
                sc.ctrl_forget.raw(),
                j * tok_act_bytes,
                hp.hidden,
                hp.gate_rank,
                t_len,
                use_bf16_act,
            )?;
        }
        MetalContext::barrier_all(enc);

        let pso_app = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_apply_bf16"
        } else {
            "ink_loop_ctrl_apply"
        })?;
        let total = t_len * hp.hidden;
        for j in 0..3 {
            MetalContext::dispatch_1d(
                enc,
                pso_app,
                &[
                    cur_srcs[j],
                    (sc.messages.raw(), j * tok_act_bytes),
                    (sc.ctrl_gain.raw(), j * tok_act_bytes),
                    (sc.ctrl_forget.raw(), j * tok_act_bytes),
                    (sc.inp_qkv_f32.raw(), j * tok_act_bytes),
                ],
                &[(5, bytemuck::bytes_of(&cp))],
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        }
        MetalContext::barrier_all(enc);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_loop_control(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        loop_w: &InklingLoopWeights,
        ctrl_idx: usize,
        cur_buf: &ProtocolObject<dyn MTLBuffer>,
        cur_off: usize,
        msg_off: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let hp = &self.hp;

        if inkling_stack_loop_ctrl_enabled()
            && !use_bf16_act
            && t_len < 8
            && let (Some(w_down4), Some(w_fg4)) = (
                loop_w.ctrl_down_stacked.as_ref(),
                loop_w.ctrl_fg_stacked.as_ref(),
            )
        {
            let sp = InkLoopCtrlStackParams {
                t: t_len as u32,
                h: hp.hidden as u32,
                gate_rank: hp.gate_rank as u32,
                ctrl_base: ctrl_idx as u32,
                n_ctrl: 1,
                shared_cur: 1,
                pad0: 0,
                pad1: 0,
            };
            let pso_cat = self.ctx.pipeline("ink_loop_ctrl_concat_norm_stacked")?;
            MetalContext::dispatch_2d(
                enc,
                pso_cat,
                &[(cur_buf, cur_off), (sc.messages.raw(), 0), (sc.ctrl_cat.raw(), 0)],
                &[(3, bytemuck::bytes_of(&sp))],
                (t_len, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            let pso_dn = self.ctx.pipeline("ink_loop_ctrl_down_stacked_gemv")?;
            MetalContext::dispatch_3d(
                enc,
                pso_dn,
                &[(sc.ctrl_cat.raw(), 0), (w_down4.raw(), 0), (sc.ctrl_mid.raw(), 0)],
                &[(3, bytemuck::bytes_of(&sp))],
                (hp.gate_rank, t_len, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(enc);

            let pso_fga = self.ctx.pipeline("ink_loop_ctrl_fg_apply_stacked")?;
            MetalContext::dispatch_3d(
                enc,
                pso_fga,
                &[
                    (sc.ctrl_mid.raw(), 0),
                    (w_fg4.raw(), 0),
                    (cur_buf, cur_off),
                    (sc.messages.raw(), 0),
                    (out_buf, 0),
                ],
                &[(5, bytemuck::bytes_of(&sp))],
                (hp.hidden.div_ceil(2), t_len, 1),
                (64, 1, 1),
            );
            MetalContext::barrier_all(enc);
            return Ok(());
        }

        let cp = InkLoopCtrlParams {
            t: t_len as u32,
            h: hp.hidden as u32,
            pad0: 0,
            pad1: 0,
        };
        let pso_cat = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_concat_norm_bf16"
        } else {
            "ink_loop_ctrl_concat_norm"
        })?;
        MetalContext::dispatch_1d(
            enc,
            pso_cat,
            &[
                (cur_buf, cur_off),
                (sc.messages.raw(), msg_off),
                (sc.ctrl_cat.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&cp))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        self.encode_f32_mat_act(
            enc,
            sc.ctrl_cat.raw(),
            w_buf,
            loop_w.ctrl_down[ctrl_idx],
            sc.ctrl_mid.raw(),
            hp.gate_rank,
            2 * hp.hidden,
            t_len,
            use_bf16_act,
        )?;
        MetalContext::barrier_all(enc);

        self.encode_f32_mat_act(
            enc,
            sc.ctrl_mid.raw(),
            w_buf,
            loop_w.ctrl_gain[ctrl_idx],
            sc.ctrl_gain.raw(),
            hp.hidden,
            hp.gate_rank,
            t_len,
            use_bf16_act,
        )?;
        self.encode_f32_mat_act(
            enc,
            sc.ctrl_mid.raw(),
            w_buf,
            loop_w.ctrl_forget[ctrl_idx],
            sc.ctrl_forget.raw(),
            hp.hidden,
            hp.gate_rank,
            t_len,
            use_bf16_act,
        )?;
        MetalContext::barrier_all(enc);

        let pso_app = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_apply_bf16"
        } else {
            "ink_loop_ctrl_apply"
        })?;
        let total = t_len * hp.hidden;
        MetalContext::dispatch_1d(
            enc,
            pso_app,
            &[
                (cur_buf, cur_off),
                (sc.messages.raw(), msg_off),
                (sc.ctrl_gain.raw(), 0),
                (sc.ctrl_forget.raw(), 0),
                (out_buf, 0),
            ],
            &[(5, bytemuck::bytes_of(&cp))],
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);
        Ok(())
    }

    /// Fused `attn_res_mix` (`n_queries == 1`) + weighted `rms_norm` -> BF16 (F32 inputs, `INKLING_MOE_FUSE=1`).
    #[allow(clippy::too_many_arguments)]
    fn encode_mix_rms_norm_f32_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        norm_blocks: &ProtocolObject<dyn MTLBuffer>,
        cur_buf: &ProtocolObject<dyn MTLBuffer>,
        query_buf: &ProtocolObject<dyn MTLBuffer>,
        query_off: usize,
        norm_w_buf: &ProtocolObject<dyn MTLBuffer>,
        norm_w_off: usize,
        out_bf16: &ProtocolObject<dyn MTLBuffer>,
        n_blocks: usize,
        t_len: usize,
    ) -> Result<()> {
        let p = InkMixParams {
            t: t_len as u32,
            h: self.hp.hidden as u32,
            n_blocks: n_blocks as u32,
            n_queries: 1,
            inv_sqrt_h: 1.0f32 / (self.hp.hidden as f32).sqrt(),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let pso = self.ctx.pipeline("ink_attn_res_mix_rms_norm_f32_to_bf16")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[
                (norm_blocks, 0),
                (cur_buf, 0),
                (query_buf, query_off),
                (norm_w_buf, norm_w_off),
                (out_bf16, 0),
            ],
            &[(5, bytemuck::bytes_of(&p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_act_to_bf16_off(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let p = InkNormParams {
            t: t_len as u32,
            h: self.hp.hidden as u32,
            eps: self.hp.rms_eps,
            pad0: 0,
        };
        let pso = self.ctx.pipeline(if use_bf16_act {
            "ink_rms_norm_bf16_to_bf16"
        } else {
            "ink_rms_norm_f32_to_bf16"
        })?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(x_buf, x_off), (w_buf, w_off), (y_buf, y_off)],
            &[(3, bytemuck::bytes_of(&p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_act_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        self.encode_rms_norm_act_to_bf16_off(
            enc,
            x_buf,
            x_off,
            w_buf,
            w_off,
            y_buf,
            0,
            t_len,
            use_bf16_act,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        norm_blocks: &ProtocolObject<dyn MTLBuffer>,
        cur_buf: &ProtocolObject<dyn MTLBuffer>,
        query_buf: &ProtocolObject<dyn MTLBuffer>,
        query_off: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        n_blocks: usize,
        n_queries: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let p = InkMixParams {
            t: t_len as u32,
            h: self.hp.hidden as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            inv_sqrt_h: 1.0f32 / (self.hp.hidden as f32).sqrt(),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let use_sp = n_queries <= 4 && inkling_singlepass_attnres_enabled();
        let pso = self.ctx.pipeline(match (use_bf16_act, use_sp) {
            (true, true) => "ink_attn_res_mix_bf16_sp",
            (true, false) => "ink_attn_res_mix_bf16",
            (false, true) => "ink_attn_res_mix_sp",
            (false, false) => "ink_attn_res_mix",
        })?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[
                (norm_blocks, 0),
                (cur_buf, 0),
                (query_buf, query_off),
                (out_buf, 0),
            ],
            &[(4, bytemuck::bytes_of(&p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_copy_f32(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        bytes: usize,
    ) {
        let blit = cb
            .blitCommandEncoder()
            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                src, src_off, dst, dst_off, bytes,
            );
        }
        blit.endEncoding();
    }

    // -------------------------------------------------------------------------
    // Core Forward Pass (Prefill, Decode T=1, and Speculative Verify T=2..16)
    // -------------------------------------------------------------------------

    /// Run a forward pass over `tokens` starting at `state.seq_pos`.
    /// - `compute_logits`:
    ///   - `0`: skip LM head (non-final prefill chunk)
    ///   - `1`: compute logits for the LAST token only (standard decode / final prefill chunk)
    ///   - `t_len`: compute logits for ALL `t_len` tokens (speculative verification)
    /// - `verify_mode`: when `true`, short-conv histories are NOT overwritten in-place;
    ///   instead raw pre-conv inputs are saved so `commit_verify_conv(state, n_keep)` advances
    ///   every slot's conv history by the exact accepted prefix `n_keep`!
    /// - `greedy_argmax`: when `true` and `compute_logits == 1`, computes GPU argmax and returns
    ///   `Some(best_tok)` with zero 800 KB logits transfer!
    pub fn forward_tokens(
        &self,
        state: &mut InklingState,
        tokens: &[u32],
        compute_logits: usize,
        verify_mode: bool,
        greedy_argmax: bool,
    ) -> Result<Option<u32>> {
        self.forward_tokens_ex(
            state,
            tokens,
            compute_logits,
            verify_mode,
            greedy_argmax,
            ShortSpecStep::None,
            false,
            false,
        )
    }

    /// Forward pass with explicit DSpark tap capture and optional immediate KV commit (used during
    /// prefill and DSpark/copy speculative verification).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_dspark(
        &self,
        state: &mut InklingState,
        tokens: &[u32],
        compute_logits: usize,
        verify_mode: bool,
        greedy_argmax: bool,
        capture_taps: bool,
        commit_taps: bool,
    ) -> Result<Option<u32>> {
        self.forward_tokens_ex(
            state,
            tokens,
            compute_logits,
            verify_mode,
            greedy_argmax,
            ShortSpecStep::None,
            capture_taps,
            commit_taps,
        )
    }

    /// Execute one sequential trunk step inside a short-vocab self-speculative mini-burst (`T=1`).
    ///
    /// - When `snapshot_conv` is true (`step_idx == 0`), snapshots all 48 short-conv histories into
    ///   rows `0..3` of `state.verify_conv` via a single GPU blit encoder before the trunk runs.
    /// - Updates all 48 short-conv histories in-place for the next sequential step AND captures each
    ///   slot's raw pre-conv inputs into row `3 + step_idx` of `state.verify_conv` for 0-ULP rollback.
    /// - Stores the final normalized hidden state into `sc.short_spec_h[step_idx, H]`.
    /// - If `verify_batch_m > 0`, fuses the batched `M = verify_batch_m` full-vocab `lm_head` +
    ///   per-row GPU argmax directly into this command buffer!
    /// - Otherwise, if `run_shortlist` is true, runs ONLY the `K_short` row-indexed shortlist
    ///   `lm_head` + shortlist GPU argmax (`~50x` less DRAM bandwidth than full vocab!).
    #[allow(clippy::too_many_arguments)]
    fn forward_short_spec_step(
        &self,
        state: &mut InklingState,
        token: u32,
        step_idx: usize,
        snapshot_conv: bool,
        run_shortlist: bool,
        verify_batch_m: usize,
    ) -> Result<()> {
        self.forward_tokens_ex(
            state,
            &[token],
            1,
            false,
            false,
            ShortSpecStep::Draft {
                step_idx,
                snapshot_conv,
                run_shortlist,
                verify_batch_m,
            },
            false,
            false,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_ex(
        &self,
        state: &mut InklingState,
        tokens: &[u32],
        compute_logits: usize,
        verify_mode: bool,
        greedy_argmax: bool,
        short_spec: ShortSpecStep,
        capture_dspark_taps: bool,
        commit_dspark_taps: bool,
    ) -> Result<Option<u32>> {
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(None);
        }
        if state.seq_pos + t_len > state.max_seq {
            bail!(
                "Inkling sequence length {} exceeds max_seq {}",
                state.seq_pos + t_len,
                state.max_seq
            );
        }
        if verify_mode && t_len > INKLING_MAX_VERIFY_T {
            bail!("verify_mode supports at most {INKLING_MAX_VERIFY_T} tokens (got {t_len})");
        }
        let short_spec_step_idx = match short_spec {
            ShortSpecStep::None => None,
            ShortSpecStep::Draft { step_idx, .. } => {
                if t_len != 1 || verify_mode {
                    bail!("ShortSpecStep::Draft requires t_len == 1 and verify_mode == false");
                }
                if step_idx >= INKLING_MAX_SHORT_SPEC_K {
                    bail!(
                        "ShortSpecStep step_idx {step_idx} >= max {INKLING_MAX_SHORT_SPEC_K}"
                    );
                }
                Some(step_idx)
            }
        };

        let use_bf16_act = t_len > 8 && inkling_prefill_bf16_enabled();
        let use_moe_fuse = inkling_moe_fuse_enabled();
        let use_ballot_dedup_env = inkling_simd_ballot_dedup_enabled();
        let swa_half_splitk = inkling_swa_half_splitk_enabled();
        let ora_iq_opt = inkling_ora_iq_opt_enabled();
        state.ensure_scratch(&self.ctx.device, &self.hp, t_len, use_bf16_act)?;
        if verify_mode || short_spec_step_idx.is_some() {
            state.ensure_verify_conv(&self.ctx.device, &self.hp)?;
        }
        let do_dspark_taps =
            capture_dspark_taps && self.dspark.is_some() && state.dspark.is_some();
        if do_dspark_taps {
            let ds_w = self.dspark.as_ref().expect("dspark weights");
            let ds_st = state.dspark.as_mut().expect("dspark state");
            ds_st.ensure_max_t(&self.ctx.device, ds_w, t_len)?;
        }
        let do_dflash2_taps =
            capture_dspark_taps && self.dflash2.is_some() && state.dflash2.is_some();
        if do_dflash2_taps {
            let d2_w = self.dflash2.as_ref().expect("dflash2 weights");
            let d2_st = state.dflash2.as_mut().expect("dflash2 state");
            d2_st.ensure_max_t(&self.ctx.device, d2_w, t_len)?;
        }
        let do_drafter_taps = do_dspark_taps || do_dflash2_taps;

        // 1. Gather BF16 token embeddings via zero-RAM SSD reader + hot cache
        {
            let mut emb_cache = self
                .embed_cache
                .lock()
                .map_err(|_| anyhow!("InklingEmbedCache mutex poisoned"))?;
            let emb_dst = state.scratch.emb_bf16.as_mut_slice::<u16>(t_len * self.hp.hidden);
            emb_cache.gather_bf16(&self.ssd, tokens, emb_dst)?;
        }

        let pos_start = state.seq_pos;
        let hp = &self.hp;
        let h = hp.hidden;
        let act_elem_bytes = if use_bf16_act { 2usize } else { 4usize };
        let tok_act_bytes = t_len * h * act_elem_bytes;
        let sched = hp.execution_schedule();

        // Check if Hybrid GPU || ANE Prefill is eligible for this chunk
        let mut ane_guard = self
            .ane
            .lock()
            .map_err(|_| anyhow!("InklingAnePrefill mutex poisoned"))?;
        let use_ane = !verify_mode
            && short_spec_step_idx.is_none()
            && is_ane_prefill_bucket(t_len)
            && ane_guard.is_some();
        if use_ane {
            if let Some(ane) = ane_guard.as_mut() {
                ane.ensure_bucket(&self.ctx.device, t_len)?;
            }
        }

        // Track block residual stack depth (`n_blocks` in `sc.norm_blocks` and `bank_n_blocks` in `sc.bank_norm_blocks`).
        let mut n_blocks = 0usize;
        let mut prelude_n_blocks = 0usize;
        let mut bank_n_blocks = 0usize;

        let sc = &state.scratch;
        let verify_conv = state.verify_conv.as_ref();
        let ds_state_ref = state.dspark.as_ref();
        let d2_state_ref = state.dflash2.as_ref();

        // Open initial CB (optionally snapshotting all 48 short-conv histories on short_spec step 0!)
        let mut cb = self.ctx.new_command_buffer();
        if matches!(
            short_spec,
            ShortSpecStep::Draft {
                snapshot_conv: true,
                ..
            }
        ) {
            let vc = verify_conv.expect("verify_conv allocated for short_spec");
            let kv_hist_bytes = (hp.l_cache - 1) * hp.kv_dim * 4;
            let h_hist_bytes = (hp.l_cache - 1) * hp.hidden * 4;
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for (slot_idx, slot) in state.slots.iter().enumerate() {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.k_hist.raw(),
                        0,
                        vc.k_raw[slot_idx].raw(),
                        0,
                        kv_hist_bytes,
                    );
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.v_hist.raw(),
                        0,
                        vc.v_raw[slot_idx].raw(),
                        0,
                        kv_hist_bytes,
                    );
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.attn_post_hist.raw(),
                        0,
                        vc.attn_post_raw[slot_idx].raw(),
                        0,
                        h_hist_bytes,
                    );
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.ffn_post_hist.raw(),
                        0,
                        vc.ffn_post_raw[slot_idx].raw(),
                        0,
                        h_hist_bytes,
                    );
                }
            }
            blit.endEncoding();
        }
        let mut enc = MetalContext::new_concurrent_encoder(&cb);
        {
            let norm_p = InkNormParams {
                t: t_len as u32,
                h: h as u32,
                eps: hp.rms_eps,
                pad0: 0,
            };
            let pso = self.ctx.pipeline(if use_bf16_act {
                "ink_rms_norm_bf16_to_bf16"
            } else {
                "ink_rms_norm_bf16_to_f32"
            })?;
            MetalContext::dispatch_1d(
                &enc,
                pso,
                &[
                    (sc.emb_bf16.raw(), 0),
                    (self.tok_norm.buf.raw(), self.tok_norm.inner_offset),
                    (sc.cur.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_p))],
                (t_len, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
        }

        let pso_unit_norm = self.ctx.pipeline(if use_bf16_act {
            "ink_rms_norm_unit_bf16"
        } else {
            "ink_rms_norm_unit_f32"
        })?;
        let pso_conv_bf16 = self.ctx.pipeline("ink_short_conv_bf16")?;
        let pso_conv_bf16_fused_hist = self.ctx.pipeline("ink_short_conv_bf16_fused_hist")?;
        let pso_conv_bf16_to_bf16 = self.ctx.pipeline("ink_short_conv_bf16_to_bf16")?;
        let pso_conv_f32 = self.ctx.pipeline("ink_short_conv_f32")?;
        let pso_hist_bf16 = self.ctx.pipeline("ink_short_conv_update_hist_bf16")?;
        let pso_hist_f32 = self.ctx.pipeline("ink_short_conv_update_hist_f32")?;
        let pso_bf16_to_f32 = self.ctx.pipeline("ink_bf16_to_f32_vec")?;
        let pso_copy_f32 = self.ctx.pipeline("ink_copy_f32_vec")?;
        let pso_q_clip = self.ctx.pipeline("ink_q_clip_bf16_to_f32")?;
        let pso_k_clip = self.ctx.pipeline("ink_k_clip_and_cache")?;
        let pso_v_norm = self.ctx.pipeline("ink_v_norm_and_cache")?;
        let pso_r_clip = self.ctx.pipeline("ink_rel_clip_f32")?;
        let pso_attn_1pass = self.ctx.pipeline("ink_attn_single_pass")?;
        let pso_attn_part = self.ctx.pipeline("ink_attn_splitk_part")?;
        let pso_attn_1pass_q4 = self.ctx.pipeline("ink_attn_single_pass_q4_0")?;
        let pso_attn_part_q4 = self.ctx.pipeline("ink_attn_splitk_part_q4_0")?;
        let pso_attn_1pass_q8 = self.ctx.pipeline("ink_attn_single_pass_q8")?;
        let pso_attn_part_q8 = self.ctx.pipeline("ink_attn_splitk_part_q8")?;
        let pso_attn_red = self.ctx.pipeline("ink_attn_splitk_reduce")?;
        let pso_router_mat = self.ctx.pipeline("ink_f32_gemv_bf16_in")?;
        let pso_router_gemm = self.ctx.pipeline("ink_f32_gemm_bf16_in")?;
        let pso_router_gemm_64 = self.ctx.pipeline("ink_f32_gemm_bf16_in_64x32")?;
        let pso_router_topk = self.ctx.pipeline("ink_moe_router_topk8")?;
        let pso_grp_build = self.ctx.pipeline(if inkling_atomic_moe_groups_enabled() {
            "ink_moe_build_groups_atomic"
        } else {
            "ink_moe_build_groups"
        })?;
        let pso_moe_wsum = self.ctx.pipeline("ink_moe_weighted_sum")?;

        let mut prev_pass = 0usize;
        let mut entered_core = false;

        for (visit_idx, &(slot_idx, phys, pass)) in sched.iter().enumerate() {
            // Handle prelude snapshot & pass transitions (`inkling2-loop.cpp:92-105`)
            if !entered_core && phys == hp.core_start && pass == 0 {
                entered_core = true;
                prelude_n_blocks = n_blocks;
                enc.endEncoding();
                Self::encode_copy_f32(&cb, sc.cur.raw(), 0, sc.prelude.raw(), 0, tok_act_bytes);
                enc = MetalContext::new_concurrent_encoder(&cb);
            } else if pass > prev_pass {
                // Previous pass just finished:
                // `bank = blocks[prelude_n_blocks + 1 .. n_blocks]`
                // `bank_out = cur`
                // `cur = prelude`
                // `blocks = prelude_blocks`
                bank_n_blocks = n_blocks.saturating_sub(prelude_n_blocks + 1);
                enc.endEncoding();
                if bank_n_blocks > 0 {
                    Self::encode_copy_f32(
                        &cb,
                        sc.norm_blocks.raw(),
                        (prelude_n_blocks + 1) * tok_act_bytes,
                        sc.bank_norm_blocks.raw(),
                        0,
                        bank_n_blocks * tok_act_bytes,
                    );
                }
                Self::encode_copy_f32(&cb, sc.cur.raw(), 0, sc.bank_out.raw(), 0, tok_act_bytes);
                Self::encode_copy_f32(&cb, sc.prelude.raw(), 0, sc.cur.raw(), 0, tok_act_bytes);
                enc = MetalContext::new_concurrent_encoder(&cb);
                n_blocks = prelude_n_blocks;
                prev_pass = pass;
            }

            // Capture DSpark / DFlash-2 target hidden tap entering visit `visit_idx` (after loop reset!)
            if do_dspark_taps
                && let (Some(ds_w), Some(ds_st)) = (self.dspark.as_ref(), ds_state_ref)
            {
                for (tap_i, &target_v) in ds_w.tap_ids.iter().enumerate() {
                    if target_v == visit_idx {
                        self.encode_dspark_capture_tap(
                            &enc,
                            sc.cur.raw(),
                            ds_st.taps.raw(),
                            t_len,
                            tap_i,
                            use_bf16_act,
                        )?;
                    }
                }
            }
            if do_dflash2_taps
                && let (Some(d2_w), Some(d2_st)) = (self.dflash2.as_ref(), d2_state_ref)
            {
                for (tap_i, &target_v) in d2_w.tap_ids.iter().enumerate() {
                    if target_v == visit_idx {
                        self.encode_dspark_capture_tap(
                            &enc,
                            sc.cur.raw(),
                            d2_st.taps.raw(),
                            t_len,
                            tap_i,
                            use_bf16_act,
                        )?;
                    }
                }
            }

            let layer = &self.phys_layers[phys];
            let slot = &state.slots[slot_idx];
            let w_raw = layer.slice.buf.raw();
            let is_swa = layer.is_swa;
            let has_loop = pass > 0;
            let loop_w = if has_loop {
                layer.loop_w.as_ref()
            } else {
                None
            };

            // 1. If pass > 0, compute 4 cross-pass messages `[Q, K, V, FFN]` from previous pass bank!
            if let Some(lw) = loop_w {
                self.encode_mix(
                    &enc,
                    sc.bank_norm_blocks.raw(),
                    sc.bank_out.raw(),
                    w_raw,
                    lw.msg_query.off,
                    sc.messages.raw(),
                    bank_n_blocks,
                    4,
                    t_len,
                    use_bf16_act,
                )?;
                MetalContext::barrier_all(&enc);
            }

            // 2. Attention inputs (`inkling2.cpp:369-395`)
            let (q_bf_raw, k_bf_raw, v_bf_raw) = if use_moe_fuse
                && !use_bf16_act
                && is_swa
                && !has_loop
                && let Some(res_q) = layer.attn_res_query
            {
                // Fused `attn_res_mix` + `attn_norm` -> BF16 (saves 1 dispatch + 1 barrier + `sc.mixed` DRAM!)
                let nw = layer.attn_norm.expect("SWA attn_norm");
                self.encode_mix_rms_norm_f32_to_bf16(
                    &enc,
                    sc.norm_blocks.raw(),
                    sc.cur.raw(),
                    w_raw,
                    res_q.off,
                    w_raw,
                    nw.off,
                    sc.inp_q_bf16.raw(),
                    n_blocks,
                    t_len,
                )?;
                MetalContext::barrier_all(&enc);
                (sc.inp_q_bf16.raw(), sc.inp_q_bf16.raw(), sc.inp_q_bf16.raw())
            } else {
                let mut q_src_raw = sc.cur.raw();
                let mut q_src_off = 0usize;
                let mut k_src_raw = sc.cur.raw();
                let mut k_src_off = 0usize;
                let mut v_src_raw = sc.cur.raw();
                let mut v_src_off = 0usize;

                if let Some(res_q) = layer.attn_res_query {
                    let n_q = if is_swa { 1 } else { 3 };
                    self.encode_mix(
                        &enc,
                        sc.norm_blocks.raw(),
                        sc.cur.raw(),
                        w_raw,
                        res_q.off,
                        sc.mixed.raw(),
                        n_blocks,
                        n_q,
                        t_len,
                        use_bf16_act,
                    )?;
                    MetalContext::barrier_all(&enc);
                    q_src_raw = sc.mixed.raw();
                    q_src_off = 0;
                    if is_swa {
                        k_src_raw = sc.mixed.raw();
                        k_src_off = 0;
                        v_src_raw = sc.mixed.raw();
                        v_src_off = 0;
                    } else {
                        k_src_raw = sc.mixed.raw();
                        k_src_off = tok_act_bytes;
                        v_src_raw = sc.mixed.raw();
                        v_src_off = 2 * tok_act_bytes;
                    }
                }

                if let Some(lw) = loop_w {
                    self.encode_loop_control_qkv_parallel(
                        &enc,
                        sc,
                        w_raw,
                        lw,
                        [
                            (q_src_raw, q_src_off),
                            (k_src_raw, k_src_off),
                            (v_src_raw, v_src_off),
                        ],
                        is_swa,
                        t_len,
                        use_bf16_act,
                    )?;
                    q_src_raw = sc.inp_qkv_f32.raw();
                    q_src_off = 0;
                    k_src_raw = sc.inp_qkv_f32.raw();
                    k_src_off = tok_act_bytes;
                    v_src_raw = sc.inp_qkv_f32.raw();
                    v_src_off = 2 * tok_act_bytes;
                }

                // RMSNorm -> BF16 inputs for Q/K/V projections
                let res = if is_swa && has_loop {
                    let nw = layer.attn_norm.expect("SWA attn_norm");
                    self.encode_rms_norm_act_to_bf16(&enc, q_src_raw, q_src_off, w_raw, nw.off, sc.inp_q_bf16.raw(), t_len, use_bf16_act)?;
                    self.encode_rms_norm_act_to_bf16(&enc, k_src_raw, k_src_off, w_raw, nw.off, sc.inp_k_bf16.raw(), t_len, use_bf16_act)?;
                    self.encode_rms_norm_act_to_bf16(&enc, v_src_raw, v_src_off, w_raw, nw.off, sc.inp_v_bf16.raw(), t_len, use_bf16_act)?;
                    (sc.inp_q_bf16.raw(), sc.inp_k_bf16.raw(), sc.inp_v_bf16.raw())
                } else if is_swa {
                    let nw = layer.attn_norm.expect("SWA attn_norm");
                    self.encode_rms_norm_act_to_bf16(&enc, q_src_raw, q_src_off, w_raw, nw.off, sc.inp_q_bf16.raw(), t_len, use_bf16_act)?;
                    (sc.inp_q_bf16.raw(), sc.inp_q_bf16.raw(), sc.inp_q_bf16.raw())
                } else {
                    let nq = layer.attn_q_inp_norm.expect("full attn_q_inp_norm");
                    let nk = layer.attn_k_inp_norm.expect("full attn_k_inp_norm");
                    let nv = layer.attn_v_inp_norm.expect("full attn_v_inp_norm");
                    self.encode_rms_norm_act_to_bf16(&enc, q_src_raw, q_src_off, w_raw, nq.off, sc.inp_q_bf16.raw(), t_len, use_bf16_act)?;
                    self.encode_rms_norm_act_to_bf16(&enc, k_src_raw, k_src_off, w_raw, nk.off, sc.inp_k_bf16.raw(), t_len, use_bf16_act)?;
                    self.encode_rms_norm_act_to_bf16(&enc, v_src_raw, v_src_off, w_raw, nv.off, sc.inp_v_bf16.raw(), t_len, use_bf16_act)?;
                    (sc.inp_q_bf16.raw(), sc.inp_k_bf16.raw(), sc.inp_v_bf16.raw())
                };
                MetalContext::barrier_all(&enc);
                res
            };

            // 3. Q, K, V, R, Sink, Dynamic Conv Taps + Attn Gate (with Hybrid GPU || ANE 3x-reuse option!)
            let can_ane_gate = use_ane
                && AneBridgePipelines::supports_ggml_type(layer.attn_gate.dtype);

            let (gate_raw_buf, gate_is_fp16): (&ProtocolObject<dyn MTLBuffer>, u32) = if can_ane_gate {
                let ane = ane_guard.as_mut().expect("ANE prefill active");
                let is_mid = phys >= hp.core_start && phys < hp.core_end;
                let mid_idx = phys.saturating_sub(hp.core_start);
                let ane_sc = ane.scratch.as_mut().expect("ANE scratch allocated");

                // Stage A (in current CB): slice X_q BF16 -> FP16, and dequantize `attn_gate`
                // ONLY if prelude/tail OR first pass (pass == 0) of middle layer!
                // On passes 1 & 2 of middle layers: ZERO GPU DEQUANT (3x weight reuse)!
                ane.bridge.encode_bf16_to_fp16_tile(
                    &enc,
                    &sc.inp_q_bf16,
                    0,
                    ane_sc.x_gate.mtl_buf(),
                    t_len,
                    h,
                    0,
                    h,
                );
                let need_dequant = !is_mid || !ane_sc.loop_populated[mid_idx];
                if need_dequant {
                    let dst_w = if is_mid {
                        ane_sc.loop_w_gate[mid_idx].mtl_buf()
                    } else {
                        ane_sc.w_scratch.mtl_buf()
                    };
                    ane.bridge.encode_dequant_ggml_tile(
                        &enc,
                        layer.attn_gate.dtype,
                        &layer.slice.buf,
                        layer.attn_gate.off,
                        Some(&self.iq_tables),
                        dst_w,
                        hp.q_dim,
                        h,
                        0,
                        0,
                        hp.q_dim,
                        h,
                    )?;
                    if is_mid {
                        ane_sc.loop_populated[mid_idx] = true;
                    }
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal CB failed in Inkling ANE gate prep (slot {slot_idx}): {}",
                        err.localizedDescription()
                    );
                }

                // Stage B: CONCURRENTLY execute ANE `attn_gate` while Metal GPU executes
                // `attn_q`, `attn_k`, `attn_v`, `attn_rel`, `attn_sink_proj`, `k/v_conv_proj`,
                // `k/v_conv`, `q/k/r clip`, and `v_norm`!
                let prog = ane.programs.get(&t_len).expect("ANE program compiled");
                let req = if is_mid {
                    &ane_sc.req_loop[mid_idx]
                } else {
                    &ane_sc.req_scratch
                };

                std::thread::scope(|s| -> Result<()> {
                    let ane_handle = s.spawn(|| prog.eval(req));

                    let cb_gpu = self.ctx.new_command_buffer();
                    let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
                    self.encode_qkv_r_sink_conv_clip(
                        &enc_gpu,
                        sc,
                        slot,
                        verify_conv,
                        slot_idx,
                        layer,
                        q_bf_raw,
                        k_bf_raw,
                        v_bf_raw,
                        t_len,
                        pos_start,
                        false, // skip GPU attn_gate — ANE computes it concurrently!
                        verify_mode,
                        None,
                        pso_conv_bf16,
                        pso_hist_bf16,
                        pso_bf16_to_f32,
                        pso_q_clip,
                        pso_k_clip,
                        pso_v_norm,
                        pso_r_clip,
                    )?;
                    enc_gpu.endEncoding();
                    cb_gpu.commit();
                    crate::metal::wait_command_buffer(&cb_gpu);
                    if let Some(err) = cb_gpu.error() {
                        bail!(
                            "Metal CB failed in Inkling GPU||ANE QKVR (slot {slot_idx}): {}",
                            err.localizedDescription()
                        );
                    }

                    ane_handle
                        .join()
                        .map_err(|_| anyhow!("ANE attn_gate thread panicked (slot {slot_idx})"))?
                        .with_context(|| format!("ANE attn_gate eval failed (slot {slot_idx})"))
                })?;

                // Stage C: Open fresh CB for Attention (reading ANE's zero-copy FP16 y_gate!) -> MoE
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
                (ane_sc.y_gate.mtl_buf().raw(), 1u32)
            } else {
                self.encode_qkv_r_sink_conv_clip(
                    &enc,
                    sc,
                    slot,
                    verify_conv,
                    slot_idx,
                    layer,
                    q_bf_raw,
                    k_bf_raw,
                    v_bf_raw,
                    t_len,
                    pos_start,
                    true, // compute GPU attn_gate
                    verify_mode,
                    short_spec_step_idx,
                    pso_conv_bf16,
                    pso_hist_bf16,
                    pso_bf16_to_f32,
                    pso_q_clip,
                    pso_k_clip,
                    pso_v_norm,
                    pso_r_clip,
                )?;
                (sc.gate_bf16.raw(), 0u32)
            };

            // 4. NoPE GQA Relative-Position Bias + Sink Attention + Fused Sigmoid Gate -> sc.attn_gated_bf16
            let eff_keys = if is_swa {
                (pos_start + t_len).min(hp.swa_window)
            } else {
                pos_start + t_len
            };
            let n_splits = inkling_compute_attn_splits(t_len, eff_keys, is_swa, swa_half_splitk);
            let attn_p = InkAttnParams {
                t: t_len as u32,
                n_head: hp.n_head as u32,
                n_head_kv: hp.n_head_kv as u32,
                head_dim: hp.head_dim as u32,
                pos_start: pos_start as u32,
                k_cap: slot.k_cap as u32,
                is_swa: u32::from(is_swa),
                swa_window: hp.swa_window as u32,
                rel_len: hp.rel_len as u32,
                rel_extent: hp.rel_extent as u32,
                n_splits: n_splits as u32,
                scale: 1.0f32 / (hp.head_dim as f32).sqrt(),
                gate_is_fp16,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            if n_splits == 1 {
                let gqa_ratio = hp.n_head / hp.n_head_kv;
                match (slot.kv_mode, is_swa) {
                    (InklingKvQuantMode::Q4Hybrid, true) => {
                        let k_sc = slot.k_scales.as_ref().expect("SWA Q8 k_scales");
                        let v_sc = slot.v_scales.as_ref().expect("SWA Q8 v_scales");
                        MetalContext::dispatch_2d(
                            &enc,
                            pso_attn_1pass_q8,
                            &[
                                (sc.q_f32.raw(), 0),
                                (slot.k_cache.raw(), 0),
                                (slot.v_cache.raw(), 0),
                                (k_sc.raw(), 0),
                                (v_sc.raw(), 0),
                                (sc.r_f32.raw(), 0),
                                (w_raw, layer.attn_rel_bias.off),
                                (sc.sinks_f32.raw(), 0),
                                (gate_raw_buf, 0),
                                (sc.attn_gated_bf16.raw(), 0),
                            ],
                            &[(10, bytemuck::bytes_of(&attn_p))],
                            (hp.n_head_kv, t_len, 1),
                            (32, gqa_ratio, 1),
                        );
                    }
                    (InklingKvQuantMode::Q4Hybrid, false) => {
                        MetalContext::dispatch_2d(
                            &enc,
                            pso_attn_1pass_q4,
                            &[
                                (sc.q_f32.raw(), 0),
                                (slot.k_cache.raw(), 0),
                                (slot.v_cache.raw(), 0),
                                (sc.r_f32.raw(), 0),
                                (w_raw, layer.attn_rel_bias.off),
                                (sc.sinks_f32.raw(), 0),
                                (gate_raw_buf, 0),
                                (sc.attn_gated_bf16.raw(), 0),
                            ],
                            &[(8, bytemuck::bytes_of(&attn_p))],
                            (hp.n_head_kv, t_len, 1),
                            (32, gqa_ratio, 1),
                        );
                    }
                    (InklingKvQuantMode::Fp16, _) => {
                        MetalContext::dispatch_2d(
                            &enc,
                            pso_attn_1pass,
                            &[
                                (sc.q_f32.raw(), 0),
                                (slot.k_cache.raw(), 0),
                                (slot.v_cache.raw(), 0),
                                (sc.r_f32.raw(), 0),
                                (w_raw, layer.attn_rel_bias.off),
                                (sc.sinks_f32.raw(), 0),
                                (gate_raw_buf, 0),
                                (sc.attn_gated_bf16.raw(), 0),
                            ],
                            &[(8, bytemuck::bytes_of(&attn_p))],
                            (hp.n_head_kv, t_len, 1),
                            (32, gqa_ratio, 1),
                        );
                    }
                }
            } else {
                let gqa_ratio = hp.n_head / hp.n_head_kv;
                let max_t_tile = (12 / gqa_ratio.max(1)).clamp(1, 4);
                let t_tile = t_len.min(max_t_tile);
                match (slot.kv_mode, is_swa) {
                    (InklingKvQuantMode::Q4Hybrid, true) => {
                        let k_sc = slot.k_scales.as_ref().expect("SWA Q8 k_scales");
                        let v_sc = slot.v_scales.as_ref().expect("SWA Q8 v_scales");
                        MetalContext::dispatch_3d(
                            &enc,
                            pso_attn_part_q8,
                            &[
                                (sc.q_f32.raw(), 0),
                                (slot.k_cache.raw(), 0),
                                (slot.v_cache.raw(), 0),
                                (k_sc.raw(), 0),
                                (v_sc.raw(), 0),
                                (sc.r_f32.raw(), 0),
                                (w_raw, layer.attn_rel_bias.off),
                                (sc.sinks_f32.raw(), 0),
                                (sc.part_o.raw(), 0),
                                (sc.part_ml.raw(), 0),
                            ],
                            &[(10, bytemuck::bytes_of(&attn_p))],
                            (hp.n_head_kv, n_splits, t_len.div_ceil(t_tile)),
                            (32, gqa_ratio, t_tile),
                        );
                    }
                    (InklingKvQuantMode::Q4Hybrid, false) => {
                        MetalContext::dispatch_3d(
                            &enc,
                            pso_attn_part_q4,
                            &[
                                (sc.q_f32.raw(), 0),
                                (slot.k_cache.raw(), 0),
                                (slot.v_cache.raw(), 0),
                                (sc.r_f32.raw(), 0),
                                (w_raw, layer.attn_rel_bias.off),
                                (sc.sinks_f32.raw(), 0),
                                (sc.part_o.raw(), 0),
                                (sc.part_ml.raw(), 0),
                            ],
                            &[(8, bytemuck::bytes_of(&attn_p))],
                            (hp.n_head_kv, n_splits, t_len.div_ceil(t_tile)),
                            (32, gqa_ratio, t_tile),
                        );
                    }
                    (InklingKvQuantMode::Fp16, _) => {
                        MetalContext::dispatch_3d(
                            &enc,
                            pso_attn_part,
                            &[
                                (sc.q_f32.raw(), 0),
                                (slot.k_cache.raw(), 0),
                                (slot.v_cache.raw(), 0),
                                (sc.r_f32.raw(), 0),
                                (w_raw, layer.attn_rel_bias.off),
                                (sc.sinks_f32.raw(), 0),
                                (sc.part_o.raw(), 0),
                                (sc.part_ml.raw(), 0),
                            ],
                            &[(8, bytemuck::bytes_of(&attn_p))],
                            (hp.n_head_kv, n_splits, t_len.div_ceil(t_tile)),
                            (32, gqa_ratio, t_tile),
                        );
                    }
                }
                MetalContext::barrier_all(&enc);
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_red,
                    &[
                        (sc.part_o.raw(), 0),
                        (sc.part_ml.raw(), 0),
                        (gate_raw_buf, 0),
                        (sc.attn_gated_bf16.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&attn_p))],
                    (hp.n_head, t_len, 1),
                    (32, 1, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            // 5. Output projection `attn_output` -> `attn_post_conv` + block residual update (`inkling2.cpp:452-466`)
            self.encode_quant_proj_split(
                &enc,
                sc.attn_gated_bf16.raw(),
                0,
                w_raw,
                layer.attn_output,
                layer.split_q8.get(&layer.attn_output.off),
                sc.attn_o_bf16.raw(),
                0,
                h,
                hp.q_dim,
                t_len,
            )?;
            MetalContext::barrier_all(&enc);

            let is_block_start = phys % hp.attn_res_block_size == 0;
            if is_block_start {
                // Push normalized `inpSA` (= `sc.cur`) onto `sc.norm_blocks[n_blocks]` BEFORE replacing `cur`!
                let norm_p = InkNormParams {
                    t: t_len as u32,
                    h: h as u32,
                    eps: 1e-6,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_unit_norm,
                    &[
                        (sc.cur.raw(), 0),
                        (sc.norm_blocks.raw(), n_blocks * tok_act_bytes),
                    ],
                    &[(2, bytemuck::bytes_of(&norm_p))],
                    (t_len, 1, 1),
                    (256, 1, 1),
                );
                n_blocks += 1;
            }

            // `attn_post_conv`: if `!is_block_start`, fuse `+ inpSA` (`sc.cur`) into `sc.ffn_inp`!
            // If `is_block_start`, write directly to `sc.ffn_inp` with `add_res = 0`!
            let post_p = InkShortConvParams {
                t: t_len as u32,
                c: h as u32,
                head_dim: hp.head_dim as u32,
                has_dynamic: 0,
                inv_sqrt_n: 1.0f32 / ((hp.l_cache + 1) as f32).sqrt(),
                add_res: u32::from(!is_block_start),
                pad0: 0,
                pad1: 0,
            };
            let fuse_attn_post_hist =
                use_moe_fuse && t_len == 1 && !verify_mode && short_spec_step_idx.is_none() && !use_bf16_act;
            if fuse_attn_post_hist {
                MetalContext::dispatch_1d(
                    &enc,
                    pso_conv_bf16_fused_hist,
                    &[
                        (sc.attn_o_bf16.raw(), 0),
                        (w_raw, layer.attn_post_conv.off),
                        (sc.k_dyn_f32.raw(), 0), // unused when has_dynamic==0
                        (slot.attn_post_hist.raw(), 0),
                        (sc.cur.raw(), 0),
                        (sc.ffn_inp.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&post_p))],
                    (h.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(&enc);
            } else {
                if use_bf16_act {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_conv_bf16_to_bf16,
                        &[
                            (sc.attn_o_bf16.raw(), 0),
                            (w_raw, layer.attn_post_conv.off),
                            (slot.attn_post_hist.raw(), 0),
                            (sc.cur.raw(), 0),
                            (sc.ffn_inp.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&post_p))],
                        (h.div_ceil(32), t_len.div_ceil(4), 1),
                        (32, 4, 1),
                    );
                } else {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_conv_bf16,
                        &[
                            (sc.attn_o_bf16.raw(), 0),
                            (w_raw, layer.attn_post_conv.off),
                            (sc.k_dyn_f32.raw(), 0), // unused when has_dynamic==0
                            (slot.attn_post_hist.raw(), 0),
                            (sc.cur.raw(), 0),
                            (sc.ffn_inp.raw(), 0),
                        ],
                        &[(6, bytemuck::bytes_of(&post_p))],
                        (h.div_ceil(32), t_len.div_ceil(4), 1),
                        (32, 4, 1),
                    );
                }
                MetalContext::barrier_all(&enc);

                if verify_mode {
                    let vc = verify_conv.expect("verify_conv allocated");
                    let n_el = (t_len * h) as u32;
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_bf16_to_f32,
                        &[(sc.attn_o_bf16.raw(), 0), (vc.attn_post_raw[slot_idx].raw(), 0)],
                        &[(2, bytemuck::bytes_of(&n_el))],
                        ((n_el as usize).div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                } else {
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_hist_bf16,
                        &[(sc.attn_o_bf16.raw(), 0), (slot.attn_post_hist.raw(), 0)],
                        &[(2, bytemuck::bytes_of(&post_p))],
                        (h.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                    if let Some(s_idx) = short_spec_step_idx {
                        let vc = verify_conv.expect("verify_conv allocated for short_spec");
                        let n_el = h as u32;
                        let dst_off = ((hp.l_cache - 1) + s_idx) * h * 4;
                        MetalContext::dispatch_1d(
                            &enc,
                            pso_bf16_to_f32,
                            &[(sc.attn_o_bf16.raw(), 0), (vc.attn_post_raw[slot_idx].raw(), dst_off)],
                            &[(2, bytemuck::bytes_of(&n_el))],
                            (h.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        );
                    }
                }
                MetalContext::barrier_all(&enc);
            }

            // 6. MoE FFN (`inkling2.cpp:470-496`)
            if use_moe_fuse && !use_bf16_act && loop_w.is_none() {
                // Fused `attn_res_mix` + `ffn_norm` -> `ffn_norm_bf16` (saves 1 dispatch + 1 barrier!)
                self.encode_mix_rms_norm_f32_to_bf16(
                    &enc,
                    sc.norm_blocks.raw(),
                    sc.ffn_inp.raw(),
                    w_raw,
                    layer.ffn_res_query.off,
                    w_raw,
                    layer.ffn_norm.off,
                    sc.ffn_norm_bf16.raw(),
                    n_blocks,
                    t_len,
                )?;
                MetalContext::barrier_all(&enc);
            } else {
                self.encode_mix(
                    &enc,
                    sc.norm_blocks.raw(),
                    sc.ffn_inp.raw(),
                    w_raw,
                    layer.ffn_res_query.off,
                    sc.mixed.raw(),
                    n_blocks,
                    1,
                    t_len,
                    use_bf16_act,
                )?;
                MetalContext::barrier_all(&enc);

                let ffn_ctrl_raw = if let Some(lw) = loop_w {
                    self.encode_loop_control(
                        &enc,
                        sc,
                        w_raw,
                        lw,
                        3,
                        sc.mixed.raw(),
                        0,
                        3 * tok_act_bytes,
                        sc.inp_qkv_f32.raw(),
                        t_len,
                        use_bf16_act,
                    )?;
                    sc.inp_qkv_f32.raw()
                } else {
                    sc.mixed.raw()
                };

                self.encode_rms_norm_act_to_bf16(
                    &enc,
                    ffn_ctrl_raw,
                    0,
                    w_raw,
                    layer.ffn_norm.off,
                    sc.ffn_norm_bf16.raw(),
                    t_len,
                    use_bf16_act,
                )?;
                MetalContext::barrier_all(&enc);
            }

            // 6a. Router matmul (`ffn_gate_inp`) + top-8 selection (`sigmoid` + `exp_probs_b` + norm + scale=8.0)
            let rmat_p = InkMatParams {
                m: hp.n_expert as u32,
                k: h as u32,
                t: t_len as u32,
                pad0: 0,
            };
            if t_len >= INKLING_MMA_64X32_THRESHOLD {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_router_gemm_64,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_inp.off),
                        (sc.router_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rmat_p))],
                    (hp.n_expert.div_ceil(32), t_len.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else if t_len >= 8 {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_router_gemm,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_inp.off),
                        (sc.router_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rmat_p))],
                    (hp.n_expert.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            } else {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_router_mat,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_inp.off),
                        (sc.router_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rmat_p))],
                    (hp.n_expert.div_ceil(4), t_len, 1),
                    (64, 1, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            let (bias_off, has_bias) = match layer.exp_probs_b {
                Some(b) => (b.off, 1u32),
                None => (layer.ffn_norm.off, 0u32), // dummy valid offset when has_bias==0
            };
            let rtop_p = InkRouterParams {
                t: t_len as u32,
                n_expert: hp.n_expert as u32,
                k_used: hp.n_expert_used as u32,
                weight_scale: hp.expert_weights_scale,
                norm_eps: hp.expert_weights_norm_eps,
                has_bias,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_router_topk,
                &[
                    (sc.router_logits.raw(), 0),
                    (w_raw, bias_off),
                    (sc.topk_ids.raw(), 0),
                    (sc.topk_w.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&rtop_p))],
                (t_len, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 6b. MoE `ffn_gate_up_exps` (fused SiTU) + `ffn_down_exps`
            let gu_prefix = moe_gu_prefix_opt(layer.ffn_gate_up_exps.dtype, ora_iq_opt)?;
            let dn_prefix = moe_down_prefix_opt(layer.ffn_down_exps.dtype, ora_iq_opt)
                .with_context(|| format!("Unsupported MoE down dtype in blk.{phys}"))?;

            let gu_p = InkMoeParams {
                t: t_len as u32,
                k: h as u32,
                n_out: hp.n_ff_exp as u32,
                k_used: hp.n_expert_used as u32,
                n_expert: hp.n_expert as u32,
                situ_beta: hp.situ_beta,
                situ_lb: hp.situ_linear_beta,
                act_bf16: u32::from(use_bf16_act),
            };
            let dn_p = InkMoeParams {
                t: t_len as u32,
                k: hp.n_ff_exp as u32,
                n_out: h as u32,
                k_used: hp.n_expert_used as u32,
                n_expert: hp.n_expert as u32,
                situ_beta: hp.situ_beta,
                situ_lb: hp.situ_linear_beta,
                act_bf16: u32::from(use_bf16_act),
            };

            let use_ballot_dedup = use_ballot_dedup_env
                && t_len <= INKLING_MAX_VERIFY_T
                && inkling_should_use_simd_ballot_dedup(t_len, hp.n_expert_used, hp.n_expert);
            let mut ffn_post_already_fused = false;

            if use_ballot_dedup {
                // Apple7 zero-barrier 128-slot `uint64_t` SIMD-ballot MoE expert dedup (`T = 8..16`):
                let total_slots = t_len * hp.n_expert_used;
                let pso_gu = self
                    .ctx
                    .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_dedup"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_gu,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_up_exps.off),
                        (self.iq_tables.raw(), 0),
                        (sc.topk_ids.raw(), 0),
                        (sc.moe_h.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&gu_p))],
                    (hp.n_ff_exp.div_ceil(8), total_slots, 1),
                    (64, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                let pso_dn = self
                    .ctx
                    .pipeline(&format!("ink_moe_down_{dn_prefix}_dedup"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_dn,
                    &[
                        (sc.moe_h.raw(), 0),
                        (w_raw, layer.ffn_down_exps.off),
                        (sc.topk_ids.raw(), 0),
                        (sc.moe_y_slot.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(8), total_slots, 1),
                    (64, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                MetalContext::dispatch_2d(
                    &enc,
                    pso_moe_wsum,
                    &[
                        (sc.moe_y_slot.raw(), 0),
                        (sc.topk_w.raw(), 0),
                        (sc.moe_out.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(32), t_len.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::barrier_all(&enc);
            } else if t_len >= 16 {
                // Prefill Grouped Batched MoE MMA GEMM:
                // Dual `BM=64, BN=32` (`cnt >= 48`) + `32x32` fallback (`rem < 48`), concurrent!
                let total_slots = t_len * hp.n_expert_used;
                let max_tiles_32 = hp.n_expert + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
                let max_tiles_64 = total_slots / INKLING_MMA_64X32_THRESHOLD;
                let grp_p = InkGroupBuildParams {
                    total_slots: total_slots as u32,
                    n_expert: hp.n_expert as u32,
                    tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
                    k_used: hp.n_expert_used as u32,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_grp_build,
                    &[
                        (sc.topk_ids.raw(), 0),
                        (sc.grp_sorted_slots.raw(), 0),
                        (sc.grp_sorted_toks.raw(), 0),
                        (sc.grp_tile_expert.raw(), 0),
                        (sc.grp_tile_start.raw(), 0),
                        (sc.grp_tile_count.raw(), 0),
                        (sc.grp_meta.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                let gu_bufs = [
                    (sc.ffn_norm_bf16.raw(), 0),
                    (w_raw, layer.ffn_gate_up_exps.off),
                    (self.iq_tables.raw(), 0),
                    (sc.grp_sorted_slots.raw(), 0),
                    (sc.grp_sorted_toks.raw(), 0),
                    (sc.grp_tile_expert.raw(), 0),
                    (sc.grp_tile_start.raw(), 0),
                    (sc.grp_tile_count.raw(), 0),
                    (sc.grp_meta.raw(), 0),
                    (sc.moe_h.raw(), 0),
                ];
                let pso_gu = self
                    .ctx
                    .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_grouped"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_gu,
                    &gu_bufs,
                    &[(10, bytemuck::bytes_of(&gu_p))],
                    (hp.n_ff_exp.div_ceil(16), max_tiles_32, 1),
                    (128, 1, 1),
                );
                if max_tiles_64 > 0 {
                    let pso_gu_64 = self
                        .ctx
                        .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_grouped_64x32"))?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_gu_64,
                        &gu_bufs,
                        &[(10, bytemuck::bytes_of(&gu_p))],
                        (hp.n_ff_exp.div_ceil(16), max_tiles_64, 1),
                        (128, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);

                let dn_bufs = [
                    (sc.moe_h.raw(), 0),
                    (w_raw, layer.ffn_down_exps.off),
                    (sc.grp_sorted_slots.raw(), 0),
                    (sc.grp_tile_expert.raw(), 0),
                    (sc.grp_tile_start.raw(), 0),
                    (sc.grp_tile_count.raw(), 0),
                    (sc.grp_meta.raw(), 0),
                    (sc.moe_y_slot.raw(), 0),
                ];
                let pso_dn = self
                    .ctx
                    .pipeline(&format!("ink_moe_down_{dn_prefix}_grouped"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_dn,
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(32), max_tiles_32, 1),
                    (128, 1, 1),
                );
                if max_tiles_64 > 0 {
                    let pso_dn_64 = self
                        .ctx
                        .pipeline(&format!("ink_moe_down_{dn_prefix}_grouped_64x32"))?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_dn_64,
                        &dn_bufs,
                        &[(8, bytemuck::bytes_of(&dn_p))],
                        (h.div_ceil(32), max_tiles_64, 1),
                        (128, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);

                MetalContext::dispatch_2d(
                    &enc,
                    pso_moe_wsum,
                    &[
                        (sc.moe_y_slot.raw(), 0),
                        (sc.topk_w.raw(), 0),
                        (sc.moe_out.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(32), t_len.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::barrier_all(&enc);
            } else {
                // Decode / Small-batch (`T = 1..15`)
                let pso_gu = self
                    .ctx
                    .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_decode"))?;
                MetalContext::dispatch_3d(
                    &enc,
                    pso_gu,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_up_exps.off),
                        (self.iq_tables.raw(), 0),
                        (sc.topk_ids.raw(), 0),
                        (sc.moe_h.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&gu_p))],
                    (hp.n_ff_exp.div_ceil(8), hp.n_expert_used, t_len),
                    (64, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                if use_moe_fuse
                    && t_len == 1
                    && !verify_mode
                    && short_spec_step_idx.is_none()
                    && !use_bf16_act
                {
                    // Fused MoE down + `ffn_post_conv` + `ffn_post_hist` + residual add -> `sc.cur`!
                    // Eliminates 2 dispatches + 2 barriers + `moe_out` DRAM round-trip per slot.
                    let fp = InkMoeFusedPostParams {
                        t: 1,
                        k: hp.n_ff_exp as u32,
                        n_out: h as u32,
                        k_used: hp.n_expert_used as u32,
                        n_expert: hp.n_expert as u32,
                        inv_sqrt_n: 1.0f32 / ((hp.l_cache + 1) as f32).sqrt(),
                        add_res: 1,
                        pad0: 0,
                    };
                    let pso_dn_f = self
                        .ctx
                        .pipeline(&format!("ink_moe_down_{dn_prefix}_decode_fused_postconv"))?;
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_dn_f,
                        &[
                            (sc.moe_h.raw(), 0),
                            (w_raw, layer.ffn_down_exps.off),
                            (sc.topk_ids.raw(), 0),
                            (sc.topk_w.raw(), 0),
                            (w_raw, layer.ffn_post_conv.off),
                            (slot.ffn_post_hist.raw(), 0),
                            (sc.ffn_inp.raw(), 0),
                            (sc.cur.raw(), 0),
                        ],
                        &[(8, bytemuck::bytes_of(&fp))],
                        (h.div_ceil(8), 1, 1),
                        (64, 1, 1),
                    );
                    MetalContext::barrier_all(&enc);
                    ffn_post_already_fused = true;
                } else {
                    let pso_dn = self
                        .ctx
                        .pipeline(&format!("ink_moe_down_{dn_prefix}_decode"))?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_dn,
                        &[
                            (sc.moe_h.raw(), 0),
                            (w_raw, layer.ffn_down_exps.off),
                            (sc.topk_ids.raw(), 0),
                            (sc.topk_w.raw(), 0),
                            (sc.moe_out.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&dn_p))],
                        (h.div_ceil(8), t_len, 1),
                        (64, 1, 1),
                    );
                    MetalContext::barrier_all(&enc);
                }
            }

            // 6c. `ffn_post_conv` + fused residual add `ffn_inp + ffn_out` -> `sc.cur`
            if !ffn_post_already_fused {
                let fpost_p = InkShortConvParams {
                    t: t_len as u32,
                    c: h as u32,
                    head_dim: hp.head_dim as u32,
                    has_dynamic: 0,
                    inv_sqrt_n: 1.0f32 / ((hp.l_cache + 1) as f32).sqrt(),
                    add_res: 1,
                    pad0: 0,
                    pad1: 0,
                };
                MetalContext::dispatch_2d(
                    &enc,
                    if use_bf16_act {
                        pso_conv_bf16_to_bf16
                    } else {
                        pso_conv_f32
                    },
                    &[
                        (sc.moe_out.raw(), 0),
                        (w_raw, layer.ffn_post_conv.off),
                        (slot.ffn_post_hist.raw(), 0),
                        (sc.ffn_inp.raw(), 0),
                        (sc.cur.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&fpost_p))],
                    (h.div_ceil(32), t_len.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::barrier_all(&enc);

                if verify_mode {
                    let vc = verify_conv.expect("verify_conv allocated");
                    if use_bf16_act {
                        let n_el = (t_len * h) as u32;
                        MetalContext::dispatch_1d(
                            &enc,
                            pso_bf16_to_f32,
                            &[(sc.moe_out.raw(), 0), (vc.ffn_post_raw[slot_idx].raw(), 0)],
                            &[(2, bytemuck::bytes_of(&n_el))],
                            ((n_el as usize).div_ceil(256), 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::barrier_all(&enc);
                    } else {
                        enc.endEncoding();
                        Self::encode_copy_f32(
                            &cb,
                            sc.moe_out.raw(),
                            0,
                            vc.ffn_post_raw[slot_idx].raw(),
                            0,
                            tok_act_bytes,
                        );
                        enc = MetalContext::new_concurrent_encoder(&cb);
                    }
                } else {
                    MetalContext::dispatch_1d(
                        &enc,
                        if use_bf16_act {
                            pso_hist_bf16
                        } else {
                            pso_hist_f32
                        },
                        &[(sc.moe_out.raw(), 0), (slot.ffn_post_hist.raw(), 0)],
                        &[(2, bytemuck::bytes_of(&fpost_p))],
                        (h.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                    if let Some(s_idx) = short_spec_step_idx {
                        let vc = verify_conv.expect("verify_conv allocated for short_spec");
                        let n_el = h as u32;
                        let dst_off = ((hp.l_cache - 1) + s_idx) * h * 4;
                        MetalContext::dispatch_1d(
                            &enc,
                            pso_copy_f32,
                            &[(sc.moe_out.raw(), 0), (vc.ffn_post_raw[slot_idx].raw(), dst_off)],
                            &[(2, bytemuck::bytes_of(&n_el))],
                            (h.div_ceil(256), 1, 1),
                            (256, 1, 1),
                        );
                    }
                    MetalContext::barrier_all(&enc);
                }
            }

            // Periodic CB split during non-ANE long prefills to keep macOS GPU watchdog happy
            if !use_ane && t_len >= 128 && (visit_idx + 1) % 8 == 0 && visit_idx + 1 < sched.len() {
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal CB failed during Inkling prefill (slot {slot_idx}): {}",
                        err.localizedDescription()
                    );
                }
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }
        }

        // 7. Final Output Mix + Norm + Optional DSpark/DFlash-2 Tap 48 & Commit + Softcapped LM Head
        let mut argmax_computed = false;
        if compute_logits > 0 || do_drafter_taps {
            match short_spec {
                ShortSpecStep::Draft {
                    step_idx,
                    run_shortlist,
                    verify_batch_m,
                    ..
                } => {
                    self.encode_mix(
                        &enc,
                        sc.norm_blocks.raw(),
                        sc.cur.raw(),
                        self.output_res_query.buf.raw(),
                        self.output_res_query.inner_offset,
                        sc.mixed.raw(),
                        n_blocks,
                        1,
                        t_len,
                        use_bf16_act,
                    )?;
                    MetalContext::barrier_all(&enc);

                    let h_off = step_idx * h * 2;
                    self.encode_rms_norm_act_to_bf16_off(
                        &enc,
                        sc.mixed.raw(),
                        0,
                        self.output_norm.buf.raw(),
                        self.output_norm.inner_offset,
                        sc.short_spec_h.raw(),
                        h_off,
                        1,
                        false,
                    )?;
                    MetalContext::barrier_all(&enc);

                    if verify_batch_m > 0 {
                        self.encode_lm_head_from(
                            &enc,
                            sc.short_spec_h.raw(),
                            0,
                            sc.logits.raw(),
                            verify_batch_m,
                        )?;
                        MetalContext::barrier_all(&enc);
                        self.encode_argmax_batch(
                            &enc,
                            sc.logits.raw(),
                            sc.argmax_id.raw(),
                            verify_batch_m,
                        )?;
                    } else if run_shortlist {
                        self.encode_lm_head_shortlist(
                            &enc,
                            sc.short_spec_h.raw(),
                            h_off,
                            sc.logits.raw(),
                            self.shortlist_ids.raw(),
                            self.shortlist_k,
                        )?;
                        MetalContext::barrier_all(&enc);
                        self.encode_argmax_shortlist(
                            &enc,
                            sc.logits.raw(),
                            self.shortlist_ids.raw(),
                            sc.argmax_id.raw(),
                            self.shortlist_k,
                        )?;
                    }
                }
                ShortSpecStep::None => {
                    if do_drafter_taps {
                        // Compute final output mix + output_norm for ALL `t_len` rows so DSpark /
                        // DFlash-2 tap `48` (`== hp.n_slots`) captures every row's final normalized state!
                        if use_moe_fuse && !use_bf16_act {
                            self.encode_mix_rms_norm_f32_to_bf16(
                                &enc,
                                sc.norm_blocks.raw(),
                                sc.cur.raw(),
                                self.output_res_query.buf.raw(),
                                self.output_res_query.inner_offset,
                                self.output_norm.buf.raw(),
                                self.output_norm.inner_offset,
                                sc.ffn_norm_bf16.raw(),
                                n_blocks,
                                t_len,
                            )?;
                            MetalContext::barrier_all(&enc);
                        } else {
                            self.encode_mix(
                                &enc,
                                sc.norm_blocks.raw(),
                                sc.cur.raw(),
                                self.output_res_query.buf.raw(),
                                self.output_res_query.inner_offset,
                                sc.mixed.raw(),
                                n_blocks,
                                1,
                                t_len,
                                use_bf16_act,
                            )?;
                            MetalContext::barrier_all(&enc);
                            self.encode_rms_norm_act_to_bf16(
                                &enc,
                                sc.mixed.raw(),
                                0,
                                self.output_norm.buf.raw(),
                                self.output_norm.inner_offset,
                                sc.ffn_norm_bf16.raw(),
                                t_len,
                                use_bf16_act,
                            )?;
                            MetalContext::barrier_all(&enc);
                        }

                        if do_dspark_taps
                            && let (Some(ds_w), Some(ds_st)) = (self.dspark.as_ref(), ds_state_ref)
                        {
                            for (tap_i, &target_v) in ds_w.tap_ids.iter().enumerate() {
                                if target_v == hp.n_slots {
                                    self.encode_dspark_capture_tap(
                                        &enc,
                                        sc.ffn_norm_bf16.raw(),
                                        ds_st.taps.raw(),
                                        t_len,
                                        tap_i,
                                        true,
                                    )?;
                                }
                            }
                            MetalContext::barrier_all(&enc);
                            if commit_dspark_taps {
                                self.encode_dspark_commit(&enc, ds_w, ds_st, pos_start, t_len)?;
                            }
                        }

                        if do_dflash2_taps
                            && let (Some(d2_w), Some(d2_st)) = (self.dflash2.as_ref(), d2_state_ref)
                        {
                            for (tap_i, &target_v) in d2_w.tap_ids.iter().enumerate() {
                                if target_v == hp.n_slots {
                                    self.encode_dspark_capture_tap(
                                        &enc,
                                        sc.ffn_norm_bf16.raw(),
                                        d2_st.taps.raw(),
                                        t_len,
                                        tap_i,
                                        true,
                                    )?;
                                }
                            }
                            MetalContext::barrier_all(&enc);
                            if commit_dspark_taps {
                                self.encode_dflash2_commit(&enc, d2_w, d2_st, pos_start, t_len)?;
                            }
                        }

                        if compute_logits > 0 {
                            let (logit_rows, norm_off_bytes) = if compute_logits == 1 {
                                (1usize, (t_len - 1) * h * 2)
                            } else {
                                (compute_logits.min(t_len), 0usize)
                            };
                            self.encode_lm_head_from(
                                &enc,
                                sc.ffn_norm_bf16.raw(),
                                norm_off_bytes,
                                sc.logits.raw(),
                                logit_rows,
                            )?;
                            MetalContext::barrier_all(&enc);

                            if greedy_argmax && logit_rows == 1 {
                                let ap = InkArgmaxParams {
                                    vocab_unpadded: hp.vocab_unpadded as u32,
                                    pad0: 0,
                                    pad1: 0,
                                    pad2: 0,
                                };
                                let pso_am = self.ctx.pipeline("ink_argmax_f32")?;
                                MetalContext::dispatch_1d(
                                    &enc,
                                    pso_am,
                                    &[(sc.logits.raw(), 0), (sc.argmax_id.raw(), 0)],
                                    &[(2, bytemuck::bytes_of(&ap))],
                                    (1, 1, 1),
                                    (256, 1, 1),
                                );
                                argmax_computed = true;
                            }
                        }
                    } else if compute_logits > 0 {
                        let (logit_rows, src_off_bytes) = if compute_logits == 1 {
                            (1usize, (t_len - 1) * h * act_elem_bytes)
                        } else {
                            (compute_logits.min(t_len), 0usize)
                        };

                        if use_moe_fuse && !use_bf16_act && (compute_logits > 1 || t_len == 1) {
                            self.encode_mix_rms_norm_f32_to_bf16(
                                &enc,
                                sc.norm_blocks.raw(),
                                sc.cur.raw(),
                                self.output_res_query.buf.raw(),
                                self.output_res_query.inner_offset,
                                self.output_norm.buf.raw(),
                                self.output_norm.inner_offset,
                                sc.ffn_norm_bf16.raw(),
                                n_blocks,
                                t_len,
                            )?;
                            MetalContext::barrier_all(&enc);
                        } else {
                            self.encode_mix(
                                &enc,
                                sc.norm_blocks.raw(),
                                sc.cur.raw(),
                                self.output_res_query.buf.raw(),
                                self.output_res_query.inner_offset,
                                sc.mixed.raw(),
                                n_blocks,
                                1,
                                t_len,
                                use_bf16_act,
                            )?;
                            MetalContext::barrier_all(&enc);

                            self.encode_rms_norm_act_to_bf16(
                                &enc,
                                sc.mixed.raw(),
                                src_off_bytes,
                                self.output_norm.buf.raw(),
                                self.output_norm.inner_offset,
                                sc.ffn_norm_bf16.raw(),
                                logit_rows,
                                use_bf16_act,
                            )?;
                            MetalContext::barrier_all(&enc);
                        }

                        self.encode_lm_head(&enc, sc, logit_rows)?;
                        MetalContext::barrier_all(&enc);

                        if greedy_argmax && logit_rows == 1 {
                            let ap = InkArgmaxParams {
                                vocab_unpadded: hp.vocab_unpadded as u32,
                                pad0: 0,
                                pad1: 0,
                                pad2: 0,
                            };
                            let pso_am = self.ctx.pipeline("ink_argmax_f32")?;
                            MetalContext::dispatch_1d(
                                &enc,
                                pso_am,
                                &[(sc.logits.raw(), 0), (sc.argmax_id.raw(), 0)],
                                &[(2, bytemuck::bytes_of(&ap))],
                                (1, 1, 1),
                                (256, 1, 1),
                            );
                            argmax_computed = true;
                        }
                    }
                }
            }
        }

        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in Inkling forward: {}",
                err.localizedDescription()
            );
        }

        if !verify_mode {
            state.seq_pos += t_len;
            if do_dspark_taps && commit_dspark_taps {
                if let Some(ds_st) = state.dspark.as_mut() {
                    ds_st.seq_pos = state.seq_pos;
                }
            }
            if do_dflash2_taps && commit_dspark_taps {
                if let Some(d2_st) = state.dflash2.as_mut() {
                    d2_st.seq_pos = state.seq_pos;
                }
            }
        }

        if argmax_computed {
            let best = state.scratch.argmax_id.as_slice::<u32>(1)[0];
            Ok(Some(best))
        } else {
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qkv_r_sink_conv_clip(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        slot: &InklingSlotState,
        verify_conv: Option<&InklingVerifyConvBuf>,
        slot_idx: usize,
        layer: &InklingPhysLayer,
        q_bf_raw: &ProtocolObject<dyn MTLBuffer>,
        k_bf_raw: &ProtocolObject<dyn MTLBuffer>,
        v_bf_raw: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        pos_start: usize,
        run_gpu_gate: bool,
        verify_mode: bool,
        short_spec_step_idx: Option<usize>,
        pso_conv_bf16: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_hist_bf16: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_bf16_to_f32: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_q_clip: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_k_clip: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_v_norm: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_r_clip: &ProtocolObject<dyn MTLComputePipelineState>,
    ) -> Result<()> {
        let hp = &self.hp;
        let w_raw = layer.slice.buf.raw();
        let is_swa = layer.is_swa;

        // Concurrent Q, K, V, R, Sink, Dynamic Conv Taps, and (optionally) Gate!
        self.encode_quant_proj_split(enc, q_bf_raw, 0, w_raw, layer.attn_q, layer.split_q8.get(&layer.attn_q.off), sc.q_bf16.raw(), 0, hp.q_dim, hp.hidden, t_len)?;
        self.encode_quant_proj_split(enc, k_bf_raw, 0, w_raw, layer.attn_k, layer.split_q8.get(&layer.attn_k.off), sc.k_bf16.raw(), 0, hp.kv_dim, hp.hidden, t_len)?;
        self.encode_quant_proj_split(enc, v_bf_raw, 0, w_raw, layer.attn_v, layer.split_q8.get(&layer.attn_v.off), sc.v_bf16.raw(), 0, hp.kv_dim, hp.hidden, t_len)?;
        self.encode_bf16_mat_f32(enc, q_bf_raw, w_raw, layer.attn_rel, sc.r_f32.raw(), hp.n_head * hp.rel_len, hp.hidden, t_len)?;
        self.encode_bf16_mat_f32(enc, q_bf_raw, w_raw, layer.attn_sink_proj, sc.sinks_f32.raw(), hp.n_head, hp.hidden, t_len)?;
        if !is_swa {
            let kp = layer.attn_k_conv_proj.expect("full attn_k_conv_proj");
            let vp = layer.attn_v_conv_proj.expect("full attn_v_conv_proj");
            self.encode_bf16_mat_f32(enc, k_bf_raw, w_raw, kp, sc.k_dyn_f32.raw(), hp.l_cache * hp.n_head_kv, hp.hidden, t_len)?;
            self.encode_bf16_mat_f32(enc, v_bf_raw, w_raw, vp, sc.v_dyn_f32.raw(), hp.l_cache * hp.n_head_kv, hp.hidden, t_len)?;
        }
        if run_gpu_gate {
            self.encode_quant_proj_split(enc, q_bf_raw, 0, w_raw, layer.attn_gate, layer.split_q8.get(&layer.attn_gate.off), sc.gate_bf16.raw(), 0, hp.q_dim, hp.hidden, t_len)?;
        }
        MetalContext::barrier_all(enc);

        // K & V causal short convolutions (static-only for SWA -> 1/sqrt(5), static+dynamic for full -> 1/3)
        let conv_denom = if is_swa { hp.l_cache + 1 } else { 2 * hp.l_cache + 1 };
        let kv_conv_p = InkShortConvParams {
            t: t_len as u32,
            c: hp.kv_dim as u32,
            head_dim: hp.head_dim as u32,
            has_dynamic: u32::from(!is_swa),
            inv_sqrt_n: 1.0f32 / (conv_denom as f32).sqrt(),
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_conv_bf16,
            &[
                (sc.k_bf16.raw(), 0),
                (w_raw, layer.attn_k_conv.off),
                (sc.k_dyn_f32.raw(), 0),
                (slot.k_hist.raw(), 0),
                (sc.cur.raw(), 0),
                (sc.k_conv_f32.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&kv_conv_p))],
            (hp.kv_dim.div_ceil(32), t_len.div_ceil(4), 1),
            (32, 4, 1),
        );
        MetalContext::dispatch_2d(
            enc,
            pso_conv_bf16,
            &[
                (sc.v_bf16.raw(), 0),
                (w_raw, layer.attn_v_conv.off),
                (sc.v_dyn_f32.raw(), 0),
                (slot.v_hist.raw(), 0),
                (sc.cur.raw(), 0),
                (sc.v_conv_f32.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&kv_conv_p))],
            (hp.kv_dim.div_ceil(32), t_len.div_ceil(4), 1),
            (32, 4, 1),
        );
        // Q & R clips run concurrently with K/V convs!
        let q_clip_p = InkQkClipParams {
            t: t_len as u32,
            n_heads: hp.n_head as u32,
            head_dim: hp.head_dim as u32,
            has_scale: 1,
            threshold: hp.qk_clip,
            apply_tau: u32::from(!is_swa),
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            write_kv: 0,
            log_floor_inv: 1.0f32 / (hp.log_scale_floor as f32),
            log_alpha: hp.log_scale_alpha,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_q_clip,
            &[
                (sc.q_bf16.raw(), 0),
                (w_raw, layer.attn_q_clip.off),
                (sc.q_f32.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&q_clip_p))],
            (hp.n_head, t_len, 1),
            (32, 1, 1),
        );
        let r_clip_p = InkQkClipParams {
            t: t_len as u32,
            n_heads: hp.n_head as u32,
            head_dim: hp.rel_len as u32,
            has_scale: 1,
            threshold: hp.rel_clip,
            apply_tau: u32::from(!is_swa),
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            write_kv: 0,
            log_floor_inv: 1.0f32 / (hp.log_scale_floor as f32),
            log_alpha: hp.log_scale_alpha,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_r_clip,
            &[(sc.r_f32.raw(), 0), (w_raw, layer.attn_rel_clip.off)],
            &[(2, bytemuck::bytes_of(&r_clip_p))],
            (hp.n_head.div_ceil(2), t_len, 1),
            (32, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Update K/V conv histories (or save raw for verify rollback) + K clip->KV + V norm->KV
        if verify_mode {
            let vc = verify_conv.expect("verify_conv allocated");
            let n_el = (t_len * hp.kv_dim) as u32;
            MetalContext::dispatch_1d(
                enc,
                pso_bf16_to_f32,
                &[(sc.k_bf16.raw(), 0), (vc.k_raw[slot_idx].raw(), 0)],
                &[(2, bytemuck::bytes_of(&n_el))],
                ((n_el as usize).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                pso_bf16_to_f32,
                &[(sc.v_bf16.raw(), 0), (vc.v_raw[slot_idx].raw(), 0)],
                &[(2, bytemuck::bytes_of(&n_el))],
                ((n_el as usize).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        } else {
            MetalContext::dispatch_1d(
                enc,
                pso_hist_bf16,
                &[(sc.k_bf16.raw(), 0), (slot.k_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_conv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                pso_hist_bf16,
                &[(sc.v_bf16.raw(), 0), (slot.v_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_conv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            if let Some(s_idx) = short_spec_step_idx {
                let vc = verify_conv.expect("verify_conv allocated for short_spec");
                let n_el = hp.kv_dim as u32;
                let dst_off = ((hp.l_cache - 1) + s_idx) * hp.kv_dim * 4;
                MetalContext::dispatch_1d(
                    enc,
                    pso_bf16_to_f32,
                    &[(sc.k_bf16.raw(), 0), (vc.k_raw[slot_idx].raw(), dst_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (hp.kv_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    enc,
                    pso_bf16_to_f32,
                    &[(sc.v_bf16.raw(), 0), (vc.v_raw[slot_idx].raw(), dst_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (hp.kv_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
            }
        }

        let k_clip_p = InkQkClipParams {
            t: t_len as u32,
            n_heads: hp.n_head_kv as u32,
            head_dim: hp.head_dim as u32,
            has_scale: 0,
            threshold: hp.qk_clip,
            apply_tau: 0,
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            write_kv: 1,
            log_floor_inv: 1.0f32 / (hp.log_scale_floor as f32),
            log_alpha: hp.log_scale_alpha,
        };
        let v_norm_p = InkVNormParams {
            t: t_len as u32,
            n_head_kv: hp.n_head_kv as u32,
            head_dim: hp.head_dim as u32,
            eps: hp.rms_eps,
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            pad0: 0,
        };
        match (slot.kv_mode, is_swa) {
            (InklingKvQuantMode::Q4Hybrid, true) => {
                let k_sc = slot.k_scales.as_ref().expect("SWA Q8 k_scales");
                let v_sc = slot.v_scales.as_ref().expect("SWA Q8 v_scales");
                let pso_kq8 = self.ctx.pipeline("ink_k_clip_and_cache_q8")?;
                let pso_vq8 = self.ctx.pipeline("ink_v_norm_and_cache_q8")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_kq8,
                    &[
                        (sc.k_conv_f32.raw(), 0),
                        (slot.k_cache.raw(), 0),
                        (k_sc.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&k_clip_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    pso_vq8,
                    &[
                        (sc.v_conv_f32.raw(), 0),
                        (slot.v_cache.raw(), 0),
                        (v_sc.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&v_norm_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, 1, 1),
                );
            }
            (InklingKvQuantMode::Q4Hybrid, false) => {
                let pso_kq4 = self.ctx.pipeline("ink_k_clip_and_cache_q4_0")?;
                let pso_vq4 = self.ctx.pipeline("ink_v_norm_and_cache_q4_0")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_kq4,
                    &[(sc.k_conv_f32.raw(), 0), (slot.k_cache.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&k_clip_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    pso_vq4,
                    &[(sc.v_conv_f32.raw(), 0), (slot.v_cache.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&v_norm_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, 1, 1),
                );
            }
            (InklingKvQuantMode::Fp16, _) => {
                MetalContext::dispatch_2d(
                    enc,
                    pso_k_clip,
                    &[(sc.k_conv_f32.raw(), 0), (slot.k_cache.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&k_clip_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    pso_v_norm,
                    &[(sc.v_conv_f32.raw(), 0), (slot.v_cache.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&v_norm_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, 1, 1),
                );
            }
        }
        MetalContext::barrier_all(enc);
        Ok(())
    }

    fn encode_lm_head(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        logit_rows: usize,
    ) -> Result<()> {
        self.encode_lm_head_from(enc, sc.ffn_norm_bf16.raw(), 0, sc.logits.raw(), logit_rows)
    }

    fn encode_lm_head_from(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        logits_buf: &ProtocolObject<dyn MTLBuffer>,
        logit_rows: usize,
    ) -> Result<()> {
        self.encode_lm_head_from_ex(
            enc,
            x_buf,
            x_off,
            logits_buf,
            logit_rows,
            self.hp.final_logit_softcapping,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_from_ex(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        logits_buf: &ProtocolObject<dyn MTLBuffer>,
        logit_rows: usize,
        softcap: f32,
    ) -> Result<()> {
        let hp = &self.hp;
        let v_out = hp.vocab_unpadded;

        if self.output_weight_dtype == GgmlType::Q8_0 {
            let use_split = self.output_weight_split.is_some() && hp.hidden.is_multiple_of(256);
            let (ow_buf, ow_off) = if let Some(sb) = self.output_weight_split.as_ref().filter(|_| use_split) {
                (sb.raw(), 0usize)
            } else {
                (self.output_weight.buf.raw(), self.output_weight.inner_offset)
            };
            let mut row_off = 0usize;
            let pso = self.ctx.pipeline(if use_split {
                "ink_lm_head_batch_q8_0_split"
            } else {
                "ink_lm_head_batch_q8_0"
            })?;
            while row_off < logit_rows {
                let chunk_b = (logit_rows - row_off).min(8);
                let p = InkLmBatchParams {
                    m: v_out as u32,
                    k: hp.hidden as u32,
                    b: chunk_b as u32,
                    softcap,
                };
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &[
                        (x_buf, x_off + row_off * hp.hidden * 2),
                        (ow_buf, ow_off),
                        (logits_buf, row_off * v_out * 4),
                    ],
                    &[(3, bytemuck::bytes_of(&p))],
                    (v_out.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
                row_off += chunk_b;
            }
            return Ok(());
        }

        let lm_p = Q4kGemvParams {
            m: v_out as u32,
            n: hp.hidden as u32,
            b: logit_rows as u32,
            out_f32: 1,
            logit_scale: 1.0,
            softcap,
            pad0: 0,
            pad1: 0,
        };

        if self.output_weight_dtype == GgmlType::Q4_K {
            let bufs = [
                (x_buf, x_off),
                (self.output_weight.buf.raw(), self.output_weight.inner_offset),
                (logits_buf, 0),
            ];
            let (name, rows_tg, tgs) = if logit_rows == 1 {
                ("q4k_lm_head_t1", 16, 64)
            } else if logit_rows <= 4 {
                ("q4k_lm_head_t24", 16, 64)
            } else if logit_rows <= 8 {
                ("q4k_lm_head_batch_b8", 32, 32)
            } else {
                ("q4k_lm_head_batch", 32, 32)
            };
            let pso = self.ctx.pipeline(name)?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
            return Ok(());
        }

        let prefix = iq_kernel_prefix(self.output_weight_dtype)?;
        let bufs = [
            (x_buf, x_off),
            (self.output_weight.buf.raw(), self.output_weight.inner_offset),
            (logits_buf, 0),
            (self.iq_tables.raw(), 0),
        ];
        if logit_rows == 1 {
            let (rows_tg, tgs) = iq_t1_rows_tgs(self.output_weight_dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_lm_head_t1"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if (2..=4).contains(&logit_rows) {
            let (rows_tg, tgs) = iq_t24_rows_tgs(self.output_weight_dtype);
            let pso = self
                .ctx
                .pipeline(&format!("iq_{prefix}_lm_head_t{logit_rows}"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else {
            let (rows_tg, tgs) = iq_smallb_rows_tgs(self.output_weight_dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_lm_head_batch"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_shortlist(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        out_logits: &ProtocolObject<dyn MTLBuffer>,
        shortlist_buf: &ProtocolObject<dyn MTLBuffer>,
        k_short: usize,
    ) -> Result<()> {
        let ora_opt = inkling_ora_iq_opt_enabled();
        let use_split_q8 = self.output_weight_dtype == GgmlType::Q8_0
            && self.output_weight_split.is_some()
            && self.hp.hidden.is_multiple_of(256);
        let name = shortlist_lm_kernel_name_opt(self.output_weight_dtype, ora_opt, use_split_q8)
            .ok_or_else(|| {
                anyhow!(
                    "No shortlist LM head kernel for output.weight dtype {:?}",
                    self.output_weight_dtype
                )
            })?;
        let p = InkShortlistLmParams {
            k_short: k_short as u32,
            h: self.hp.hidden as u32,
            softcap: self.hp.final_logit_softcapping,
            pad0: 0,
        };
        let pso = self.ctx.pipeline(name)?;
        if self.output_weight_dtype == GgmlType::Q8_0 {
            let (ow_buf, ow_off) = if let Some(sb) = self.output_weight_split.as_ref().filter(|_| use_split_q8) {
                (sb.raw(), 0usize)
            } else {
                (self.output_weight.buf.raw(), self.output_weight.inner_offset)
            };
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[
                    (x_buf, x_off),
                    (ow_buf, ow_off),
                    (shortlist_buf, 0),
                    (out_logits, 0),
                ],
                &[(4, bytemuck::bytes_of(&p))],
                (k_short.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
        } else {
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[
                    (x_buf, x_off),
                    (self.output_weight.buf.raw(), self.output_weight.inner_offset),
                    (shortlist_buf, 0),
                    (self.iq_tables.raw(), 0),
                    (out_logits, 0),
                ],
                &[(5, bytemuck::bytes_of(&p))],
                (k_short.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
        }
        Ok(())
    }

    fn encode_argmax_shortlist(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shortlist_logits: &ProtocolObject<dyn MTLBuffer>,
        shortlist_buf: &ProtocolObject<dyn MTLBuffer>,
        out_id: &ProtocolObject<dyn MTLBuffer>,
        k_short: usize,
    ) -> Result<()> {
        let ap = InkArgmaxParams {
            vocab_unpadded: k_short as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let pso = self.ctx.pipeline("ink_argmax_shortlist_f32")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(shortlist_logits, 0), (shortlist_buf, 0), (out_id, 0)],
            &[(3, bytemuck::bytes_of(&ap))],
            (1, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_argmax_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        logits_buf: &ProtocolObject<dyn MTLBuffer>,
        out_ids_buf: &ProtocolObject<dyn MTLBuffer>,
        n_rows: usize,
    ) -> Result<()> {
        let ap = InkArgmaxBatchParams {
            vocab_unpadded: self.hp.vocab_unpadded as u32,
            n_rows: n_rows as u32,
            row_stride: self.hp.vocab_unpadded as u32,
            pad0: 0,
        };
        let pso = self.ctx.pipeline("ink_argmax_batch_f32")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(logits_buf, 0), (out_ids_buf, 0)],
            &[(2, bytemuck::bytes_of(&ap))],
            (n_rows, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    /// Run a standalone batched full-vocab `lm_head` + per-row GPU argmax over `sc.short_spec_h[0..m]`
    /// (used when a short-spec mini-burst stops early on a drafted EOS before reaching `K`).
    fn verify_short_spec_batch(&self, state: &mut InklingState, m: usize) -> Result<Vec<u32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        let sc = &state.scratch;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        self.encode_lm_head_from(&enc, sc.short_spec_h.raw(), 0, sc.logits.raw(), m)?;
        MetalContext::barrier_all(&enc);
        self.encode_argmax_batch(&enc, sc.logits.raw(), sc.argmax_id.raw(), m)?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in verify_short_spec_batch: {}",
                err.localizedDescription()
            );
        }
        Ok(self.read_argmax_batch(state, m))
    }

    fn read_argmax_batch(&self, state: &InklingState, m: usize) -> Vec<u32> {
        state.scratch.argmax_id.as_slice::<u32>(m).to_vec()
    }

    /// Roll back `state.seq_pos` and all 48 slots' 3-slot short-conv histories to `pos_0 + n_keep`
    /// after a mid-burst mismatch in short-vocab self-speculative decode (`0-ULP` bit-exact!).
    ///
    /// Because `vc.*_raw[slot]` holds `[h_{-3}, h_{-2}, h_{-1}, x_0, x_1, ..., x_{K-1}]`,
    /// the exact 3-slot history after `n_keep` steps is the contiguous slice `[n_keep .. n_keep + 3]`.
    pub fn rollback_short_spec_state(
        &self,
        state: &mut InklingState,
        pos_0: usize,
        n_keep: usize,
    ) -> Result<()> {
        let vc = state
            .verify_conv
            .as_ref()
            .ok_or_else(|| anyhow!("rollback_short_spec_state called without verify_conv"))?;
        let hp = &self.hp;
        let kv_hist_bytes = (hp.l_cache - 1) * hp.kv_dim * 4;
        let h_hist_bytes = (hp.l_cache - 1) * hp.hidden * 4;
        let kv_src_off = n_keep * hp.kv_dim * 4;
        let h_src_off = n_keep * hp.hidden * 4;

        let cb = self.ctx.new_command_buffer();
        let blit = cb
            .blitCommandEncoder()
            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
        for (slot_idx, slot) in state.slots.iter().enumerate() {
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.k_raw[slot_idx].raw(),
                    kv_src_off,
                    slot.k_hist.raw(),
                    0,
                    kv_hist_bytes,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.v_raw[slot_idx].raw(),
                    kv_src_off,
                    slot.v_hist.raw(),
                    0,
                    kv_hist_bytes,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.attn_post_raw[slot_idx].raw(),
                    h_src_off,
                    slot.attn_post_hist.raw(),
                    0,
                    h_hist_bytes,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.ffn_post_raw[slot_idx].raw(),
                    h_src_off,
                    slot.ffn_post_hist.raw(),
                    0,
                    h_hist_bytes,
                );
            }
        }
        blit.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in rollback_short_spec_state: {}",
                err.localizedDescription()
            );
        }
        state.seq_pos = pos_0 + n_keep;
        Ok(())
    }

    /// Commit exactly `n_keep` (`1..=T`) accepted tokens from a `verify_mode = true` forward pass
    /// into every slot's persistent 3-slot short-conv history and advance `state.seq_pos`.
    pub fn commit_verify_state(&self, state: &mut InklingState, n_keep: usize) -> Result<()> {
        self.commit_verify_state_ex(state, n_keep, false)
    }

    /// Commit `n_keep` accepted verify rows into target short-conv histories AND (when
    /// `commit_dspark` is true) into DSpark's 3-layer KV cache in ONE command buffer.
    pub fn commit_verify_state_ex(
        &self,
        state: &mut InklingState,
        n_keep: usize,
        commit_dspark: bool,
    ) -> Result<()> {
        if n_keep == 0 {
            return Ok(());
        }
        let start_pos = state.seq_pos;
        let vc = state
            .verify_conv
            .as_ref()
            .ok_or_else(|| anyhow!("commit_verify_state called without active verify_conv"))?;
        let hp = &self.hp;
        let pso_hist_f32 = self.ctx.pipeline("ink_short_conv_update_hist_f32")?;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        let kv_p = InkShortConvParams {
            t: n_keep as u32,
            c: hp.kv_dim as u32,
            head_dim: hp.head_dim as u32,
            has_dynamic: 0,
            inv_sqrt_n: 1.0,
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };
        let h_p = InkShortConvParams {
            t: n_keep as u32,
            c: hp.hidden as u32,
            head_dim: hp.head_dim as u32,
            has_dynamic: 0,
            inv_sqrt_n: 1.0,
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };

        for (slot_idx, slot) in state.slots.iter().enumerate() {
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[(vc.k_raw[slot_idx].raw(), 0), (slot.k_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[(vc.v_raw[slot_idx].raw(), 0), (slot.v_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[
                    (vc.attn_post_raw[slot_idx].raw(), 0),
                    (slot.attn_post_hist.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&h_p))],
                (hp.hidden.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[
                    (vc.ffn_post_raw[slot_idx].raw(), 0),
                    (slot.ffn_post_hist.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&h_p))],
                (hp.hidden.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        }

        if commit_dspark
            && let (Some(ds_w), Some(ds_st)) = (self.dspark.as_ref(), state.dspark.as_ref())
        {
            self.encode_dspark_commit(&enc, ds_w, ds_st, start_pos, n_keep)?;
        }
        if commit_dspark
            && let (Some(d2_w), Some(d2_st)) = (self.dflash2.as_ref(), state.dflash2.as_ref())
        {
            self.encode_dflash2_commit(&enc, d2_w, d2_st, start_pos, n_keep)?;
        }

        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in commit_verify_state: {}",
                err.localizedDescription()
            );
        }
        state.seq_pos += n_keep;
        if commit_dspark
            && let Some(ds_st) = state.dspark.as_mut()
        {
            ds_st.seq_pos = state.seq_pos;
        }
        if commit_dspark
            && let Some(d2_st) = state.dflash2.as_mut()
        {
            d2_st.seq_pos = state.seq_pos;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // GGUF DSpark Companion Drafter Execution (`DeeStiz/quench` PR #246)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_dspark_capture_tap(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_buf: &ProtocolObject<dyn MTLBuffer>,
        taps_buf: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        tap_idx: usize,
        src_bf16: bool,
    ) -> Result<()> {
        let p = InkDsTapParams {
            t: t_len as u32,
            h: self.hp.hidden as u32,
            tap_idx: tap_idx as u32,
            num_taps: 4,
            src_bf16: u32::from(src_bf16),
            row_idx: 0,
            pad0: 0,
            pad1: 0,
        };
        let pso = self.ctx.pipeline("ink_ds_capture_tap")?;
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[(src_buf, 0), (taps_buf, 0)],
            &[(2, bytemuck::bytes_of(&p))],
            (self.hp.hidden.div_ceil(256), t_len, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dspark_q8_proj(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ds_w: &InklingDSparkWeights,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        w_t: &DSparkQ8Tensor,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        let (w_buf, w_off) = w_t.buf_and_off(&ds_w.slice);
        let loc = InklingTensorLoc {
            off: w_off,
            dtype: GgmlType::Q8_0,
        };
        self.encode_quant_proj(enc, x_buf, 0, w_buf, loc, y_buf, 0, m, k, t_len)
    }

    /// Encode DSpark context KV commit for `rows` captured rows `[0..rows)` at positions
    /// `[start_pos .. start_pos + rows)`, plus `last_taps` update for the Markov RNN.
    fn encode_dspark_commit(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ds_w: &InklingDSparkWeights,
        ds_st: &InklingDSparkState,
        start_pos: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let h = ds_w.hidden;
        let kvd = ds_w.n_kv * ds_w.head_dim;

        // 1. Copy last committed row's 4 taps -> `ds_st.last_taps` for Markov `f_rnn`.
        let cp = InkDsTapParams {
            t: rows as u32,
            h: h as u32,
            tap_idx: 0,
            num_taps: 4,
            src_bf16: 1,
            row_idx: (rows - 1) as u32,
            pad0: 0,
            pad1: 0,
        };
        let pso_copy = self.ctx.pipeline("ink_ds_copy_last_taps")?;
        MetalContext::dispatch_1d(
            enc,
            pso_copy,
            &[(ds_st.taps.raw(), 0), (ds_st.last_taps.raw(), 0)],
            &[(2, bytemuck::bytes_of(&cp))],
            ((4 * h).div_ceil(256), 1, 1),
            (256, 1, 1),
        );

        let pso_mix = self.ctx.pipeline("ink_ds_dflare_mix_norm")?;
        let pso_kappend = self.ctx.pipeline("ink_ds_k_norm_rope_append_bf16")?;

        for (lw, lkv) in ds_w.layers.iter().zip(ds_st.layers.iter()) {
            let mut l_off = 0usize;
            let mut l_pos = start_pos;
            let mut l_rows = rows;
            if lw.is_local && l_rows > ds_w.window {
                let skip = l_rows - ds_w.window;
                l_off += skip;
                l_pos += skip;
                l_rows = ds_w.window;
            }

            let mp = InkDsMixParams {
                rows: l_rows as u32,
                h: h as u32,
                row_off: l_off as u32,
                eps: ds_w.eps,
                a0: lw.alpha[0],
                a1: lw.alpha[1],
                a2: lw.alpha[2],
                a3: lw.alpha[3],
            };
            MetalContext::dispatch_2d(
                enc,
                pso_mix,
                &[
                    (ds_st.taps.raw(), 0),
                    (lw.ctx_norm.raw(), 0),
                    (ds_st.ctx_mix.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mp))],
                (1, l_rows, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            self.encode_dspark_q8_proj(
                enc,
                ds_w,
                ds_st.ctx_mix.raw(),
                &lw.attn_k_ctx,
                ds_st.ctx_k.raw(),
                kvd,
                h,
                l_rows,
            )?;
            self.encode_dspark_q8_proj(
                enc,
                ds_w,
                ds_st.ctx_mix.raw(),
                &lw.attn_v_ctx,
                ds_st.ctx_v.raw(),
                kvd,
                h,
                l_rows,
            )?;
            MetalContext::barrier_all(enc);

            let rp = InkDsRopeParams {
                rows: l_rows as u32,
                start_pos: l_pos as u32,
                cap: lkv.cap as u32,
                n_heads: ds_w.n_heads as u32,
                n_kv: ds_w.n_kv as u32,
                is_ring: u32::from(lkv.is_local),
                eps: ds_w.eps,
                theta: ds_w.rope_theta,
            };
            MetalContext::dispatch_2d(
                enc,
                pso_kappend,
                &[
                    (ds_st.ctx_k.raw(), 0),
                    (ds_st.ctx_v.raw(), 0),
                    (lw.attn_k_ctx_norm.raw(), 0),
                    (lkv.k_cache.raw(), 0),
                    (lkv.v_cache.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&rp))],
                (ds_w.n_kv, l_rows, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(enc);
        }
        Ok(())
    }

    /// Run a full DSpark block-8 draft round (`3` bidirectional layers + un-softcapped target
    /// `lm_head` + `draft_count` Markov RNN steps).
    ///
    /// - In greedy mode (`sampling.temperature <= 0.0`), all `draft_count` steps execute inside
    ///   ONE single Metal command buffer and return `(draft_tokens, slot_conf, None)`.
    /// - In sampling mode (`sampling.temperature > 0.0`), computes exact per-slot draft
    ///   probabilities `q_probs[step]` for mathematically lossless Leviathan rejection sampling!
    pub fn dspark_draft(
        &self,
        state: &mut InklingState,
        anchor_tok: u32,
        prefix_len: usize,
        draft_count: usize,
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(Vec<u32>, Vec<f32>, Option<Vec<Vec<f32>>>)> {
        let ds_w = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow!("dspark_draft called without loaded DSpark companion"))?;
        let ds_st = state
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow!("dspark_draft called without DSpark state"))?;
        if ds_st.seq_pos != prefix_len {
            bail!(
                "DSpark KV seq_pos ({}) out of sync with target prefix_len ({prefix_len})",
                ds_st.seq_pos
            );
        }
        let b = ds_w.block_size;
        let max_slots = b - 1;
        let count = draft_count.clamp(1, max_slots);
        let h = ds_w.hidden;
        let qd = ds_w.n_heads * ds_w.head_dim;
        let kvd = ds_w.n_kv * ds_w.head_dim;
        let sc = &state.scratch;
        let greedy = sampling.temperature <= 0.0;

        // 1. Gather raw BF16 embedding for `anchor_tok` into `sc.emb_bf16[0..H]` and seed `draft_ids[0]`.
        {
            let mut emb_cache = self
                .embed_cache
                .lock()
                .map_err(|_| anyhow!("InklingEmbedCache mutex poisoned"))?;
            let emb_dst = sc.emb_bf16.as_mut_slice::<u16>(h);
            emb_cache.gather_bf16(&self.ssd, &[anchor_tok], emb_dst)?;
        }
        ds_st.draft_ids.as_mut_slice::<u32>(b)[0] = anchor_tok;

        let pso_tok_norm = self.ctx.pipeline("ink_rms_norm_bf16_to_bf16")?;
        let pso_build_blk = self.ctx.pipeline("ink_ds_build_block_input")?;
        let pso_add_norm = self.ctx.pipeline("ink_ds_add_rmsnorm")?;
        let pso_qk_rope = self.ctx.pipeline("ink_ds_qk_norm_rope_bf16")?;
        let pso_attn_1 = self.ctx.pipeline("ink_ds_bidir_attn_single")?;
        let pso_attn_p = self.ctx.pipeline("ink_ds_bidir_attn_splitk_part")?;
        let pso_attn_r = self.ctx.pipeline("ink_ds_bidir_attn_splitk_reduce")?;
        let pso_swiglu = self.ctx.pipeline("ink_ds_swiglu_bf16")?;
        let pso_final_norm = self.ctx.pipeline("ink_ds_final_norm_pred")?;
        let pso_mix = self.ctx.pipeline("ink_ds_dflare_mix_norm")?;
        let pso_mctx = self.ctx.pipeline("ink_ds_markov_context_q8_0")?;
        let pso_mrnn = self.ctx.pipeline("ink_ds_markov_rnn_step_q8_0")?;

        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        // 1a. Anchor RMSNorm (`token_embd_norm`) -> `ds_st.anchor_emb`, then build `[B=8, H]` block.
        let tn_p = InkNormParams {
            t: 1,
            h: h as u32,
            eps: self.hp.rms_eps,
            pad0: 0,
        };
        MetalContext::dispatch_1d(
            &enc,
            pso_tok_norm,
            &[
                (sc.emb_bf16.raw(), 0),
                (self.tok_norm.buf.raw(), self.tok_norm.inner_offset),
                (ds_st.anchor_emb.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&tn_p))],
            (1, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        let bp = InkDsBlockParams {
            h: h as u32,
            b: b as u32,
            eps: ds_w.eps,
            has_res: 0,
        };
        MetalContext::dispatch_2d(
            &enc,
            pso_build_blk,
            &[
                (ds_st.anchor_emb.raw(), 0),
                (ds_w.mask_embd_bf16.raw(), 0),
                (ds_st.blk_x.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&bp))],
            (h.div_ceil(256), b, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        // 2. Run all 3 bidirectional DSpark transformer layers over full block B=8!
        let mut cur_res_is_a = true;
        for (l, (lw, lkv)) in ds_w.layers.iter().zip(ds_st.layers.iter()).enumerate() {
            let (cur_res, alt_res) = if cur_res_is_a {
                (ds_st.blk_res_a.raw(), ds_st.blk_res_b.raw())
            } else {
                (ds_st.blk_res_b.raw(), ds_st.blk_res_a.raw())
            };
            let res_in = if l == 0 { ds_st.blk_x.raw() } else { cur_res };
            let res_mid = if l == 0 { cur_res } else { alt_res };

            let an_p = InkDsBlockParams {
                h: h as u32,
                b: b as u32,
                eps: ds_w.eps,
                has_res: u32::from(l > 0),
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_add_norm,
                &[
                    (ds_st.blk_x.raw(), 0),
                    (res_in, 0),
                    (lw.attn_norm.raw(), 0),
                    (ds_st.blk_norm.raw(), 0),
                    (res_mid, 0),
                ],
                &[(5, bytemuck::bytes_of(&an_p))],
                (1, b, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // Concurrent Q, K, V projections (Q8_0, B=8 -> Apple7 32x32 MMA reads weights ONCE!)
            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_norm.raw(), &lw.attn_q, ds_st.blk_q_raw.raw(), qd, h, b)?;
            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_norm.raw(), &lw.attn_k, ds_st.blk_k_raw.raw(), kvd, h, b)?;
            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_norm.raw(), &lw.attn_v, ds_st.blk_v_blk.raw(), kvd, h, b)?;
            MetalContext::barrier_all(&enc);

            // Q/K RMSNorm + NeoX RoPE at `prefix_len + row`
            let rp = InkDsRopeParams {
                rows: b as u32,
                start_pos: prefix_len as u32,
                cap: lkv.cap as u32,
                n_heads: ds_w.n_heads as u32,
                n_kv: ds_w.n_kv as u32,
                is_ring: u32::from(lkv.is_local),
                eps: ds_w.eps,
                theta: ds_w.rope_theta,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_qk_rope,
                &[
                    (ds_st.blk_q_raw.raw(), 0),
                    (ds_st.blk_k_raw.raw(), 0),
                    (lw.attn_q_norm.raw(), 0),
                    (lw.attn_k_norm.raw(), 0),
                    (ds_st.blk_q_rot.raw(), 0),
                    (ds_st.blk_k_blk.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&rp))],
                (ds_w.n_heads + ds_w.n_kv, b, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // Bidirectional GQA attention over context KV + block KV
            let eff_ctx = if lkv.is_local {
                prefix_len.min(ds_w.window)
            } else {
                prefix_len
            };
            let n_splits = if eff_ctx > 256 {
                (eff_ctx / 128).clamp(2, INKLING_MAX_ATTN_SPLITS)
            } else {
                1
            };
            let ap = InkDsAttnParams {
                b: b as u32,
                n_head: ds_w.n_heads as u32,
                n_head_kv: ds_w.n_kv as u32,
                head_dim: ds_w.head_dim as u32,
                prefix_len: prefix_len as u32,
                cap: lkv.cap as u32,
                is_ring: u32::from(lkv.is_local),
                window: ds_w.window as u32,
                n_splits: n_splits as u32,
                scale: 1.0f32 / (ds_w.head_dim as f32).sqrt(),
                pad0: 0,
                pad1: 0,
            };
            let gqa_ratio = ds_w.n_heads / ds_w.n_kv;
            if n_splits == 1 {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_1,
                    &[
                        (ds_st.blk_q_rot.raw(), 0),
                        (lkv.k_cache.raw(), 0),
                        (lkv.v_cache.raw(), 0),
                        (ds_st.blk_k_blk.raw(), 0),
                        (ds_st.blk_v_blk.raw(), 0),
                        (ds_st.blk_attn.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&ap))],
                    (ds_w.n_kv, b, 1),
                    (32, gqa_ratio, 1),
                );
            } else {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_attn_p,
                    &[
                        (ds_st.blk_q_rot.raw(), 0),
                        (lkv.k_cache.raw(), 0),
                        (lkv.v_cache.raw(), 0),
                        (ds_st.blk_k_blk.raw(), 0),
                        (ds_st.blk_v_blk.raw(), 0),
                        (ds_st.attn_part_o.raw(), 0),
                        (ds_st.attn_part_ml.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&ap))],
                    (ds_w.n_kv, n_splits, b),
                    (32, gqa_ratio, 1),
                );
                MetalContext::barrier_all(&enc);
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_r,
                    &[
                        (ds_st.attn_part_o.raw(), 0),
                        (ds_st.attn_part_ml.raw(), 0),
                        (ds_st.blk_attn.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&ap))],
                    (ds_w.n_heads, b, 1),
                    (32, 1, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            // Attention O projection
            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_attn.raw(), &lw.attn_output, ds_st.blk_o.raw(), h, qd, b)?;
            MetalContext::barrier_all(&enc);

            // Post-attention residual add + RMSNorm
            let res_end_is_a = !std::ptr::eq(res_mid, ds_st.blk_res_a.raw());
            let res_end = if res_end_is_a {
                ds_st.blk_res_a.raw()
            } else {
                ds_st.blk_res_b.raw()
            };
            let pn_p = InkDsBlockParams {
                h: h as u32,
                b: b as u32,
                eps: ds_w.eps,
                has_res: 1,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_add_norm,
                &[
                    (ds_st.blk_o.raw(), 0),
                    (res_mid, 0),
                    (lw.ffn_norm.raw(), 0),
                    (ds_st.blk_norm.raw(), 0),
                    (res_end, 0),
                ],
                &[(5, bytemuck::bytes_of(&pn_p))],
                (1, b, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // SwiGLU MLP: gate & up concurrent -> swiglu -> down -> `blk_x`
            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_norm.raw(), &lw.ffn_gate, ds_st.blk_mlp_gate.raw(), ds_w.inter, h, b)?;
            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_norm.raw(), &lw.ffn_up, ds_st.blk_mlp_up.raw(), ds_w.inter, h, b)?;
            MetalContext::barrier_all(&enc);

            let n_mlp = (b * ds_w.inter) as u32;
            MetalContext::dispatch_1d(
                &enc,
                pso_swiglu,
                &[
                    (ds_st.blk_mlp_gate.raw(), 0),
                    (ds_st.blk_mlp_up.raw(), 0),
                    (ds_st.blk_mlp_out.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&n_mlp))],
                ((n_mlp as usize).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            self.encode_dspark_q8_proj(&enc, ds_w, ds_st.blk_mlp_out.raw(), &lw.ffn_down, ds_st.blk_x.raw(), h, ds_w.inter, b)?;
            MetalContext::barrier_all(&enc);

            cur_res_is_a = res_end_is_a;
        }

        // 3. Final residual add + RMSNorm on prediction rows `1..=count` -> `pred_x[0..count-1]`.
        let final_res = if cur_res_is_a {
            ds_st.blk_res_a.raw()
        } else {
            ds_st.blk_res_b.raw()
        };
        let fn_p = InkDsBlockParams {
            h: h as u32,
            b: count as u32,
            eps: ds_w.eps,
            has_res: 1,
        };
        MetalContext::dispatch_2d(
            &enc,
            pso_final_norm,
            &[
                (ds_st.blk_x.raw(), 0),
                (final_res, 0),
                (ds_w.output_norm_f32.raw(), 0),
                (ds_st.pred_x.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&fn_p))],
            (1, count, 1),
            (256, 1, 1),
        );
        // Concurrently fuse `last_taps` -> `f_rnn` for Markov RNN!
        let fmp = InkDsMixParams {
            rows: 1,
            h: h as u32,
            row_off: 0,
            eps: ds_w.eps,
            a0: ds_w.markov_alpha[0],
            a1: ds_w.markov_alpha[1],
            a2: ds_w.markov_alpha[2],
            a3: ds_w.markov_alpha[3],
        };
        MetalContext::dispatch_2d(
            &enc,
            pso_mix,
            &[
                (ds_st.last_taps.raw(), 0),
                (ds_w.markov_ctx_norm_f32.raw(), 0),
                (ds_st.f_rnn.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&fmp))],
            (1, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        // 4. Batched un-softcapped (`softcap = 0.0`) target `lm_head` -> `sc.logits[0..count, V]`
        //    AND Markov static context `markov_ctx[0..count, 3 * rank]` (concurrent!).
        self.encode_lm_head_from_ex(&enc, ds_st.pred_x.raw(), 0, sc.logits.raw(), count, 0.0)?;

        let (rnn_w_buf, rnn_w_off) = ds_w.joint_proj_w.buf_and_off(&ds_w.slice);
        let mctx_p = InkDsMarkovCtxParams {
            h: h as u32,
            rank: ds_w.rank as u32,
            count: count as u32,
            pad0: 0,
        };
        MetalContext::dispatch_1d(
            &enc,
            pso_mctx,
            &[
                (ds_st.pred_x.raw(), 0),
                (ds_st.f_rnn.raw(), 0),
                (rnn_w_buf, rnn_w_off),
                (ds_w.joint_proj_bias_f32.raw(), 0),
                (ds_st.markov_ctx.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&mctx_p))],
            ((3 * ds_w.rank).div_ceil(4), 1, 1),
            (128, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        let (w1_buf, w1_off) = ds_w.markov_w1.buf_and_off(&ds_w.slice);
        let (w2_buf, w2_off) = ds_w.markov_w2.buf_and_off(&ds_w.slice);
        let n_blks_row = (2 * ds_w.rank + 2 * h) / 32;

        if greedy {
            // 5a. Greedy mode: run ALL `count` sequential Markov RNN + fused Q8_0 argmax steps
            //     inside THIS single command buffer (zero intermediate CPU syncs!).
            let pso_vp1 = self.ctx.pipeline("ink_ds_markov_vocab_greedy_p1_q8_0")?;
            let pso_vp2 = self.ctx.pipeline("ink_ds_markov_vocab_greedy_p2")?;

            for step in 0..count {
                let (s_in, s_out) = if (step & 1) == 0 {
                    (ds_st.state_a.raw(), ds_st.state_b.raw())
                } else {
                    (ds_st.state_b.raw(), ds_st.state_a.raw())
                };
                let sp = InkDsMarkovStepParams {
                    step: step as u32,
                    rank: ds_w.rank as u32,
                    n_blks_row: n_blks_row as u32,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_mrnn,
                    &[
                        (ds_st.draft_ids.raw(), 0),
                        (w1_buf, w1_off),
                        (rnn_w_buf, rnn_w_off),
                        (ds_st.markov_ctx.raw(), 0),
                        (s_in, 0),
                        (s_out, 0),
                        (ds_st.latent.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&sp))],
                    (ds_w.rank.div_ceil(4), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                let vp = InkDsMarkovVocabParams {
                    v: ds_w.vocab_unpadded as u32,
                    step: step as u32,
                    softcap: ds_w.softcap,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_vp1,
                    &[
                        (sc.logits.raw(), 0),
                        (w2_buf, w2_off),
                        (ds_w.markov_w2_bias_f32.raw(), 0),
                        (ds_st.latent.raw(), 0),
                        (ds_st.greedy_p1.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&vp))],
                    (256, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                MetalContext::dispatch_1d(
                    &enc,
                    pso_vp2,
                    &[
                        (ds_st.greedy_p1.raw(), 0),
                        (ds_st.draft_ids.raw(), 0),
                        (ds_st.slot_conf.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&vp))],
                    (1, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(&enc);
            }

            enc.endEncoding();
            cb.commit();
            crate::metal::wait_command_buffer_if(&cb, true);
            if let Some(err) = cb.error() {
                bail!(
                    "Metal CB failed in dspark_draft (greedy): {}",
                    err.localizedDescription()
                );
            }
            let ids = ds_st.draft_ids.as_slice::<u32>(1 + count)[1..1 + count].to_vec();
            let confs = ds_st.slot_conf.as_slice::<f32>(count).to_vec();
            Ok((ids, confs, None))
        } else {
            // 5b. Sampling mode: finish block + base_logits + markov_ctx first, then sample each
            //     Markov step with exact draft distribution `q_probs` for lossless verification!
            enc.endEncoding();
            cb.commit();
            crate::metal::wait_command_buffer_if(&cb, true);
            if let Some(err) = cb.error() {
                bail!(
                    "Metal CB failed in dspark_draft (sampling prep): {}",
                    err.localizedDescription()
                );
            }

            let pso_vlogits = self.ctx.pipeline("ink_ds_markov_vocab_logits_q8_0")?;
            let v_out = ds_w.vocab_unpadded;
            let draft_logits_off = max_slots * v_out * 4;
            let mut ids = Vec::with_capacity(count);
            let mut confs = Vec::with_capacity(count);
            let mut all_q_probs: Vec<Vec<f32>> = Vec::with_capacity(count);

            for step in 0..count {
                let (s_in, s_out) = if (step & 1) == 0 {
                    (ds_st.state_a.raw(), ds_st.state_b.raw())
                } else {
                    (ds_st.state_b.raw(), ds_st.state_a.raw())
                };
                let cb_s = self.ctx.new_command_buffer();
                let enc_s = MetalContext::new_concurrent_encoder(&cb_s);
                let sp = InkDsMarkovStepParams {
                    step: step as u32,
                    rank: ds_w.rank as u32,
                    n_blks_row: n_blks_row as u32,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    &enc_s,
                    pso_mrnn,
                    &[
                        (ds_st.draft_ids.raw(), 0),
                        (w1_buf, w1_off),
                        (rnn_w_buf, rnn_w_off),
                        (ds_st.markov_ctx.raw(), 0),
                        (s_in, 0),
                        (s_out, 0),
                        (ds_st.latent.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&sp))],
                    (ds_w.rank.div_ceil(4), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(&enc_s);

                let vp = InkDsMarkovVocabParams {
                    v: v_out as u32,
                    step: step as u32,
                    softcap: ds_w.softcap,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    &enc_s,
                    pso_vlogits,
                    &[
                        (sc.logits.raw(), 0),
                        (w2_buf, w2_off),
                        (ds_w.markov_w2_bias_f32.raw(), 0),
                        (ds_st.latent.raw(), 0),
                        (sc.logits.raw(), draft_logits_off),
                    ],
                    &[(5, bytemuck::bytes_of(&vp))],
                    (v_out.div_ceil(16), 1, 1),
                    (128, 1, 1),
                );
                enc_s.endEncoding();
                cb_s.commit();
                crate::metal::wait_command_buffer_if(&cb_s, true);
                if let Some(err) = cb_s.error() {
                    bail!(
                        "Metal CB failed in dspark_draft (sampling step {step}): {}",
                        err.localizedDescription()
                    );
                }

                let row_logits = &sc.logits.as_slice::<f32>((max_slots + 1) * v_out)
                    [max_slots * v_out..(max_slots + 1) * v_out];
                let q_probs = compute_probs_top_p(row_logits, sampling);
                let tok = sample_categorical(&q_probs, rng) as u32;
                let conf = q_probs.get(tok as usize).copied().unwrap_or(0.0);
                ds_st.draft_ids.as_mut_slice::<u32>(b)[step + 1] = tok;
                ids.push(tok);
                confs.push(conf);
                all_q_probs.push(q_probs);
            }
            Ok((ids, confs, Some(all_q_probs)))
        }
    }

    // -------------------------------------------------------------------------
    // 5-Layer IQ4_NL DFlash-2 Companion Drafter (`Kryzern/ember-engine`)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_mat_proj(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        d2_w: &InklingDFlash2Weights,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_t: &DFlash2MatTensor,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        let (w_buf, loc, split_q8) = w_t.resolve(&d2_w.slice);
        self.encode_quant_proj_split(enc, x_buf, x_off, w_buf, loc, split_q8, y_buf, y_off, m, k, t_len)
    }

    /// Encode DFlash-2 context KV commit for `rows` captured rows `[0..rows)` at positions
    /// `[start_pos .. start_pos + rows)`: `fc.weight` -> `hidden_norm` -> 5-layer ring K/V append.
    fn encode_dflash2_commit(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        d2_w: &InklingDFlash2Weights,
        d2_st: &InklingDFlash2State,
        start_pos: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let h = d2_w.hidden;
        let kvd = d2_w.n_kv * d2_w.head_dim;

        // All 5 DFlash-2 layers are SWA `w=2048` rings (`cap=2080`): skip older rows beyond `window`.
        let (row_off, l_pos, l_rows) = if rows > d2_w.window {
            let skip = rows - d2_w.window;
            (skip, start_pos + skip, d2_w.window)
        } else {
            (0usize, start_pos, rows)
        };
        let tap_byte_off = row_off * 4 * h * 2;

        // 1. `taps[row_off..row_off+l_rows, 4*H]` -> `fc.weight` -> `ctx_fc[l_rows, H]`
        self.encode_dflash2_mat_proj(
            enc,
            d2_w,
            d2_st.taps.raw(),
            tap_byte_off,
            &d2_w.fc,
            d2_st.ctx_fc.raw(),
            0,
            h,
            4 * h,
            l_rows,
        )?;
        MetalContext::barrier_all(enc);

        // 2. `hidden_norm` -> `ctx_norm[l_rows, H]`
        let np = InkNormParams {
            t: l_rows as u32,
            h: h as u32,
            eps: d2_w.eps,
            pad0: 0,
        };
        let pso_norm = self.ctx.pipeline("ink_rms_norm_bf16_to_bf16")?;
        MetalContext::dispatch_1d(
            enc,
            pso_norm,
            &[
                (d2_st.ctx_fc.raw(), 0),
                (d2_w.hidden_norm.raw(), 0),
                (d2_st.ctx_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&np))],
            (l_rows, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // 3. Project context K & V + per-head K RMSNorm + NeoX RoPE into all 5 SWA rings!
        let pso_kappend = self.ctx.pipeline("ink_ds_k_norm_rope_append_bf16")?;
        for (lw, lkv) in d2_w.layers.iter().zip(d2_st.layers.iter()) {
            self.encode_dflash2_mat_proj(
                enc,
                d2_w,
                d2_st.ctx_norm.raw(),
                0,
                &lw.k_proj,
                d2_st.ctx_k.raw(),
                0,
                kvd,
                h,
                l_rows,
            )?;
            self.encode_dflash2_mat_proj(
                enc,
                d2_w,
                d2_st.ctx_norm.raw(),
                0,
                &lw.v_proj,
                d2_st.ctx_v.raw(),
                0,
                kvd,
                h,
                l_rows,
            )?;
            MetalContext::barrier_all(enc);

            let rp = InkDsRopeParams {
                rows: l_rows as u32,
                start_pos: l_pos as u32,
                cap: lkv.cap as u32,
                n_heads: d2_w.n_heads as u32,
                n_kv: d2_w.n_kv as u32,
                is_ring: 1,
                eps: d2_w.eps,
                theta: d2_w.rope_theta,
            };
            MetalContext::dispatch_2d(
                enc,
                pso_kappend,
                &[
                    (d2_st.ctx_k.raw(), 0),
                    (d2_st.ctx_v.raw(), 0),
                    (lw.k_norm.raw(), 0),
                    (lkv.k_cache.raw(), 0),
                    (lkv.v_cache.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&rp))],
                (d2_w.n_kv, l_rows, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(enc);
        }
        Ok(())
    }

    /// Run a full 5-layer `IQ4_NL` DFlash-2 block-8 draft round in ONE Metal command buffer:
    ///   - 5 non-causal SWA-2048 layers with 2-tap grouped dynamic depthwise conv (`attn` + `mlp`)
    ///   - Un-softcapped target `lm_head` on slots `1..=count` + `hidden_projection` (`rank=256`)
    ///   - Exact 2-stage full-vocab Top-16 + sequential rank-256 CandidateSelector walk
    ///
    /// Returns `(draft_ids, slot_confs, Option<(q_ids [count*16], q_probs [count*16])>)`.
    /// In sampling mode (`temperature > 0`), the sparse top-16 `q` distribution enables
    /// mathematically lossless Leviathan rejection sampling against the target!
    pub fn dflash2_draft(
        &self,
        state: &mut InklingState,
        anchor_tok: u32,
        prefix_len: usize,
        draft_count: usize,
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(Vec<u32>, Vec<f32>, Option<(Vec<u32>, Vec<f32>)>)> {
        let d2_w = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow!("dflash2_draft called without loaded DFlash-2 companion"))?;
        let d2_st = state
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow!("dflash2_draft called without DFlash-2 state"))?;
        if d2_st.seq_pos != prefix_len {
            bail!(
                "DFlash-2 KV seq_pos ({}) out of sync with target prefix_len ({prefix_len})",
                d2_st.seq_pos
            );
        }
        let max_slots = d2_w.block_size - 1;
        let count = draft_count.clamp(1, max_slots);
        let b = count + 1;
        let h = d2_w.hidden;
        let qd = d2_w.n_heads * d2_w.head_dim;
        let kvd = d2_w.n_kv * d2_w.head_dim;
        let conv_out = 4 * (h / 16);
        let sc = &state.scratch;
        let greedy = sampling.temperature <= 0.0;

        // 1. Gather raw BF16 embeddings for `[anchor_tok, mask_tok, ..., mask_tok]` into `sc.emb_bf16`.
        let mut blk_toks = vec![d2_w.mask_token_id; b];
        blk_toks[0] = anchor_tok;
        {
            let mut emb_cache = self
                .embed_cache
                .lock()
                .map_err(|_| anyhow!("InklingEmbedCache mutex poisoned"))?;
            let emb_dst = sc.emb_bf16.as_mut_slice::<u16>(b * h);
            emb_cache.gather_bf16(&self.ssd, &blk_toks, emb_dst)?;
        }

        let pso_norm = self.ctx.pipeline("ink_rms_norm_bf16_to_bf16")?;
        let pso_gconv = self.ctx.pipeline("ink_d2_grouped_conv_bf16")?;
        let pso_qk_rope = self.ctx.pipeline("ink_ds_qk_norm_rope_bf16")?;
        let pso_attn_1 = self.ctx.pipeline("ink_ds_bidir_attn_single")?;
        let pso_attn_p = self.ctx.pipeline("ink_ds_bidir_attn_splitk_part")?;
        let pso_attn_r = self.ctx.pipeline("ink_ds_bidir_attn_splitk_reduce")?;
        let pso_swiglu = self.ctx.pipeline("ink_ds_swiglu_bf16")?;
        let pso_topk1 = self.ctx.pipeline("ink_d2_topk16_stage1")?;
        let pso_topk2 = self.ctx.pipeline("ink_d2_topk16_stage2")?;
        let pso_walk = self.ctx.pipeline("ink_d2_selector_walk")?;

        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        // 1a. Target `token_embd_norm` on `[B, H]` -> `d2_st.blk_h`
        let emb_np = InkNormParams {
            t: b as u32,
            h: h as u32,
            eps: self.hp.rms_eps,
            pad0: 0,
        };
        MetalContext::dispatch_1d(
            &enc,
            pso_norm,
            &[
                (sc.emb_bf16.raw(), 0),
                (self.tok_norm.buf.raw(), self.tok_norm.inner_offset),
                (d2_st.blk_h.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&emb_np))],
            (b, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        let d2_np = InkNormParams {
            t: b as u32,
            h: h as u32,
            eps: d2_w.eps,
            pad0: 0,
        };
        let conv_prep_p = InkD2ConvParams {
            b: b as u32,
            h: h as u32,
            side: 0,
            add_to_out: 0,
        };
        let conv_fin_p = InkD2ConvParams {
            b: b as u32,
            h: h as u32,
            side: 1,
            add_to_out: 1,
        };
        let gqa_ratio = d2_w.n_heads / d2_w.n_kv;
        let eff_ctx = prefix_len.min(d2_w.window);
        let n_splits = inkling_compute_attn_splits(b, eff_ctx, true, inkling_swa_half_splitk_enabled());

        // 2. Run all 5 DFlash-2 transformer layers with grouped dynamic depthwise convs!
        for (lw, lkv) in d2_w.layers.iter().zip(d2_st.layers.iter()) {
            // 2a. Pre-attention RMSNorm -> `blk_norm`
            MetalContext::dispatch_1d(
                &enc,
                pso_norm,
                &[
                    (d2_st.blk_h.raw(), 0),
                    (lw.attn_norm.raw(), 0),
                    (d2_st.blk_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&d2_np))],
                (b, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2b. `attention_conv.prepare`: coeff = proj(norm) -> grouped conv(norm, coeff, base, side=0) -> `blk_conv_in`
            self.encode_dflash2_mat_proj(
                &enc,
                d2_w,
                d2_st.blk_norm.raw(),
                0,
                &lw.attn_conv_proj,
                d2_st.blk_conv_coeff.raw(),
                0,
                conv_out,
                h,
                b,
            )?;
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_gconv,
                &[
                    (d2_st.blk_norm.raw(), 0),
                    (d2_st.blk_conv_coeff.raw(), 0),
                    (lw.attn_conv_base.raw(), 0),
                    (d2_st.blk_conv_in.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&conv_prep_p))],
                (h.div_ceil(256), b, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2c. Concurrent Q, K, V projections -> Q/K RMSNorm + RoPE -> non-causal SWA-2048 attention -> O proj
            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_conv_in.raw(), 0, &lw.q_proj, d2_st.blk_q_raw.raw(), 0, qd, h, b)?;
            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_conv_in.raw(), 0, &lw.k_proj, d2_st.blk_k_raw.raw(), 0, kvd, h, b)?;
            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_conv_in.raw(), 0, &lw.v_proj, d2_st.blk_v_blk.raw(), 0, kvd, h, b)?;
            MetalContext::barrier_all(&enc);

            let rp = InkDsRopeParams {
                rows: b as u32,
                start_pos: prefix_len as u32,
                cap: lkv.cap as u32,
                n_heads: d2_w.n_heads as u32,
                n_kv: d2_w.n_kv as u32,
                is_ring: 1,
                eps: d2_w.eps,
                theta: d2_w.rope_theta,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_qk_rope,
                &[
                    (d2_st.blk_q_raw.raw(), 0),
                    (d2_st.blk_k_raw.raw(), 0),
                    (lw.q_norm.raw(), 0),
                    (lw.k_norm.raw(), 0),
                    (d2_st.blk_q_rot.raw(), 0),
                    (d2_st.blk_k_blk.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&rp))],
                (d2_w.n_heads + d2_w.n_kv, b, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            let ap = InkDsAttnParams {
                b: b as u32,
                n_head: d2_w.n_heads as u32,
                n_head_kv: d2_w.n_kv as u32,
                head_dim: d2_w.head_dim as u32,
                prefix_len: prefix_len as u32,
                cap: lkv.cap as u32,
                is_ring: 1,
                window: d2_w.window as u32,
                n_splits: n_splits as u32,
                scale: 1.0f32 / (d2_w.head_dim as f32).sqrt(),
                pad0: 0,
                pad1: 0,
            };
            if n_splits == 1 {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_1,
                    &[
                        (d2_st.blk_q_rot.raw(), 0),
                        (lkv.k_cache.raw(), 0),
                        (lkv.v_cache.raw(), 0),
                        (d2_st.blk_k_blk.raw(), 0),
                        (d2_st.blk_v_blk.raw(), 0),
                        (d2_st.blk_attn.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&ap))],
                    (d2_w.n_kv, b, 1),
                    (32, gqa_ratio, 1),
                );
            } else {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_attn_p,
                    &[
                        (d2_st.blk_q_rot.raw(), 0),
                        (lkv.k_cache.raw(), 0),
                        (lkv.v_cache.raw(), 0),
                        (d2_st.blk_k_blk.raw(), 0),
                        (d2_st.blk_v_blk.raw(), 0),
                        (d2_st.attn_part_o.raw(), 0),
                        (d2_st.attn_part_ml.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&ap))],
                    (d2_w.n_kv, n_splits, b),
                    (32, gqa_ratio, 1),
                );
                MetalContext::barrier_all(&enc);
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_r,
                    &[
                        (d2_st.attn_part_o.raw(), 0),
                        (d2_st.attn_part_ml.raw(), 0),
                        (d2_st.blk_attn.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&ap))],
                    (d2_w.n_heads, b, 1),
                    (32, 1, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_attn.raw(), 0, &lw.o_proj, d2_st.blk_proj.raw(), 0, h, qd, b)?;
            MetalContext::barrier_all(&enc);

            // 2d. `attention_conv.finish` + residual add into `blk_h`
            MetalContext::dispatch_2d(
                &enc,
                pso_gconv,
                &[
                    (d2_st.blk_proj.raw(), 0),
                    (d2_st.blk_conv_coeff.raw(), 0),
                    (lw.attn_conv_base.raw(), 0),
                    (d2_st.blk_h.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&conv_fin_p))],
                (h.div_ceil(256), b, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2e. Post-attention RMSNorm + `mlp_conv.prepare`
            MetalContext::dispatch_1d(
                &enc,
                pso_norm,
                &[
                    (d2_st.blk_h.raw(), 0),
                    (lw.ffn_norm.raw(), 0),
                    (d2_st.blk_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&d2_np))],
                (b, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            self.encode_dflash2_mat_proj(
                &enc,
                d2_w,
                d2_st.blk_norm.raw(),
                0,
                &lw.mlp_conv_proj,
                d2_st.blk_conv_coeff.raw(),
                0,
                conv_out,
                h,
                b,
            )?;
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_gconv,
                &[
                    (d2_st.blk_norm.raw(), 0),
                    (d2_st.blk_conv_coeff.raw(), 0),
                    (lw.mlp_conv_base.raw(), 0),
                    (d2_st.blk_conv_in.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&conv_prep_p))],
                (h.div_ceil(256), b, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2f. SwiGLU MLP + `mlp_conv.finish` + residual add into `blk_h`
            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_conv_in.raw(), 0, &lw.mlp_gate, d2_st.blk_mlp_gate.raw(), 0, d2_w.ffn, h, b)?;
            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_conv_in.raw(), 0, &lw.mlp_up, d2_st.blk_mlp_up.raw(), 0, d2_w.ffn, h, b)?;
            MetalContext::barrier_all(&enc);

            let n_mlp = (b * d2_w.ffn) as u32;
            MetalContext::dispatch_1d(
                &enc,
                pso_swiglu,
                &[
                    (d2_st.blk_mlp_gate.raw(), 0),
                    (d2_st.blk_mlp_up.raw(), 0),
                    (d2_st.blk_mlp_out.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&n_mlp))],
                ((n_mlp as usize).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            self.encode_dflash2_mat_proj(&enc, d2_w, d2_st.blk_mlp_out.raw(), 0, &lw.mlp_down, d2_st.blk_proj.raw(), 0, h, d2_w.ffn, b)?;
            MetalContext::barrier_all(&enc);

            MetalContext::dispatch_2d(
                &enc,
                pso_gconv,
                &[
                    (d2_st.blk_proj.raw(), 0),
                    (d2_st.blk_conv_coeff.raw(), 0),
                    (lw.mlp_conv_base.raw(), 0),
                    (d2_st.blk_h.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&conv_fin_p))],
                (h.div_ceil(256), b, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
        }

        // 3. Final norm -> `d2_st.final_h[B, H]`, then concurrent un-softcapped target LM head
        //    AND `candidate_selector.hidden_projection` on rows `1..=count`!
        MetalContext::dispatch_1d(
            &enc,
            pso_norm,
            &[
                (d2_st.blk_h.raw(), 0),
                (d2_w.output_norm.raw(), 0),
                (d2_st.final_h.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&d2_np))],
            (b, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        let pred_off = h * 2; // skip anchor row 0 -> rows 1..=count
        self.encode_lm_head_from_ex(&enc, d2_st.final_h.raw(), pred_off, sc.logits.raw(), count, 0.0)?;
        self.encode_dflash2_mat_proj(
            &enc,
            d2_w,
            d2_st.final_h.raw(),
            pred_off,
            &d2_w.hidden_proj,
            d2_st.h_proj.raw(),
            0,
            d2_w.rank,
            h,
            count,
        )?;
        MetalContext::barrier_all(&enc);

        // 4. Exact 2-stage Top-16 over full vocab (`vocab_unpadded`) + rank-256 CandidateSelector walk!
        let tk_p = InkD2TopkParams {
            k: count as u32,
            n_vocab: d2_w.vocab_unpadded as u32,
            row_stride: d2_w.vocab_unpadded as u32,
            pad0: 0,
        };
        MetalContext::dispatch_2d(
            &enc,
            pso_topk1,
            &[
                (sc.logits.raw(), 0),
                (d2_st.s1_ids.raw(), 0),
                (d2_st.s1_vals.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&tk_p))],
            (128, count, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        MetalContext::dispatch_1d(
            &enc,
            pso_topk2,
            &[
                (d2_st.s1_ids.raw(), 0),
                (d2_st.s1_vals.raw(), 0),
                (d2_st.s2_ids.raw(), 0),
                (d2_st.s2_vals.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&tk_p))],
            (count, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        let (pred_buf, pred_cb_off) = d2_w.pred_codebook.buf_and_off(&d2_w.slice);
        let (succ_buf, succ_cb_off) = d2_w.succ_codebook.buf_and_off(&d2_w.slice);
        let sel_seed = rng.next_u64();
        let sel_p = InkD2SelectorParams {
            k: count as u32,
            rank: d2_w.rank as u32,
            anchor_tok,
            use_sampling: u32::from(!greedy),
            temperature: sampling.temperature,
            min_p: 0.0,
            unary_softcap: d2_w.unary_softcap,
            pad0: 0,
            seed: sel_seed,
            pad1: 0,
        };
        MetalContext::dispatch_1d(
            &enc,
            pso_walk,
            &[
                (d2_st.s2_ids.raw(), 0),
                (d2_st.s2_vals.raw(), 0),
                (d2_st.h_proj.raw(), 0),
                (pred_buf, pred_cb_off),
                (succ_buf, succ_cb_off),
                (d2_st.out_drafts.raw(), 0),
                (d2_st.out_conf.raw(), 0),
                (d2_st.out_q_ids.raw(), 0),
                (d2_st.out_q_probs.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&sel_p))],
            (1, 1, 1),
            (512, 1, 1),
        );

        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in dflash2_draft: {}",
                err.localizedDescription()
            );
        }

        let ids = d2_st.out_drafts.as_slice::<u32>(count).to_vec();
        let confs = d2_st.out_conf.as_slice::<f32>(count).to_vec();
        let sparse_q = if greedy {
            None
        } else {
            let q_ids = d2_st.out_q_ids.as_slice::<u32>(count * 16).to_vec();
            let q_probs = d2_st.out_q_probs.as_slice::<f32>(count * 16).to_vec();
            Some((q_ids, q_probs))
        };
        Ok((ids, confs, sparse_q))
    }

    /// Release ephemeral ANE + large prefill scratch buffers after prefill finishes.
    pub fn release_prefill_scratch(&self, state: &mut InklingState) -> Result<()> {
        if let Ok(mut guard) = self.ane.lock() {
            if let Some(ane) = guard.as_mut() {
                ane.release_scratch();
            }
        }
        state.shrink_scratch_after_prefill(
            &self.ctx.device,
            &self.hp,
            self.dspark.as_ref(),
            self.dflash2.as_ref(),
        )
    }

    /// Read row `row_idx` (`0..logit_rows`) of unpadded FP32 logits (`0..vocab_unpadded`).
    pub fn logits_row<'a>(&self, state: &'a InklingState, row_idx: usize) -> &'a [f32] {
        let v = self.hp.vocab_unpadded;
        let all = state.scratch.logits.as_slice::<f32>((row_idx + 1) * v);
        &all[row_idx * v..(row_idx + 1) * v]
    }
}

// =============================================================================
// High-Level InklingRuntime (Prefill + Standalone & ContextCopyOnly Decode)
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct InklingDecodeStats {
    pub tokens_generated: usize,
    pub decode_sec: f64,
    pub tok_per_sec: f64,
    pub verify_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub dspark_steps: usize,
    pub dspark_proposed: usize,
    pub dspark_accepted: usize,
    pub dflash2_steps: usize,
    pub dflash2_proposed: usize,
    pub dflash2_accepted: usize,
    pub short_spec_bursts: usize,
    pub short_spec_drafted: usize,
    pub short_spec_accepted: usize,
}

pub struct InklingRuntime {
    pub engine: InklingEngine,
    pub state: InklingState,
    pub context_copy_only: bool,
    pub reasoning_effort: String,
    pub load_ms: f64,
    pub global_sam: Option<Arc<GlobalSamCache>>,
    history: Vec<u32>,
    sam: SuffixAutomatonDrafter,
}

impl InklingRuntime {
    pub fn load(cfg: &InklingConfig) -> Result<(Self, Arc<InklingTokenizer>)> {
        let t0 = Instant::now();
        let (mut engine, gguf) = InklingEngine::load(&cfg.model_path)?;
        let tokenizer = Arc::new(InklingTokenizer::from_gguf(&gguf)?);
        {
            let sl_k = inkling_shortlist_k(engine.hp.vocab_unpadded);
            let sl_ids = build_shortlist_ids(
                engine.hp.vocab_unpadded,
                sl_k,
                &tokenizer.special_shortlist_ids(),
            );
            engine.set_shortlist_ids(&sl_ids)?;
        }
        let state = InklingState::new_with_drafters(
            &engine.ctx.device,
            &engine.hp,
            cfg.max_seq,
            engine.dspark.as_ref(),
            engine.dflash2.as_ref(),
        )?;
        {
            let mut state_bufs: Vec<&MtlBuffer> = Vec::with_capacity(state.slots.len() * 8 + 32);
            for sl in &state.slots {
                state_bufs.push(&sl.k_cache);
                state_bufs.push(&sl.v_cache);
                if let Some(ref ks) = sl.k_scales {
                    state_bufs.push(ks);
                }
                if let Some(ref vs) = sl.v_scales {
                    state_bufs.push(vs);
                }
                state_bufs.push(&sl.k_hist);
                state_bufs.push(&sl.v_hist);
                state_bufs.push(&sl.attn_post_hist);
                state_bufs.push(&sl.ffn_post_hist);
            }
            if let Some(ref ds_st) = state.dspark {
                for l in &ds_st.layers {
                    state_bufs.push(&l.k_cache);
                    state_bufs.push(&l.v_cache);
                }
            }
            if let Some(ref d2_st) = state.dflash2 {
                for l in &d2_st.layers {
                    state_bufs.push(&l.k_cache);
                    state_bufs.push(&l.v_cache);
                }
            }
            engine.ctx.register_resident(&state_bufs);
        }
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if !cfg.quiet {
            let ane_tag = if engine.ane_prefill_active() {
                " | ane_prefill=on(3x-loop-reuse)"
            } else {
                ""
            };
            let spec_tag = if cfg.context_copy_only {
                " | spec=ContextCopyOnly(7->15)"
            } else {
                ""
            };
            let kv_tag = match state.kv_mode {
                InklingKvQuantMode::Fp16 => "",
                InklingKvQuantMode::Q4Hybrid => " | kv=q4_hybrid",
            };
            let ds_tag = format!(" | dspark={}", engine.dspark_status_note());
            let d2_tag = if engine.dflash2_active() || inkling_dflash2_env_enabled() {
                format!(" | dflash2={}", engine.dflash2_status_note())
            } else {
                String::new()
            };
            eprintln!(
                "[Inkling-2-Mini] Loaded {} ({} phys / {} logical slots, H={}, 128E top-8, ctx={}) in {:.0} ms | RAM {:.2} GB (SSD-streamed token_embd){kv_tag}{ane_tag}{spec_tag}{ds_tag}{d2_tag}",
                cfg.model_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("inkling.gguf"),
                engine.hp.n_phys,
                engine.hp.n_slots,
                engine.hp.hidden,
                cfg.max_seq,
                load_ms,
                engine.active_ram_bytes(&state) as f64 / 1e9,
            );
        }

        Ok((
            Self {
                engine,
                state,
                context_copy_only: cfg.context_copy_only,
                reasoning_effort: cfg.reasoning_effort.clone(),
                load_ms,
                global_sam: None,
                history: Vec::new(),
                sam: SuffixAutomatonDrafter::new(),
            },
            tokenizer,
        ))
    }

    pub fn active_ram_bytes(&self) -> usize {
        self.engine.active_ram_bytes(&self.state)
    }

    /// Prefill `prompt_ids` in chunks (choosing ANE-aligned buckets `{512, 256, 128}` when active),
    /// release ephemeral prefill scratch, and sample/argmax the first generated token.
    pub fn prefill(
        &mut self,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(u32, f64)> {
        self.prefill_with_grammar(prompt_ids, sampling, rng, None, None)
    }

    /// Prefill `prompt_ids` with optional [`InklingGrammarGuard`] structured-output constraint.
    pub fn prefill_with_grammar(
        &mut self,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        rng: &mut Rng64,
        mut grammar: Option<&mut InklingGrammarGuard>,
        grammar_tok: Option<&InklingTokenizer>,
    ) -> Result<(u32, f64)> {
        if prompt_ids.is_empty() {
            bail!("Cannot prefill empty prompt");
        }
        self.state.reset(&self.engine.hp);
        self.history.clear();
        self.history.extend_from_slice(prompt_ids);
        self.sam.reset();
        self.sam.feed_slice(prompt_ids);

        let t0 = Instant::now();
        let total = prompt_ids.len();
        let greedy = sampling.temperature <= 0.0;
        let grammar_active = grammar.as_deref().is_some_and(|g| !g.is_bypassed());
        let ane_on = self.engine.ane_prefill_active();
        let drafter_on = self.engine.drafter_active();

        let mut offset = 0usize;
        let mut last_argmax: Option<u32> = None;
        while offset < total {
            let rem = total - offset;
            let chunk = if ane_on {
                if rem >= 512 {
                    512
                } else if rem >= 256 {
                    256
                } else if rem >= 128 {
                    128
                } else {
                    rem
                }
            } else {
                rem.min(INKLING_DEFAULT_PREFILL_CHUNK)
            };
            let is_last = offset + chunk == total;
            last_argmax = self.engine.forward_tokens_dspark(
                &mut self.state,
                &prompt_ids[offset..offset + chunk],
                if is_last { 1 } else { 0 },
                false,
                is_last && greedy && !grammar_active,
                drafter_on,
                drafter_on,
            )?;
            offset += chunk;
        }

        let first_tok = if let (Some(guard), Some(tk)) = (grammar.as_deref_mut(), grammar_tok)
            && !guard.is_bypassed()
        {
            let logits = self.engine.logits_row(&self.state, 0);
            guard.select_token(logits, sampling, rng, |id| tk.decode_token_piece(id))
        } else if greedy {
            last_argmax.unwrap_or_else(|| {
                let logits = self.engine.logits_row(&self.state, 0);
                sample_from_logits(logits, sampling, rng) as u32
            })
        } else {
            let logits = self.engine.logits_row(&self.state, 0);
            sample_from_logits(logits, sampling, rng) as u32
        };

        // Release ephemeral ANE + prefill scratch buffers immediately so decode RAM stays minimal!
        self.engine.release_prefill_scratch(&mut self.state)?;
        let pp_sec = t0.elapsed().as_secs_f64();
        Ok((first_tok, pp_sec))
    }

    /// Decode up to `max_tokens` starting from `first_tok`, using zero-RAM `ContextCopyOnly`
    /// speculation (`ContextCopyWindow` `7->15` + `SuffixAutomatonDrafter`) when enabled,
    /// falling back to short-vocab self-speculative `lm_head` amortization (`INKLING_SHORT_SPEC`)
    /// during standalone greedy decode!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_logprobs<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_spec: bool,
        eos_set: &HashSet<u32>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        top_logprobs: Option<usize>,
        lp_tok: Option<&InklingTokenizer>,
        on_token: F,
    ) -> Result<InklingDecodeStats>
    where
        F: FnMut(u32, Option<TokenLogprob>) -> bool,
    {
        self.decode_with_grammar(
            first_tok,
            max_tokens,
            use_spec,
            eos_set,
            sampling,
            rng,
            top_logprobs,
            lp_tok,
            None,
            None,
            on_token,
        )
    }

    /// Decode up to `max_tokens` with optional [`InklingGrammarGuard`] (JSON grammar + automatic
    /// tool-call escape), `ContextCopyOnly` speculation, and short-vocab self-speculative `lm_head`
    /// amortization (`INKLING_SHORT_SPEC`, default on for greedy decode).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_grammar<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_spec: bool,
        eos_set: &HashSet<u32>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        top_logprobs: Option<usize>,
        lp_tok: Option<&InklingTokenizer>,
        mut grammar: Option<&mut InklingGrammarGuard>,
        grammar_tok: Option<&InklingTokenizer>,
        mut on_token: F,
    ) -> Result<InklingDecodeStats>
    where
        F: FnMut(u32, Option<TokenLogprob>) -> bool,
    {
        let mut stats = InklingDecodeStats::default();
        if max_tokens == 0 {
            return Ok(stats);
        }

        let t_start = Instant::now();
        let greedy = sampling.temperature <= 0.0;
        let want_lp = top_logprobs.is_some();
        let short_spec_env = inkling_short_spec_enabled();
        let short_spec_k = inkling_short_spec_k();
        let engine_short_spec_ok = self.engine.supports_short_spec();

        // Emit first_tok (already sampled from prefill logits)
        let first_lp = if let (Some(k), Some(tk)) = (top_logprobs, lp_tok) {
            let logits = self.engine.logits_row(&self.state, 0);
            Some(compute_token_logprob(logits, first_tok, k, |id| {
                tk.decode_token_piece(id).unwrap_or_default()
            }))
        } else {
            None
        };
        stats.tokens_generated += 1;
        let mut cur_tok = first_tok;
        if eos_set.contains(&cur_tok) || !on_token(cur_tok, first_lp) || stats.tokens_generated >= max_tokens {
            stats.decode_sec = t_start.elapsed().as_secs_f64();
            stats.tok_per_sec = stats.tokens_generated as f64 / stats.decode_sec.max(1e-6);
            return Ok(stats);
        }
        self.history.push(cur_tok);
        self.sam.feed_token(cur_tok);

        let mut copy_win = ContextCopyWindow::default();
        let dspark_loaded = self.engine.dspark_active();
        let dflash2_loaded = self.engine.dflash2_active();
        let drafter_loaded = dspark_loaded || dflash2_loaded;

        while stats.tokens_generated < max_tokens && self.state.seq_pos + 1 < self.state.max_seq {
            let grammar_active = grammar.as_deref().is_some_and(|g| !g.is_bypassed());
            let spec_active = use_spec && !want_lp && !grammar_active;
            let dflash2_active =
                use_spec && dflash2_loaded && !want_lp && !grammar_active;
            let dspark_active =
                use_spec && dspark_loaded && !dflash2_active && !want_lp && !grammar_active;
            let short_spec_active = greedy
                && !want_lp
                && !grammar_active
                && !dspark_active
                && !dflash2_active
                && short_spec_env
                && short_spec_k >= 2
                && engine_short_spec_ok;

            let rem_tokens = max_tokens - stats.tokens_generated;
            let rem_ctx = self.state.max_seq - self.state.seq_pos - 1;
            let max_draft = if spec_active {
                let cap = copy_win
                    .current_window(MAX_PROMPT_LOOKUP_DRAFT)
                    .min(INKLING_MAX_VERIFY_T - 1);
                cap.min(rem_tokens.saturating_sub(1)).min(rem_ctx)
            } else {
                0
            };

            let draft: Vec<u32> = if max_draft >= 2 {
                self.sam
                    .propose(max_draft)
                    .or_else(|| {
                        self.global_sam
                            .as_ref()
                            .and_then(|gsam| gsam.propose_suffix(&self.history, max_draft))
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            if draft.len() >= 2 {
                // 1. ContextCopyOnly speculative verification: verify `[cur_tok, draft[0], ..., draft[m-1]]`!
                let mut batch = Vec::with_capacity(1 + draft.len());
                batch.push(cur_tok);
                batch.extend_from_slice(&draft);
                let b_len = batch.len();

                self.engine.forward_tokens_dspark(
                    &mut self.state,
                    &batch,
                    b_len,
                    true,
                    false,
                    drafter_loaded,
                    false,
                )?;
                stats.verify_steps += 1;
                stats.draft_proposed += draft.len();

                let mut accepted = 0usize;
                let mut next_tok = 0u32;
                let mut stopped = false;

                for (i, &cand) in draft.iter().enumerate() {
                    let logits = self.engine.logits_row(&self.state, i);
                    let target_tok = if greedy {
                        sample_from_logits(logits, sampling, rng) as u32
                    } else {
                        let probs = compute_probs_top_p(logits, sampling);
                        let p_cand = probs.get(cand as usize).copied().unwrap_or(0.0);
                        if rng.next_f32() < p_cand {
                            cand
                        } else {
                            sample_categorical(&probs, rng) as u32
                        }
                    };
                    if target_tok == cand {
                        accepted += 1;
                        stats.draft_accepted += 1;
                        stats.tokens_generated += 1;
                        self.history.push(cand);
                        self.sam.feed_token(cand);
                        if eos_set.contains(&cand) || !on_token(cand, None) || stats.tokens_generated >= max_tokens {
                            next_tok = cand;
                            stopped = true;
                            break;
                        }
                    } else {
                        next_tok = target_tok;
                        break;
                    }
                }

                // If all drafted tokens matched and we haven't stopped, sample bonus token from row `draft.len()`!
                if !stopped && accepted == draft.len() {
                    let bonus_logits = self.engine.logits_row(&self.state, draft.len());
                    next_tok = sample_from_logits(bonus_logits, sampling, rng) as u32;
                }

                copy_win.observe(draft.len(), accepted);
                self.sam.observe_outcome(draft.len(), accepted);

                // Commit EXACT `1 + accepted` tokens to KV, short-conv, and drafter KV!
                let n_keep = 1 + accepted;
                self.engine
                    .commit_verify_state_ex(&mut self.state, n_keep, drafter_loaded)?;

                if stopped {
                    break;
                }

                // Emit the correction / bonus token `next_tok`
                stats.tokens_generated += 1;
                cur_tok = next_tok;
                if eos_set.contains(&cur_tok) || !on_token(cur_tok, None) || stats.tokens_generated >= max_tokens {
                    break;
                }
                self.history.push(cur_tok);
                self.sam.feed_token(cur_tok);
                continue;
            } else if spec_active {
                copy_win.observe_miss();
            }

            // 1c. 5-Layer IQ4_NL DFlash-2 Companion Speculative Drafting (`Kryzern/ember-engine`):
            //     Runs 5-layer SWA-2048 non-causal block-8 + dynamic grouped conv + rank-256
            //     CandidateSelector and verifies with 100% lossless greedy / sparse-16 rejection!
            if dflash2_active && rem_tokens >= 2 && rem_ctx >= 2 {
                let d2_max_draft = self
                    .engine
                    .dflash2
                    .as_ref()
                    .map(|d| d.block_size - 1)
                    .unwrap_or(0)
                    .min(rem_tokens.saturating_sub(1))
                    .min(rem_ctx);
                if d2_max_draft >= 2 {
                    let prefix_len = self.state.seq_pos;
                    let (d2_ids, d2_confs, d2_sparse_q) = self.engine.dflash2_draft(
                        &mut self.state,
                        cur_tok,
                        prefix_len,
                        d2_max_draft,
                        sampling,
                        rng,
                    )?;
                    let use_k = if let Ok(raw) = std::env::var("INKLING_DFLASH2_FIXED_DRAFTS") {
                        raw.trim()
                            .parse::<usize>()
                            .map(|n| n.clamp(1, d2_ids.len()))
                            .unwrap_or_else(|_| dspark_choose_verify_drafts(&d2_confs, d2_ids.len()))
                    } else {
                        dspark_choose_verify_drafts(&d2_confs, d2_ids.len())
                    };
                    let d2_draft = &d2_ids[..use_k];

                    let mut batch = Vec::with_capacity(1 + use_k);
                    batch.push(cur_tok);
                    batch.extend_from_slice(d2_draft);
                    let b_len = batch.len();

                    self.engine.forward_tokens_dspark(
                        &mut self.state,
                        &batch,
                        b_len,
                        true,
                        false,
                        true,
                        false,
                    )?;
                    stats.verify_steps += 1;
                    stats.draft_proposed += use_k;
                    stats.dflash2_steps += 1;
                    stats.dflash2_proposed += use_k;

                    let mut accepted = 0usize;
                    let mut next_tok = 0u32;
                    let mut stopped = false;

                    for (i, &cand) in d2_draft.iter().enumerate() {
                        let logits = self.engine.logits_row(&self.state, i);
                        let (is_acc, corr_tok) = if greedy {
                            let tgt = sample_from_logits(logits, sampling, rng) as u32;
                            (tgt == cand, tgt)
                        } else {
                            // Exact sparse-16 Leviathan/Chen rejection sampling:
                            // accept with min(1, p(cand)/q(cand)); on reject, sample normalized max(0, p - q).
                            let p = compute_probs_top_p(logits, sampling);
                            let p_c = p.get(cand as usize).copied().unwrap_or(0.0);
                            if let Some((ref all_q_ids, ref all_q_probs)) = d2_sparse_q {
                                let q_ids = &all_q_ids[i * 16..(i + 1) * 16];
                                let q_probs = &all_q_probs[i * 16..(i + 1) * 16];
                                let mut q_c = 0.0f32;
                                for j in 0..16 {
                                    if q_ids[j] == cand {
                                        q_c += q_probs[j];
                                    }
                                }
                                let acc_prob = if q_c > 1e-12 {
                                    (p_c / q_c).min(1.0)
                                } else {
                                    0.0
                                };
                                if rng.next_f32() < acc_prob {
                                    (true, cand)
                                } else {
                                    let mut res = p.clone();
                                    for j in 0..16 {
                                        let vid = q_ids[j] as usize;
                                        if vid < res.len() {
                                            res[vid] = (res[vid] - q_probs[j]).max(0.0);
                                        }
                                    }
                                    let rsum: f32 = res.iter().sum();
                                    let tok = if rsum > 1e-12 {
                                        let inv = 1.0 / rsum;
                                        for v in &mut res {
                                            *v *= inv;
                                        }
                                        sample_categorical(&res, rng) as u32
                                    } else {
                                        sample_categorical(&p, rng) as u32
                                    };
                                    (false, tok)
                                }
                            } else {
                                (false, sample_categorical(&p, rng) as u32)
                            }
                        };

                        if is_acc {
                            accepted += 1;
                            stats.draft_accepted += 1;
                            stats.dflash2_accepted += 1;
                            stats.tokens_generated += 1;
                            self.history.push(cand);
                            self.sam.feed_token(cand);
                            if eos_set.contains(&cand)
                                || !on_token(cand, None)
                                || stats.tokens_generated >= max_tokens
                            {
                                next_tok = cand;
                                stopped = true;
                                break;
                            }
                        } else {
                            next_tok = corr_tok;
                            break;
                        }
                    }

                    if !stopped && accepted == use_k {
                        let bonus_logits = self.engine.logits_row(&self.state, use_k);
                        next_tok = sample_from_logits(bonus_logits, sampling, rng) as u32;
                    }

                    let n_keep = 1 + accepted;
                    self.engine
                        .commit_verify_state_ex(&mut self.state, n_keep, true)?;

                    if stopped {
                        break;
                    }

                    stats.tokens_generated += 1;
                    cur_tok = next_tok;
                    if eos_set.contains(&cur_tok)
                        || !on_token(cur_tok, None)
                        || stats.tokens_generated >= max_tokens
                    {
                        break;
                    }
                    self.history.push(cur_tok);
                    self.sam.feed_token(cur_tok);
                    continue;
                }
            }

            // 1b. GGUF DSpark Companion Speculative Drafting (`DeeStiz/quench` PR #246):
            //     Runs 3-layer bidirectional block-8 + Markov RNN drafter and verifies with
            //     100% lossless exact greedy / Leviathan rejection sampling!
            if dspark_active && rem_tokens >= 2 && rem_ctx >= 2 {
                let ds_max_draft = self
                    .engine
                    .dspark
                    .as_ref()
                    .map(|d| d.block_size - 1)
                    .unwrap_or(0)
                    .min(rem_tokens.saturating_sub(1))
                    .min(rem_ctx);
                if ds_max_draft >= 2 {
                    let prefix_len = self.state.seq_pos;
                    let (ds_ids, ds_confs, ds_q_probs) = self.engine.dspark_draft(
                        &mut self.state,
                        cur_tok,
                        prefix_len,
                        ds_max_draft,
                        sampling,
                        rng,
                    )?;
                    let use_k = dspark_choose_verify_drafts(&ds_confs, ds_ids.len());
                    let ds_draft = &ds_ids[..use_k];

                    let mut batch = Vec::with_capacity(1 + use_k);
                    batch.push(cur_tok);
                    batch.extend_from_slice(ds_draft);
                    let b_len = batch.len();

                    self.engine.forward_tokens_dspark(
                        &mut self.state,
                        &batch,
                        b_len,
                        true,
                        false,
                        true,
                        false,
                    )?;
                    stats.verify_steps += 1;
                    stats.draft_proposed += use_k;
                    stats.dspark_steps += 1;
                    stats.dspark_proposed += use_k;

                    let mut accepted = 0usize;
                    let mut next_tok = 0u32;
                    let mut stopped = false;

                    for (i, &cand) in ds_draft.iter().enumerate() {
                        let logits = self.engine.logits_row(&self.state, i);
                        let (is_acc, corr_tok) = if greedy {
                            let tgt = sample_from_logits(logits, sampling, rng) as u32;
                            (tgt == cand, tgt)
                        } else {
                            // Exact Leviathan/Chen rejection sampling: accept with min(1, p(c)/q(c));
                            // on reject, sample from normalized max(0, p - q).
                            let p = compute_probs_top_p(logits, sampling);
                            let q = ds_q_probs
                                .as_ref()
                                .and_then(|v| v.get(i))
                                .map(|v| v.as_slice());
                            let p_c = p.get(cand as usize).copied().unwrap_or(0.0);
                            let q_c = q
                                .and_then(|qv| qv.get(cand as usize).copied())
                                .unwrap_or(1.0)
                                .max(1e-12);
                            let acc_prob = (p_c / q_c).min(1.0);
                            if rng.next_f32() < acc_prob {
                                (true, cand)
                            } else if let Some(qv) = q {
                                let mut res = vec![0.0f32; p.len()];
                                let mut rsum = 0.0f32;
                                for idx in 0..p.len() {
                                    let d = (p[idx] - qv.get(idx).copied().unwrap_or(0.0)).max(0.0);
                                    res[idx] = d;
                                    rsum += d;
                                }
                                let tok = if rsum > 1e-12 {
                                    let inv = 1.0 / rsum;
                                    for v in &mut res {
                                        *v *= inv;
                                    }
                                    sample_categorical(&res, rng) as u32
                                } else {
                                    sample_categorical(&p, rng) as u32
                                };
                                (false, tok)
                            } else {
                                (false, sample_categorical(&p, rng) as u32)
                            }
                        };

                        if is_acc {
                            accepted += 1;
                            stats.draft_accepted += 1;
                            stats.dspark_accepted += 1;
                            stats.tokens_generated += 1;
                            self.history.push(cand);
                            self.sam.feed_token(cand);
                            if eos_set.contains(&cand)
                                || !on_token(cand, None)
                                || stats.tokens_generated >= max_tokens
                            {
                                next_tok = cand;
                                stopped = true;
                                break;
                            }
                        } else {
                            next_tok = corr_tok;
                            break;
                        }
                    }

                    if !stopped && accepted == use_k {
                        let bonus_logits = self.engine.logits_row(&self.state, use_k);
                        next_tok = sample_from_logits(bonus_logits, sampling, rng) as u32;
                    }

                    let n_keep = 1 + accepted;
                    self.engine
                        .commit_verify_state_ex(&mut self.state, n_keep, true)?;

                    if stopped {
                        break;
                    }

                    stats.tokens_generated += 1;
                    cur_tok = next_tok;
                    if eos_set.contains(&cur_tok)
                        || !on_token(cur_tok, None)
                        || stats.tokens_generated >= max_tokens
                    {
                        break;
                    }
                    self.history.push(cur_tok);
                    self.sam.feed_token(cur_tok);
                    continue;
                }
            }

            // 2. Short-Vocab Self-Speculative `lm_head` Amortization (`koshibatRL/dram-per-token`):
            //    Run `K` sequential trunk steps with the ~50x smaller 4096-row shortlist `lm_head`,
            //    then ONE batched `M=K` full-vocab `output.weight` GEMM + per-row GPU argmax!
            if short_spec_active {
                let rem_ctx_steps = self.state.max_seq.saturating_sub(self.state.seq_pos);
                let burst_k = short_spec_k.min(rem_tokens).min(rem_ctx_steps);
                if burst_k >= 2 {
                    let pos_0 = self.state.seq_pos;
                    let mut step_tok = cur_tok;
                    let mut drafted: Vec<u32> = Vec::with_capacity(burst_k);
                    let mut steps_run = 0usize;
                    let mut verified_opt: Option<Vec<u32>> = None;

                    for s in 0..burst_k {
                        let is_last = s + 1 == burst_k;
                        self.engine.forward_short_spec_step(
                            &mut self.state,
                            step_tok,
                            s,
                            s == 0,
                            !is_last,
                            if is_last { burst_k } else { 0 },
                        )?;
                        steps_run = s + 1;

                        if is_last {
                            verified_opt = Some(self.engine.read_argmax_batch(&self.state, burst_k));
                        } else {
                            let d_tok = self.engine.read_argmax_batch(&self.state, 1)[0];
                            drafted.push(d_tok);
                            step_tok = d_tok;
                            if eos_set.contains(&d_tok) {
                                verified_opt =
                                    Some(self.engine.verify_short_spec_batch(&mut self.state, steps_run)?);
                                break;
                            }
                        }
                    }

                    let verified = verified_opt.unwrap_or_default();
                    stats.short_spec_bursts += 1;
                    stats.short_spec_drafted += steps_run.saturating_sub(1);

                    let mut n_keep = 0usize;
                    let mut stopped = false;
                    let mut next_cur_tok = cur_tok;
                    for (j, &tok) in verified.iter().enumerate().take(steps_run) {
                        n_keep = j + 1;
                        stats.tokens_generated += 1;
                        next_cur_tok = tok;
                        if eos_set.contains(&tok)
                            || !on_token(tok, None)
                            || stats.tokens_generated >= max_tokens
                        {
                            stopped = true;
                            break;
                        }
                        self.history.push(tok);
                        self.sam.feed_token(tok);
                        if j + 1 < steps_run {
                            if drafted[j] == tok {
                                stats.short_spec_accepted += 1;
                            } else {
                                // First mismatch at `j`: `t_0..=t_j` are 100% exact; roll back
                                // `seq_pos` and all 48 short-conv histories cleanly to `pos_0 + j + 1`.
                                break;
                            }
                        }
                    }

                    if n_keep < steps_run {
                        self.engine
                            .rollback_short_spec_state(&mut self.state, pos_0, n_keep)?;
                    }
                    cur_tok = next_cur_tok;
                    if stopped {
                        break;
                    }
                    continue;
                }
            }

            // 3. Standard T=1 decode step (sampling, logprobs, active JSON grammar, or final token)
            let am = self.engine.forward_tokens_dspark(
                &mut self.state,
                &[cur_tok],
                1,
                false,
                greedy && !want_lp && !grammar_active,
                drafter_loaded,
                drafter_loaded,
            )?;
            let next_tok = if let (Some(guard), Some(tk)) = (grammar.as_deref_mut(), grammar_tok)
                && !guard.is_bypassed()
            {
                let logits = self.engine.logits_row(&self.state, 0);
                guard.select_token(logits, sampling, rng, |id| tk.decode_token_piece(id))
            } else if greedy && !want_lp {
                am.unwrap_or_else(|| {
                    sample_from_logits(self.engine.logits_row(&self.state, 0), sampling, rng) as u32
                })
            } else {
                sample_from_logits(self.engine.logits_row(&self.state, 0), sampling, rng) as u32
            };

            let lp_entry = if let (Some(k), Some(tk)) = (top_logprobs, lp_tok) {
                let logits = self.engine.logits_row(&self.state, 0);
                Some(compute_token_logprob(logits, next_tok, k, |id| {
                    tk.decode_token_piece(id).unwrap_or_default()
                }))
            } else {
                None
            };

            stats.tokens_generated += 1;
            cur_tok = next_tok;
            if eos_set.contains(&cur_tok) || !on_token(cur_tok, lp_entry) || stats.tokens_generated >= max_tokens {
                break;
            }
            self.history.push(cur_tok);
            self.sam.feed_token(cur_tok);
        }

        stats.decode_sec = t_start.elapsed().as_secs_f64();
        stats.tok_per_sec = stats.tokens_generated as f64 / stats.decode_sec.max(1e-6);
        Ok(stats)
    }
}

// =============================================================================
// Server Integration (`InferenceBackend` for `pewter serve`)
// =============================================================================

pub struct InklingBundle {
    model_id: String,
    runtime: Mutex<InklingRuntime>,
    tokenizer: Arc<InklingTokenizer>,
    telemetry: Option<TelemetryStore>,
    sysmon: Mutex<SysMonitor>,
}

impl InklingBundle {
    pub fn load(cfg: InklingConfig) -> Result<Self> {
        let (rt, tokenizer) = InklingRuntime::load(&cfg)?;
        Ok(Self {
            model_id: INKLING_MODEL_ID.to_string(),
            runtime: Mutex::new(rt),
            tokenizer,
            telemetry: None,
            sysmon: Mutex::new(SysMonitor::new()),
        })
    }

    pub fn with_telemetry(mut self, store: TelemetryStore) -> Self {
        self.telemetry = Some(store);
        self
    }

    pub fn build_config_info(&self, bind_addr: &str, stuck_mode: &str) -> EngineConfigInfo {
        let rt = self.runtime.lock().expect("InklingRuntime mutex poisoned");
        EngineConfigInfo {
            model_id: self.model_id.clone(),
            quant_label: if rt.context_copy_only {
                "GSQ-RCO-IQ2_S+CopyOnly".to_string()
            } else {
                "GSQ-RCO-IQ2_S".to_string()
            },
            embed_mode: "SsdStream".to_string(),
            engram_mode: "none".to_string(),
            experts_mode: "resident-loop3x".to_string(),
            dflash_enabled: rt.context_copy_only,
            adaptive_draft: rt.context_copy_only,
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

impl InferenceBackend for InklingBundle {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn attach_global_sam(&self, sam: Arc<GlobalSamCache>) {
        if let Ok(mut rt) = self.runtime.lock() {
            rt.global_sam = Some(sam);
        }
    }

    fn count_tokens(&self, req: &crate::server::CountTokensInput) -> Result<usize> {
        let effort = InklingTokenizer::resolve_effort_str(
            req.reasoning_effort.as_deref(),
            req.enable_thinking,
        );
        let rendered = if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                effort,
                req.tools.as_deref(),
            )
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effort, req.tools.as_deref())
        };
        Ok(self.tokenizer.encode(&rendered)?.len())
    }

    fn generate_stream(
        &self,
        req: GenRequest,
        tx: mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()> {
        let mut rt = self
            .runtime
            .lock()
            .map_err(|_| anyhow!("InklingRuntime mutex poisoned"))?;

        let configured = (!rt.reasoning_effort.is_empty()).then_some(rt.reasoning_effort.as_str());
        let effort = InklingTokenizer::resolve_effort_str(
            req.reasoning_effort.as_deref().or(configured),
            req.enable_thinking,
        );

        if let Some(ref store) = self.telemetry {
            let kv_bytes = rt.state.kv_bytes();
            let weights_gb = rt
                .active_ram_bytes()
                .saturating_sub(kv_bytes) as f64
                / 1e9;
            store.update_memory_breakdown(weights_gb, kv_bytes as f64 / 1e9);
        }

        let rendered = if let Some(ref raw) = req.raw_prompt {
            raw.clone()
        } else if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                effort,
                req.tools.as_deref(),
            )
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effort, req.tools.as_deref())
        };
        let prompt_ids = self.tokenizer.encode(&rendered)?;
        let prompt_len = prompt_ids.len();
        if tx.is_closed() {
            return Err(anyhow!("{}", crate::server::CLIENT_DISCONNECTED_ERR));
        }

        let sampling = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
        };
        let mut rng = Rng64::from_entropy();
        let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
        let json_think_budget = if req.enable_thinking {
            ((req.max_tokens / 2).clamp(64, 4096)) * 4
        } else {
            0
        };
        let mut grammar_guard = req.response_format.as_ref().map(|spec| {
            InklingGrammarGuard::new(
                spec,
                InklingGrammarControlIds::from_tokenizer(&self.tokenizer),
                has_tools,
                req.enable_thinking,
                json_think_budget,
            )
        });
        let use_spec = req.use_dflash && rt.context_copy_only && !req.logprobs;

        if let Some(ref store) = self.telemetry {
            store.begin_prefill(prompt_len, 0);
        }
        let (first_tok, pp_sec) = rt.prefill_with_grammar(
            &prompt_ids,
            sampling,
            &mut rng,
            grammar_guard.as_mut(),
            Some(self.tokenizer.as_ref()),
        )?;
        if let Some(ref store) = self.telemetry {
            store.finish_prefill(prompt_len, 0, pp_sec);
        }

        let mut eos_set = HashSet::new();
        eos_set.insert(self.tokenizer.eos_id);
        eos_set.insert(self.tokenizer.eot_id);

        let tok_ref = self.tokenizer.clone();
        let mut stream_dec = InklingStreamDecoder::new(req.enable_thinking);
        let mut full_emitted = String::new();
        let mut emitted_len = 0usize;
        let stop_seqs = req.stop.clone();
        let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut hit_custom_stop = false;
        let t_dec = Instant::now();
        let mut token_count = 0usize;
        let lp_opt = req.logprobs.then_some(req.top_logprobs);
        let lp_tok_ref = req.logprobs.then_some(self.tokenizer.as_ref());
        let mut pending_lps: Vec<TokenLogprob> = Vec::new();

        let stats = rt.decode_with_grammar(
            first_tok,
            req.max_tokens,
            use_spec,
            &eos_set,
            sampling,
            &mut rng,
            lp_opt,
            lp_tok_ref,
            grammar_guard.as_mut(),
            Some(self.tokenizer.as_ref()),
            |tid, lp| {
                token_count += 1;
                if let Some(entry) = lp {
                    pending_lps.push(entry);
                }
                let piece = stream_dec.push_token(&tok_ref, tid);
                if !piece.is_empty() {
                    full_emitted.push_str(&piece);
                    if !stop_seqs.is_empty() {
                        for seq in &stop_seqs {
                            if !seq.is_empty()
                                && let Some(pos) = full_emitted.find(seq.as_str())
                            {
                                let tail = if pos > emitted_len {
                                    full_emitted[emitted_len..pos].to_string()
                                } else {
                                    String::new()
                                };
                                emitted_len = pos;
                                hit_custom_stop = true;
                                if !tail.is_empty() {
                                    let _ = tx.send(Ok(GenChunk {
                                        text: tail,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: token_count,
                                        tok_per_sec: token_count as f64
                                            / t_dec.elapsed().as_secs_f64().max(1e-6),
                                        token_logprobs: (!pending_lps.is_empty())
                                            .then(|| std::mem::take(&mut pending_lps)),
                                    }));
                                }
                                return false;
                            }
                        }
                    }
                    let safe_end = full_emitted.len().saturating_sub(max_stop_len);
                    let mut flush_to = safe_end;
                    while flush_to > emitted_len && !full_emitted.is_char_boundary(flush_to) {
                        flush_to -= 1;
                    }
                    if flush_to > emitted_len {
                        let out = full_emitted[emitted_len..flush_to].to_string();
                        emitted_len = flush_to;
                        let _ = tx.send(Ok(GenChunk {
                            text: out,
                            finish_reason: None,
                            prompt_tokens: prompt_len,
                            completion_tokens: token_count,
                            tok_per_sec: token_count as f64
                                / t_dec.elapsed().as_secs_f64().max(1e-6),
                            token_logprobs: (!pending_lps.is_empty())
                                .then(|| std::mem::take(&mut pending_lps)),
                        }));
                    }
                }
                !tx.is_closed()
            },
        )?;

        let tail = if !hit_custom_stop && emitted_len < full_emitted.len() {
            full_emitted[emitted_len..].to_string()
        } else {
            String::new()
        };
        let finish_reason = if hit_custom_stop {
            "stop"
        } else if stats.tokens_generated >= req.max_tokens {
            "length"
        } else {
            "stop"
        };
        let _ = tx.send(Ok(GenChunk {
            text: tail,
            finish_reason: Some(finish_reason.to_string()),
            prompt_tokens: prompt_len,
            completion_tokens: stats.tokens_generated,
            tok_per_sec: stats.tok_per_sec,
            token_logprobs: (!pending_lps.is_empty()).then(|| std::mem::take(&mut pending_lps)),
        }));

        if let Ok(mut mon) = self.sysmon.lock() {
            let _ = mon.sample();
        }
        Ok(())
    }
}

// =============================================================================
// CLI Subcommands: generate, chat, bench
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_generate(
    cfg: InklingConfig,
    prompt: &str,
    max_tokens: usize,
    thinking: bool,
    raw: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let (mut rt, tok) = InklingRuntime::load(&cfg)?;
    let effort = InklingTokenizer::resolve_effort_str(
        (!cfg.reasoning_effort.is_empty()).then_some(cfg.reasoning_effort.as_str()),
        thinking,
    );
    let rendered = if raw {
        prompt.to_string()
    } else {
        tok.apply_chat_template(&[("user".to_string(), prompt.to_string())], effort, None)
    };
    let prompt_ids = tok.encode(&rendered)?;
    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();

    let (first_tok, pp_sec) = rt.prefill(&prompt_ids, sampling, &mut rng)?;
    let mut eos_set = HashSet::new();
    eos_set.insert(tok.eos_id);
    eos_set.insert(tok.eot_id);

    let mut dec = InklingStreamDecoder::new(thinking);
    let stdout = io::stdout();
    let mut out = stdout.lock();

    let stats = rt.decode_with_logprobs(
        first_tok,
        max_tokens,
        rt.context_copy_only,
        &eos_set,
        sampling,
        &mut rng,
        None,
        None,
        |tid, _| {
            let piece = dec.push_token(&tok, tid);
            if !piece.is_empty() {
                let _ = write!(out, "{piece}");
                let _ = out.flush();
            }
            true
        },
    )?;
    let _ = writeln!(out);

    let metal_gb = rt.engine.ctx.device.currentAllocatedSize() as f64 / 1e9;
    let (rss_gb, phys_gb) = sysmon::process_memory_gb();
    let dspark_str = if stats.dspark_proposed > 0 {
        format!(" (dspark {}/{})", stats.dspark_accepted, stats.dspark_proposed)
    } else {
        String::new()
    };
    eprintln!(
        "\n[Inkling-2-Mini] prefill: {} tok in {:.3}s ({:.1} tok/s) | decode: {} tok in {:.3}s ({:.2} tok/s) | spec accept: {}/{}{dspark_str} | RAM: Metal={:.2} GB Phys={:.2} GB RSS={:.2} GB",
        prompt_ids.len(),
        pp_sec,
        prompt_ids.len() as f64 / pp_sec.max(1e-6),
        stats.tokens_generated,
        stats.decode_sec,
        stats.tok_per_sec,
        stats.draft_accepted,
        stats.draft_proposed,
        metal_gb,
        phys_gb,
        rss_gb,
    );
    Ok(())
}

pub fn run_chat(
    cfg: InklingConfig,
    max_tokens: usize,
    thinking: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let (mut rt, tok) = InklingRuntime::load(&cfg)?;
    let effort = InklingTokenizer::resolve_effort_str(
        (!cfg.reasoning_effort.is_empty()).then_some(cfg.reasoning_effort.as_str()),
        thinking,
    );
    let mut messages: Vec<(String, String)> = Vec::new();
    let mut eos_set = HashSet::new();
    eos_set.insert(tok.eos_id);
    eos_set.insert(tok.eot_id);
    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();

    println!("Inkling-2-Mini interactive chat (type '/quit' to exit, '/clear' to reset):");
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let user_text = line?;
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/clear" {
            messages.clear();
            println!("[Conversation cleared]");
            continue;
        }
        messages.push(("user".to_string(), trimmed.to_string()));
        let rendered = tok.apply_chat_template(&messages, effort, None);
        let prompt_ids = tok.encode(&rendered)?;
        let (first_tok, _) = rt.prefill(&prompt_ids, sampling, &mut rng)?;

        let mut dec = InklingStreamDecoder::new(thinking);
        let mut assistant_reply = String::new();
        let stdout = io::stdout();
        let mut out = stdout.lock();
        let stats = rt.decode_with_logprobs(
            first_tok,
            max_tokens,
            rt.context_copy_only,
            &eos_set,
            sampling,
            &mut rng,
            None,
            None,
            |tid, _| {
                let piece = dec.push_token(&tok, tid);
                if !piece.is_empty() {
                    assistant_reply.push_str(&piece);
                    let _ = write!(out, "{piece}");
                    let _ = out.flush();
                }
                true
            },
        )?;
        let _ = writeln!(out);
        eprintln!("[{:.2} tok/s]", stats.tok_per_sec);
        messages.push(("assistant".to_string(), assistant_reply));
    }
    Ok(())
}

pub fn run_bench(cfg: InklingConfig, pp_len: usize, tg_len: usize) -> Result<()> {
    let (mut rt, tok) = InklingRuntime::load(&cfg)?;
    let metal_gb = rt.engine.ctx.device.currentAllocatedSize() as f64 / 1e9;
    let (rss_gb, phys_gb) = sysmon::process_memory_gb();

    println!("\n=== Inkling-2-Mini Benchmark (M1 Pro / Apple Silicon) ===");
    println!("  Model      : {}", cfg.model_path.display());
    println!("  Load time  : {:.1} ms", rt.load_ms);
    println!(
        "  Memory     : Metal={:.2} GB | Phys={:.2} GB | RSS={:.2} GB (KV={:.1} MB)",
        metal_gb,
        phys_gb,
        rss_gb,
        rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
    );
    println!(
        "  ANE Prefill: {}",
        if rt.engine.ane_prefill_active() {
            "ON (3x middle-loop weight reuse)"
        } else {
            "OFF (100% Metal)"
        }
    );
    println!("  DSpark     : {}", rt.engine.dspark_status_note());
    println!(
        "  Wave 1C    : stack_loop_ctrl={} | simd_ballot_dedup={} | moe_fuse={}",
        inkling_stack_loop_ctrl_enabled(),
        inkling_simd_ballot_dedup_enabled(),
        inkling_moe_fuse_enabled(),
    );

    // 1. Prompt prefill benchmark (`pp_len`)
    let seed_text = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n";
    let seed_ids = tok.encode(seed_text)?;
    let mut pp_ids = Vec::with_capacity(pp_len);
    while pp_ids.len() < pp_len {
        let take = (pp_len - pp_ids.len()).min(seed_ids.len());
        pp_ids.extend_from_slice(&seed_ids[..take]);
    }
    let greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
    };
    let mut rng = Rng64::new(42);
    // Warmup short pass
    let _ = rt.prefill(&pp_ids[..pp_len.min(128)], greedy, &mut rng)?;
    let (_, pp_sec) = rt.prefill(&pp_ids, greedy, &mut rng)?;
    println!(
        "  Prefill pp{pp_len:<4} : {:8.2} tok/s  ({:.3} s)",
        pp_len as f64 / pp_sec.max(1e-6),
        pp_sec
    );

    // 2. 3-Domain (`code` / `math` / `prose`) tg benchmark: Standalone vs ContextCopyOnly
    let domains: &[(&str, &str)] = &[
        (
            "code",
            "Refactor this Python function by adding type annotations and docstrings without changing the logic:\n```python\ndef merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or merged[-1][1] < start:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged\n```",
        ),
        (
            "math",
            "Solve step by step: A train travels 180 km at 60 km/h and returns the same 180 km at 90 km/h. What is the average speed for the entire round trip?",
        ),
        (
            "prose",
            "Write a concise technical overview of how Apple Silicon unified memory architecture reduces latency for large language model inference.",
        ),
    ];

    let mut eos_set = HashSet::new();
    eos_set.insert(tok.eos_id);
    eos_set.insert(tok.eot_id);

    println!("\n  --- Standalone Decode (tg{tg_len}) ---");
    let mut standalone_tps = Vec::new();
    for &(label, p) in domains {
        let rendered = tok.apply_chat_template(&[("user".to_string(), p.to_string())], "0", None);
        let ids = tok.encode(&rendered)?;
        let (first_tok, _) = rt.prefill(&ids, greedy, &mut rng)?;
        let st = rt.decode_with_logprobs(
            first_tok,
            tg_len,
            false,
            &eos_set,
            greedy,
            &mut rng,
            None,
            None,
            |_, _| true,
        )?;
        standalone_tps.push(st.tok_per_sec);
        println!(
            "    {label:<6}: {:7.2} tok/s  ({} tok in {:.3}s)",
            st.tok_per_sec, st.tokens_generated, st.decode_sec
        );
    }
    let standalone_mean = standalone_tps.iter().sum::<f64>() / standalone_tps.len() as f64;
    println!("    Mean  : {:7.2} tok/s", standalone_mean);

    let spec_hdr = if rt.engine.dflash2_active() {
        format!("Speculative Decode (DFlash-2 5L IQ4_NL B=8 + ContextCopyOnly SAM 7->15, tg{tg_len})")
    } else if rt.engine.dspark_active() {
        format!("Speculative Decode (DSpark B=8 + ContextCopyOnly SAM 7->15, tg{tg_len})")
    } else {
        format!("ContextCopyOnly Speculation (0 MB RAM, SAM 7->15, tg{tg_len})")
    };
    println!("\n  --- {spec_hdr} ---");
    let mut copy_tps = Vec::new();
    for &(label, p) in domains {
        let rendered = tok.apply_chat_template(&[("user".to_string(), p.to_string())], "0", None);
        let ids = tok.encode(&rendered)?;
        let (first_tok, _) = rt.prefill(&ids, greedy, &mut rng)?;
        let st = rt.decode_with_logprobs(
            first_tok,
            tg_len,
            true,
            &eos_set,
            greedy,
            &mut rng,
            None,
            None,
            |_, _| true,
        )?;
        copy_tps.push(st.tok_per_sec);
        let ds_part = if st.dflash2_proposed > 0 {
            format!(" | dflash2 {}/{}", st.dflash2_accepted, st.dflash2_proposed)
        } else if st.dspark_proposed > 0 {
            format!(" | dspark {}/{}", st.dspark_accepted, st.dspark_proposed)
        } else {
            String::new()
        };
        println!(
            "    {label:<6}: {:7.2} tok/s  ({} tok in {:.3}s | accept {}/{}{ds_part})",
            st.tok_per_sec, st.tokens_generated, st.decode_sec, st.draft_accepted, st.draft_proposed
        );
    }
    let copy_mean = copy_tps.iter().sum::<f64>() / copy_tps.len() as f64;
    println!(
        "    Mean  : {:7.2} tok/s  ({:.2}x vs standalone)",
        copy_mean,
        copy_mean / standalone_mean.max(1e-6)
    );

    let metal_end_gb = rt.engine.ctx.device.currentAllocatedSize() as f64 / 1e9;
    let (rss_end_gb, phys_end_gb) = sysmon::process_memory_gb();
    println!(
        "\n  Post-Bench Memory: Metal={:.2} GB | Phys={:.2} GB | RSS={:.2} GB\n",
        metal_end_gb,
        phys_end_gb,
        rss_end_gb,
    );
    Ok(())
}

// =============================================================================
// Unit & Metal / ANE Hardware Parity Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::bf16_to_f32;

    fn make_test_ctx() -> MetalContext {
        let mut ctx = MetalContext::new().expect("MetalContext::new");
        ctx.compile_library(INKLING_SHADER_SOURCES, None)
            .expect("compile Inkling shader library");
        ctx
    }

    fn run_cb(ctx: &MetalContext, f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>)) {
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        f(&enc);
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
        if let Some(err) = cb.error() {
            panic!("Metal CB error: {}", err.localizedDescription());
        }
    }

    #[test]
    fn test_inkling_metal_q8_0_q2_0_iq4_nl_iq1_s_situ_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. Q8_0 dense GEMV (`ink_q8_0_gemv_bf16`)
        let (m, k, t) = (32usize, 256usize, 3usize);
        let rb_q8 = GgmlType::Q8_0.row_bytes(k);
        let mut w_q8 = vec![0u8; m * rb_q8];
        for r in 0..m {
            for b in 0..(k / 32) {
                let off = r * rb_q8 + b * 34;
                w_q8[off..off + 2].copy_from_slice(&f16::from_f32(0.03 + 0.002 * r as f32).to_le_bytes());
                for j in 0..32 {
                    w_q8[off + 2 + j] = next_u8();
                }
            }
        }
        let mut x_bf16 = vec![0u16; t * k];
        for (i, v) in x_bf16.iter_mut().enumerate() {
            *v = f32_to_bf16_rne(((i % 19) as f32 - 9.0) * 0.125);
        }
        let x_buf = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let w_buf = MtlBuffer::from_slice(dev, &w_q8).unwrap();
        let y_buf = MtlBuffer::alloc(dev, t * m * 2).unwrap();
        let mp = InkMatParams { m: m as u32, k: k as u32, t: t as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_q8_0_gemv_bf16").unwrap(),
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                (m.div_ceil(8), t, 1),
                (128, 1, 1),
            );
        });
        let y_got = y_buf.as_slice::<u16>(t * m);
        let mut row_f = vec![0.0f32; k];
        for ti in 0..t {
            for r in 0..m {
                dequant_row_f32(GgmlType::Q8_0, &w_q8[r * rb_q8..(r + 1) * rb_q8], &mut row_f).unwrap();
                let expected: f32 = (0..k).map(|c| row_f[c] * bf16_to_f32(x_bf16[ti * k + c])).sum();
                let got = bf16_to_f32(y_got[ti * m + r]);
                assert!(
                    (got - expected).abs() <= 0.05 * expected.abs().max(1.0),
                    "Q8_0 mismatch t={ti} r={r}: got={got} expected={expected}"
                );
            }
        }

        // 2. IQ1_S MoE gate_up + SiTU (`ink_moe_gu_situ_iq1s_decode`)
        let (k_gu, n_ff, k_used) = (256usize, 16usize, 2usize);
        let rb_iq1s = GgmlType::IQ1_S.row_bytes(k_gu);
        let exp_b = 2 * n_ff * rb_iq1s;
        let mut w_iq1s = vec![0u8; 4 * exp_b];
        for e in 0..4usize {
            for r in 0..(2 * n_ff) {
                let off = e * exp_b + r * rb_iq1s;
                w_iq1s[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.005 * e as f32).to_le_bytes());
                for j in 2..rb_iq1s {
                    w_iq1s[off + j] = next_u8();
                }
            }
        }
        let topk_ids = vec![2u32, 0u32];
        let x_gu_buf = MtlBuffer::from_slice(dev, &x_bf16[..k_gu]).unwrap();
        let w_gu_buf = MtlBuffer::from_slice(dev, &w_iq1s).unwrap();
        let ids_buf = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let h_buf = MtlBuffer::alloc(dev, k_used * n_ff * 4).unwrap();
        let moe_p = InkMoeParams {
            t: 1,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_used as u32,
            n_expert: 4,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[
                    (x_gu_buf.raw(), 0),
                    (w_gu_buf.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (ids_buf.raw(), 0),
                    (h_buf.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&moe_p))],
                (n_ff.div_ceil(8), k_used, 1),
                (64, 1, 1),
            );
        });
        let h_got = h_buf.as_slice::<f32>(k_used * n_ff);
        let mut wg_f = vec![0.0f32; k_gu];
        let mut wu_f = vec![0.0f32; k_gu];
        for (ki, &eid) in topk_ids.iter().enumerate() {
            for r in 0..n_ff {
                let g_off = eid as usize * exp_b + r * rb_iq1s;
                let u_off = eid as usize * exp_b + (n_ff + r) * rb_iq1s;
                dequant_row_f32(GgmlType::IQ1_S, &w_iq1s[g_off..g_off + rb_iq1s], &mut wg_f).unwrap();
                dequant_row_f32(GgmlType::IQ1_S, &w_iq1s[u_off..u_off + rb_iq1s], &mut wu_f).unwrap();
                let g: f32 = (0..k_gu).map(|c| wg_f[c] * bf16_to_f32(x_bf16[c])).sum();
                let u: f32 = (0..k_gu).map(|c| wu_f[c] * bf16_to_f32(x_bf16[c])).sum();
                let sig = 1.0 / (1.0 + (-g).exp());
                let exp_v = (4.0 * (g / 4.0).tanh() * sig) * (25.0 * (u / 25.0).tanh());
                assert!(
                    (h_got[ki * n_ff + r] - exp_v).abs() < 1e-3,
                    "IQ1_S+SiTU mismatch ki={ki} r={r}: got={} exp={exp_v}",
                    h_got[ki * n_ff + r]
                );
            }
        }

        // 3. Q2_0 & IQ4_NL MoE down (`ink_moe_down_q2_0_decode` & `ink_moe_down_iq4nl_decode`)
        let (k_dn, n_dn) = (128usize, 16usize);
        let h_in: Vec<f32> = (0..k_used * k_dn)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let topk_w = vec![3.0f32, 5.0f32];
        let h_in_buf = MtlBuffer::from_slice(dev, &h_in).unwrap();
        let w_rk_buf = MtlBuffer::from_slice(dev, &topk_w).unwrap();
        let out_buf = MtlBuffer::alloc(dev, n_dn * 4).unwrap();
        let dn_p = InkMoeParams {
            t: 1,
            k: k_dn as u32,
            n_out: n_dn as u32,
            k_used: k_used as u32,
            n_expert: 4,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        for &(ty, kname) in &[
            (GgmlType::Q2_0, "ink_moe_down_q2_0_decode"),
            (GgmlType::IQ4_NL, "ink_moe_down_iq4nl_decode"),
        ] {
            let rb = ty.row_bytes(k_dn);
            let eb = n_dn * rb;
            let mut w_dn = vec![0u8; 4 * eb];
            let blks_per_row = k_dn / ty.block_elems();
            let bb = ty.block_bytes();
            for e in 0..4usize {
                for r in 0..n_dn {
                    for b in 0..blks_per_row {
                        let off = e * eb + r * rb + b * bb;
                        w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.04 + 0.01 * e as f32).to_le_bytes());
                        for j in 2..bb {
                            w_dn[off + j] = next_u8();
                        }
                    }
                }
            }
            let w_dn_buf = MtlBuffer::from_slice(dev, &w_dn).unwrap();
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(kname).unwrap(),
                    &[
                        (h_in_buf.raw(), 0),
                        (w_dn_buf.raw(), 0),
                        (ids_buf.raw(), 0),
                        (w_rk_buf.raw(), 0),
                        (out_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(8), 1, 1),
                    (64, 1, 1),
                );
            });
            let got = out_buf.as_slice::<f32>(n_dn);
            let mut wr = vec![0.0f32; k_dn];
            for r in 0..n_dn {
                let mut exp_sum = 0.0f32;
                for (ki, &eid) in topk_ids.iter().enumerate() {
                    let off = eid as usize * eb + r * rb;
                    dequant_row_f32(ty, &w_dn[off..off + rb], &mut wr).unwrap();
                    let dot: f32 = (0..k_dn).map(|c| wr[c] * h_in[ki * k_dn + c]).sum();
                    exp_sum += topk_w[ki] * dot;
                }
                assert!(
                    (got[r] - exp_sum).abs() < 1e-3 * exp_sum.abs().max(1.0),
                    "{ty:?} MoE down mismatch r={r}: got={} exp={exp_sum}",
                    got[r]
                );
            }
        }
    }

    #[test]
    fn test_inkling_short_conv_clip_mix_loop_ctrl_rel_attn_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        // 1. Dynamic + static short convolution (`ink_short_conv_bf16`)
        let (t, c, head_dim) = (4usize, 256usize, 128usize);
        let n_heads = c / head_dim;
        let cur_bf16: Vec<u16> = (0..t * c)
            .map(|i| f32_to_bf16_rne(((i % 17) as f32 - 8.0) * 0.25))
            .collect();
        let w_conv: Vec<f32> = (0..c * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let dyn_taps: Vec<f32> = (0..t * n_heads * 4)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.15)
            .collect();
        let hist: Vec<f32> = (0..3 * c).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();

        let cur_b = MtlBuffer::from_slice(dev, &cur_bf16).unwrap();
        let w_b = MtlBuffer::from_slice(dev, &w_conv).unwrap();
        let dyn_b = MtlBuffer::from_slice(dev, &dyn_taps).unwrap();
        let hist_b = MtlBuffer::from_slice(dev, &hist).unwrap();
        let dummy_res = MtlBuffer::alloc(dev, t * c * 4).unwrap();
        let out_b = MtlBuffer::alloc(dev, t * c * 4).unwrap();
        let cp = InkShortConvParams {
            t: t as u32,
            c: c as u32,
            head_dim: head_dim as u32,
            has_dynamic: 1,
            inv_sqrt_n: 1.0 / 3.0,
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_short_conv_bf16").unwrap(),
                &[
                    (cur_b.raw(), 0),
                    (w_b.raw(), 0),
                    (dyn_b.raw(), 0),
                    (hist_b.raw(), 0),
                    (dummy_res.raw(), 0),
                    (out_b.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&cp))],
                (c.div_ceil(32), t.div_ceil(4), 1),
                (32, 4, 1),
            );
        });
        let got_conv = out_b.as_slice::<f32>(t * c);
        for ti in 0..t {
            for ci in 0..c {
                let get_x = |lag: usize| -> f32 {
                    if ti >= lag {
                        bf16_to_f32(cur_bf16[(ti - lag) * c + ci])
                    } else {
                        hist[(3 - (lag - ti)) * c + ci]
                    }
                };
                let (x0, x1, x2, x3) = (get_x(0), get_x(1), get_x(2), get_x(3));
                let w = &w_conv[ci * 4..ci * 4 + 4];
                let h_i = ci / head_dim;
                let d = &dyn_taps[(ti * n_heads + h_i) * 4..(ti * n_heads + h_i) * 4 + 4];
                let static_v = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
                let dyn_v = x0 * d[0] + x1 * d[1] + x2 * d[2] + x3 * d[3];
                let exp_v = (x0 + static_v + dyn_v) / 3.0;
                assert!(
                    (got_conv[ti * c + ci] - exp_v).abs() < 1e-4,
                    "short_conv mismatch t={ti} c={ci}: got={} exp={exp_v}",
                    got_conv[ti * c + ci]
                );
            }
        }

        // 2. Relative-position bias + sink attention (`ink_attn_single_pass`)
        let (n_h, n_kv, d_h, rel_len, rel_ext, kv_len) = (3usize, 1usize, 128usize, 16usize, 8usize, 5usize);
        let q: Vec<f32> = (0..n_h * d_h).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let k_h16: Vec<u16> = (0..kv_len * n_kv * d_h)
            .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.1).to_bits())
            .collect();
        let v_h16: Vec<u16> = (0..kv_len * n_kv * d_h)
            .map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.2).to_bits())
            .collect();
        let r_vec: Vec<f32> = (0..n_h * rel_len).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let rel_bias: Vec<f32> = (0..rel_ext * rel_len).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let sinks = vec![0.5f32, -0.3f32, 1.2f32];
        let gate_fp16: Vec<u16> = (0..n_h * d_h)
            .map(|i| f16::from_f32(((i % 9) as f32 - 4.0) * 0.3).to_bits())
            .collect();

        let q_b = MtlBuffer::from_slice(dev, &q).unwrap();
        let k_b = MtlBuffer::from_slice(dev, &k_h16).unwrap();
        let v_b = MtlBuffer::from_slice(dev, &v_h16).unwrap();
        let r_b = MtlBuffer::from_slice(dev, &r_vec).unwrap();
        let rb_b = MtlBuffer::from_slice(dev, &rel_bias).unwrap();
        let s_b = MtlBuffer::from_slice(dev, &sinks).unwrap();
        let g_b = MtlBuffer::from_slice(dev, &gate_fp16).unwrap();
        let o_b = MtlBuffer::alloc(dev, n_h * d_h * 2).unwrap();

        let ap = InkAttnParams {
            t: 1,
            n_head: n_h as u32,
            n_head_kv: n_kv as u32,
            head_dim: d_h as u32,
            pos_start: (kv_len - 1) as u32,
            k_cap: kv_len as u32,
            is_swa: 0,
            swa_window: 1024,
            rel_len: rel_len as u32,
            rel_extent: rel_ext as u32,
            n_splits: 1,
            scale: 1.0 / (d_h as f32).sqrt(),
            gate_is_fp16: 1,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_attn_single_pass").unwrap(),
                &[
                    (q_b.raw(), 0),
                    (k_b.raw(), 0),
                    (v_b.raw(), 0),
                    (r_b.raw(), 0),
                    (rb_b.raw(), 0),
                    (s_b.raw(), 0),
                    (g_b.raw(), 0),
                    (o_b.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&ap))],
                (n_kv, 1, 1),
                (32, n_h / n_kv, 1),
            );
        });
        let got_o = o_b.as_slice::<u16>(n_h * d_h);
        for hi in 0..n_h {
            let mut scores = vec![0.0f32; kv_len];
            for pos_k in 0..kv_len {
                let mut dot = 0.0f32;
                for d in 0..d_h {
                    dot += q[hi * d_h + d] * f16::from_bits(k_h16[pos_k * d_h + d]).to_f32();
                }
                let dist = (kv_len - 1) - pos_k;
                let mut rb = 0.0f32;
                for rl in 0..rel_len {
                    rb += r_vec[hi * rel_len + rl] * rel_bias[dist * rel_len + rl];
                }
                scores[pos_k] = dot / (d_h as f32).sqrt() + rb;
            }
            let m = scores.iter().copied().fold(sinks[hi], f32::max);
            let mut denom = (sinks[hi] - m).exp();
            let mut acc = vec![0.0f32; d_h];
            for pos_k in 0..kv_len {
                let w = (scores[pos_k] - m).exp();
                denom += w;
                for d in 0..d_h {
                    acc[d] += w * f16::from_bits(v_h16[pos_k * d_h + d]).to_f32();
                }
            }
            for d in 0..d_h {
                let g = f16::from_bits(gate_fp16[hi * d_h + d]).to_f32();
                let sig = 1.0 / (1.0 + (-g).exp());
                let exp_v = (acc[d] / denom) * sig;
                let got_v = bf16_to_f32(got_o[hi * d_h + d]);
                assert!(
                    (got_v - exp_v).abs() < 5e-3,
                    "rel_attn mismatch h={hi} d={d}: got={got_v} exp={exp_v}"
                );
            }
        }
    }

    #[test]
    fn test_inkling_ane_bridge_iq4xs_q2_0_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let bridge = AneBridgePipelines::from_context(&ctx).expect("AneBridgePipelines");
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let (m, k) = (64usize, 256usize);
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        for &ty in &[
            GgmlType::Q2_0,
            GgmlType::IQ4_NL,
            GgmlType::Q8_0,
            GgmlType::IQ1_S,
            GgmlType::IQ4_XS,
        ] {
            let rb = ty.row_bytes(k);
            let blks = k / ty.block_elems();
            let bb = ty.block_bytes();
            let mut raw = vec![0u8; m * rb];
            for r in 0..m {
                for b in 0..blks {
                    let off = r * rb + b * bb;
                    raw[off..off + 2].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
                    for j in 2..bb {
                        raw[off + j] = next_u8();
                    }
                }
            }
            let w_buf = MtlBuffer::from_slice(dev, &raw).unwrap();
            let dst = MtlBuffer::alloc(dev, m * k * 2).unwrap();
            run_cb(&ctx, |enc| {
                bridge
                    .encode_dequant_ggml_tile(
                        enc,
                        ty,
                        &w_buf,
                        0,
                        Some(&iq_tbl),
                        &dst,
                        m,
                        k,
                        0,
                        0,
                        m,
                        k,
                    )
                    .unwrap();
            });
            let got = dst.as_slice::<u16>(m * k);
            let mut ref_row = vec![0.0f32; k];
            for r in 0..m {
                dequant_row_f32(ty, &raw[r * rb..(r + 1) * rb], &mut ref_row).unwrap();
                for c in 0..k {
                    let exp_h = f16::from_f32(ref_row[c]).to_f32();
                    let got_h = f16::from_bits(got[r * k + c]).to_f32();
                    assert!(
                        (got_h - exp_h).abs() <= 1e-2 * exp_h.abs().max(1.0),
                        "ANE tile dequant mismatch for {ty:?} at ({r},{c}): got={got_h} exp={exp_h}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_inkling_mma_prefill_gemm_and_grouped_moe_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0x5EED_C0DE_1122_3344u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. F32 32x32 MMA GEMM (`ink_f32_gemm_f32_in`) with non-multiple T=37, M=48, K=64
        let (m, k, t) = (48usize, 64usize, 37usize);
        let x: Vec<f32> = (0..t * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let xb = MtlBuffer::from_slice(dev, &x).unwrap();
        let wb = MtlBuffer::from_slice(dev, &w).unwrap();
        let yb = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let mp = InkMatParams { m: m as u32, k: k as u32, t: t as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_f32_in").unwrap(),
                &[(xb.raw(), 0), (wb.raw(), 0), (yb.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                (m.div_ceil(32), t.div_ceil(32), 1),
                (128, 1, 1),
            );
        });
        let yg = yb.as_slice::<f32>(t * m);
        for ti in 0..t {
            for r in 0..m {
                let exp: f32 = (0..k).map(|c| x[ti * k + c] * w[r * k + c]).sum();
                assert!(
                    (yg[ti * m + r] - exp).abs() < 1e-3,
                    "ink_f32_gemm_f32_in mismatch t={ti} r={r}: got={} exp={exp}",
                    yg[ti * m + r]
                );
            }
        }

        // 2. Grouped BT=32 MMA MoE (`ink_moe_build_groups` + `ink_moe_gu_situ_iq1s_grouped` + `ink_moe_down_q2_0_grouped`)
        let (t_m, k_gu, n_ff, k_used, n_exp) = (20usize, 256usize, 32usize, 2usize, 4usize);
        let total_slots = t_m * k_used;
        let max_tiles = n_exp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let x_bf16: Vec<u16> = (0..t_m * k_gu)
            .map(|i| f32_to_bf16_rne(((i % 15) as f32 - 7.0) * 0.1))
            .collect();
        let topk_ids: Vec<u32> = (0..total_slots).map(|i| (i * 3 + 1) as u32 % n_exp as u32).collect();

        let rb_iq1s = GgmlType::IQ1_S.row_bytes(k_gu);
        let eb_gu = 2 * n_ff * rb_iq1s;
        let mut w_gu = vec![0u8; n_exp * eb_gu];
        for e in 0..n_exp {
            for r in 0..(2 * n_ff) {
                let off = e * eb_gu + r * rb_iq1s;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.004 * e as f32).to_le_bytes());
                for j in 2..rb_iq1s {
                    w_gu[off + j] = next_u8();
                }
            }
        }
        let xb_m = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let wg_m = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let ids_m = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let s_slots = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
        let t_st = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
        let t_cnt = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
        let meta = MtlBuffer::alloc(dev, 16).unwrap();
        let h_grp = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();
        let h_dec = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: n_exp as u32,
            tile_bt: INKLING_MOE_GROUP_BT as u32,
            k_used: k_used as u32,
        };
        let gu_p = InkMoeParams {
            t: t_m as u32,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_used as u32,
            n_expert: n_exp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_build_groups").unwrap(),
                &[
                    (ids_m.raw(), 0),
                    (s_slots.raw(), 0),
                    (s_toks.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&grp_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(),
                &[
                    (xb_m.raw(), 0),
                    (wg_m.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (s_slots.raw(), 0),
                    (s_toks.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                    (h_grp.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(16), max_tiles, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[
                    (xb_m.raw(), 0),
                    (wg_m.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (ids_m.raw(), 0),
                    (h_dec.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(8), k_used, t_m),
                (64, 1, 1),
            );
        });
        let g_out = h_grp.as_slice::<f32>(total_slots * n_ff);
        let d_out = h_dec.as_slice::<f32>(total_slots * n_ff);
        for i in 0..(total_slots * n_ff) {
            assert!(
                (g_out[i] - d_out[i]).abs() < 5e-3 * d_out[i].abs().max(1.0),
                "Grouped MMA vs decode IQ1_S+SiTU mismatch at {i}: grp={} dec={}",
                g_out[i],
                d_out[i]
            );
        }
    }

    #[test]
    fn test_inkling_mma_64x32_dense_and_grouped_moe_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0xD00D_F00D_CAFE_1234u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. Dense BM=64, BN=32 GEMMs with non-multiple T=73 (>= 48), M=48, K=64 (and K=256 for Q8_0)
        let (m, k, t) = (48usize, 64usize, 73usize);
        let x_f32: Vec<f32> = (0..t * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let w_f32: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();

        let xb_f = MtlBuffer::from_slice(dev, &x_f32).unwrap();
        let xb_b = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let wb_f = MtlBuffer::from_slice(dev, &w_f32).unwrap();
        let wb_b = MtlBuffer::from_slice(dev, &w_bf16).unwrap();
        let y_f32_buf = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let y_bf_w_buf = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let y_bf_in_buf = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let y_bf_out_buf = MtlBuffer::alloc(dev, t * m * 2).unwrap();
        let mp = InkMatParams { m: m as u32, k: k as u32, t: t as u32, pad0: 0 };

        run_cb(&ctx, |enc| {
            let grid = (m.div_ceil(32), t.div_ceil(64), 1);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_f32_in_64x32").unwrap(),
                &[(xb_f.raw(), 0), (wb_f.raw(), 0), (y_f32_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_bf16_gemm_f32_64x32").unwrap(),
                &[(xb_b.raw(), 0), (wb_b.raw(), 0), (y_bf_w_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_bf16_in_64x32").unwrap(),
                &[(xb_b.raw(), 0), (wb_f.raw(), 0), (y_bf_in_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_bf16_to_bf16_64x32").unwrap(),
                &[(xb_b.raw(), 0), (wb_f.raw(), 0), (y_bf_out_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
        });

        let g_f32 = y_f32_buf.as_slice::<f32>(t * m);
        let g_bf_w = y_bf_w_buf.as_slice::<f32>(t * m);
        let g_bf_in = y_bf_in_buf.as_slice::<f32>(t * m);
        let g_bf_out = y_bf_out_buf.as_slice::<u16>(t * m);
        for ti in 0..t {
            for r in 0..m {
                let exp_f: f32 = (0..k).map(|c| x_f32[ti * k + c] * w_f32[r * k + c]).sum();
                let exp_b: f32 = (0..k)
                    .map(|c| bf16_to_f32(x_bf16[ti * k + c]) * bf16_to_f32(w_bf16[r * k + c]))
                    .sum();
                let exp_bi: f32 = (0..k)
                    .map(|c| bf16_to_f32(x_bf16[ti * k + c]) * w_f32[r * k + c])
                    .sum();
                assert!((g_f32[ti * m + r] - exp_f).abs() < 2e-3, "f32_64x32 mismatch ({ti},{r})");
                assert!((g_bf_w[ti * m + r] - exp_b).abs() < 2e-3, "bf16_64x32 mismatch ({ti},{r})");
                assert!((g_bf_in[ti * m + r] - exp_bi).abs() < 2e-3, "f32_bf16in_64x32 mismatch ({ti},{r})");
                let got_bo = bf16_to_f32(g_bf_out[ti * m + r]);
                assert!(
                    (got_bo - exp_bi).abs() <= 0.02 * exp_bi.abs().max(0.5),
                    "f32_bf16_to_bf16_64x32 mismatch ({ti},{r}): got={got_bo} exp={exp_bi}"
                );
            }
        }

        // 2. Q8_0 BM=64, BN=32 GEMM (`ink_q8_0_gemm_bf16_64x32`)
        let (mq, kq, tq) = (48usize, 256usize, 73usize);
        let rb_q8 = GgmlType::Q8_0.row_bytes(kq);
        let mut w_q8 = vec![0u8; mq * rb_q8];
        for r in 0..mq {
            for b in 0..(kq / 32) {
                let off = r * rb_q8 + b * 34;
                w_q8[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.001 * r as f32).to_le_bytes());
                for j in 0..32 {
                    w_q8[off + 2 + j] = next_u8();
                }
            }
        }
        let xq_bf16: Vec<u16> = (0..tq * kq)
            .map(|i| f32_to_bf16_rne(((i % 19) as f32 - 9.0) * 0.1))
            .collect();
        let xq_b = MtlBuffer::from_slice(dev, &xq_bf16).unwrap();
        let wq_b = MtlBuffer::from_slice(dev, &w_q8).unwrap();
        let yq_b = MtlBuffer::alloc(dev, tq * mq * 2).unwrap();
        let mpq = InkMatParams { m: mq as u32, k: kq as u32, t: tq as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_q8_0_gemm_bf16_64x32").unwrap(),
                &[(xq_b.raw(), 0), (wq_b.raw(), 0), (yq_b.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mpq))],
                (mq.div_ceil(32), tq.div_ceil(64), 1),
                (128, 1, 1),
            );
        });
        let yq_got = yq_b.as_slice::<u16>(tq * mq);
        let mut row_f = vec![0.0f32; kq];
        for r in 0..mq {
            dequant_row_f32(GgmlType::Q8_0, &w_q8[r * rb_q8..(r + 1) * rb_q8], &mut row_f).unwrap();
            for ti in 0..tq {
                let exp: f32 = (0..kq).map(|c| row_f[c] * bf16_to_f32(xq_bf16[ti * kq + c])).sum();
                let got = bf16_to_f32(yq_got[ti * mq + r]);
                assert!(
                    (got - exp).abs() <= 0.05 * exp.abs().max(1.0),
                    "q8_0_64x32 mismatch t={ti} r={r}: got={got} exp={exp}"
                );
            }
        }

        // 3. Dual 64x32 (`cnt >= 48`) + 32x32 (`rem < 48`) Grouped MoE (`gate_up` + `down` Q2_0 & IQ4_NL)
        // Construct expert counts [112 (64+48), 75 (64+11), 47 (32+15), 22 (22)] => total_slots = 256 (T=128, k_used=2)
        // Expected tiles: n64 = 2 + 1 + 0 + 0 = 3; n32 = 0 + 1 + 2 + 1 = 4!
        let (t_m, k_gu, n_ff, k_used, n_exp) = (128usize, 256usize, 32usize, 2usize, 4usize);
        let total_slots = t_m * k_used;
        let mut topk_ids = Vec::with_capacity(total_slots);
        topk_ids.extend(std::iter::repeat_n(0u32, 112));
        topk_ids.extend(std::iter::repeat_n(1u32, 75));
        topk_ids.extend(std::iter::repeat_n(2u32, 47));
        topk_ids.extend(std::iter::repeat_n(3u32, 22));
        assert_eq!(topk_ids.len(), total_slots);

        let max_tiles_32 = n_exp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let max_tiles_64 = total_slots / INKLING_MMA_64X32_THRESHOLD;
        let x_m_bf16: Vec<u16> = (0..t_m * k_gu)
            .map(|i| f32_to_bf16_rne(((i % 15) as f32 - 7.0) * 0.08))
            .collect();
        let rb_iq1s = GgmlType::IQ1_S.row_bytes(k_gu);
        let eb_gu = 2 * n_ff * rb_iq1s;
        let mut w_gu = vec![0u8; n_exp * eb_gu];
        for e in 0..n_exp {
            for r in 0..(2 * n_ff) {
                let off = e * eb_gu + r * rb_iq1s;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.003 * e as f32).to_le_bytes());
                for j in 2..rb_iq1s {
                    w_gu[off + j] = next_u8();
                }
            }
        }
        let xb_m = MtlBuffer::from_slice(dev, &x_m_bf16).unwrap();
        let wg_m = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let ids_m = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let s_slots = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_st = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_cnt = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let meta = MtlBuffer::alloc(dev, 16).unwrap();
        let h_grp = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();
        let h_dec = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: n_exp as u32,
            tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
            k_used: k_used as u32,
        };
        let gu_p = InkMoeParams {
            t: t_m as u32,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_used as u32,
            n_expert: n_exp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_build_groups").unwrap(),
                &[
                    (ids_m.raw(), 0),
                    (s_slots.raw(), 0),
                    (s_toks.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&grp_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            let gu_bufs = [
                (xb_m.raw(), 0),
                (wg_m.raw(), 0),
                (iq_tbl.raw(), 0),
                (s_slots.raw(), 0),
                (s_toks.raw(), 0),
                (t_exp.raw(), 0),
                (t_st.raw(), 0),
                (t_cnt.raw(), 0),
                (meta.raw(), 0),
                (h_grp.raw(), 0),
            ];
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(),
                &gu_bufs,
                &[(10, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(16), max_tiles_32, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_grouped_64x32").unwrap(),
                &gu_bufs,
                &[(10, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(16), max_tiles_64, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[
                    (xb_m.raw(), 0),
                    (wg_m.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (ids_m.raw(), 0),
                    (h_dec.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(8), k_used, t_m),
                (64, 1, 1),
            );
        });
        let m_slice = meta.as_slice::<u32>(2);
        assert_eq!(m_slice[0], 4, "expected 4 32-tiles for counts [112,75,47,22]");
        assert_eq!(m_slice[1], 3, "expected 3 64-tiles for counts [112,75,47,22]");
        let g_out = h_grp.as_slice::<f32>(total_slots * n_ff);
        let d_out = h_dec.as_slice::<f32>(total_slots * n_ff);
        for i in 0..(total_slots * n_ff) {
            assert!(
                (g_out[i] - d_out[i]).abs() < 5e-3 * d_out[i].abs().max(1.0),
                "Dual 64x32+32x32 IQ1_S+SiTU mismatch at {i}: grp={} dec={}",
                g_out[i],
                d_out[i]
            );
        }

        // Verify both Q2_0 and IQ4_NL dual 64x32+32x32 grouped down vs BOTH pure 32x32 grouped (near 0-ULP) and FP32 decode
        let (k_dn, n_dn) = (128usize, 48usize);
        let h_in_dn: Vec<f32> = (0..total_slots * k_dn)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.15)
            .collect();
        let topk_w: Vec<f32> = (0..total_slots).map(|i| 0.5 + 0.25 * (i % 5) as f32).collect();
        let h_dn_b = MtlBuffer::from_slice(dev, &h_in_dn).unwrap();
        let tw_b = MtlBuffer::from_slice(dev, &topk_w).unwrap();
        let y_slot_b = MtlBuffer::alloc(dev, total_slots * n_dn * 4).unwrap();
        let y_slot_32_b = MtlBuffer::alloc(dev, total_slots * n_dn * 4).unwrap();
        let y_grp_b = MtlBuffer::alloc(dev, t_m * n_dn * 4).unwrap();
        let y_grp32_b = MtlBuffer::alloc(dev, t_m * n_dn * 4).unwrap();
        let y_dec_b = MtlBuffer::alloc(dev, t_m * n_dn * 4).unwrap();
        let s_slots32 = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks32 = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp32 = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_st32 = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_cnt32 = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let meta32 = MtlBuffer::alloc(dev, 16).unwrap();
        let grp32_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: n_exp as u32,
            tile_bt: INKLING_MOE_GROUP_BT as u32,
            k_used: k_used as u32,
        };
        let dn_p = InkMoeParams {
            t: t_m as u32,
            k: k_dn as u32,
            n_out: n_dn as u32,
            k_used: k_used as u32,
            n_expert: n_exp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        for &(ty, prefix) in &[(GgmlType::Q2_0, "q2_0"), (GgmlType::IQ4_NL, "iq4nl")] {
            let rb = ty.row_bytes(k_dn);
            let eb = n_dn * rb;
            let blks = k_dn / ty.block_elems();
            let bb = ty.block_bytes();
            let mut w_dn = vec![0u8; n_exp * eb];
            for e in 0..n_exp {
                for r in 0..n_dn {
                    for b in 0..blks {
                        let off = e * eb + r * rb + b * bb;
                        w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.03 + 0.005 * e as f32).to_le_bytes());
                        for j in 2..bb {
                            w_dn[off + j] = next_u8();
                        }
                    }
                }
            }
            let w_dn_b = MtlBuffer::from_slice(dev, &w_dn).unwrap();
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_moe_build_groups").unwrap(),
                    &[
                        (ids_m.raw(), 0),
                        (s_slots32.raw(), 0),
                        (s_toks32.raw(), 0),
                        (t_exp32.raw(), 0),
                        (t_st32.raw(), 0),
                        (t_cnt32.raw(), 0),
                        (meta32.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp32_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                let dn_bufs = [
                    (h_dn_b.raw(), 0),
                    (w_dn_b.raw(), 0),
                    (s_slots.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                    (y_slot_b.raw(), 0),
                ];
                let dn32_bufs = [
                    (h_dn_b.raw(), 0),
                    (w_dn_b.raw(), 0),
                    (s_slots32.raw(), 0),
                    (t_exp32.raw(), 0),
                    (t_st32.raw(), 0),
                    (t_cnt32.raw(), 0),
                    (meta32.raw(), 0),
                    (y_slot_32_b.raw(), 0),
                ];
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_grouped")).unwrap(),
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), max_tiles_32, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_grouped_64x32")).unwrap(),
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), max_tiles_64, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_grouped")).unwrap(),
                    &dn32_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), max_tiles_32, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_weighted_sum").unwrap(),
                    &[(y_slot_b.raw(), 0), (tw_b.raw(), 0), (y_grp_b.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), t_m.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_weighted_sum").unwrap(),
                    &[(y_slot_32_b.raw(), 0), (tw_b.raw(), 0), (y_grp32_b.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), t_m.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_decode")).unwrap(),
                    &[
                        (h_dn_b.raw(), 0),
                        (w_dn_b.raw(), 0),
                        (ids_m.raw(), 0),
                        (tw_b.raw(), 0),
                        (y_dec_b.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(8), t_m, 1),
                    (64, 1, 1),
                );
            });
            let g_dn = y_grp_b.as_slice::<f32>(t_m * n_dn);
            let g32_dn = y_grp32_b.as_slice::<f32>(t_m * n_dn);
            let d_dn = y_dec_b.as_slice::<f32>(t_m * n_dn);
            for i in 0..(t_m * n_dn) {
                assert!(
                    (g_dn[i] - g32_dn[i]).abs() < 1e-5,
                    "Dual 64x32+32x32 vs pure 32x32 {ty:?} down mismatch at {i}: grp64={} grp32={}",
                    g_dn[i],
                    g32_dn[i]
                );
                assert!(
                    (g_dn[i] - d_dn[i]).abs() < 2.5e-2 * d_dn[i].abs().max(1.0),
                    "Dual 64x32+32x32 {ty:?} down vs FP32 decode mismatch at {i}: grp={} dec={}",
                    g_dn[i],
                    d_dn[i]
                );
            }
        }
    }

    #[test]
    fn test_inkling_bf16_prefill_activations_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        // 1. Verify BF16 prefill scratch RAM is substantially smaller (~45%+ savings) than FP32 scratch
        let hp_mock = InklingHyperParams {
            n_phys: 24,
            core_start: 6,
            core_end: 18,
            n_passes: 3,
            n_slots: 48,
            gate_rank: 64,
            hidden: 2304,
            n_head: 24,
            n_head_kv: 8,
            head_dim: 128,
            q_dim: 3072,
            kv_dim: 1024,
            n_expert: 128,
            n_expert_used: 8,
            n_ff_exp: 1152,
            vocab_padded: 201_024,
            vocab_unpadded: 200_058,
            rms_eps: 1e-6,
            qk_clip: 22.627_417,
            rel_len: 16,
            rel_extent: 1024,
            rel_clip: 8.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            swa_window: 1024,
            is_swa_phys: vec![true; 24],
            l_cache: 4,
            attn_res_block_size: 6,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            expert_weights_scale: 8.0,
            expert_weights_norm_eps: 1e-20,
            final_logit_softcapping: 30.0,
        };
        let sc_bf16 = InklingScratch::alloc(dev, &hp_mock, 128, true).unwrap();
        let sc_f32 = InklingScratch::alloc(dev, &hp_mock, 128, false).unwrap();
        assert_eq!(sc_bf16.act_elem_bytes, 2);
        assert_eq!(sc_f32.act_elem_bytes, 4);
        assert!(
            sc_bf16.total_bytes() * 100 < sc_f32.total_bytes() * 68,
            "BF16 prefill scratch {} should save >32% vs FP32 {}",
            sc_bf16.total_bytes(),
            sc_f32.total_bytes()
        );

        // 2. Compare BF16 vs FP32 `attn_res_mix`, `loop_ctrl_concat_norm`, `loop_ctrl_apply`, `short_conv_bf16_to_bf16` at H=2304, T=12
        let (t, h, n_blocks, n_q) = (12usize, 2304usize, 2usize, 3usize);
        let cur_f: Vec<f32> = (0..t * h).map(|i| ((i % 23) as f32 - 11.0) * 0.125).collect();
        let cur_b: Vec<u16> = cur_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let nb_f: Vec<f32> = (0..n_blocks * t * h).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let nb_b: Vec<u16> = nb_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let q_w: Vec<f32> = (0..n_q * h).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();

        let cur_fb = MtlBuffer::from_slice(dev, &cur_f).unwrap();
        let cur_bb = MtlBuffer::from_slice(dev, &cur_b).unwrap();
        let nb_fb = MtlBuffer::from_slice(dev, &nb_f).unwrap();
        let nb_bb = MtlBuffer::from_slice(dev, &nb_b).unwrap();
        let qw_b = MtlBuffer::from_slice(dev, &q_w).unwrap();
        let mix_f_out = MtlBuffer::alloc(dev, n_q * t * h * 4).unwrap();
        let mix_b_out = MtlBuffer::alloc(dev, n_q * t * h * 2).unwrap();
        let cat_f_out = MtlBuffer::alloc(dev, t * 2 * h * 4).unwrap();
        let cat_b_out = MtlBuffer::alloc(dev, t * 2 * h * 2).unwrap();
        let app_f_out = MtlBuffer::alloc(dev, t * h * 4).unwrap();
        let app_b_out = MtlBuffer::alloc(dev, t * h * 2).unwrap();

        let mix_p = InkMixParams {
            t: t as u32,
            h: h as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_q as u32,
            inv_sqrt_h: 1.0 / (h as f32).sqrt(),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let lcp = InkLoopCtrlParams { t: t as u32, h: h as u32, pad0: 0, pad1: 0 };

        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_attn_res_mix").unwrap(),
                &[(nb_fb.raw(), 0), (cur_fb.raw(), 0), (qw_b.raw(), 0), (mix_f_out.raw(), 0)],
                &[(4, bytemuck::bytes_of(&mix_p))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_attn_res_mix_bf16").unwrap(),
                &[(nb_bb.raw(), 0), (cur_bb.raw(), 0), (qw_b.raw(), 0), (mix_b_out.raw(), 0)],
                &[(4, bytemuck::bytes_of(&mix_p))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_concat_norm").unwrap(),
                &[(cur_fb.raw(), 0), (nb_fb.raw(), 0), (cat_f_out.raw(), 0)],
                &[(3, bytemuck::bytes_of(&lcp))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_concat_norm_bf16").unwrap(),
                &[(cur_bb.raw(), 0), (nb_bb.raw(), 0), (cat_b_out.raw(), 0)],
                &[(3, bytemuck::bytes_of(&lcp))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_apply").unwrap(),
                &[
                    (cur_fb.raw(), 0),
                    (nb_fb.raw(), 0),
                    (cur_fb.raw(), 0),
                    (nb_fb.raw(), 0),
                    (app_f_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&lcp))],
                ((t * h).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_apply_bf16").unwrap(),
                &[
                    (cur_bb.raw(), 0),
                    (nb_bb.raw(), 0),
                    (cur_bb.raw(), 0),
                    (nb_bb.raw(), 0),
                    (app_b_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&lcp))],
                ((t * h).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        });
        let mf = mix_f_out.as_slice::<f32>(n_q * t * h);
        let mb = mix_b_out.as_slice::<u16>(n_q * t * h);
        for i in 0..(n_q * t * h) {
            let b = bf16_to_f32(mb[i]);
            assert!(
                (b - mf[i]).abs() <= 0.02 * mf[i].abs().max(0.25),
                "attn_res_mix_bf16 mismatch at {i}: bf16={b} f32={}",
                mf[i]
            );
        }
        let cf = cat_f_out.as_slice::<f32>(t * 2 * h);
        let cb_out = cat_b_out.as_slice::<u16>(t * 2 * h);
        for i in 0..(t * 2 * h) {
            let b = bf16_to_f32(cb_out[i]);
            assert!(
                (b - cf[i]).abs() <= 0.02 * cf[i].abs().max(0.25),
                "loop_ctrl_concat_norm_bf16 mismatch at {i}: bf16={b} f32={}",
                cf[i]
            );
        }
        let af = app_f_out.as_slice::<f32>(t * h);
        let ab = app_b_out.as_slice::<u16>(t * h);
        for i in 0..(t * h) {
            let b = bf16_to_f32(ab[i]);
            assert!(
                (b - af[i]).abs() <= 0.02 * af[i].abs().max(0.25),
                "loop_ctrl_apply_bf16 mismatch at {i}: bf16={b} f32={}",
                af[i]
            );
        }

        // 3. MoE SiTU + down + weighted_sum with `act_bf16 = 1` vs `act_bf16 = 0`
        let (tm, km, nff, ku, nexp) = (64usize, 256usize, 64usize, 2usize, 4usize);
        let total_slots = tm * ku;
        let max_t32 = nexp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let max_t64 = total_slots / INKLING_MMA_64X32_THRESHOLD;
        let mut seed = 0x9988_7766_5544_3322u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        let x_bf: Vec<u16> = (0..tm * km).map(|i| f32_to_bf16_rne(((i % 13) as f32 - 6.0) * 0.1)).collect();
        let ids: Vec<u32> = (0..total_slots).map(|i| if i < 60 { 0 } else { (i % nexp) as u32 }).collect();
        let tw: Vec<f32> = (0..total_slots).map(|i| 1.0 + 0.2 * (i % 4) as f32).collect();

        let rb_gu = GgmlType::IQ1_S.row_bytes(km);
        let eb_gu = 2 * nff * rb_gu;
        let mut w_gu = vec![0u8; nexp * eb_gu];
        for e in 0..nexp {
            for r in 0..(2 * nff) {
                let off = e * eb_gu + r * rb_gu;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
                for j in 2..rb_gu { w_gu[off + j] = next_u8(); }
            }
        }
        let rb_dn = GgmlType::Q2_0.row_bytes(nff);
        let eb_dn = 64 * rb_dn;
        let mut w_dn = vec![0u8; nexp * eb_dn];
        for e in 0..nexp {
            for r in 0..64 {
                let off = e * eb_dn + r * rb_dn;
                w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
                for j in 2..rb_dn { w_dn[off + j] = next_u8(); }
            }
        }

        let xb = MtlBuffer::from_slice(dev, &x_bf).unwrap();
        let wgb = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let wdb = MtlBuffer::from_slice(dev, &w_dn).unwrap();
        let idb = MtlBuffer::from_slice(dev, &ids).unwrap();
        let twb = MtlBuffer::from_slice(dev, &tw).unwrap();
        let s_slots = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
        let t_st = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
        let t_cnt = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
        let meta = MtlBuffer::alloc(dev, 16).unwrap();

        let h_f32 = MtlBuffer::alloc(dev, total_slots * nff * 4).unwrap();
        let h_bf16 = MtlBuffer::alloc(dev, total_slots * nff * 2).unwrap();
        let ys_f32 = MtlBuffer::alloc(dev, total_slots * 64 * 4).unwrap();
        let ys_bf16 = MtlBuffer::alloc(dev, total_slots * 64 * 2).unwrap();
        let out_f32 = MtlBuffer::alloc(dev, tm * 64 * 4).unwrap();
        let out_bf16 = MtlBuffer::alloc(dev, tm * 64 * 2).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: nexp as u32,
            tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
            k_used: ku as u32,
        };
        let gu_f = InkMoeParams { t: tm as u32, k: km as u32, n_out: nff as u32, k_used: ku as u32, n_expert: nexp as u32, situ_beta: 4.0, situ_lb: 25.0, act_bf16: 0 };
        let gu_b = InkMoeParams { act_bf16: 1, ..gu_f };
        let dn_f = InkMoeParams { t: tm as u32, k: nff as u32, n_out: 64, k_used: ku as u32, n_expert: nexp as u32, situ_beta: 4.0, situ_lb: 25.0, act_bf16: 0 };
        let dn_b = InkMoeParams { act_bf16: 1, ..dn_f };

        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_build_groups").unwrap(),
                &[(idb.raw(), 0), (s_slots.raw(), 0), (s_toks.raw(), 0), (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0)],
                &[(7, bytemuck::bytes_of(&grp_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            for (gp, dp, hb, ysb, ob) in [
                (&gu_f, &dn_f, &h_f32, &ys_f32, &out_f32),
                (&gu_b, &dn_b, &h_bf16, &ys_bf16, &out_bf16),
            ] {
                let gbufs = [(xb.raw(), 0), (wgb.raw(), 0), (iq_tbl.raw(), 0), (s_slots.raw(), 0), (s_toks.raw(), 0), (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0), (hb.raw(), 0)];
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(), &gbufs, &[(10, bytemuck::bytes_of(gp))], (nff.div_ceil(16), max_t32, 1), (128, 1, 1));
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_gu_situ_iq1s_grouped_64x32").unwrap(), &gbufs, &[(10, bytemuck::bytes_of(gp))], (nff.div_ceil(16), max_t64, 1), (128, 1, 1));
                MetalContext::barrier_all(enc);
                let dbufs = [(hb.raw(), 0), (wdb.raw(), 0), (s_slots.raw(), 0), (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0), (ysb.raw(), 0)];
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_down_q2_0_grouped").unwrap(), &dbufs, &[(8, bytemuck::bytes_of(dp))], (64usize.div_ceil(32), max_t32, 1), (128, 1, 1));
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_down_q2_0_grouped_64x32").unwrap(), &dbufs, &[(8, bytemuck::bytes_of(dp))], (64usize.div_ceil(32), max_t64, 1), (128, 1, 1));
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_weighted_sum").unwrap(), &[(ysb.raw(), 0), (twb.raw(), 0), (ob.raw(), 0)], &[(3, bytemuck::bytes_of(dp))], (64usize.div_ceil(32), tm.div_ceil(4), 1), (32, 4, 1));
                MetalContext::barrier_all(enc);
            }
        });
        let of = out_f32.as_slice::<f32>(tm * 64);
        let ob = out_bf16.as_slice::<u16>(tm * 64);
        for i in 0..(tm * 64) {
            let bv = bf16_to_f32(ob[i]);
            assert!(
                (bv - of[i]).abs() <= 0.03 * of[i].abs().max(0.25),
                "BF16 MoE pipeline mismatch at {i}: bf16={bv} f32={}",
                of[i]
            );
        }
    }

    #[test]
    fn test_inkling_shared_kv_splitk_attention_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        let (n_h, n_kv, d_h, rel_len, rel_ext) = (24usize, 8usize, 128usize, 16usize, 32usize);
        let gqa_ratio = n_h / n_kv;
        let max_t_tile = (12 / gqa_ratio).clamp(1, 4);

        // Test both global (T=1, T=5, T=10) and SWA ring-wrapped (T=6, pos_start=60, k_cap=48, swa_window=32)!
        let cases: &[(usize, usize, usize, u32, usize, usize)] = &[
            (1, 40, 80, 0, 1024, 4),
            (5, 40, 80, 0, 1024, 4),
            (10, 35, 80, 0, 1024, 3),
            (6, 60, 48, 1, 32, 3),
        ];

        for &(t_len, pos_start, k_cap, is_swa, swa_window, n_splits) in cases {
            let q: Vec<f32> = (0..t_len * n_h * d_h).map(|i| ((i % 11) as f32 - 5.0) * 0.09).collect();
            let k_h16: Vec<u16> = (0..k_cap * n_kv * d_h)
                .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.08).to_bits())
                .collect();
            let v_h16: Vec<u16> = (0..k_cap * n_kv * d_h)
                .map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.18).to_bits())
                .collect();
            let r_vec: Vec<f32> = (0..t_len * n_h * rel_len).map(|i| ((i % 5) as f32 - 2.0) * 0.15).collect();
            let rel_bias: Vec<f32> = (0..rel_ext * rel_len).map(|i| ((i % 9) as f32 - 4.0) * 0.08).collect();
            let sinks: Vec<f32> = (0..t_len * n_h).map(|i| ((i % 7) as f32 - 3.0) * 0.35).collect();
            let gate_bf16: Vec<u16> = (0..t_len * n_h * d_h)
                .map(|i| f32_to_bf16_rne(((i % 9) as f32 - 4.0) * 0.25))
                .collect();

            let q_b = MtlBuffer::from_slice(dev, &q).unwrap();
            let k_b = MtlBuffer::from_slice(dev, &k_h16).unwrap();
            let v_b = MtlBuffer::from_slice(dev, &v_h16).unwrap();
            let r_b = MtlBuffer::from_slice(dev, &r_vec).unwrap();
            let rb_b = MtlBuffer::from_slice(dev, &rel_bias).unwrap();
            let s_b = MtlBuffer::from_slice(dev, &sinks).unwrap();
            let g_b = MtlBuffer::from_slice(dev, &gate_bf16).unwrap();
            let part_o = MtlBuffer::alloc(dev, t_len * n_h * n_splits * d_h * 4).unwrap();
            let part_ml = MtlBuffer::alloc(dev, t_len * n_h * n_splits * 8).unwrap();
            let out_split = MtlBuffer::alloc(dev, t_len * n_h * d_h * 2).unwrap();
            let out_1pass = MtlBuffer::alloc(dev, t_len * n_h * d_h * 2).unwrap();

            let ap = InkAttnParams {
                t: t_len as u32,
                n_head: n_h as u32,
                n_head_kv: n_kv as u32,
                head_dim: d_h as u32,
                pos_start: pos_start as u32,
                k_cap: k_cap as u32,
                is_swa,
                swa_window: swa_window as u32,
                rel_len: rel_len as u32,
                rel_extent: rel_ext as u32,
                n_splits: n_splits as u32,
                scale: 1.0 / (d_h as f32).sqrt(),
                gate_is_fp16: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let t_tile = t_len.min(max_t_tile);
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_3d(
                    enc,
                    ctx.pipeline("ink_attn_splitk_part").unwrap(),
                    &[
                        (q_b.raw(), 0),
                        (k_b.raw(), 0),
                        (v_b.raw(), 0),
                        (r_b.raw(), 0),
                        (rb_b.raw(), 0),
                        (s_b.raw(), 0),
                        (part_o.raw(), 0),
                        (part_ml.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&ap))],
                    (n_kv, n_splits, t_len.div_ceil(t_tile)),
                    (32, gqa_ratio, t_tile),
                );
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_attn_splitk_reduce").unwrap(),
                    &[
                        (part_o.raw(), 0),
                        (part_ml.raw(), 0),
                        (g_b.raw(), 0),
                        (out_split.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&ap))],
                    (n_h, t_len, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_attn_single_pass").unwrap(),
                    &[
                        (q_b.raw(), 0),
                        (k_b.raw(), 0),
                        (v_b.raw(), 0),
                        (r_b.raw(), 0),
                        (rb_b.raw(), 0),
                        (s_b.raw(), 0),
                        (g_b.raw(), 0),
                        (out_1pass.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&ap))],
                    (n_kv, t_len, 1),
                    (32, gqa_ratio, 1),
                );
            });
            let got_s = out_split.as_slice::<u16>(t_len * n_h * d_h);
            let got_1 = out_1pass.as_slice::<u16>(t_len * n_h * d_h);
            for i in 0..(t_len * n_h * d_h) {
                let vs = bf16_to_f32(got_s[i]);
                let v1 = bf16_to_f32(got_1[i]);
                assert!(
                    (vs - v1).abs() <= 5e-3 * v1.abs().max(0.25),
                    "Shared-KV Split-K mismatch (T={t_len}, is_swa={is_swa}) at {i}: splitk={vs} single_pass={v1}"
                );
            }
        }
    }

    #[test]
    fn test_inkling_rmsnorm_h2304_register_resident_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let (t, h, eps) = (17usize, 2304usize, 1e-6f32);

        let x_f32: Vec<f32> = (0..t * h)
            .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.125)
            .collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let w_f32: Vec<f32> = (0..h).map(|i| 0.5 + ((i % 17) as f32) * 0.0625).collect();

        let xf_b = MtlBuffer::from_slice(dev, &x_f32).unwrap();
        let xb_b = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let w_b = MtlBuffer::from_slice(dev, &w_f32).unwrap();

        let y_b2f = MtlBuffer::alloc(dev, t * h * 4).unwrap();
        let y_b2b = MtlBuffer::alloc(dev, t * h * 2).unwrap();
        let y_f2b = MtlBuffer::alloc(dev, t * h * 2).unwrap();
        let y_uf = MtlBuffer::alloc(dev, t * h * 4).unwrap();
        let y_ub = MtlBuffer::alloc(dev, t * h * 2).unwrap();

        let np = InkNormParams { t: t as u32, h: h as u32, eps, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_bf16_to_f32").unwrap(),
                &[(xb_b.raw(), 0), (w_b.raw(), 0), (y_b2f.raw(), 0)],
                &[(3, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_bf16_to_bf16").unwrap(),
                &[(xb_b.raw(), 0), (w_b.raw(), 0), (y_b2b.raw(), 0)],
                &[(3, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_f32_to_bf16").unwrap(),
                &[(xf_b.raw(), 0), (w_b.raw(), 0), (y_f2b.raw(), 0)],
                &[(3, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_unit_f32").unwrap(),
                &[(xf_b.raw(), 0), (y_uf.raw(), 0)],
                &[(2, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_unit_bf16").unwrap(),
                &[(xb_b.raw(), 0), (y_ub.raw(), 0)],
                &[(2, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
        });

        let g_b2f = y_b2f.as_slice::<f32>(t * h);
        let g_b2b = y_b2b.as_slice::<u16>(t * h);
        let g_f2b = y_f2b.as_slice::<u16>(t * h);
        let g_uf = y_uf.as_slice::<f32>(t * h);
        let g_ub = y_ub.as_slice::<u16>(t * h);

        for ti in 0..t {
            let ss_f: f64 = (0..h).map(|d| (x_f32[ti * h + d] as f64).powi(2)).sum();
            let inv_f = 1.0f32 / ((ss_f / h as f64) as f32 + eps).sqrt();
            let ss_b: f64 = (0..h).map(|d| (bf16_to_f32(x_bf16[ti * h + d]) as f64).powi(2)).sum();
            let inv_b = 1.0f32 / ((ss_b / h as f64) as f32 + eps).sqrt();

            for d in 0..h {
                let idx = ti * h + d;
                let xf = x_f32[idx];
                let xb = bf16_to_f32(x_bf16[idx]);
                let wd = w_f32[d];

                let exp_b2f = xb * inv_b * wd;
                assert!(
                    (g_b2f[idx] - exp_b2f).abs() < 1e-5,
                    "rms_norm_bf16_to_f32 H=2304 mismatch ({ti},{d}): got={} exp={exp_b2f}",
                    g_b2f[idx]
                );
                assert_eq!(
                    g_b2b[idx],
                    f32_to_bf16_rne(g_b2f[idx]),
                    "rms_norm_bf16_to_bf16 H=2304 not bit-exact with bf16(bf16_to_f32) at ({ti},{d})"
                );
                let exp_f2b = f32_to_bf16_rne(xf * inv_f * wd);
                assert!(
                    (bf16_to_f32(g_f2b[idx]) - bf16_to_f32(exp_f2b)).abs() <= 1e-2 * exp_b2f.abs().max(0.1),
                    "rms_norm_f32_to_bf16 H=2304 mismatch ({ti},{d})"
                );
                let exp_uf = xf * inv_f;
                assert!(
                    (g_uf[idx] - exp_uf).abs() < 1e-5,
                    "rms_norm_unit_f32 H=2304 mismatch ({ti},{d}): got={} exp={exp_uf}",
                    g_uf[idx]
                );
                assert_eq!(
                    g_ub[idx],
                    f32_to_bf16_rne(xb * inv_b),
                    "rms_norm_unit_bf16 H=2304 not 0-ULP bit-exact at ({ti},{d})"
                );
            }
        }
    }

    #[test]
    fn test_inkling_short_spec_lm_head_and_conv_rollback_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        // 1. Verify shortlist construction: sorted, deduplicated, exact K_short, includes 0.. and special IDs
        let specials = [200_006u32, 200_008, 200_004, 200_010, 200_001, 200_049, 200_006, 999_999];
        let sl = build_shortlist_ids(200_058, 4096, &specials);
        assert_eq!(sl.len(), 4096);
        assert!(sl.windows(2).all(|w| w[0] < w[1]), "shortlist must be strictly sorted & deduped");
        assert_eq!(sl[0], 0);
        assert!(sl.contains(&4080));
        for &sp in &[200_001u32, 200_004, 200_006, 200_008, 200_010, 200_049] {
            assert!(sl.binary_search(&sp).is_ok(), "missing special token {sp} in shortlist");
        }
        assert!(sl.binary_search(&999_999).is_err(), "out-of-range ID must be filtered");

        // 2. GPU 0-ULP argmax parity: batched M=4 full-vocab lm_head + ink_argmax_batch_f32
        //    vs 4x M=1 full-vocab lm_head + ink_argmax_f32, AND zero-RAM shortlist lm_head parity!
        let (v_out, h, m_batch, softcap) = (1024usize, 2304usize, 4usize, 30.0f32);
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        let h_batch_bf16: Vec<u16> = (0..m_batch * h)
            .map(|i| {
                let row = i / h;
                let col = i % h;
                let v = ((((col * (row + 3) + row * 19) % 29) as f32) - 14.0) * 0.08;
                f32_to_bf16_rne(v)
            })
            .collect();
        let h_batch_buf = MtlBuffer::from_slice(dev, &h_batch_bf16).unwrap();

        let sl_ids = build_shortlist_ids(v_out, 256, &[900, 950, 1001, 1023]);
        let sl_k = sl_ids.len();
        let sl_buf = MtlBuffer::from_slice(dev, &sl_ids).unwrap();

        // Test IQ4_XS (Inkling-2-Mini's actual output.weight dtype) + Q4_K + Q8_0!
        let test_dtypes = [
            (GgmlType::IQ4_XS, "iq_iq4xs_lm_head_t1", "iq_iq4xs_lm_head_t4", "ink_lm_head_shortlist_iq4xs", true),
            (GgmlType::Q4_K, "q4k_lm_head_t1", "q4k_lm_head_t24", "ink_lm_head_shortlist_q4k", false),
            (GgmlType::Q8_0, "ink_lm_head_batch_q8_0", "ink_lm_head_batch_q8_0", "ink_lm_head_shortlist_q8_0", false),
        ];

        let logits_m4 = MtlBuffer::alloc(dev, m_batch * v_out * 4).unwrap();
        let logits_m1 = MtlBuffer::alloc(dev, m_batch * v_out * 4).unwrap();
        let logits_sl = MtlBuffer::alloc(dev, sl_k * 4).unwrap();
        let argmax_m4 = MtlBuffer::alloc(dev, m_batch * 4).unwrap();
        let argmax_m1 = MtlBuffer::alloc(dev, m_batch * 4).unwrap();
        let argmax_sl = MtlBuffer::alloc(dev, 16).unwrap();

        for &(dtype, k_t1, k_t4, k_sl, uses_iq_tbl) in &test_dtypes {
            let row_b = dtype.row_bytes(h);
            let blk_b = dtype.block_bytes();
            let n_blk = h / dtype.block_elems();
            let mut w_raw = vec![0u8; v_out * row_b];
            for r in 0..v_out {
                for b in 0..n_blk {
                    let off = r * row_b + b * blk_b;
                    let scale = 0.015 + ((r % 11) as f32) * 0.0025;
                    w_raw[off..off + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
                    if dtype == GgmlType::Q4_K {
                        w_raw[off + 2..off + 4].copy_from_slice(&f16::from_f32(0.004).to_le_bytes());
                        for j in 4..blk_b {
                            w_raw[off + j] = next_u8();
                        }
                    } else {
                        for j in 2..blk_b {
                            w_raw[off + j] = next_u8();
                        }
                    }
                }
            }
            let w_buf = MtlBuffer::from_slice(dev, &w_raw).unwrap();

            run_cb(&ctx, |enc| {
                // Batched M=4 full-vocab lm_head
                if dtype == GgmlType::Q8_0 {
                    let p4 = InkLmBatchParams { m: v_out as u32, k: h as u32, b: m_batch as u32, softcap };
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline(k_t4).unwrap(),
                        &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (logits_m4.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p4))],
                        (v_out.div_ceil(8), 1, 1),
                        (128, 1, 1),
                    );
                } else {
                    let p4 = Q4kGemvParams {
                        m: v_out as u32,
                        n: h as u32,
                        b: m_batch as u32,
                        out_f32: 1,
                        logit_scale: 1.0,
                        softcap,
                        pad0: 0,
                        pad1: 0,
                    };
                    if uses_iq_tbl {
                        let (rows_tg, tgs) = iq_t24_rows_tgs(dtype);
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline(k_t4).unwrap(),
                            &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (logits_m4.raw(), 0), (iq_tbl.raw(), 0)],
                            &[(4, bytemuck::bytes_of(&p4))],
                            (v_out.div_ceil(rows_tg), 1, 1),
                            (tgs, 1, 1),
                        );
                    } else {
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline(k_t4).unwrap(),
                            &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (logits_m4.raw(), 0)],
                            &[(3, bytemuck::bytes_of(&p4))],
                            (v_out.div_ceil(16), 1, 1),
                            (64, 1, 1),
                        );
                    }
                }
                MetalContext::barrier_all(enc);
                let abp = InkArgmaxBatchParams {
                    vocab_unpadded: v_out as u32,
                    n_rows: m_batch as u32,
                    row_stride: v_out as u32,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_argmax_batch_f32").unwrap(),
                    &[(logits_m4.raw(), 0), (argmax_m4.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&abp))],
                    (m_batch, 1, 1),
                    (256, 1, 1),
                );

                // 4 separate M=1 full-vocab lm_head + ink_argmax_f32 calls
                for r in 0..m_batch {
                    let x_off = r * h * 2;
                    let y_off = r * v_out * 4;
                    if dtype == GgmlType::Q8_0 {
                        let p1 = InkLmBatchParams { m: v_out as u32, k: h as u32, b: 1, softcap };
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline(k_t1).unwrap(),
                            &[(h_batch_buf.raw(), x_off), (w_buf.raw(), 0), (logits_m1.raw(), y_off)],
                            &[(3, bytemuck::bytes_of(&p1))],
                            (v_out.div_ceil(8), 1, 1),
                            (128, 1, 1),
                        );
                    } else {
                        let p1 = Q4kGemvParams {
                            m: v_out as u32,
                            n: h as u32,
                            b: 1,
                            out_f32: 1,
                            logit_scale: 1.0,
                            softcap,
                            pad0: 0,
                            pad1: 0,
                        };
                        if uses_iq_tbl {
                            let (rows_tg, tgs) = iq_t1_rows_tgs(dtype);
                            MetalContext::dispatch_1d(
                                enc,
                                ctx.pipeline(k_t1).unwrap(),
                                &[(h_batch_buf.raw(), x_off), (w_buf.raw(), 0), (logits_m1.raw(), y_off), (iq_tbl.raw(), 0)],
                                &[(4, bytemuck::bytes_of(&p1))],
                                (v_out.div_ceil(rows_tg), 1, 1),
                                (tgs, 1, 1),
                            );
                        } else {
                            MetalContext::dispatch_1d(
                                enc,
                                ctx.pipeline(k_t1).unwrap(),
                                &[(h_batch_buf.raw(), x_off), (w_buf.raw(), 0), (logits_m1.raw(), y_off)],
                                &[(3, bytemuck::bytes_of(&p1))],
                                (v_out.div_ceil(16), 1, 1),
                                (64, 1, 1),
                            );
                        }
                    }
                    MetalContext::barrier_all(enc);
                    let ap1 = InkArgmaxParams { vocab_unpadded: v_out as u32, pad0: 0, pad1: 0, pad2: 0 };
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline("ink_argmax_f32").unwrap(),
                        &[(logits_m1.raw(), y_off), (argmax_m1.raw(), r * 4)],
                        &[(2, bytemuck::bytes_of(&ap1))],
                        (1, 1, 1),
                        (256, 1, 1),
                    );
                }

                // Shortlist lm_head + ink_argmax_shortlist_f32 on row 0
                let slp = InkShortlistLmParams { k_short: sl_k as u32, h: h as u32, softcap, pad0: 0 };
                if dtype == GgmlType::Q8_0 {
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline(k_sl).unwrap(),
                        &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (sl_buf.raw(), 0), (logits_sl.raw(), 0)],
                        &[(4, bytemuck::bytes_of(&slp))],
                        (sl_k.div_ceil(8), 1, 1),
                        (128, 1, 1),
                    );
                } else {
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline(k_sl).unwrap(),
                        &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (sl_buf.raw(), 0), (iq_tbl.raw(), 0), (logits_sl.raw(), 0)],
                        &[(5, bytemuck::bytes_of(&slp))],
                        (sl_k.div_ceil(8), 1, 1),
                        (64, 1, 1),
                    );
                }
                MetalContext::barrier_all(enc);
                let ap_sl = InkArgmaxParams { vocab_unpadded: sl_k as u32, pad0: 0, pad1: 0, pad2: 0 };
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_argmax_shortlist_f32").unwrap(),
                    &[(logits_sl.raw(), 0), (sl_buf.raw(), 0), (argmax_sl.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&ap_sl))],
                    (1, 1, 1),
                    (256, 1, 1),
                );
            });

            let am4 = argmax_m4.as_slice::<u32>(m_batch);
            let am1 = argmax_m1.as_slice::<u32>(m_batch);
            assert_eq!(am4, am1, "{dtype:?} batched M=4 full-vocab lm_head must have 0-ULP argmax parity with M=1");

            let l4 = logits_m4.as_slice::<f32>(m_batch * v_out);
            let l1 = logits_m1.as_slice::<f32>(m_batch * v_out);
            for i in 0..(m_batch * v_out) {
                assert!(
                    (l4[i] - l1[i]).abs() < 1e-4,
                    "{dtype:?} M=4 vs M=1 logit diff at {i}: m4={} m1={}",
                    l4[i],
                    l1[i]
                );
            }

            let lsl = logits_sl.as_slice::<f32>(sl_k);
            let mut exp_best_v = f32::NEG_INFINITY;
            let mut exp_best_id = 0u32;
            for (slot_i, &vid) in sl_ids.iter().enumerate() {
                let ref_v = l1[vid as usize];
                assert!(
                    (lsl[slot_i] - ref_v).abs() < 1e-3 * ref_v.abs().max(1.0),
                    "{dtype:?} shortlist logit mismatch at slot {slot_i} (vocab {vid}): got={} exp={ref_v}",
                    lsl[slot_i]
                );
                if ref_v > exp_best_v {
                    exp_best_v = ref_v;
                    exp_best_id = vid;
                }
            }
            let got_sl_id = argmax_sl.as_slice::<u32>(1)[0];
            assert_eq!(
                got_sl_id, exp_best_id,
                "{dtype:?} shortlist argmax mismatch: got={got_sl_id} exp={exp_best_id}"
            );
        }

        // 3. GPU 0-ULP short-conv snapshot + 4-step burst + mid-burst rollback parity (`n_keep = 1, 2, 3`)
        let c_dim = 256usize;
        let l_hist = 3usize;
        let init_hist: Vec<f32> = (0..l_hist * c_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let step_x_f32: Vec<Vec<f32>> = (0..4)
            .map(|s| {
                (0..c_dim)
                    .map(|c| (((s * 31 + c * 7 + 5) % 23) as f32 - 11.0) * 0.125)
                    .collect()
            })
            .collect();
        let step_x_bf16: Vec<Vec<u16>> = step_x_f32
            .iter()
            .map(|v| v.iter().map(|&x| f32_to_bf16_rne(x)).collect())
            .collect();

        for n_keep in 1..=3usize {
            // Burst path: snapshot -> run all 4 steps updating live_hist + capturing to vc_raw[3 + s] -> rollback to n_keep!
            let live_hist_bf = MtlBuffer::from_slice(dev, &init_hist).unwrap();
            let live_hist_f32 = MtlBuffer::from_slice(dev, &init_hist).unwrap();
            let vc_raw_bf = MtlBuffer::alloc(dev, (l_hist + 4) * c_dim * 4).unwrap();
            let vc_raw_f32 = MtlBuffer::alloc(dev, (l_hist + 4) * c_dim * 4).unwrap();

            // Reference path: run ONLY `n_keep` steps on clean histories!
            let ref_hist_bf = MtlBuffer::from_slice(dev, &init_hist).unwrap();
            let ref_hist_f32 = MtlBuffer::from_slice(dev, &init_hist).unwrap();

            let x_bf_bufs: Vec<MtlBuffer> = step_x_bf16
                .iter()
                .map(|v| MtlBuffer::from_slice(dev, v).unwrap())
                .collect();
            let x_f32_bufs: Vec<MtlBuffer> = step_x_f32
                .iter()
                .map(|v| MtlBuffer::from_slice(dev, v).unwrap())
                .collect();

            let cp = InkShortConvParams {
                t: 1,
                c: c_dim as u32,
                head_dim: 128,
                has_dynamic: 0,
                inv_sqrt_n: 1.0,
                add_res: 0,
                pad0: 0,
                pad1: 0,
            };
            let n_el = c_dim as u32;
            let hist_bytes = l_hist * c_dim * 4;

            // Step 0 snapshot + 4 sequential burst steps + rollback blit
            let cb = ctx.new_command_buffer();
            InklingEngine::encode_copy_f32(&cb, live_hist_bf.raw(), 0, vc_raw_bf.raw(), 0, hist_bytes);
            InklingEngine::encode_copy_f32(&cb, live_hist_f32.raw(), 0, vc_raw_f32.raw(), 0, hist_bytes);
            let enc = MetalContext::new_concurrent_encoder(&cb);
            for s in 0..4usize {
                let cap_off = (l_hist + s) * c_dim * 4;
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_short_conv_update_hist_bf16").unwrap(),
                    &[(x_bf_bufs[s].raw(), 0), (live_hist_bf.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&cp))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_bf16_to_f32_vec").unwrap(),
                    &[(x_bf_bufs[s].raw(), 0), (vc_raw_bf.raw(), cap_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_short_conv_update_hist_f32").unwrap(),
                    &[(x_f32_bufs[s].raw(), 0), (live_hist_f32.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&cp))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_copy_f32_vec").unwrap(),
                    &[(x_f32_bufs[s].raw(), 0), (vc_raw_f32.raw(), cap_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                if s < n_keep {
                    MetalContext::dispatch_1d(
                        &enc,
                        ctx.pipeline("ink_short_conv_update_hist_bf16").unwrap(),
                        &[(x_bf_bufs[s].raw(), 0), (ref_hist_bf.raw(), 0)],
                        &[(2, bytemuck::bytes_of(&cp))],
                        (c_dim.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                    MetalContext::dispatch_1d(
                        &enc,
                        ctx.pipeline("ink_short_conv_update_hist_f32").unwrap(),
                        &[(x_f32_bufs[s].raw(), 0), (ref_hist_f32.raw(), 0)],
                        &[(2, bytemuck::bytes_of(&cp))],
                        (c_dim.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);
            }
            enc.endEncoding();
            // Contiguous 3-row rollback blit from offset `n_keep * c_dim * 4`!
            InklingEngine::encode_copy_f32(
                &cb,
                vc_raw_bf.raw(),
                n_keep * c_dim * 4,
                live_hist_bf.raw(),
                0,
                hist_bytes,
            );
            InklingEngine::encode_copy_f32(
                &cb,
                vc_raw_f32.raw(),
                n_keep * c_dim * 4,
                live_hist_f32.raw(),
                0,
                hist_bytes,
            );
            cb.commit();
            crate::metal::wait_command_buffer_if(&cb, true);
            assert!(cb.error().is_none(), "conv rollback CB failed");

            let got_bf = live_hist_bf.as_slice::<u32>(l_hist * c_dim);
            let exp_bf = ref_hist_bf.as_slice::<u32>(l_hist * c_dim);
            assert_eq!(
                got_bf, exp_bf,
                "BF16 short-conv rollback (n_keep={n_keep}) must restore 0-ULP bit-exact history"
            );

            let got_f32 = live_hist_f32.as_slice::<u32>(l_hist * c_dim);
            let exp_f32 = ref_hist_f32.as_slice::<u32>(l_hist * c_dim);
            assert_eq!(
                got_f32, exp_f32,
                "F32 short-conv rollback (n_keep={n_keep}) must restore 0-ULP bit-exact history"
            );
        }
    }

    #[test]
    fn test_inkling_grammar_and_tools_interop_transitions() {
        // Synthetic mini-vocabulary matching Inkling-2 control tags + JSON + tool blocks
        const T_EOS: u32 = 0;
        const T_MODEL: u32 = 1;
        const T_THINK: u32 = 2;
        const T_TEXT: u32 = 3;
        const T_END_MSG: u32 = 4;
        const T_INVOKE_TOOL_JSON: u32 = 5;
        const T_PROSE: u32 = 6;
        const T_LBRACE: u32 = 7;
        const T_KEY_ANSWER: u32 = 8;
        const T_KEY_BAD: u32 = 9;
        const T_COLON_VAL: u32 = 10;
        const T_RBRACE: u32 = 11;
        const T_TOOL_TAG: u32 = 12;
        const T_LT: u32 = 13;
        const T_TOOL_WORD: u32 = 14;
        const T_GT: u32 = 15;
        const T_DIV_WORD: u32 = 16;
        const T_THINK_TEXT: u32 = 17;
        const V: usize = 18;

        let decode = |id: u32| -> Option<String> {
            let s = match id {
                T_EOS => "<|content_model_end_sampling|>",
                T_MODEL => "<|message_model|>",
                T_THINK => "<|content_thinking|>",
                T_TEXT => "<|content_text|>",
                T_END_MSG => "<|end_message|>",
                T_INVOKE_TOOL_JSON => "<|content_invoke_tool_json|>",
                T_PROSE => "Sure! Here is",
                T_LBRACE => "{",
                T_KEY_ANSWER => "\"answer\"",
                T_KEY_BAD => "\"forbidden\"",
                T_COLON_VAL => ": 42",
                T_RBRACE => "}",
                T_TOOL_TAG => "<tool>",
                T_LT => "<",
                T_TOOL_WORD => "tool",
                T_GT => ">",
                T_DIV_WORD => "div>",
                T_THINK_TEXT => "reasoning step...",
                _ => return None,
            };
            Some(s.to_string())
        };

        let ctrl = InklingGrammarControlIds {
            eos_id: T_EOS,
            eot_id: T_EOS,
            model_msg_id: Some(T_MODEL),
            thinking_start_id: Some(T_THINK),
            text_start_id: Some(T_TEXT),
            end_msg_id: Some(T_END_MSG),
            invoke_tool_json_id: Some(T_INVOKE_TOOL_JSON),
            invoke_tool_text_id: None,
        };
        let schema_spec = ResponseFormatSpec::JsonSchema {
            allowed_root_keys: Some(vec!["answer".to_string()]),
            required_root_keys: vec!["answer".to_string()],
        };
        let greedy = SamplingParams { temperature: 0.0, top_p: 1.0 };
        let mut rng = Rng64::new(42);
        let mk_logits = |scores: &[(u32, f32)]| -> Vec<f32> {
            let mut l = vec![-10.0f32; V];
            for &(id, s) in scores {
                l[id as usize] = s;
            }
            l
        };

        // Case 1: Strict JSON Schema (has_tools = false) masks prose AND tool tokens!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, false, false, 0);
            assert_eq!(g.phase(), InklingGrammarPhase::PendingChannel);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);

            // Even if prose and `<tool>` and `<|content_invoke_tool_json|>` have highest logits,
            // `has_tools == false` MUST mask them all and force `{`!
            let tok = g.select_token(
                &mk_logits(&[(T_INVOKE_TOOL_JSON, 12.0), (T_TOOL_TAG, 11.0), (T_PROSE, 10.0), (T_LBRACE, 2.0)]),
                greedy,
                &mut rng,
                decode,
            );
            assert_eq!(tok, T_LBRACE);
            assert!(!g.is_bypassed());

            // Rejects forbidden key & premature `}` (required key "answer" missing), selects `"answer"`!
            let tok = g.select_token(
                &mk_logits(&[(T_KEY_BAD, 10.0), (T_RBRACE, 9.0), (T_KEY_ANSWER, 3.0)]),
                greedy,
                &mut rng,
                decode,
            );
            assert_eq!(tok, T_KEY_ANSWER);
            assert_eq!(g.select_token(&mk_logits(&[(T_COLON_VAL, 8.0)]), greedy, &mut rng, decode), T_COLON_VAL);
            assert_eq!(g.select_token(&mk_logits(&[(T_RBRACE, 8.0)]), greedy, &mut rng, decode), T_RBRACE);
            assert!(g.is_json_complete());
            // Once JSON completes, `<|end_message|>` or EOS terminates cleanly
            assert_eq!(g.select_token(&mk_logits(&[(T_PROSE, 10.0), (T_EOS, 1.0)]), greedy, &mut rng, decode), T_EOS);
        }

        // Case 2: Thinking channel + budget cap -> transitions cleanly to strict JSON!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, false, true, 16);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(g.select_token(&mk_logits(&[(T_THINK, 9.0)]), greedy, &mut rng, decode), T_THINK);
            assert_eq!(g.phase(), InklingGrammarPhase::InThinkingChannel);
            // 17 chars > 16 char budget on first reasoning token -> second token forces `<|end_message|>`!
            assert_eq!(g.select_token(&mk_logits(&[(T_THINK_TEXT, 9.0)]), greedy, &mut rng, decode), T_THINK_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_THINK_TEXT, 9.0)]), greedy, &mut rng, decode), T_END_MSG);
            assert_eq!(g.phase(), InklingGrammarPhase::PendingChannel);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);
            assert_eq!(
                g.select_token(&mk_logits(&[(T_PROSE, 10.0), (T_LBRACE, 1.0)]), greedy, &mut rng, decode),
                T_LBRACE
            );
        }

        // Case 3A: Tools + JSON interop -> `<|content_invoke_tool_json|>` bypasses grammar!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(
                g.select_token(&mk_logits(&[(T_INVOKE_TOOL_JSON, 10.0), (T_LBRACE, 2.0)]), greedy, &mut rng, decode),
                T_INVOKE_TOOL_JSON
            );
            assert!(g.is_bypassed());
            assert_eq!(g.phase(), InklingGrammarPhase::BypassedForTools);
            // Subsequent arbitrary tokens pass unconstrained!
            assert_eq!(g.select_token(&mk_logits(&[(T_PROSE, 10.0)]), greedy, &mut rng, decode), T_PROSE);
        }

        // Case 3B: Tools + JSON interop -> single-token `<tool>` after `<|content_text|>` bypasses grammar!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);
            assert_eq!(
                g.select_token(&mk_logits(&[(T_TOOL_TAG, 10.0), (T_LBRACE, 2.0)]), greedy, &mut rng, decode),
                T_TOOL_TAG
            );
            assert!(g.is_bypassed());
            assert_eq!(g.select_token(&mk_logits(&[(T_PROSE, 10.0)]), greedy, &mut rng, decode), T_PROSE);
        }

        // Case 3C: Tools + JSON interop -> multi-token `<` + `tool` + `>` bypasses grammar!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_LT, 10.0), (T_LBRACE, 1.0)]), greedy, &mut rng, decode), T_LT);
            assert_eq!(g.phase(), InklingGrammarPhase::MatchingToolPrefix);
            assert_eq!(g.select_token(&mk_logits(&[(T_TOOL_WORD, 10.0)]), greedy, &mut rng, decode), T_TOOL_WORD);
            assert_eq!(g.phase(), InklingGrammarPhase::MatchingToolPrefix);
            assert_eq!(g.select_token(&mk_logits(&[(T_GT, 10.0)]), greedy, &mut rng, decode), T_GT);
            assert_eq!(g.phase(), InklingGrammarPhase::BypassedForTools);
            assert!(g.is_bypassed());
        }

        // Case 3D: Divergent `<` + `div>` reverts from `MatchingToolPrefix` back to `ConstrainingJson`!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_LT, 10.0)]), greedy, &mut rng, decode), T_LT);
            assert_eq!(g.phase(), InklingGrammarPhase::MatchingToolPrefix);
            let tok = g.select_token(&mk_logits(&[(T_DIV_WORD, 10.0), (T_LBRACE, 2.0)]), greedy, &mut rng, decode);
            assert_eq!(tok, T_LBRACE);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);
            assert!(!g.is_bypassed());
        }

        // Case 3E: Once `{` starts JSON with `has_tools = true`, `<tool>` cannot bypass mid-JSON!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_LBRACE, 10.0)]), greedy, &mut rng, decode), T_LBRACE);
            let tok = g.select_token(
                &mk_logits(&[(T_TOOL_TAG, 12.0), (T_INVOKE_TOOL_JSON, 11.0), (T_KEY_ANSWER, 3.0)]),
                greedy,
                &mut rng,
                decode,
            );
            assert_eq!(tok, T_KEY_ANSWER);
            assert!(!g.is_bypassed());
        }
    }

    #[test]
    fn test_wave1c_pure_rust_helpers() {
        // 1. Collision-density gate for Apple7 128-slot SIMD-ballot MoE dedup (`SandRunes` PR #502)
        // Inkling-2-Mini (128E, top-8): T=1 -> false; T=2..7 -> false (< 0.5 density); T=8..16 -> true; T=17 -> false (>128 slots)
        assert!(!inkling_should_use_simd_ballot_dedup(1, 8, 128));
        for t in 2..=7 {
            assert!(!inkling_should_use_simd_ballot_dedup(t, 8, 128), "T={t} should be guarded off");
        }
        for t in 8..=16 {
            assert!(inkling_should_use_simd_ballot_dedup(t, 8, 128), "T={t} should enable ballot dedup");
        }
        assert!(!inkling_should_use_simd_ballot_dedup(17, 8, 128));
        assert!(!inkling_should_use_simd_ballot_dedup(32, 4, 128));
        // Smaller MoE (32E, top-4): T=4 -> 2*16 >= 32 -> true; T=3 -> 2*12 < 32 -> false
        assert!(!inkling_should_use_simd_ballot_dedup(3, 4, 32));
        assert!(inkling_should_use_simd_ballot_dedup(4, 4, 32));
        assert!(inkling_should_use_simd_ballot_dedup(31, 4, 32));

        // 2. Stacked 4-in-1 loop controller weight layout math
        let (h, r) = (8usize, 4usize);
        let d0: Vec<f32> = (0..r * 2 * h).map(|i| 100.0 + i as f32).collect();
        let d1: Vec<f32> = (0..r * 2 * h).map(|i| 200.0 + i as f32).collect();
        let d2: Vec<f32> = (0..r * 2 * h).map(|i| 300.0 + i as f32).collect();
        let d3: Vec<f32> = (0..r * 2 * h).map(|i| 400.0 + i as f32).collect();
        let g0: Vec<f32> = (0..h * r).map(|i| 10.0 + i as f32).collect();
        let g1: Vec<f32> = (0..h * r).map(|i| 20.0 + i as f32).collect();
        let g2: Vec<f32> = (0..h * r).map(|i| 30.0 + i as f32).collect();
        let g3: Vec<f32> = (0..h * r).map(|i| 40.0 + i as f32).collect();
        let f0: Vec<f32> = (0..h * r).map(|i| -10.0 - i as f32).collect();
        let f1: Vec<f32> = (0..h * r).map(|i| -20.0 - i as f32).collect();
        let f2: Vec<f32> = (0..h * r).map(|i| -30.0 - i as f32).collect();
        let f3: Vec<f32> = (0..h * r).map(|i| -40.0 - i as f32).collect();
        let (down_s, fg_s) =
            stack_loop_ctrl_weights_f32([&d0, &d1, &d2, &d3], [&g0, &g1, &g2, &g3], [&f0, &f1, &f2, &f3], h, r)
                .unwrap();
        assert_eq!(down_s.len(), 4 * r * 2 * h);
        assert_eq!(fg_s.len(), 8 * h * r);
        assert_eq!(&down_s[2 * r * 2 * h..3 * r * 2 * h], d2.as_slice());
        assert_eq!(&fg_s[6 * h * r..7 * h * r], g3.as_slice());
        assert_eq!(&fg_s[7 * h * r..8 * h * r], f3.as_slice());

        // 3. DSpark tensor parser (`DeeStiz/quench` PR #246 layout)
        assert_eq!(parse_dspark_tensor_role("blk.0.ctx_mix.weight"), Some(DSparkTensorRole::LayerCtxMix(0)));
        assert_eq!(parse_dspark_tensor_role("blk.2.attn_k_ctx_norm.weight"), Some(DSparkTensorRole::LayerAttnKCtxNorm(2)));
        assert_eq!(parse_dspark_tensor_role("blk.1.ffn_down.weight"), Some(DSparkTensorRole::LayerFfnDown(1)));
        assert_eq!(parse_dspark_tensor_role("markov_w1.weight"), Some(DSparkTensorRole::MarkovW1));
        assert_eq!(parse_dspark_tensor_role("markov_w2.weight"), Some(DSparkTensorRole::MarkovW2));
        assert_eq!(parse_dspark_tensor_role("markov_w2.bias"), Some(DSparkTensorRole::MarkovW2Bias));
        assert_eq!(parse_dspark_tensor_role("joint_proj.weight"), Some(DSparkTensorRole::JointProjWeight));
        assert_eq!(parse_dspark_tensor_role("joint_proj.bias"), Some(DSparkTensorRole::JointProjBias));
        assert_eq!(parse_dspark_tensor_role("mask_embd.weight"), Some(DSparkTensorRole::MaskEmbd));
        assert_eq!(parse_dspark_tensor_role("token_embd_norm.weight"), Some(DSparkTensorRole::TokenEmbdNorm));
        assert_eq!(parse_dspark_tensor_role("unknown.tensor"), None);

        // 4. Adaptive DSpark verify draft count
        assert_eq!(dspark_choose_verify_drafts(&[0.99; 7], 7), 7);
        assert_eq!(dspark_choose_verify_drafts(&[0.10; 7], 7), 2);
        assert_eq!(dspark_choose_verify_drafts(&[0.95, 0.90, 0.05, 0.05, 0.05, 0.05, 0.05], 7), 2);

        // 5. Q8_0 row quantizer roundtrip accuracy
        let row: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.05).collect();
        let mut q8 = vec![0u8; 2 * 34];
        quantize_f32_row_to_q8_0(&row, &mut q8).unwrap();
        let mut back = vec![0.0f32; 64];
        dequant_row_f32(GgmlType::Q8_0, &q8, &mut back).unwrap();
        for i in 0..64 {
            assert!(
                (row[i] - back[i]).abs() < 0.02,
                "Q8_0 roundtrip diff at {i}: orig={} back={}",
                row[i],
                back[i]
            );
        }
    }

    #[test]
    fn test_wave1c_metal_stacked_ctrl_ballot_dedup_and_moe_fuse_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0x1C1C_5A5A_7788_99AAu64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. Stacked 4-in-1 loop controller (`ink_loop_ctrl_concat_norm_stacked` + `down_stacked_gemv`
        //    + `fg_apply_stacked`) vs separate `concat_norm` + `gemv` + `apply` -> 0-ULP parity!
        let (t, h, r) = (3usize, 256usize, 64usize);
        let cur: Vec<f32> = (0..3 * t * h).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let msg: Vec<f32> = (0..4 * t * h).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let mk_mat = |len: usize, bias: f32| -> Vec<f32> {
            (0..len).map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.02 + bias).collect()
        };
        let downs = [mk_mat(r * 2 * h, 0.01), mk_mat(r * 2 * h, -0.01), mk_mat(r * 2 * h, 0.02), mk_mat(r * 2 * h, 0.0)];
        let gains = [mk_mat(h * r, 0.01), mk_mat(h * r, -0.02), mk_mat(h * r, 0.015), mk_mat(h * r, 0.0)];
        let forgets = [mk_mat(h * r, -0.01), mk_mat(h * r, 0.02), mk_mat(h * r, -0.015), mk_mat(h * r, 0.0)];
        let (down_s, fg_s) = stack_loop_ctrl_weights_f32(
            [&downs[0], &downs[1], &downs[2], &downs[3]],
            [&gains[0], &gains[1], &gains[2], &gains[3]],
            [&forgets[0], &forgets[1], &forgets[2], &forgets[3]],
            h,
            r,
        )
        .unwrap();

        let cur_b = MtlBuffer::from_slice(dev, &cur).unwrap();
        let msg_b = MtlBuffer::from_slice(dev, &msg).unwrap();
        let down_sb = MtlBuffer::from_slice(dev, &down_s).unwrap();
        let fg_sb = MtlBuffer::from_slice(dev, &fg_s).unwrap();
        let cat_s = MtlBuffer::alloc(dev, 3 * t * 2 * h * 4).unwrap();
        let mid_s = MtlBuffer::alloc(dev, 3 * t * r * 4).unwrap();
        let out_stacked = MtlBuffer::alloc(dev, 3 * t * h * 4).unwrap();

        let cat_ref = MtlBuffer::alloc(dev, 3 * t * 2 * h * 4).unwrap();
        let mid_ref = MtlBuffer::alloc(dev, 3 * t * r * 4).unwrap();
        let g_ref = MtlBuffer::alloc(dev, 3 * t * h * 4).unwrap();
        let f_ref = MtlBuffer::alloc(dev, 3 * t * h * 4).unwrap();
        let out_ref = MtlBuffer::alloc(dev, 3 * t * h * 4).unwrap();

        let sp = InkLoopCtrlStackParams {
            t: t as u32,
            h: h as u32,
            gate_rank: r as u32,
            ctrl_base: 0,
            n_ctrl: 3,
            shared_cur: 0,
            pad0: 0,
            pad1: 0,
        };
        let cp = InkLoopCtrlParams { t: t as u32, h: h as u32, pad0: 0, pad1: 0 };
        let mp_dn = InkMatParams { m: r as u32, k: (2 * h) as u32, t: t as u32, pad0: 0 };
        let mp_fg = InkMatParams { m: h as u32, k: r as u32, t: t as u32, pad0: 0 };

        run_cb(&ctx, |enc| {
            // Stacked 3-dispatch path
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_loop_ctrl_concat_norm_stacked").unwrap(),
                &[(cur_b.raw(), 0), (msg_b.raw(), 0), (cat_s.raw(), 0)],
                &[(3, bytemuck::bytes_of(&sp))],
                (t, 3, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_loop_ctrl_down_stacked_gemv").unwrap(),
                &[(cat_s.raw(), 0), (down_sb.raw(), 0), (mid_s.raw(), 0)],
                &[(3, bytemuck::bytes_of(&sp))],
                (r, t, 3),
                (32, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_loop_ctrl_fg_apply_stacked").unwrap(),
                &[(mid_s.raw(), 0), (fg_sb.raw(), 0), (cur_b.raw(), 0), (msg_b.raw(), 0), (out_stacked.raw(), 0)],
                &[(5, bytemuck::bytes_of(&sp))],
                (h.div_ceil(2), t, 3),
                (64, 1, 1),
            );

            // Reference separate-dispatch path
            for j in 0..3 {
                let tok_b = t * h * 4;
                let cat_b = t * 2 * h * 4;
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_loop_ctrl_concat_norm").unwrap(),
                    &[(cur_b.raw(), j * tok_b), (msg_b.raw(), j * tok_b), (cat_ref.raw(), j * cat_b)],
                    &[(3, bytemuck::bytes_of(&cp))],
                    (t, 1, 1),
                    (256, 1, 1),
                );
            }
            MetalContext::barrier_all(enc);
            for j in 0..3 {
                let cat_b = t * 2 * h * 4;
                let mid_b = t * r * 4;
                let d_off = j * r * 2 * h * 4;
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_f32_gemv_f32_in").unwrap(),
                    &[(cat_ref.raw(), j * cat_b), (down_sb.raw(), d_off), (mid_ref.raw(), j * mid_b)],
                    &[(3, bytemuck::bytes_of(&mp_dn))],
                    (r, t, 1),
                    (32, 1, 1),
                );
            }
            MetalContext::barrier_all(enc);
            for j in 0..3 {
                let tok_b = t * h * 4;
                let mid_b = t * r * 4;
                let g_off = (2 * j) * h * r * 4;
                let f_off = (2 * j + 1) * h * r * 4;
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_f32_gemv_f32_in").unwrap(),
                    &[(mid_ref.raw(), j * mid_b), (fg_sb.raw(), g_off), (g_ref.raw(), j * tok_b)],
                    &[(3, bytemuck::bytes_of(&mp_fg))],
                    (h, t, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_f32_gemv_f32_in").unwrap(),
                    &[(mid_ref.raw(), j * mid_b), (fg_sb.raw(), f_off), (f_ref.raw(), j * tok_b)],
                    &[(3, bytemuck::bytes_of(&mp_fg))],
                    (h, t, 1),
                    (32, 1, 1),
                );
            }
            MetalContext::barrier_all(enc);
            for j in 0..3 {
                let tok_b = t * h * 4;
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_loop_ctrl_apply").unwrap(),
                    &[
                        (cur_b.raw(), j * tok_b),
                        (msg_b.raw(), j * tok_b),
                        (g_ref.raw(), j * tok_b),
                        (f_ref.raw(), j * tok_b),
                        (out_ref.raw(), j * tok_b),
                    ],
                    &[(5, bytemuck::bytes_of(&cp))],
                    ((t * h).div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
            }
        });
        let got_st = out_stacked.as_slice::<u32>(3 * t * h);
        let exp_st = out_ref.as_slice::<u32>(3 * t * h);
        assert_eq!(got_st, exp_st, "Stacked 4-in-1 loop controller must be 0-ULP bit-exact");

        // 2. Apple7 128-slot SIMD-ballot MoE dedup (`gate_up` IQ1_S + `down` Q2_0) vs `_decode` -> bit-exact!
        let (tm, km, nff, ku, nexp) = (12usize, 256usize, 64usize, 8usize, 16usize);
        let total_slots = tm * ku; // 96 slots (>64, exercises both `lo` & `hi` 64-bit ballot masks!)
        assert!(inkling_should_use_simd_ballot_dedup(tm, ku, nexp));
        let x_bf: Vec<u16> = (0..tm * km).map(|i| f32_to_bf16_rne(((i % 15) as f32 - 7.0) * 0.1)).collect();
        let topk_ids: Vec<u32> = (0..total_slots).map(|i| ((i * 5 + 3) % nexp) as u32).collect();
        let topk_w: Vec<f32> = (0..total_slots).map(|i| 0.5 + ((i % 7) as f32) * 0.2).collect();

        let rb_gu = GgmlType::IQ1_S.row_bytes(km);
        let eb_gu = 2 * nff * rb_gu;
        let mut w_gu = vec![0u8; nexp * eb_gu];
        for e in 0..nexp {
            for row in 0..(2 * nff) {
                let off = e * eb_gu + row * rb_gu;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.002 * e as f32).to_le_bytes());
                for j in 2..rb_gu { w_gu[off + j] = next_u8(); }
            }
        }
        let rb_dn = GgmlType::Q2_0.row_bytes(nff);
        let eb_dn = 64 * rb_dn;
        let mut w_dn = vec![0u8; nexp * eb_dn];
        for e in 0..nexp {
            for row in 0..64 {
                let off = e * eb_dn + row * rb_dn;
                w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.03 + 0.003 * e as f32).to_le_bytes());
                for j in 2..rb_dn { w_dn[off + j] = next_u8(); }
            }
        }

        let xb = MtlBuffer::from_slice(dev, &x_bf).unwrap();
        let wgb = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let wdb = MtlBuffer::from_slice(dev, &w_dn).unwrap();
        let idb = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let twb = MtlBuffer::from_slice(dev, &topk_w).unwrap();
        let h_dedup = MtlBuffer::alloc(dev, total_slots * nff * 4).unwrap();
        let h_dec = MtlBuffer::alloc(dev, total_slots * nff * 4).unwrap();
        let y_slot = MtlBuffer::alloc(dev, total_slots * 64 * 4).unwrap();
        let out_dedup = MtlBuffer::alloc(dev, tm * 64 * 4).unwrap();
        let out_dec = MtlBuffer::alloc(dev, tm * 64 * 4).unwrap();

        let gu_p = InkMoeParams {
            t: tm as u32,
            k: km as u32,
            n_out: nff as u32,
            k_used: ku as u32,
            n_expert: nexp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        let dn_p = InkMoeParams {
            t: tm as u32,
            k: nff as u32,
            n_out: 64,
            k_used: ku as u32,
            n_expert: nexp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };

        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_dedup").unwrap(),
                &[(xb.raw(), 0), (wgb.raw(), 0), (iq_tbl.raw(), 0), (idb.raw(), 0), (h_dedup.raw(), 0)],
                &[(5, bytemuck::bytes_of(&gu_p))],
                (nff.div_ceil(8), total_slots, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[(xb.raw(), 0), (wgb.raw(), 0), (iq_tbl.raw(), 0), (idb.raw(), 0), (h_dec.raw(), 0)],
                &[(5, bytemuck::bytes_of(&gu_p))],
                (nff.div_ceil(8), ku, tm),
                (64, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_down_q2_0_dedup").unwrap(),
                &[(h_dedup.raw(), 0), (wdb.raw(), 0), (idb.raw(), 0), (y_slot.raw(), 0)],
                &[(4, bytemuck::bytes_of(&dn_p))],
                (64usize.div_ceil(8), total_slots, 1),
                (64, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_weighted_sum").unwrap(),
                &[(y_slot.raw(), 0), (twb.raw(), 0), (out_dedup.raw(), 0)],
                &[(3, bytemuck::bytes_of(&dn_p))],
                (64usize.div_ceil(32), tm.div_ceil(4), 1),
                (32, 4, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_down_q2_0_decode").unwrap(),
                &[(h_dec.raw(), 0), (wdb.raw(), 0), (idb.raw(), 0), (twb.raw(), 0), (out_dec.raw(), 0)],
                &[(5, bytemuck::bytes_of(&dn_p))],
                (64usize.div_ceil(8), tm, 1),
                (64, 1, 1),
            );
        });
        assert_eq!(
            h_dedup.as_slice::<u32>(total_slots * nff),
            h_dec.as_slice::<u32>(total_slots * nff),
            "SIMD-ballot dedup gate_up must be 0-ULP bit-exact vs decode"
        );
        let od = out_dedup.as_slice::<f32>(tm * 64);
        let oe = out_dec.as_slice::<f32>(tm * 64);
        for i in 0..(tm * 64) {
            assert!(
                (od[i] - oe[i]).abs() < 1e-4 * oe[i].abs().max(1.0),
                "SIMD-ballot dedup down mismatch at {i}: dedup={} dec={}",
                od[i],
                oe[i]
            );
        }

        // 3. Fused MoE down + `ffn_post_conv` + `ffn_post_hist` (`T == 1`) vs unfused -> 0-ULP bit-exact!
        let conv_w: Vec<f32> = (0..64 * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let hist_init: Vec<f32> = (0..3 * 64).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let res_in: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.15).collect();
        let cw_b = MtlBuffer::from_slice(dev, &conv_w).unwrap();
        let h_fused = MtlBuffer::from_slice(dev, &hist_init).unwrap();
        let h_unfused = MtlBuffer::from_slice(dev, &hist_init).unwrap();
        let res_b = MtlBuffer::from_slice(dev, &res_in).unwrap();
        let cur_fused = MtlBuffer::alloc(dev, 64 * 4).unwrap();
        let cur_unfused = MtlBuffer::alloc(dev, 64 * 4).unwrap();
        let moe_tmp = MtlBuffer::alloc(dev, 64 * 4).unwrap();

        let dn1_p = InkMoeParams { t: 1, ..dn_p };
        let fp = InkMoeFusedPostParams {
            t: 1,
            k: nff as u32,
            n_out: 64,
            k_used: ku as u32,
            n_expert: nexp as u32,
            inv_sqrt_n: 1.0f32 / 5.0f32.sqrt(),
            add_res: 1,
            pad0: 0,
        };
        let sc_p = InkShortConvParams {
            t: 1,
            c: 64,
            head_dim: 128,
            has_dynamic: 0,
            inv_sqrt_n: 1.0f32 / 5.0f32.sqrt(),
            add_res: 1,
            pad0: 0,
            pad1: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_down_q2_0_decode_fused_postconv").unwrap(),
                &[
                    (h_dec.raw(), 0),
                    (wdb.raw(), 0),
                    (idb.raw(), 0),
                    (twb.raw(), 0),
                    (cw_b.raw(), 0),
                    (h_fused.raw(), 0),
                    (res_b.raw(), 0),
                    (cur_fused.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&fp))],
                (64usize.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_down_q2_0_decode").unwrap(),
                &[(h_dec.raw(), 0), (wdb.raw(), 0), (idb.raw(), 0), (twb.raw(), 0), (moe_tmp.raw(), 0)],
                &[(5, bytemuck::bytes_of(&dn1_p))],
                (64usize.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_short_conv_f32").unwrap(),
                &[(moe_tmp.raw(), 0), (cw_b.raw(), 0), (h_unfused.raw(), 0), (res_b.raw(), 0), (cur_unfused.raw(), 0)],
                &[(5, bytemuck::bytes_of(&sc_p))],
                (64usize.div_ceil(32), 1, 1),
                (32, 4, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_short_conv_update_hist_f32").unwrap(),
                &[(moe_tmp.raw(), 0), (h_unfused.raw(), 0)],
                &[(2, bytemuck::bytes_of(&sc_p))],
                (1, 1, 1),
                (256, 1, 1),
            );
        });
        assert_eq!(
            cur_fused.as_slice::<u32>(64),
            cur_unfused.as_slice::<u32>(64),
            "Fused MoE down + post_conv must be 0-ULP bit-exact"
        );
        assert_eq!(
            h_fused.as_slice::<u32>(3 * 64),
            h_unfused.as_slice::<u32>(3 * 64),
            "Fused MoE down + post_hist must be 0-ULP bit-exact"
        );
    }

    #[test]
    fn test_sprint_a3_pure_rust_helpers_and_dflash2_parser() {
        // 1. SWA half Split-K partition logic (`INKLING_SWA_HALF_SPLITK`)
        assert_eq!(inkling_compute_attn_splits(1, 1024, true, false), 8);
        assert_eq!(inkling_compute_attn_splits(1, 1024, true, true), 4);
        assert_eq!(inkling_compute_attn_splits(1, 512, true, false), 4);
        assert_eq!(inkling_compute_attn_splits(1, 512, true, true), 1);
        assert_eq!(inkling_compute_attn_splits(1, 768, true, true), 3);
        // Global visits remain full Split-K regardless of `swa_half_splitk`
        assert_eq!(inkling_compute_attn_splits(1, 1024, false, true), 8);
        assert_eq!(inkling_compute_attn_splits(1, 4096, false, true), INKLING_MAX_ATTN_SPLITS);
        // Prefill (`t_len > 16`) always uses single-pass
        assert_eq!(inkling_compute_attn_splits(32, 1024, true, true), 1);
        assert_eq!(inkling_compute_attn_splits(32, 4096, false, true), 1);

        // 2. ORA IQ opt prefix selection
        assert_eq!(moe_gu_prefix_opt(GgmlType::IQ2_S, true).unwrap(), "iq2s_ora");
        assert_eq!(moe_gu_prefix_opt(GgmlType::IQ2_S, false).unwrap(), "iq2s");
        assert_eq!(moe_gu_prefix_opt(GgmlType::IQ4_XS, true).unwrap(), "iq4xs_ora");
        assert_eq!(moe_gu_prefix_opt(GgmlType::Q4_K, true).unwrap(), "q4k_ora");
        assert_eq!(moe_down_prefix_opt(GgmlType::IQ4_NL, true).unwrap(), "iq4nl_ora");
        assert_eq!(moe_down_prefix_opt(GgmlType::IQ4_NL, false).unwrap(), "iq4nl");
        assert_eq!(
            shortlist_lm_kernel_name_opt(GgmlType::Q8_0, true, true),
            Some("ink_lm_head_shortlist_q8_0_split")
        );
        assert_eq!(
            shortlist_lm_kernel_name_opt(GgmlType::IQ4_XS, true, false),
            Some("ink_lm_head_shortlist_iq4xs_ora")
        );

        // 3. Planar Split-Q8_0 repack (0 extra bytes, exact byte preservation)
        let (rows, k) = (4usize, 256usize);
        let rb = GgmlType::Q8_0.row_bytes(k);
        let mut src = vec![0u8; rows * rb];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let split = repack_q8_0_to_split(&src, rows, k).unwrap();
        assert_eq!(split.len(), src.len(), "Split-Q8_0 must add 0 extra bytes");
        for r in 0..rows {
            for blk in 0..(k / 32) {
                let s_blk = &src[r * rb + blk * 34..r * rb + (blk + 1) * 34];
                assert_eq!(&split[r * rb + blk * 32..r * rb + (blk + 1) * 32], &s_blk[2..34]);
                assert_eq!(&split[r * rb + k + blk * 2..r * rb + k + (blk + 1) * 2], &s_blk[0..2]);
            }
        }
        assert!(repack_q8_0_to_split(&src, 1, 128).is_err());

        // 4. 128K Hybrid KV footprint math (8 global Q4_0 visits = exact 1.125 GiB @ 128K!)
        let hp = InklingHyperParams {
            n_phys: 24,
            core_start: 6,
            core_end: 18,
            n_passes: 3,
            n_slots: 48,
            gate_rank: 64,
            hidden: 2304,
            n_head: 24,
            n_head_kv: 8,
            head_dim: 128,
            q_dim: 3072,
            kv_dim: 1024,
            n_expert: 128,
            n_expert_used: 8,
            n_ff_exp: 1152,
            vocab_padded: 201_024,
            vocab_unpadded: 200_058,
            rms_eps: 1e-6,
            qk_clip: 22.627_417,
            rel_len: 16,
            rel_extent: 1024,
            rel_clip: 8.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            swa_window: 1024,
            is_swa_phys: (0..24).map(|i| i % 6 != 5).collect(),
            l_cache: 4,
            attn_res_block_size: 6,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            expert_weights_scale: 8.0,
            expert_weights_norm_eps: 1e-20,
            final_logit_softcapping: 30.0,
        };
        let (fp16_g, fp16_s) = inkling_kv_footprint_bytes(&hp, 131_072, InklingKvQuantMode::Fp16);
        let (q4_g, q4_s) = inkling_kv_footprint_bytes(&hp, 131_072, InklingKvQuantMode::Q4Hybrid);
        // 8 global visits * 131072 pos * 8 kv_heads * 72 B/head * 2 (K+V) = 1,207,959,552 B = 1.125 GiB
        assert_eq!(q4_g, 1_207_959_552, "128K global Q4_0 KV must be exactly 1.125 GiB");
        assert_eq!(fp16_g, 4_294_967_296, "128K global FP16 KV must be 4.0 GiB");
        assert!(q4_s < fp16_s, "SWA Q8 KV ({q4_s}) must be smaller than FP16 ({fp16_s})");
        assert!(q4_s < 130 * 1024 * 1024, "SWA Q8 KV ({q4_s}) must stay under 130 MiB");

        // 5. DFlash-2 tensor role parser & architecture detection
        assert_eq!(parse_dflash2_tensor_role("fc.weight"), Some(DFlash2TensorRole::FcWeight));
        assert_eq!(parse_dflash2_tensor_role("hidden_norm.weight"), Some(DFlash2TensorRole::HiddenNorm));
        assert_eq!(parse_dflash2_tensor_role("norm.weight"), Some(DFlash2TensorRole::OutputNorm));
        assert_eq!(
            parse_dflash2_tensor_role("candidate_selector.hidden_projection.weight"),
            Some(DFlash2TensorRole::SelectorHiddenProj)
        );
        assert_eq!(
            parse_dflash2_tensor_role("candidate_selector.predecessor_codebook"),
            Some(DFlash2TensorRole::SelectorPredCodebook)
        );
        assert_eq!(
            parse_dflash2_tensor_role("candidate_selector.successor_codebook"),
            Some(DFlash2TensorRole::SelectorSuccCodebook)
        );
        assert_eq!(
            parse_dflash2_tensor_role("layers.0.self_attn.q_proj.weight"),
            Some(DFlash2TensorRole::LayerAttnQ(0))
        );
        assert_eq!(
            parse_dflash2_tensor_role("layers.4.attention_conv.kernel_projection.weight"),
            Some(DFlash2TensorRole::LayerAttnConvProj(4))
        );
        assert_eq!(
            parse_dflash2_tensor_role("layers.4.attention_conv.base_kernel"),
            Some(DFlash2TensorRole::LayerAttnConvBase(4))
        );
        assert_eq!(
            parse_dflash2_tensor_role("layers.3.mlp_conv.kernel_projection.weight"),
            Some(DFlash2TensorRole::LayerMlpConvProj(3))
        );
        assert_eq!(
            parse_dflash2_tensor_role("layers.3.mlp_conv.base_kernel"),
            Some(DFlash2TensorRole::LayerMlpConvBase(3))
        );
        assert_eq!(
            parse_dflash2_tensor_role("layers.2.mlp.down_proj.weight"),
            Some(DFlash2TensorRole::LayerMlpDown(2))
        );
        assert_eq!(parse_dflash2_tensor_role("blk.0.attn_q.weight"), None);
        assert!(is_dflash2_tensor_names(&[
            "fc.weight",
            "hidden_norm.weight",
            "candidate_selector.hidden_projection.weight",
            "layers.0.self_attn.q_proj.weight",
        ]));
        assert!(!is_dflash2_tensor_names(&[
            "blk.0.ctx_mix.weight",
            "markov_w1.weight",
        ]));
    }

    #[test]
    fn test_sprint_a3_metal_split_q8_and_ora_iq_zero_ulp_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0xA3A3_5151_9090_1234u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. Planar Split-Q8_0 vs interleaved Q8_0: 0-ULP bit-exact across GEMV, 32x32 MMA,
        //    64x32 MMA, batched LM head, and shortlist LM head!
        let (m, k) = (128usize, 512usize);
        let rb_q8 = GgmlType::Q8_0.row_bytes(k);
        let mut w_q8 = vec![0u8; m * rb_q8];
        for r in 0..m {
            for b in 0..(k / 32) {
                let off = r * rb_q8 + b * 34;
                w_q8[off..off + 2]
                    .copy_from_slice(&f16::from_f32(0.02 + 0.001 * (r % 17) as f32).to_le_bytes());
                for j in 0..32 {
                    w_q8[off + 2 + j] = next_u8();
                }
            }
        }
        let w_split = repack_q8_0_to_split(&w_q8, m, k).unwrap();
        let w_q8_b = MtlBuffer::from_slice(dev, &w_q8).unwrap();
        let w_sp_b = MtlBuffer::from_slice(dev, &w_split).unwrap();

        let max_t = 64usize;
        let x_bf: Vec<u16> = (0..max_t * k)
            .map(|i| f32_to_bf16_rne(((i * 13 + 7) % 31) as f32 * 0.08 - 1.2))
            .collect();
        let x_b = MtlBuffer::from_slice(dev, &x_bf).unwrap();

        // 1a. GEMV (T=3), GEMM 32x32 (T=16), GEMM 64x32 (T=64)
        for &(t_len, k_base, k_split, grid) in &[
            (3usize, "ink_q8_0_gemv_bf16", "ink_q8_0_split_gemv_bf16", (m.div_ceil(8), 3usize, 1usize)),
            (16usize, "ink_q8_0_gemm_bf16", "ink_q8_0_split_gemm_bf16", (m.div_ceil(32), 16usize.div_ceil(32), 1usize)),
            (64usize, "ink_q8_0_gemm_bf16_64x32", "ink_q8_0_split_gemm_bf16_64x32", (m.div_ceil(32), 64usize.div_ceil(64), 1usize)),
        ] {
            let y_base = MtlBuffer::alloc(dev, t_len * m * 2).unwrap();
            let y_sp = MtlBuffer::alloc(dev, t_len * m * 2).unwrap();
            let mp = InkMatParams { m: m as u32, k: k as u32, t: t_len as u32, pad0: 0 };
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(k_base).unwrap(),
                    &[(x_b.raw(), 0), (w_q8_b.raw(), 0), (y_base.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&mp))],
                    grid,
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(k_split).unwrap(),
                    &[(x_b.raw(), 0), (w_sp_b.raw(), 0), (y_sp.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&mp))],
                    grid,
                    (128, 1, 1),
                );
            });
            assert_eq!(
                y_sp.as_slice::<u16>(t_len * m),
                y_base.as_slice::<u16>(t_len * m),
                "{k_split} must be 0-ULP bit-exact vs {k_base} (T={t_len})"
            );
        }

        // 1b. Batched Q8_0 LM head & shortlist Q8_0 LM head
        let lm_b = 4usize;
        let l_base = MtlBuffer::alloc(dev, lm_b * m * 4).unwrap();
        let l_sp = MtlBuffer::alloc(dev, lm_b * m * 4).unwrap();
        let lmp = InkLmBatchParams { m: m as u32, k: k as u32, b: lm_b as u32, softcap: 30.0 };
        let sl_ids: Vec<u32> = (0..64u32).map(|i| (i * 2) % (m as u32)).collect();
        let sl_b = MtlBuffer::from_slice(dev, &sl_ids).unwrap();
        let s_base = MtlBuffer::alloc(dev, 64 * 4).unwrap();
        let s_sp = MtlBuffer::alloc(dev, 64 * 4).unwrap();
        let slp = InkShortlistLmParams { k_short: 64, h: k as u32, softcap: 30.0, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_lm_head_batch_q8_0").unwrap(),
                &[(x_b.raw(), 0), (w_q8_b.raw(), 0), (l_base.raw(), 0)],
                &[(3, bytemuck::bytes_of(&lmp))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_lm_head_batch_q8_0_split").unwrap(),
                &[(x_b.raw(), 0), (w_sp_b.raw(), 0), (l_sp.raw(), 0)],
                &[(3, bytemuck::bytes_of(&lmp))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_lm_head_shortlist_q8_0").unwrap(),
                &[(x_b.raw(), 0), (w_q8_b.raw(), 0), (sl_b.raw(), 0), (s_base.raw(), 0)],
                &[(4, bytemuck::bytes_of(&slp))],
                (64usize.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_lm_head_shortlist_q8_0_split").unwrap(),
                &[(x_b.raw(), 0), (w_sp_b.raw(), 0), (sl_b.raw(), 0), (s_sp.raw(), 0)],
                &[(4, bytemuck::bytes_of(&slp))],
                (64usize.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
        });
        assert_eq!(
            l_sp.as_slice::<u32>(lm_b * m),
            l_base.as_slice::<u32>(lm_b * m),
            "ink_lm_head_batch_q8_0_split must be 0-ULP bit-exact"
        );
        assert_eq!(
            s_sp.as_slice::<u32>(64),
            s_base.as_slice::<u32>(64),
            "ink_lm_head_shortlist_q8_0_split must be 0-ULP bit-exact"
        );

        // 2. ORA register-only IQ4_XS / IQ2_S / Q4_K gate_up & IQ4_NL down vs baseline -> 0-ULP bit-exact!
        let (k_gu, n_ff, ku, nexp) = (256usize, 16usize, 2usize, 4usize);
        let ids_b = MtlBuffer::from_slice(dev, &[2u32, 1u32]).unwrap();
        let moe_p = InkMoeParams {
            t: 1,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: ku as u32,
            n_expert: nexp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        for &(dtype, base_k, ora_k) in &[
            (GgmlType::IQ4_XS, "ink_moe_gu_situ_iq4xs_decode", "ink_moe_gu_situ_iq4xs_ora_decode"),
            (GgmlType::IQ2_S, "ink_moe_gu_situ_iq2s_decode", "ink_moe_gu_situ_iq2s_ora_decode"),
            (GgmlType::Q4_K, "ink_moe_gu_situ_q4k_decode", "ink_moe_gu_situ_q4k_ora_decode"),
        ] {
            let rb = dtype.row_bytes(k_gu);
            let mut w_raw = vec![0u8; nexp * 2 * n_ff * rb];
            for r in 0..(nexp * 2 * n_ff) {
                let off = r * rb;
                w_raw[off..off + 2].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
                if dtype == GgmlType::Q4_K {
                    w_raw[off + 2..off + 4].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                    for j in 4..rb { w_raw[off + j] = next_u8(); }
                } else {
                    for j in 2..rb { w_raw[off + j] = next_u8(); }
                }
            }
            let wb = MtlBuffer::from_slice(dev, &w_raw).unwrap();
            let o_base = MtlBuffer::alloc(dev, ku * n_ff * 4).unwrap();
            let o_ora = MtlBuffer::alloc(dev, ku * n_ff * 4).unwrap();
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_3d(
                    enc,
                    ctx.pipeline(base_k).unwrap(),
                    &[(x_b.raw(), 0), (wb.raw(), 0), (iq_tbl.raw(), 0), (ids_b.raw(), 0), (o_base.raw(), 0)],
                    &[(5, bytemuck::bytes_of(&moe_p))],
                    (n_ff.div_ceil(8), ku, 1),
                    (64, 1, 1),
                );
                MetalContext::dispatch_3d(
                    enc,
                    ctx.pipeline(ora_k).unwrap(),
                    &[(x_b.raw(), 0), (wb.raw(), 0), (iq_tbl.raw(), 0), (ids_b.raw(), 0), (o_ora.raw(), 0)],
                    &[(5, bytemuck::bytes_of(&moe_p))],
                    (n_ff.div_ceil(8), ku, 1),
                    (64, 1, 1),
                );
            });
            assert_eq!(
                o_ora.as_slice::<u32>(ku * n_ff),
                o_base.as_slice::<u32>(ku * n_ff),
                "{ora_k} must be 0-ULP bit-exact vs {base_k}"
            );
        }

        // 3. Register-only IQ4_NL MoE down + dense IQ4_NL GEMV/GEMM parity
        let (n_out_dn, k_dn) = (64usize, 256usize);
        let rb_iq4nl = GgmlType::IQ4_NL.row_bytes(k_dn);
        let mut w_nl = vec![0u8; nexp * n_out_dn * rb_iq4nl];
        for r in 0..(nexp * n_out_dn) {
            for b in 0..(k_dn / 32) {
                let off = r * rb_iq4nl + b * 18;
                w_nl[off..off + 2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
                for j in 0..16 { w_nl[off + 2 + j] = next_u8(); }
            }
        }
        let h_in: Vec<f32> = (0..ku * k_dn).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let tw_b = MtlBuffer::from_slice(dev, &[0.6f32, 0.4f32]).unwrap();
        let h_b = MtlBuffer::from_slice(dev, &h_in).unwrap();
        let w_nl_b = MtlBuffer::from_slice(dev, &w_nl).unwrap();
        let dn_base = MtlBuffer::alloc(dev, n_out_dn * 4).unwrap();
        let dn_ora = MtlBuffer::alloc(dev, n_out_dn * 4).unwrap();
        let dn_p = InkMoeParams {
            t: 1,
            k: k_dn as u32,
            n_out: n_out_dn as u32,
            k_used: ku as u32,
            n_expert: nexp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        let y_gemv = MtlBuffer::alloc(dev, 3 * n_out_dn * 2).unwrap();
        let y_gemm = MtlBuffer::alloc(dev, 12 * n_out_dn * 2).unwrap();
        let mp_gv = InkMatParams { m: n_out_dn as u32, k: k_dn as u32, t: 3, pad0: 0 };
        let mp_gm = InkMatParams { m: n_out_dn as u32, k: k_dn as u32, t: 12, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_down_iq4nl_decode").unwrap(),
                &[(h_b.raw(), 0), (w_nl_b.raw(), 0), (ids_b.raw(), 0), (tw_b.raw(), 0), (dn_base.raw(), 0)],
                &[(5, bytemuck::bytes_of(&dn_p))],
                (n_out_dn.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_down_iq4nl_ora_decode").unwrap(),
                &[(h_b.raw(), 0), (w_nl_b.raw(), 0), (ids_b.raw(), 0), (tw_b.raw(), 0), (dn_ora.raw(), 0)],
                &[(5, bytemuck::bytes_of(&dn_p))],
                (n_out_dn.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_iq4nl_gemv_bf16").unwrap(),
                &[(x_b.raw(), 0), (w_nl_b.raw(), 0), (y_gemv.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp_gv))],
                (n_out_dn.div_ceil(8), 3, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_iq4nl_gemm_bf16").unwrap(),
                &[(x_b.raw(), 0), (w_nl_b.raw(), 0), (y_gemm.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp_gm))],
                (n_out_dn.div_ceil(32), 12usize.div_ceil(32), 1),
                (128, 1, 1),
            );
        });
        assert_eq!(
            dn_ora.as_slice::<u32>(n_out_dn),
            dn_base.as_slice::<u32>(n_out_dn),
            "ink_moe_down_iq4nl_ora_decode must be 0-ULP bit-exact vs baseline"
        );
        let mut row_f = vec![0.0f32; k_dn];
        for r in 0..n_out_dn {
            dequant_row_f32(GgmlType::IQ4_NL, &w_nl[r * rb_iq4nl..(r + 1) * rb_iq4nl], &mut row_f).unwrap();
            let expected: f32 = (0..k_dn).map(|c| row_f[c] * bf16_to_f32(x_bf[c])).sum();
            let got_v = bf16_to_f32(y_gemv.as_slice::<u16>(3 * n_out_dn)[r]);
            let got_m = bf16_to_f32(y_gemm.as_slice::<u16>(12 * n_out_dn)[r]);
            assert!((got_v - expected).abs() <= 0.05 * expected.abs().max(1.0));
            assert!((got_m - expected).abs() <= 0.05 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn test_sprint_a3_metal_128k_hybrid_kv_attention_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        let (n_head, n_head_kv, head_dim) = (24usize, 8usize, 128usize);
        let (rel_len, rel_extent) = (16usize, 64usize);
        let seq_len = 640usize; // > 512 -> tests both single-pass AND Split-K (n_splits=4)!
        let k_cap = 1024usize;
        let gqa_ratio = n_head / n_head_kv;

        let mut k_in: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.06)
            .collect();
        let v_in: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
            .map(|i| (((i * 23 + 11) % 37) as f32 - 18.0) * 0.07)
            .collect();
        let q_in: Vec<f32> = (0..n_head * head_dim)
            .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.08)
            .collect();
        // Inject realistic peaked attention keys across splits (otherwise 640 flat zero-mean
        // uniform tokens cancel the attention output by ~25x to 0.004, amplifying 4-bit noise).
        for kv_h in 0..n_head_kv {
            let q_base = (kv_h * gqa_ratio) * head_dim;
            for &pos in &[37usize, 211, 419, 601] {
                let k_base = (pos * n_head_kv + kv_h) * head_dim;
                for d in 0..head_dim {
                    k_in[k_base + d] += q_in[q_base + d] * 0.9;
                }
            }
        }
        let r_in: Vec<f32> = (0..n_head * rel_len)
            .map(|i| (((i * 7 + 1) % 15) as f32 - 7.0) * 0.05)
            .collect();
        let rel_bias: Vec<f32> = (0..rel_extent * rel_len)
            .map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.03)
            .collect();
        let sinks: Vec<f32> = (0..n_head).map(|h| -1.5 + 0.05 * h as f32).collect();
        let gate_bf: Vec<u16> = (0..n_head * head_dim)
            .map(|i| f32_to_bf16_rne(((i % 17) as f32 - 8.0) * 0.15))
            .collect();

        let k_in_b = MtlBuffer::from_slice(dev, &k_in).unwrap();
        let v_in_b = MtlBuffer::from_slice(dev, &v_in).unwrap();
        let q_b = MtlBuffer::from_slice(dev, &q_in).unwrap();
        let r_b = MtlBuffer::from_slice(dev, &r_in).unwrap();
        let rb_b = MtlBuffer::from_slice(dev, &rel_bias).unwrap();
        let snk_b = MtlBuffer::from_slice(dev, &sinks).unwrap();
        let gate_b = MtlBuffer::from_slice(dev, &gate_bf).unwrap();

        // Allocate FP16, Global Q4_0 (72 B/head), and SWA Q8 (128 B + 2 B scale/head) caches
        let k_fp16 = MtlBuffer::alloc(dev, k_cap * n_head_kv * head_dim * 2).unwrap();
        let v_fp16 = MtlBuffer::alloc(dev, k_cap * n_head_kv * head_dim * 2).unwrap();
        let k_q4 = MtlBuffer::alloc(dev, k_cap * n_head_kv * 72).unwrap();
        let v_q4 = MtlBuffer::alloc(dev, k_cap * n_head_kv * 72).unwrap();
        let k_q8 = MtlBuffer::alloc(dev, k_cap * n_head_kv * head_dim).unwrap();
        let v_q8 = MtlBuffer::alloc(dev, k_cap * n_head_kv * head_dim).unwrap();
        let ks_q8 = MtlBuffer::alloc(dev, k_cap * n_head_kv * 2).unwrap();
        let vs_q8 = MtlBuffer::alloc(dev, k_cap * n_head_kv * 2).unwrap();

        let out_fp16 = MtlBuffer::alloc(dev, n_head * head_dim * 2).unwrap();
        let out_q4_1p = MtlBuffer::alloc(dev, n_head * head_dim * 2).unwrap();
        let out_q4_sk = MtlBuffer::alloc(dev, n_head * head_dim * 2).unwrap();
        let out_q8_1p = MtlBuffer::alloc(dev, n_head * head_dim * 2).unwrap();
        let out_q8_sk = MtlBuffer::alloc(dev, n_head * head_dim * 2).unwrap();
        let part_o = MtlBuffer::alloc(dev, n_head * 4 * head_dim * 4).unwrap();
        let part_ml = MtlBuffer::alloc(dev, n_head * 4 * 8).unwrap();

        let kc_p = InkQkClipParams {
            t: seq_len as u32,
            n_heads: n_head_kv as u32,
            head_dim: head_dim as u32,
            has_scale: 0,
            threshold: 22.627_417,
            apply_tau: 0,
            pos_start: 0,
            k_cap: k_cap as u32,
            is_swa: 0,
            write_kv: 1,
            log_floor_inv: 1.0 / 8192.0,
            log_alpha: 0.1,
        };
        let vn_p = InkVNormParams {
            t: seq_len as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            eps: 1e-6,
            pos_start: 0,
            k_cap: k_cap as u32,
            is_swa: 0,
            pad0: 0,
        };
        let ap_1p = InkAttnParams {
            t: 1,
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            pos_start: (seq_len - 1) as u32,
            k_cap: k_cap as u32,
            is_swa: 0,
            swa_window: 1024,
            rel_len: rel_len as u32,
            rel_extent: rel_extent as u32,
            n_splits: 1,
            scale: 1.0 / (head_dim as f32).sqrt(),
            gate_is_fp16: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let ap_sk = InkAttnParams { n_splits: 4, ..ap_1p };

        run_cb(&ctx, |enc| {
            // Write all 3 KV cache representations
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_k_clip_and_cache").unwrap(), &[(k_in_b.raw(), 0), (k_fp16.raw(), 0)], &[(2, bytemuck::bytes_of(&kc_p))], (n_head_kv, seq_len, 1), (32, 1, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_v_norm_and_cache").unwrap(), &[(v_in_b.raw(), 0), (v_fp16.raw(), 0)], &[(2, bytemuck::bytes_of(&vn_p))], (n_head_kv, seq_len, 1), (32, 1, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_k_clip_and_cache_q4_0").unwrap(), &[(k_in_b.raw(), 0), (k_q4.raw(), 0)], &[(2, bytemuck::bytes_of(&kc_p))], (n_head_kv, seq_len, 1), (32, 1, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_v_norm_and_cache_q4_0").unwrap(), &[(v_in_b.raw(), 0), (v_q4.raw(), 0)], &[(2, bytemuck::bytes_of(&vn_p))], (n_head_kv, seq_len, 1), (32, 1, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_k_clip_and_cache_q8").unwrap(), &[(k_in_b.raw(), 0), (k_q8.raw(), 0), (ks_q8.raw(), 0)], &[(3, bytemuck::bytes_of(&kc_p))], (n_head_kv, seq_len, 1), (32, 1, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_v_norm_and_cache_q8").unwrap(), &[(v_in_b.raw(), 0), (v_q8.raw(), 0), (vs_q8.raw(), 0)], &[(3, bytemuck::bytes_of(&vn_p))], (n_head_kv, seq_len, 1), (32, 1, 1));
            MetalContext::barrier_all(enc);

            // Single-pass FP16, Q4_0, Q8
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_attn_single_pass").unwrap(), &[(q_b.raw(), 0), (k_fp16.raw(), 0), (v_fp16.raw(), 0), (r_b.raw(), 0), (rb_b.raw(), 0), (snk_b.raw(), 0), (gate_b.raw(), 0), (out_fp16.raw(), 0)], &[(8, bytemuck::bytes_of(&ap_1p))], (n_head_kv, 1, 1), (32, gqa_ratio, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_attn_single_pass_q4_0").unwrap(), &[(q_b.raw(), 0), (k_q4.raw(), 0), (v_q4.raw(), 0), (r_b.raw(), 0), (rb_b.raw(), 0), (snk_b.raw(), 0), (gate_b.raw(), 0), (out_q4_1p.raw(), 0)], &[(8, bytemuck::bytes_of(&ap_1p))], (n_head_kv, 1, 1), (32, gqa_ratio, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_attn_single_pass_q8").unwrap(), &[(q_b.raw(), 0), (k_q8.raw(), 0), (v_q8.raw(), 0), (ks_q8.raw(), 0), (vs_q8.raw(), 0), (r_b.raw(), 0), (rb_b.raw(), 0), (snk_b.raw(), 0), (gate_b.raw(), 0), (out_q8_1p.raw(), 0)], &[(10, bytemuck::bytes_of(&ap_1p))], (n_head_kv, 1, 1), (32, gqa_ratio, 1));
            MetalContext::barrier_all(enc);

            // Split-K Q4_0 -> shared reduce
            MetalContext::dispatch_3d(enc, ctx.pipeline("ink_attn_splitk_part_q4_0").unwrap(), &[(q_b.raw(), 0), (k_q4.raw(), 0), (v_q4.raw(), 0), (r_b.raw(), 0), (rb_b.raw(), 0), (snk_b.raw(), 0), (part_o.raw(), 0), (part_ml.raw(), 0)], &[(8, bytemuck::bytes_of(&ap_sk))], (n_head_kv, 4, 1), (32, gqa_ratio, 1));
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_attn_splitk_reduce").unwrap(), &[(part_o.raw(), 0), (part_ml.raw(), 0), (gate_b.raw(), 0), (out_q4_sk.raw(), 0)], &[(4, bytemuck::bytes_of(&ap_sk))], (n_head, 1, 1), (32, 1, 1));
            MetalContext::barrier_all(enc);

            // Split-K Q8 -> shared reduce
            MetalContext::dispatch_3d(enc, ctx.pipeline("ink_attn_splitk_part_q8").unwrap(), &[(q_b.raw(), 0), (k_q8.raw(), 0), (v_q8.raw(), 0), (ks_q8.raw(), 0), (vs_q8.raw(), 0), (r_b.raw(), 0), (rb_b.raw(), 0), (snk_b.raw(), 0), (part_o.raw(), 0), (part_ml.raw(), 0)], &[(10, bytemuck::bytes_of(&ap_sk))], (n_head_kv, 4, 1), (32, gqa_ratio, 1));
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_attn_splitk_reduce").unwrap(), &[(part_o.raw(), 0), (part_ml.raw(), 0), (gate_b.raw(), 0), (out_q8_sk.raw(), 0)], &[(4, bytemuck::bytes_of(&ap_sk))], (n_head, 1, 1), (32, 1, 1));
        });

        let to_f32 = |buf: &MtlBuffer| -> Vec<f32> {
            buf.as_slice::<u16>(n_head * head_dim)
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect()
        };
        let cosine = |a: &[f32], b: &[f32]| -> f64 {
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
        let ref_v = to_f32(&out_fp16);
        let q4_1p_v = to_f32(&out_q4_1p);
        let q4_sk_v = to_f32(&out_q4_sk);
        let q8_1p_v = to_f32(&out_q8_1p);
        let q8_sk_v = to_f32(&out_q8_sk);
        let c_q4_1p = cosine(&ref_v, &q4_1p_v);
        let c_q4_sk = cosine(&ref_v, &q4_sk_v);
        let c_q4_self = cosine(&q4_1p_v, &q4_sk_v);
        let c_q8_1p = cosine(&ref_v, &q8_1p_v);
        let c_q8_sk = cosine(&ref_v, &q8_sk_v);
        assert!(c_q4_1p > 0.992, "Q4_0 single-pass KV attention cos={c_q4_1p:.6} <= 0.992");
        assert!(c_q4_sk > 0.992, "Q4_0 split-K KV attention cos={c_q4_sk:.6} <= 0.992");
        assert!(c_q4_self > 0.9999, "Q4_0 1p vs split-K cos={c_q4_self:.6} <= 0.9999");
        assert!(c_q8_1p > 0.9995, "Q8 single-pass KV attention cos={c_q8_1p:.6} <= 0.9995");
        assert!(c_q8_sk > 0.9995, "Q8 split-K KV attention cos={c_q8_sk:.6} <= 0.9995");
    }

    #[test]
    fn test_sprint_a3_metal_dflash2_conv_topk16_selector_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        // 1. `ink_d2_grouped_conv_bf16` (prepare side=0 + finish side=1 with residual add)
        let (b_rows, h) = (8usize, 256usize);
        let groups = h / 16;
        let proj_out = groups * 4;
        let x_bf: Vec<u16> = (0..b_rows * h)
            .map(|i| f32_to_bf16_rne(((i * 11 + 3) % 23) as f32 * 0.08 - 0.9))
            .collect();
        let coeff_bf: Vec<u16> = (0..b_rows * proj_out)
            .map(|i| f32_to_bf16_rne(((i * 7 + 5) % 19) as f32 * 0.04 - 0.35))
            .collect();
        let base_k: Vec<f32> = (0..4 * h)
            .map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let res_bf: Vec<u16> = (0..b_rows * h)
            .map(|i| f32_to_bf16_rne(((i * 3 + 2) % 13) as f32 * 0.1 - 0.6))
            .collect();

        let x_b = MtlBuffer::from_slice(dev, &x_bf).unwrap();
        let c_b = MtlBuffer::from_slice(dev, &coeff_bf).unwrap();
        let bk_b = MtlBuffer::from_slice(dev, &base_k).unwrap();
        let out_prep = MtlBuffer::alloc(dev, b_rows * h * 2).unwrap();
        let out_fin = MtlBuffer::from_slice(dev, &res_bf).unwrap();
        let p0 = InkD2ConvParams { b: b_rows as u32, h: h as u32, side: 0, add_to_out: 0 };
        let p1 = InkD2ConvParams { b: b_rows as u32, h: h as u32, side: 1, add_to_out: 1 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_d2_grouped_conv_bf16").unwrap(), &[(x_b.raw(), 0), (c_b.raw(), 0), (bk_b.raw(), 0), (out_prep.raw(), 0)], &[(4, bytemuck::bytes_of(&p0))], (h.div_ceil(256), b_rows, 1), (256, 1, 1));
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_d2_grouped_conv_bf16").unwrap(), &[(x_b.raw(), 0), (c_b.raw(), 0), (bk_b.raw(), 0), (out_fin.raw(), 0)], &[(4, bytemuck::bytes_of(&p1))], (h.div_ceil(256), b_rows, 1), (256, 1, 1));
        });
        let got_p = out_prep.as_slice::<u16>(b_rows * h);
        let got_f = out_fin.as_slice::<u16>(b_rows * h);
        for r in 0..b_rows {
            for col in 0..h {
                let g = col >> 4;
                let idx = r * h + col;
                let mut exp0 = (base_k[col] + bf16_to_f32(coeff_bf[r * proj_out + g])) * bf16_to_f32(x_bf[idx]);
                if r >= 1 {
                    exp0 += (base_k[h + col] + bf16_to_f32(coeff_bf[r * proj_out + groups + g])) * bf16_to_f32(x_bf[idx - h]);
                }
                assert!((bf16_to_f32(got_p[idx]) - exp0).abs() <= 0.02 * exp0.abs().max(1.0));
                let mut exp1 = (base_k[2 * h + col] + bf16_to_f32(coeff_bf[r * proj_out + 2 * groups + g])) * bf16_to_f32(x_bf[idx]);
                if r >= 1 {
                    exp1 += (base_k[3 * h + col] + bf16_to_f32(coeff_bf[r * proj_out + 3 * groups + g])) * bf16_to_f32(x_bf[idx - h]);
                }
                let exp_fin = bf16_to_f32(res_bf[idx]) + exp1;
                assert!((bf16_to_f32(got_f[idx]) - exp_fin).abs() <= 0.02 * exp_fin.abs().max(1.0));
            }
        }

        // 2. Exact 2-stage Top-16 over full Inkling vocab (`n_vocab = 200_058`, `K = 2`)
        let (k_slots, n_vocab) = (2usize, 200_058usize);
        let mut logits = vec![-5.0f32; k_slots * n_vocab];
        let planted: [[(usize, f32); 16]; 2] = [
            [
                (17, 15.0), (199_999, 14.5), (50_123, 14.0), (1024, 13.5),
                (77_777, 13.0), (123_456, 12.5), (42, 12.0), (88_888, 11.5),
                (155_000, 11.0), (3_333, 10.5), (99_999, 10.0), (65_536, 9.5),
                (200_057, 9.0), (1, 8.5), (140_000, 8.0), (25_000, 7.5),
            ],
            [
                (200_000, 20.0), (12, 19.0), (100_001, 18.0), (9_999, 17.0),
                (180_000, 16.0), (45_678, 15.0), (512, 14.0), (150_123, 13.0),
                (33_333, 12.0), (66_666, 11.0), (111_111, 10.0), (777, 9.0),
                (190_000, 8.0), (5_555, 7.0), (80_000, 6.0), (2_048, 5.0),
            ],
        ];
        for s in 0..k_slots {
            for &(vid, val) in &planted[s] {
                logits[s * n_vocab + vid] = val;
            }
        }
        let lg_b = MtlBuffer::from_slice(dev, &logits).unwrap();
        let s1_i = MtlBuffer::alloc(dev, k_slots * 128 * 16 * 4).unwrap();
        let s1_v = MtlBuffer::alloc(dev, k_slots * 128 * 16 * 4).unwrap();
        let s2_i = MtlBuffer::alloc(dev, k_slots * 16 * 4).unwrap();
        let s2_v = MtlBuffer::alloc(dev, k_slots * 16 * 4).unwrap();
        let tkp = InkD2TopkParams { k: k_slots as u32, n_vocab: n_vocab as u32, row_stride: n_vocab as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(enc, ctx.pipeline("ink_d2_topk16_stage1").unwrap(), &[(lg_b.raw(), 0), (s1_i.raw(), 0), (s1_v.raw(), 0)], &[(3, bytemuck::bytes_of(&tkp))], (128, k_slots, 1), (256, 1, 1));
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_1d(enc, ctx.pipeline("ink_d2_topk16_stage2").unwrap(), &[(s1_i.raw(), 0), (s1_v.raw(), 0), (s2_i.raw(), 0), (s2_v.raw(), 0)], &[(4, bytemuck::bytes_of(&tkp))], (k_slots, 1, 1), (256, 1, 1));
        });
        let got_ids = s2_i.as_slice::<u32>(k_slots * 16);
        let got_vals = s2_v.as_slice::<f32>(k_slots * 16);
        for s in 0..k_slots {
            for j in 0..16 {
                assert_eq!(got_ids[s * 16 + j], planted[s][j].0 as u32, "Top-16 id mismatch at row={s} j={j}");
                assert!((got_vals[s * 16 + j] - planted[s][j].1).abs() < 1e-5);
            }
        }

        // 3. Rank-256 CandidateSelector walk (greedy parity vs CPU reference + stochastic prob sum = 1)
        let (rank, small_v) = (256usize, 32usize);
        let cb_rb = GgmlType::Q8_0.row_bytes(rank);
        let mut pred_cb = vec![0u8; small_v * cb_rb];
        let mut succ_cb = vec![0u8; small_v * cb_rb];
        for v in 0..small_v {
            let p_f: Vec<f32> = (0..rank).map(|r| (((v * 7 + r * 3) % 19) as f32 - 9.0) * 0.05).collect();
            let s_f: Vec<f32> = (0..rank).map(|r| (((v * 11 + r * 5) % 23) as f32 - 11.0) * 0.05).collect();
            quantize_f32_row_to_q8_0(&p_f, &mut pred_cb[v * cb_rb..(v + 1) * cb_rb]).unwrap();
            quantize_f32_row_to_q8_0(&s_f, &mut succ_cb[v * cb_rb..(v + 1) * cb_rb]).unwrap();
        }
        let cand_ids: Vec<u32> = (0..k_slots * 16).map(|i| (i % small_v) as u32).collect();
        let unary_vals: Vec<f32> = (0..k_slots * 16).map(|i| 4.0 - (i % 16) as f32 * 0.15).collect();
        let h_proj_bf: Vec<u16> = (0..k_slots * rank)
            .map(|i| f32_to_bf16_rne(((i * 13 + 1) % 17) as f32 * 0.06 - 0.5))
            .collect();

        let cid_b = MtlBuffer::from_slice(dev, &cand_ids).unwrap();
        let un_b = MtlBuffer::from_slice(dev, &unary_vals).unwrap();
        let hp_b = MtlBuffer::from_slice(dev, &h_proj_bf).unwrap();
        let pcb_b = MtlBuffer::from_slice(dev, &pred_cb).unwrap();
        let scb_b = MtlBuffer::from_slice(dev, &succ_cb).unwrap();
        let out_d = MtlBuffer::alloc(dev, k_slots * 4).unwrap();
        let out_c = MtlBuffer::alloc(dev, k_slots * 4).unwrap();
        let out_qi = MtlBuffer::alloc(dev, k_slots * 16 * 4).unwrap();
        let out_qp = MtlBuffer::alloc(dev, k_slots * 16 * 4).unwrap();

        let sel_greedy = InkD2SelectorParams {
            k: k_slots as u32,
            rank: rank as u32,
            anchor_tok: 5,
            use_sampling: 0,
            temperature: 0.0,
            min_p: 0.0,
            unary_softcap: 30.0,
            pad0: 0,
            seed: 42,
            pad1: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_d2_selector_walk").unwrap(),
                &[
                    (cid_b.raw(), 0), (un_b.raw(), 0), (hp_b.raw(), 0),
                    (pcb_b.raw(), 0), (scb_b.raw(), 0),
                    (out_d.raw(), 0), (out_c.raw(), 0), (out_qi.raw(), 0), (out_qp.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&sel_greedy))],
                (1, 1, 1),
                (512, 1, 1),
            );
        });
        // Verify greedy walk against exact CPU calculation
        let mut prev = 5usize;
        let mut p_row = vec![0.0f32; rank];
        let mut s_row = vec![0.0f32; rank];
        for s in 0..k_slots {
            dequant_row_f32(GgmlType::Q8_0, &pred_cb[prev * cb_rb..(prev + 1) * cb_rb], &mut p_row).unwrap();
            let mut best_v = f32::NEG_INFINITY;
            let mut best_tok = 0u32;
            for c in 0..16 {
                let cid = cand_ids[s * 16 + c] as usize;
                dequant_row_f32(GgmlType::Q8_0, &succ_cb[cid * cb_rb..(cid + 1) * cb_rb], &mut s_row).unwrap();
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += p_row[r] * bf16_to_f32(h_proj_bf[s * rank + r]) * s_row[r];
                }
                let unary = 30.0 * (unary_vals[s * 16 + c] / 30.0).tanh();
                let sc = unary + dot;
                if sc > best_v {
                    best_v = sc;
                    best_tok = cid as u32;
                }
            }
            assert_eq!(out_d.as_slice::<u32>(k_slots)[s], best_tok, "Selector greedy walk mismatch at slot {s}");
            prev = best_tok as usize;
        }
        // Stochastic mode: probabilities must sum to 1.0 and picked token must be in top-16
        let sel_stoch = InkD2SelectorParams { use_sampling: 1, temperature: 0.8, ..sel_greedy };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_d2_selector_walk").unwrap(),
                &[
                    (cid_b.raw(), 0), (un_b.raw(), 0), (hp_b.raw(), 0),
                    (pcb_b.raw(), 0), (scb_b.raw(), 0),
                    (out_d.raw(), 0), (out_c.raw(), 0), (out_qi.raw(), 0), (out_qp.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&sel_stoch))],
                (1, 1, 1),
                (512, 1, 1),
            );
        });
        let st_d = out_d.as_slice::<u32>(k_slots);
        let st_qi = out_qi.as_slice::<u32>(k_slots * 16);
        let st_qp = out_qp.as_slice::<f32>(k_slots * 16);
        for s in 0..k_slots {
            let psum: f32 = st_qp[s * 16..(s + 1) * 16].iter().sum();
            assert!((psum - 1.0).abs() < 1e-4, "Stochastic selector probs sum={psum} != 1.0");
            assert!(st_qi[s * 16..(s + 1) * 16].contains(&st_d[s]));
        }
    }

    #[test]
    fn test_wave1_b_moe_build_groups_atomic_gpu_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0xB10A_701C_CAFE_1234u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // Test BOTH tile_bt=32 and dual tile_bt=64 on 128 experts with skewed counts
        // (covering 0, <32, 32..47, 48..63, 64..95, >=96 slots per expert!).
        let (t_m, n_exp, k_used) = (192usize, 128usize, 8usize);
        let total_slots = t_m * k_used; // 1536 slots
        let mut topk_ids = vec![0u32; total_slots];
        for t in 0..t_m {
            for k in 0..k_used {
                let e = match k {
                    0 => (t % 3) as u32,                     // hot experts (~64 slots -> 64-row tile)
                    1 => 3u32 + (t % 2) as u32,              // very hot experts (~96 slots -> 64+32 tiles)
                    2 => 5u32 + (t % 4) as u32,              // boundary ~48 slots -> 64-row tile
                    3 => 9u32 + (t % 5) as u32,              // ~38 slots -> 2x 32-row tiles
                    _ => 14u32 + ((t * 17 + k * 31) % 100) as u32, // spread, leaving some experts at 0
                };
                topk_ids[t * k_used + k] = e % n_exp as u32;
            }
        }
        let ids_b = MtlBuffer::from_slice(dev, &topk_ids).unwrap();

        for &tile_bt in &[INKLING_MOE_GROUP_BT, INKLING_MOE_GROUP_BT_64] {
            let max_tiles = n_exp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
            let s_slots_ref = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
            let s_toks_ref = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
            let t_exp_ref = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
            let t_st_ref = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
            let t_cnt_ref = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
            let meta_ref = MtlBuffer::alloc(dev, 16).unwrap();

            let s_slots_atm = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
            let s_toks_atm = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
            let t_exp_atm = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
            let t_st_atm = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
            let t_cnt_atm = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
            let meta_atm = MtlBuffer::alloc(dev, 16).unwrap();

            let grp_p = InkGroupBuildParams {
                total_slots: total_slots as u32,
                n_expert: n_exp as u32,
                tile_bt: tile_bt as u32,
                k_used: k_used as u32,
            };

            run_cb(&ctx, |enc| {
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_moe_build_groups").unwrap(),
                    &[
                        (ids_b.raw(), 0),
                        (s_slots_ref.raw(), 0),
                        (s_toks_ref.raw(), 0),
                        (t_exp_ref.raw(), 0),
                        (t_st_ref.raw(), 0),
                        (t_cnt_ref.raw(), 0),
                        (meta_ref.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_moe_build_groups_atomic").unwrap(),
                    &[
                        (ids_b.raw(), 0),
                        (s_slots_atm.raw(), 0),
                        (s_toks_atm.raw(), 0),
                        (t_exp_atm.raw(), 0),
                        (t_st_atm.raw(), 0),
                        (t_cnt_atm.raw(), 0),
                        (meta_atm.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
            });

            let m_ref = meta_ref.as_slice::<u32>(2);
            let m_atm = meta_atm.as_slice::<u32>(2);
            assert_eq!(m_atm[0], m_ref[0], "tile_bt={tile_bt}: total_t32 mismatch");
            assert_eq!(m_atm[1], m_ref[1], "tile_bt={tile_bt}: total_t64 mismatch");
            let tot_tiles = (m_ref[0] + m_ref[1]) as usize;
            assert!(tot_tiles > 0 && tot_tiles <= max_tiles);

            assert_eq!(
                t_exp_atm.as_slice::<u32>(tot_tiles),
                t_exp_ref.as_slice::<u32>(tot_tiles),
                "tile_bt={tile_bt}: tile_expert mismatch"
            );
            assert_eq!(
                t_st_atm.as_slice::<u32>(tot_tiles),
                t_st_ref.as_slice::<u32>(tot_tiles),
                "tile_bt={tile_bt}: tile_start mismatch"
            );
            assert_eq!(
                t_cnt_atm.as_slice::<u32>(tot_tiles),
                t_cnt_ref.as_slice::<u32>(tot_tiles),
                "tile_bt={tile_bt}: tile_count mismatch"
            );

            // Verify every expert's bucket contains the exact same set of slots and matching token IDs.
            let sl_ref = s_slots_ref.as_slice::<u32>(total_slots);
            let sl_atm = s_slots_atm.as_slice::<u32>(total_slots);
            let tk_atm = s_toks_atm.as_slice::<u32>(total_slots);
            for i in 0..total_slots {
                assert_eq!(
                    tk_atm[i],
                    sl_atm[i] / k_used as u32,
                    "sorted_toks[{i}] must equal sorted_slots[{i}] / k_used"
                );
            }
            let te = t_exp_ref.as_slice::<u32>(tot_tiles);
            let ts = t_st_ref.as_slice::<u32>(tot_tiles);
            let tc = t_cnt_ref.as_slice::<u32>(tot_tiles);
            let mut per_exp_ref: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
            let mut per_exp_atm: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
            for ti in 0..tot_tiles {
                let e = te[ti] as usize;
                let st = ts[ti] as usize;
                let cnt = tc[ti] as usize;
                per_exp_ref[e].extend_from_slice(&sl_ref[st..st + cnt]);
                per_exp_atm[e].extend_from_slice(&sl_atm[st..st + cnt]);
            }
            for e in 0..n_exp {
                per_exp_ref[e].sort_unstable();
                per_exp_atm[e].sort_unstable();
                assert_eq!(
                    per_exp_atm[e], per_exp_ref[e],
                    "tile_bt={tile_bt}: expert {e} slot set mismatch"
                );
            }
        }

        // End-to-end 0-ULP bit-exact grouped MoE MMA output check (dual 32+64 tiles: gate_up + down).
        let (t_e2e, k_gu, n_ff, k_u, n_e) = (100usize, 256usize, 64usize, 4usize, 4usize);
        let slots_e2e = t_e2e * k_u;
        let max_t32 = n_e + slots_e2e.div_ceil(INKLING_MOE_GROUP_BT);
        let max_t64 = slots_e2e / INKLING_MMA_64X32_THRESHOLD;
        let x_bf16: Vec<u16> = (0..t_e2e * k_gu)
            .map(|i| f32_to_bf16_rne(((i * 7 + 3) % 23) as f32 * 0.08 - 0.85))
            .collect();
        let ids_e2e: Vec<u32> = (0..slots_e2e)
            .map(|i| match i % 10 {
                0..=4 => 0u32, // ~200 slots -> 3x64 + 1x32
                5..=7 => 1u32, // ~120 slots -> 2x64
                8 => 2u32,     // ~40 slots  -> 2x32
                _ => 3u32,     // ~40 slots  -> 2x32
            })
            .collect();
        let rb_gu = GgmlType::IQ1_S.row_bytes(k_gu);
        let eb_gu = 2 * n_ff * rb_gu;
        let mut w_gu = vec![0u8; n_e * eb_gu];
        for e in 0..n_e {
            for r in 0..(2 * n_ff) {
                let off = e * eb_gu + r * rb_gu;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.005 * e as f32).to_le_bytes());
                for j in 2..rb_gu {
                    w_gu[off + j] = next_u8();
                }
            }
        }
        let rb_dn = GgmlType::Q2_0.row_bytes(n_ff);
        let eb_dn = k_gu * rb_dn;
        let mut w_dn = vec![0u8; n_e * eb_dn];
        for e in 0..n_e {
            for r in 0..k_gu {
                let off = e * eb_dn + r * rb_dn;
                w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.03 + 0.004 * e as f32).to_le_bytes());
                for j in 2..rb_dn {
                    w_dn[off + j] = next_u8();
                }
            }
        }
        let xb = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let wgb = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let wdb = MtlBuffer::from_slice(dev, &w_dn).unwrap();
        let idb = MtlBuffer::from_slice(dev, &ids_e2e).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: slots_e2e as u32,
            n_expert: n_e as u32,
            tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
            k_used: k_u as u32,
        };
        let gu_p = InkMoeParams {
            t: t_e2e as u32,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_u as u32,
            n_expert: n_e as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        let dn_p = InkMoeParams {
            t: t_e2e as u32,
            k: n_ff as u32,
            n_out: k_gu as u32,
            k_used: k_u as u32,
            n_expert: n_e as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };

        let run_grouped_moe = |grp_kernel: &str| -> Vec<f32> {
            let s_slots = MtlBuffer::alloc(dev, slots_e2e * 4).unwrap();
            let s_toks = MtlBuffer::alloc(dev, slots_e2e * 4).unwrap();
            let t_exp = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
            let t_st = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
            let t_cnt = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
            let meta = MtlBuffer::alloc(dev, 16).unwrap();
            let h_out = MtlBuffer::alloc(dev, slots_e2e * n_ff * 4).unwrap();
            let y_out = MtlBuffer::alloc(dev, slots_e2e * k_gu * 4).unwrap();
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline(grp_kernel).unwrap(),
                    &[
                        (idb.raw(), 0), (s_slots.raw(), 0), (s_toks.raw(), 0),
                        (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                let gu_bufs = [
                    (xb.raw(), 0), (wgb.raw(), 0), (iq_tbl.raw(), 0),
                    (s_slots.raw(), 0), (s_toks.raw(), 0),
                    (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0),
                    (meta.raw(), 0), (h_out.raw(), 0),
                ];
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(),
                    &gu_bufs,
                    &[(10, bytemuck::bytes_of(&gu_p))],
                    (n_ff.div_ceil(16), max_t32, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_gu_situ_iq1s_grouped_64x32").unwrap(),
                    &gu_bufs,
                    &[(10, bytemuck::bytes_of(&gu_p))],
                    (n_ff.div_ceil(16), max_t64, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                let dn_bufs = [
                    (h_out.raw(), 0), (wdb.raw(), 0), (s_slots.raw(), 0),
                    (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0),
                    (meta.raw(), 0), (y_out.raw(), 0),
                ];
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_down_q2_0_grouped").unwrap(),
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (k_gu.div_ceil(32), max_t32, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_down_q2_0_grouped_64x32").unwrap(),
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (k_gu.div_ceil(32), max_t64, 1),
                    (128, 1, 1),
                );
            });
            y_out.as_slice::<f32>(slots_e2e * k_gu).to_vec()
        };

        let y_ref = run_grouped_moe("ink_moe_build_groups");
        let y_atm = run_grouped_moe("ink_moe_build_groups_atomic");
        for i in 0..y_ref.len() {
            assert_eq!(
                y_atm[i].to_bits(),
                y_ref[i].to_bits(),
                "Atomic MoE grouping must produce 0-ULP bit-exact grouped MoE output at {i}: atm={} ref={}",
                y_atm[i],
                y_ref[i]
            );
        }
    }

    #[test]
    fn test_wave1_b_attn_res_mix_sp_gpu_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        for &(h, t) in &[(2304usize, 6usize), (512usize, 4usize)] {
            let cur_f: Vec<f32> = (0..t * h)
                .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.09)
                .collect();
            let cur_b: Vec<u16> = cur_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let max_blocks = 4usize;
            let nb_f: Vec<f32> = (0..max_blocks * t * h)
                .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.07)
                .collect();
            let nb_b: Vec<u16> = nb_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let max_q = 4usize;
            let q_w: Vec<f32> = (0..max_q * h)
                .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.06)
                .collect();

            let cur_fb = MtlBuffer::from_slice(dev, &cur_f).unwrap();
            let cur_bb = MtlBuffer::from_slice(dev, &cur_b).unwrap();
            let nb_fb = MtlBuffer::from_slice(dev, &nb_f).unwrap();
            let nb_bb = MtlBuffer::from_slice(dev, &nb_b).unwrap();
            let qw_b = MtlBuffer::from_slice(dev, &q_w).unwrap();

            for &n_q in &[1usize, 3usize, 4usize] {
                for n_blocks in 0usize..=4usize {
                    let out_elems = n_q * t * h;
                    let out_f_ref = MtlBuffer::alloc(dev, out_elems * 4).unwrap();
                    let out_f_sp = MtlBuffer::alloc(dev, out_elems * 4).unwrap();
                    let out_b_ref = MtlBuffer::alloc(dev, out_elems * 2).unwrap();
                    let out_b_sp = MtlBuffer::alloc(dev, out_elems * 2).unwrap();

                    let p = InkMixParams {
                        t: t as u32,
                        h: h as u32,
                        n_blocks: n_blocks as u32,
                        n_queries: n_q as u32,
                        inv_sqrt_h: 1.0 / (h as f32).sqrt(),
                        pad0: 0,
                        pad1: 0,
                        pad2: 0,
                    };

                    run_cb(&ctx, |enc| {
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline("ink_attn_res_mix").unwrap(),
                            &[(nb_fb.raw(), 0), (cur_fb.raw(), 0), (qw_b.raw(), 0), (out_f_ref.raw(), 0)],
                            &[(4, bytemuck::bytes_of(&p))],
                            (t, 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline("ink_attn_res_mix_sp").unwrap(),
                            &[(nb_fb.raw(), 0), (cur_fb.raw(), 0), (qw_b.raw(), 0), (out_f_sp.raw(), 0)],
                            &[(4, bytemuck::bytes_of(&p))],
                            (t, 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline("ink_attn_res_mix_bf16").unwrap(),
                            &[(nb_bb.raw(), 0), (cur_bb.raw(), 0), (qw_b.raw(), 0), (out_b_ref.raw(), 0)],
                            &[(4, bytemuck::bytes_of(&p))],
                            (t, 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline("ink_attn_res_mix_bf16_sp").unwrap(),
                            &[(nb_bb.raw(), 0), (cur_bb.raw(), 0), (qw_b.raw(), 0), (out_b_sp.raw(), 0)],
                            &[(4, bytemuck::bytes_of(&p))],
                            (t, 1, 1),
                            (256, 1, 1),
                        );
                    });

                    let fr = out_f_ref.as_slice::<f32>(out_elems);
                    let fs = out_f_sp.as_slice::<f32>(out_elems);
                    for i in 0..out_elems {
                        if h == 2304 {
                            assert_eq!(
                                fs[i].to_bits(),
                                fr[i].to_bits(),
                                "ink_attn_res_mix_sp (H={h}, n_q={n_q}, n_blocks={n_blocks}) mismatch at {i}: sp={} ref={}",
                                fs[i],
                                fr[i]
                            );
                        } else {
                            assert!(
                                (fs[i] - fr[i]).abs() <= 1e-6,
                                "ink_attn_res_mix_sp (H={h}, n_q={n_q}, n_blocks={n_blocks}) mismatch at {i}: sp={} ref={}",
                                fs[i],
                                fr[i]
                            );
                        }
                    }

                    let br = out_b_ref.as_slice::<u16>(out_elems);
                    let bs = out_b_sp.as_slice::<u16>(out_elems);
                    for i in 0..out_elems {
                        assert_eq!(
                            bs[i],
                            br[i],
                            "ink_attn_res_mix_bf16_sp (H={h}, n_q={n_q}, n_blocks={n_blocks}) mismatch at {i}: sp={:#06x} ref={:#06x}",
                            bs[i],
                            br[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_wave1_b_verify_m1order_zero_ulp_gpu_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        let (m, k, t_batch) = (136usize, 512usize, 6usize);
        let x_bf16: Vec<u16> = (0..t_batch * k)
            .map(|i| f32_to_bf16_rne((((i * 19 + 7) % 41) as f32 - 20.0) * 0.065))
            .collect();
        let xb = MtlBuffer::from_slice(dev, &x_bf16).unwrap();

        // 1. Q8_0 interleaved & planar Split-Q8_0: T=1 row-by-row vs T=6 m1order (0-ULP bit-exact!)
        let rb_q8 = GgmlType::Q8_0.row_bytes(k);
        let mut w_q8 = vec![0u8; m * rb_q8];
        for r in 0..m {
            let row_f: Vec<f32> = (0..k)
                .map(|c| (((r * 23 + c * 13 + 5) % 37) as f32 - 18.0) * 0.04)
                .collect();
            quantize_f32_row_to_q8_0(&row_f, &mut w_q8[r * rb_q8..(r + 1) * rb_q8]).unwrap();
        }
        let w_q8_split = repack_q8_0_to_split(&w_q8, m, k).unwrap();
        let wq_b = MtlBuffer::from_slice(dev, &w_q8).unwrap();
        let wqs_b = MtlBuffer::from_slice(dev, &w_q8_split).unwrap();

        let y_q8_t1 = MtlBuffer::alloc(dev, t_batch * m * 2).unwrap();
        let y_q8_m1 = MtlBuffer::alloc(dev, t_batch * m * 2).unwrap();
        let y_q8s_t1 = MtlBuffer::alloc(dev, t_batch * m * 2).unwrap();
        let y_q8s_m1 = MtlBuffer::alloc(dev, t_batch * m * 2).unwrap();

        // 2. BF16 weights -> F32 & BF16 outputs: T=1 row-by-row vs T=6 m1order (0-ULP bit-exact!)
        let w_bf16: Vec<u16> = (0..m * k)
            .map(|i| f32_to_bf16_rne((((i * 29 + 11) % 43) as f32 - 21.0) * 0.045))
            .collect();
        let wb_b = MtlBuffer::from_slice(dev, &w_bf16).unwrap();

        let y_bf_f32_t1 = MtlBuffer::alloc(dev, t_batch * m * 4).unwrap();
        let y_bf_f32_m1 = MtlBuffer::alloc(dev, t_batch * m * 4).unwrap();
        let y_bf_bf16_t1 = MtlBuffer::alloc(dev, t_batch * m * 2).unwrap();
        let y_bf_bf16_m1 = MtlBuffer::alloc(dev, t_batch * m * 2).unwrap();

        let p_t1 = InkMatParams { m: m as u32, k: k as u32, t: 1, pad0: 0 };
        let p_tb = InkMatParams { m: m as u32, k: k as u32, t: t_batch as u32, pad0: 0 };

        run_cb(&ctx, |enc| {
            // Row-by-row T=1 reference dispatches
            for ti in 0..t_batch {
                let x_off = ti * k * 2;
                let y_bf_off = ti * m * 2;
                let y_f32_off = ti * m * 4;
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_q8_0_gemv_bf16").unwrap(),
                    &[(xb.raw(), x_off), (wq_b.raw(), 0), (y_q8_t1.raw(), y_bf_off)],
                    &[(3, bytemuck::bytes_of(&p_t1))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_q8_0_split_gemv_bf16").unwrap(),
                    &[(xb.raw(), x_off), (wqs_b.raw(), 0), (y_q8s_t1.raw(), y_bf_off)],
                    &[(3, bytemuck::bytes_of(&p_t1))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_bf16_gemv_f32").unwrap(),
                    &[(xb.raw(), x_off), (wb_b.raw(), 0), (y_bf_f32_t1.raw(), y_f32_off)],
                    &[(3, bytemuck::bytes_of(&p_t1))],
                    (m.div_ceil(4), 1, 1),
                    (64, 1, 1),
                );
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_bf16_gemv_bf16_m1order").unwrap(),
                    &[(xb.raw(), x_off), (wb_b.raw(), 0), (y_bf_bf16_t1.raw(), y_bf_off)],
                    &[(3, bytemuck::bytes_of(&p_t1))],
                    (m.div_ceil(4), 1, 1),
                    (64, 1, 1),
                );
            }

            // Batched T=6 m1order dispatches
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_q8_0_gemv_bf16_m1order").unwrap(),
                &[(xb.raw(), 0), (wq_b.raw(), 0), (y_q8_m1.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_tb))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_q8_0_split_gemv_bf16_m1order").unwrap(),
                &[(xb.raw(), 0), (wqs_b.raw(), 0), (y_q8s_m1.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_tb))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_bf16_gemv_f32_m1order").unwrap(),
                &[(xb.raw(), 0), (wb_b.raw(), 0), (y_bf_f32_m1.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_tb))],
                (m.div_ceil(4), 1, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_bf16_gemv_bf16_m1order").unwrap(),
                &[(xb.raw(), 0), (wb_b.raw(), 0), (y_bf_bf16_m1.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_tb))],
                (m.div_ceil(4), 1, 1),
                (64, 1, 1),
            );
        });

        let n_out = t_batch * m;
        assert_eq!(
            y_q8_m1.as_slice::<u16>(n_out),
            y_q8_t1.as_slice::<u16>(n_out),
            "ink_q8_0_gemv_bf16_m1order (T={t_batch}) must be 0-ULP bit-exact vs T=1"
        );
        assert_eq!(
            y_q8s_m1.as_slice::<u16>(n_out),
            y_q8s_t1.as_slice::<u16>(n_out),
            "ink_q8_0_split_gemv_bf16_m1order (T={t_batch}) must be 0-ULP bit-exact vs T=1"
        );
        let bf_f32_ref = y_bf_f32_t1.as_slice::<f32>(n_out);
        let bf_f32_m1 = y_bf_f32_m1.as_slice::<f32>(n_out);
        for i in 0..n_out {
            assert_eq!(
                bf_f32_m1[i].to_bits(),
                bf_f32_ref[i].to_bits(),
                "ink_bf16_gemv_f32_m1order (T={t_batch}) must be 0-ULP bit-exact vs T=1 at {i}"
            );
        }
        assert_eq!(
            y_bf_bf16_m1.as_slice::<u16>(n_out),
            y_bf_bf16_t1.as_slice::<u16>(n_out),
            "ink_bf16_gemv_bf16_m1order (T={t_batch}) must be 0-ULP bit-exact vs T=1"
        );
        // Also verify ink_bf16_gemv_bf16_m1order matches rounded T=1 ink_bf16_gemv_f32!
        let bf_bf16_m1 = y_bf_bf16_m1.as_slice::<u16>(n_out);
        for i in 0..n_out {
            assert_eq!(
                bf_bf16_m1[i],
                f32_to_bf16_rne(bf_f32_ref[i]),
                "ink_bf16_gemv_bf16_m1order must match RNE(ink_bf16_gemv_f32) at {i}"
            );
        }
    }
}
