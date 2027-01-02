//! Full 40-layer `LoyalAI/Pack-of-Pups` Metal inference engine.
//!
//! Supports:
//! - Single-token decode (`T == 1`): 1 `MTLCommandBuffer` across all 40 layers + LM head + GPU argmax
//!   with concurrent compute dispatch (GDN `qkvz` || `ab`, QSA `qkv` || `idx_qk`, MoE routed || shared).
//! - Small-batch / DFlash2 speculative verify (`2 <= T <= 8`): weight-stationary Q8 GEMV, bucketed
//!   9-bit LUT MoE, DFlash2 `post_next_hc_mix` taps at layers `[20, 24, 28, 32, 36]`, full FP32 logits,
//!   and exact zero-copy rollback snapshots (`capture_snapshots` + `rollback`).
//! - Prompt prefill (`T > 8`, auto-chunked in 512-token chunks): `simdgroup_half8x8` MMA Q8/BF16 GEMM,
//!   TQ4 MMA attention, zero-expansion MMA MoE, and last-token-only logits.
//! - Both `ExpertStore::Resident` (9.31 GB zero-copy mmap, 0 mid-layer syncs) and
//!   `ExpertStore::BoundedSlru` (hard-bounded SLRU slab pool via `F_NOCACHE` `pread`).
//! - All 3 Layer-2 Engram modes (`MetalNocopy`, `CpuMmap`, `SsdStream` with async Layer-0 overlap).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState,
};

use crate::ane::{
    AneBridgePipelines, AneDoubleBufPool, AneGdnChunk16Program, AneRuntime, AneTilePool,
    ane_chunk_pipe_enabled_from_env, ane_gdn_enabled_from_env, ane_prefill_enabled_from_env,
    ane_seqlock_enabled_from_env, ane_split_pct_from_env, plan_causal_chunk_pairs,
};
use crate::embed_stream::{EmbedMode, EmbedTable};
use crate::engram::{AsyncEngramPrefetch, ENGRAM_EOS_ID, EngramMode, EngramTable};
use crate::expert_cache::{
    DEFAULT_PREFILL_SEED_MIN_TOKENS, ExpertStore, PrefillRoutingHistogram,
};
use crate::format::{DFlashSplitBufs, PupBinFile, PupBinManifest};
use crate::metal::{
    MetalContext, MtlBuffer, UmaSentinel, uma_sentinel_enabled, wavefit_split_k_for_cores,
};
use crate::prompt_lookup::{
    BULK_COPY_LARGE_LEN, BULK_COPY_SMALL_LEN, BulkCopyTracker, GlobalSamCache, PromptLookupConfig,
    bulk_copy_env_enabled, propose_prompt_lookup_long,
};
use crate::state::{
    CAUCHY_MAX_SURV, DSpine2TargetHooks, GdnLayerState, MAX_VERIFY_LEN, ModelState, QSA_K_SEL,
};

/// Layers whose post-`attn_hyper_connection` `x_mixed` feeds DFlash2's 5 context taps.
/// (`post_next_hc_mix` for `k in [19, 23, 27, 31, 35]` -> layers `[20, 24, 28, 32, 36]`).
pub const DFLASH_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

/// Returns `true` when the final layer's post-KV/SSM work (`attn`/`o_proj`, HC inject/mix,
/// and MoE FFN) can be safely skipped with 0-ULP parity (TensorFold `#11820`):
/// - Must be the final transformer layer (`layer_idx + 1 == num_layers`).
/// - Must be a non-final prefill chunk (`compute_logits == LogitsMode::None`).
/// - Must not be capturing speculative verification snapshots (`!capture_snapshots`).
/// - Must not be tapped for DFlash2 on this chunk.
#[inline]
pub(crate) fn should_skip_final_layer_post_kv(
    layer_idx: usize,
    num_layers: usize,
    compute_logits: LogitsMode,
    has_tap_out: bool,
    capture_snapshots: bool,
) -> bool {
    num_layers > 0
        && layer_idx + 1 == num_layers
        && compute_logits == LogitsMode::None
        && !capture_snapshots
        && !(has_tap_out && DFLASH_TAP_LAYERS.contains(&layer_idx))
}

/// Exact QSA RoPE log2 frequency step: `-log2(1e7) / 32.0` (`rotary_dim = 64, base = 1e7`).
const QSA_NEG_LOG2_STEP: f32 = -0.726_671_76_f32;

/// QSA attention scale `1 / sqrt(256)`.
const QSA_ATTN_SCALE: f32 = 0.0625_f32;

/// Standard RMSNorm / LayerNorm epsilon.
const NORM_EPS: f32 = 1e-6_f32;

const SHADER_SOURCES: &[(&str, &str)] = &[
    ("common", include_str!("../shaders/common.metal")),
    ("q8_gemv", include_str!("../shaders/q8_gemv.metal")),
    ("q4_q6_gemv", include_str!("../shaders/q4_q6_gemv.metal")),
    ("hc_ple", include_str!("../shaders/hc_ple.metal")),
    ("gdn_qsa", include_str!("../shaders/gdn_qsa.metal")),
    ("pup_moe", include_str!("../shaders/pup_moe.metal")),
    ("dflash", include_str!("../shaders/dflash.metal")),
    ("dspine2", include_str!("../shaders/dspine2.metal")),
];

// =============================================================================
// Shader Parameter Structs (100% verbatim match to Metal constant structs)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedQ8Params {
    t: u32,
    d: u32,
    tile4: u32,
    vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxVocabParams {
    b: u32,
    vocab_stride: u32,
    valid_vocab: u32,
    parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GrammarMaskArgmaxParams {
    b: u32,
    vocab_stride: u32,
    valid_vocab: u32,
    mask_words: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q8GemvParams {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q8CauchyParams {
    valid_vocab: u32,
    n: u32,
    seed_rows: u32,
    prev_top1: u32,
    max_surv: u32,
    count_segs: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q8ShortlistParams {
    b: u32,
    n: u32,
    m_active: u32,
    valid_vocab: u32,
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
struct HcPrologueParams {
    t: u32,
    has_inj: u32,
    eps: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HcBatchParams {
    b: u32,
    apply_silu_div4: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HcEpilogueParams {
    t: u32,
    is_permuted_2048x4: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HcInjectParams {
    t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleGatedParams {
    t: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleConvParams {
    t: u32,
    write_history: u32,
    keep: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EngramGatherParams {
    num_rows: u32,
    rows_per_shard: u32,
    trits_per_shard: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnConvGatesParams {
    t: u32,
    qkv_stride: u32,
    apply_l2norm: u32,
    write_history: u32,
    keep: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnStepT1Params {
    z_offset: u32,
    eps: f32,
    prev_keep: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnStepMultiParams {
    t: u32,
    write_state: u32,
    prev_keep: u32,
    z_stride: u32,
    z_offset: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnRecurrenceParams {
    t: u32,
    write_state: u32,
    prev_keep: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnNormGatedParams {
    t: u32,
    z_stride: u32,
    z_offset: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaPrepPackParams {
    t: u32,
    pos0: u32,
    k_cap: u32,
    q_row_stride: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    eps: f32,
    neg_log2_step: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaTq4AttnParams {
    l_q: u32,
    k_cap: u32,
    k_sel: i32,
    past_len: i32,
    splits: u32,
    has_sparse: u32,
    has_gate: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaIdxPoolParams {
    n_new_blks: u32,
    blk_off: u32,
    raw_stride: u32,
    raw_offset: u32,
    eps: f32,
    neg_log2_step: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaIdxScoreTopkParams {
    t: u32,
    n_blks: u32,
    k_sel: u32,
    pos0: i32,
    q_raw_stride: u32,
    eps: f32,
    neg_log2_step: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupRouterT1Params {
    norm_topk: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupWhtParams {
    rows: u32,
    in_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupSwigluParams {
    rows: u32,
    inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupMoeExecParams {
    top_k: u32,
    use_slot_map: u32,
    do_inject: u32,
    t: u32,
    apply_sgate_sigmoid: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupMoeProgReduceParams {
    prefix_len: u32,
    do_inject: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Wht128Params {
    rows: u32,
    dim: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupRouteParams {
    t: u32,
    norm_topk: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupResidentBiasParams {
    t: u32,
    bias: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PupSentinelParams {
    stamp: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleTreeConvParams {
    t: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    ple_sel: [[i32; 3]; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PleTreeCommitParams {
    src_sel: [i32; 9],
    pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnTreeConvParams {
    t: u32,
    qkv_stride: u32,
    apply_l2norm: u32,
    pad: u32,
    conv_sel: [[i32; 3]; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnTreeStepParams {
    t: u32,
    z_stride: u32,
    z_offset: u32,
    eps: f32,
    parent: [i32; 12],
    anc_mask: [u32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnTreeFoldParams {
    n_acc: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    path: [u32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdnConvCommitParams {
    src_sel: [i32; 3],
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaTreePrepPackParams {
    t: u32,
    pos0: u32,
    k_cap: u32,
    q_row_stride: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    eps: f32,
    neg_log2_step: f32,
    depth: [u32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaTreeIdxQParams {
    t: u32,
    pos0: i32,
    q_raw_stride: u32,
    eps: f32,
    neg_log2_step: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    depth: [u32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaTreeAttnParams {
    l_q: u32,
    k_cap: u32,
    k_sel: i32,
    past_len: i32,
    splits: u32,
    has_sparse: u32,
    has_gate: u32,
    scale: f32,
    anc_mask: [u32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QsaTreeCompactParams {
    pos0: u32,
    k_cap: u32,
    n_acc: u32,
    pad: u32,
    path: [u32; 12],
}

// =============================================================================
// Pre-Resolved Byte Offsets into `shared_buf` (Zero HashMap Lookups at Runtime)
// =============================================================================

#[derive(Clone, Copy)]
struct QuantOff {
    q: usize,  // `.q` for Q8/Q4, `.ql` for Q6
    qh: usize, // `.qh` for Q6, `0` for Q8/Q4
    s: usize,  // `.s` (f16 per 128 elements)
}

#[derive(Clone, Copy)]
struct HcOff {
    norm_p1: usize,
    inj: usize, // unused for final `hc_mixer`
    down: QuantOff,
    up: QuantOff,
}

#[derive(Clone, Copy)]
struct PleWeights {
    kv: QuantOff, // fused [key_proj (8192x2048), value_proj (2048x2048)]
    norm_key_p1: usize,
    norm_query_p1: usize,
    norm_conv_p1: usize,
    conv_w: usize,
    multipliers: [i64; 3],
    vocab_sizes: [i64; 16],
    offsets: [i64; 16],
}

#[derive(Clone, Copy)]
struct GdnWeights {
    gdn_idx: usize,
    qkvz: QuantOff,
    out: QuantOff,
    ab: usize,
    conv_w: usize,
    a_log: usize,
    dt_bias: usize,
    norm_w: usize,
}

#[derive(Clone, Copy)]
struct QsaWeights {
    qsa_idx: usize,
    qkv: QuantOff,
    o: QuantOff,
    q_norm_p1: usize,
    k_norm_p1: usize,
    idx_qk: usize,
    idx_q_norm_p1: usize,
    idx_k_norm_p1: usize,
}

#[derive(Clone, Copy)]
enum AttnWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

#[derive(Clone, Copy)]
struct MoeWeights {
    router: usize,
    shared_gate: usize,
    shared_gu: QuantOff,
    shared_dn: QuantOff,
}

#[derive(Clone, Copy)]
struct LayerWeights {
    attn_hc: HcOff,
    attn: AttnWeights,
    mlp_hc: HcOff,
    moe: MoeWeights,
}

#[derive(Clone, Copy)]
struct SharedWeights {
    lut_f16: usize,
    signs_2048: usize,
    signs_512: usize,
    signs_128: usize,
    lm_head: QuantOff,
    hc_mixer: HcOff,
    ple: Option<PleWeights>,
}

// =============================================================================
// Public Control & Output Types
// =============================================================================

/// Controls which token positions compute final HC mix + LM head FP32 logits + GPU argmax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    /// Skip final HC mixer and LM head (used for intermediate prefill chunks).
    None,
    /// Compute logits & argmax only for the final token of the input slice (prompt prefill).
    LastTokenOnly,
    /// Compute logits & argmax for all tokens in the input slice (`T <= 8`, decode & verify).
    AllTokens,
}

/// Immutable GPU handles used by [`ForwardOut::logits_slice`] to lazily materialize full FP32
/// logits from `state.scratch.x_mixed` if a caller requests them after a Cauchy-Schwarz T=1 step.
struct LazyFullLogitsTemplate {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pso_lm_t1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    shared_buf: MtlBuffer,
    q_off: usize,
    s_off: usize,
    vocab_size: usize,
    hidden_size: usize,
    is_resident: bool,
}

#[derive(Clone)]
struct LazyLogitsHandle {
    tpl: Arc<LazyFullLogitsTemplate>,
    materialized: Arc<AtomicBool>,
}

impl std::fmt::Debug for LazyLogitsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyLogitsHandle")
            .field("materialized", &self.materialized.load(Ordering::Relaxed))
            .finish()
    }
}

/// Output of `PupEngine::forward_step`.
///
/// Full FP32 logits reside in `state.scratch.logits_f32` (`logits_rows * vocab_size` floats)
/// to avoid per-step heap copies; call [`ForwardOut::logits_slice`] to borrow them directly.
/// When a `T == 1` decode step ran via the Exact 0-ULP Segmented Cauchy-Schwarz Q8 LM head,
/// calling [`ForwardOut::logits_slice`] transparently materializes full FP32 logits on demand
/// and marks `state.scratch.prefer_full_logits` so subsequent steps in non-greedy/grammar/logprob
/// requests dispatch full logits directly.
#[derive(Debug, Clone)]
pub struct ForwardOut {
    /// GPU-computed greedy argmax token IDs over `0..valid_vocab` (`len == logits_rows`).
    pub argmax_ids: Vec<u32>,
    /// Number of valid logit rows written into `state.scratch.logits_f32` (`0`, `1`, or `T`).
    pub logits_rows: usize,
    lazy_logits: Option<LazyLogitsHandle>,
}

impl ForwardOut {
    /// Borrow the FP32 logits slice (`[logits_rows * vocab_size]`) from `state.scratch.logits_f32`.
    pub fn logits_slice<'a>(&self, state: &'a ModelState, vocab_size: usize) -> &'a [f32] {
        if let Some(ref handle) = self.lazy_logits
            && !handle.materialized.swap(true, Ordering::AcqRel)
        {
            state.scratch.prefer_full_logits.store(true, Ordering::Relaxed);
            let tpl = &handle.tpl;
            let params = Q8GemvParams {
                m: tpl.vocab_size as u32,
                n: tpl.hidden_size as u32,
                b: 1,
                out_f32: 1,
            };
            let cb = tpl
                .queue
                .commandBuffer()
                .expect("MTLCommandQueue.commandBuffer() returned nil in lazy logits_slice");
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                &tpl.pso_lm_t1,
                &[
                    (state.scratch.x_mixed.raw(), 0),
                    (tpl.shared_buf.raw(), tpl.q_off),
                    (tpl.shared_buf.raw(), tpl.s_off),
                    (state.scratch.logits_f32.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&params))],
                (tpl.vocab_size.div_ceil(8), 1, 1),
                (32, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            crate::metal::wait_command_buffer_if(&cb, tpl.is_resident);
        }
        state
            .scratch
            .logits_f32
            .as_slice::<f32>(self.logits_rows * vocab_size)
    }
}

// =============================================================================
// PupEngine
// =============================================================================

enum PupAnePool {
    Single(AneTilePool),
    DoubleBuf(AneDoubleBufPool),
}

impl PupAnePool {
    fn new(rt: AneRuntime, use_seqlock: bool) -> Self {
        if use_seqlock {
            Self::DoubleBuf(AneDoubleBufPool::new(rt))
        } else {
            Self::Single(AneTilePool::new(rt))
        }
    }

    fn get_or_compile_program(&mut self, b: usize, k_t: usize, n_t: usize) -> Result<()> {
        match self {
            Self::Single(p) => {
                let _ = p.get_or_compile_program(b, k_t, n_t)?;
            }
            Self::DoubleBuf(p) => {
                let _ = p.get_or_compile_program(b, k_t, n_t)?;
            }
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        match self {
            Self::Single(p) => p.release_scratch(),
            Self::DoubleBuf(p) => p.reclaim(),
        }
    }

    fn scratch_bytes(&self) -> usize {
        match self {
            Self::Single(p) => p.scratch_bytes(),
            Self::DoubleBuf(p) => p.scratch_bytes(),
        }
    }
}

/// Hybrid concurrent GPU || ANE prefill state for Pack-of-Pups Q8 (`PEWTER_ANE_PREFILL=1`).
///
/// Compiles only 2 fixed-bucket dynamic-weight MIL programs (`pool_qkv` for `gdn.qkvz`/`qsa.qkv`
/// and `pool_out` for `gdn.out`/`qsa.o`) so compilation stays far below Apple's ~119-compile
/// limit, and releases all ephemeral IOSurface scratch immediately after prefill via
/// [`Self::release_scratch`] (0 B extra decode RAM).
///
/// When `PEWTER_ANE_SEQLOCK=1` is set, uses [`AneDoubleBufPool`] ping-pong slots (`0`/`1`) and
/// a persistent `pewter-ane-seqlock` worker synchronized via the 4 KiB lock-free seqlock page.
struct PupAnePrefill {
    bridge: AneBridgePipelines,
    split_pct: usize,
    enable_out_proj: bool,
    chunk_pipe: bool,
    pool_qkv: PupAnePool,
    pool_out: PupAnePool,
}

/// Opt-in 100%-ANE chunk-16 Euler-product Gated DeltaNet prefill state (`PUPS_ANE_GDN=1`).
struct PupAneGdn {
    bridge: AneBridgePipelines,
    program: AneGdnChunk16Program,
}

impl PupAneGdn {
    fn init(ctx: &mut MetalContext) -> Option<Self> {
        if !ane_gdn_enabled_from_env() {
            return None;
        }
        let rt = match AneRuntime::new() {
            Ok(rt) => rt,
            Err(e) => {
                eprintln!("[pewter] ANE GDN unavailable ({e}); falling back to 100% Metal");
                return None;
            }
        };
        let bridge = match AneBridgePipelines::compile(ctx) {
            Ok(b) => b,
            Err(e) => {
                eprintln!(
                    "[pewter] ANE GDN bridge shader compile failed ({e}); falling back to 100% Metal"
                );
                return None;
            }
        };
        let program = match AneGdnChunk16Program::compile(&rt, 32, 128) {
            Ok(p) => p,
            Err(e) => {
                eprintln!(
                    "[pewter] ANE GDN chunk16 compile failed ({e}); falling back to 100% Metal"
                );
                return None;
            }
        };
        Some(Self { bridge, program })
    }

    fn release_scratch(&mut self) {
        self.program.release_scratch();
    }

    fn scratch_bytes(&self) -> usize {
        self.program.scratch_bytes()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PupAnePoolKind {
    Qkv,
    Out,
}

/// Tuned default ANE row-split percentage for Pack-of-Pups Q8 on Apple Silicon (`40%`:
/// `4928` ANE rows on `gdn.qkvz`/`qsa.qkv`, `832` ANE rows on `gdn.out`/`qsa.o`).
const PUPS_DEFAULT_ANE_SPLIT_PCT: usize = 40;

impl PupAnePrefill {
    /// Fixed chunk buckets that engage ANE so MIL compilation stays strictly bounded (<= 6 total).
    #[inline]
    fn is_bucket(t_len: usize) -> bool {
        matches!(t_len, 256 | 512 | 1024)
    }

    /// Output rows assigned to ANE for `gdn.qkvz [12288, 2048]` and `qsa.qkv [9216, 2048]`.
    /// Rounded to a multiple of 64 (aligns with `q8_gemm_prefill`'s `BN = 64` tile width and ANE's
    /// 64-byte FP16 row stride) and shared across all 40 layers (1 compiled MIL program!).
    #[inline]
    fn qkv_ane_rows(&self) -> usize {
        let raw = (12288 * self.split_pct + 50) / 100;
        ((raw + 32) / 64 * 64).clamp(512, 9216 - 2048)
    }

    /// Output rows assigned to ANE for `gdn.out` and `qsa.o` (`[2048, 4096]`).
    /// Capped at `896` rows (`7.0 MB` FP16 weights) to stay strictly below M1 Pro H13 ANE's
    /// 8 MB SRAM cliff at `1024` rows (`1.65x` slower per FLOP above 896).
    #[inline]
    fn out_ane_rows(&self) -> usize {
        let raw = (2048 * self.split_pct + 50) / 100;
        ((raw + 32) / 64 * 64).clamp(256, 896)
    }

    fn init(ctx: &mut MetalContext) -> Option<Self> {
        if !ane_prefill_enabled_from_env() {
            return None;
        }
        let rt = match AneRuntime::new() {
            Ok(rt) => rt,
            Err(e) => {
                eprintln!("[pewter] ANE prefill unavailable ({e}); falling back to 100% Metal");
                return None;
            }
        };
        let bridge = match AneBridgePipelines::compile(ctx) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[pewter] ANE bridge shader compile failed ({e}); falling back to 100% Metal");
                return None;
            }
        };
        let split_pct = ane_split_pct_from_env(PUPS_DEFAULT_ANE_SPLIT_PCT);
        let chunk_pipe = ane_chunk_pipe_enabled_from_env();
        let use_seqlock = ane_seqlock_enabled_from_env();
        let enable_out_proj = std::env::var("PEWTER_ANE_OUT_PROJ")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);

        let mut this = Self {
            bridge,
            split_pct,
            enable_out_proj,
            chunk_pipe,
            // Causal chunk-pair pipelining (`PEWTER_ANE_CHUNK_PIPE=1`) overlaps async ANE `qkvz`/`qkv`
            // for `chunk_1` while Metal GPU finishes `chunk_0`, so force `AneDoubleBufPool` on `pool_qkv`.
            pool_qkv: PupAnePool::new(rt, use_seqlock || chunk_pipe),
            pool_out: PupAnePool::new(rt, use_seqlock),
        };

        // Pre-compile default B=512 MIL programs once at startup (0 IOSurfaces allocated)
        // so the very first pp512 / pp2048 chunk incurs zero MIL compilation latency.
        let qkv_n = this.qkv_ane_rows();
        if let Err(e) = this.pool_qkv.get_or_compile_program(512, 2048, qkv_n) {
            eprintln!("[pewter] ANE precompile (512,2048,{qkv_n}) failed ({e}); falling back to 100% Metal");
            return None;
        }
        if this.enable_out_proj {
            let out_n = this.out_ane_rows();
            if let Err(e) = this.pool_out.get_or_compile_program(512, 4096, out_n) {
                eprintln!("[pewter] ANE precompile out_proj failed ({e}); disabling ANE out_proj");
                this.enable_out_proj = false;
            }
        }
        Some(this)
    }

    fn release_scratch(&mut self) {
        self.pool_qkv.release_scratch();
        self.pool_out.release_scratch();
    }

    fn scratch_bytes(&self) -> usize {
        self.pool_qkv.scratch_bytes() + self.pool_out.scratch_bytes()
    }
}

/// Gate for Apple9+ (`arch_gen >= 15`, M3/M4/M5) 2-row shared-X `Q8_0` GEMV (`q8_gemv_2row_m3`,
/// `oxinfer` `9f93f5f1`) on `d_model = 2048` shapes `(>= 8192, 2048)` and `(2048, 4096)`.
#[inline]
pub fn should_use_q8_gemv_2row_m3(arch_gen: u32, m: usize, n: usize) -> bool {
    arch_gen >= 15 && ((m >= 8192 && n == 2048) || (m == 2048 && n == 4096))
}

/// Pack-of-Pups decode / speculative generation configuration options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PupDecodeConfig {
    /// Opt-in `--bulk-copy` 64–128-row prefill verification for long repeated spans
    /// (default: [`bulk_copy_env_enabled`], i.e. `false` unless `PEWTER_BULK_COPY=1`).
    pub bulk_copy: bool,
}

impl Default for PupDecodeConfig {
    fn default() -> Self {
        Self {
            bulk_copy: bulk_copy_env_enabled(),
        }
    }
}

/// Exact pre-chunk snapshot of Pack-of-Pups mutable recurrent/indexer state
/// (30 GDN `conv_state` + FP32 `ssm_state`, 10 QSA cursors + `idx_raw_tail`,
/// Layer-1 PLE `ngram_ctx` + `conv_state`, and `seq_pos`) for lossless mid-chunk
/// rollback after bulk-copy verification.
pub struct BulkCopyStateSnapshot {
    pub seq_pos: usize,
    gdn_conv: Vec<Vec<u16>>,
    gdn_ssm: Vec<Vec<f32>>,
    qsa_meta: Vec<(usize, usize, usize, Vec<u16>)>,
    ple_ngram_ctx: [i64; 2],
    ple_conv: Vec<u16>,
}

impl BulkCopyStateSnapshot {
    /// Checked variant of [`Self::capture`] that refuses to capture a checkpoint if the Metal
    /// context has recorded any GPU command-buffer error or timeout (`ctx.had_gpu_error()`).
    pub fn capture_checked(ctx: &MetalContext, state: &ModelState) -> Result<Self> {
        if ctx.had_gpu_error() {
            let detail = ctx
                .last_gpu_error()
                .unwrap_or_else(|| "unknown GPU error".to_string());
            bail!("Refusing to capture state checkpoint after GPU fault: {detail}");
        }
        Ok(Self::capture(state))
    }

    /// Capture an exact, bit-for-bit snapshot of `state` before running a bulk-copy chunk.
    ///
    /// Caller must flush any deferred `state.pending_gdn_accept` before capturing.
    pub fn capture(state: &ModelState) -> Self {
        let gdn_conv = state
            .gdn
            .iter()
            .map(|g| g.conv_state.as_slice::<u16>(3 * 8192).to_vec())
            .collect();
        let gdn_ssm = state
            .gdn
            .iter()
            .map(|g| g.ssm_state.as_slice::<f32>(32 * 128 * 128).to_vec())
            .collect();
        let qsa_meta = state
            .qsa
            .iter()
            .map(|q| {
                let tail_elems = q.tail_len * 128;
                let tail = if tail_elems > 0 {
                    q.idx_raw_tail.as_slice::<u16>(tail_elems).to_vec()
                } else {
                    Vec::new()
                };
                (q.offset, q.n_pooled, q.tail_len, tail)
            })
            .collect();
        let ple_conv = state.ple.conv_state.as_slice::<u16>(9 * 8192).to_vec();
        Self {
            seq_pos: state.seq_pos,
            gdn_conv,
            gdn_ssm,
            qsa_meta,
            ple_ngram_ctx: state.ple.ngram_ctx,
            ple_conv,
        }
    }

    /// Restore `state` bit-for-bit back to the pre-chunk boundary.
    pub fn restore(&self, state: &mut ModelState) {
        for (g, (conv, ssm)) in state
            .gdn
            .iter_mut()
            .zip(self.gdn_conv.iter().zip(self.gdn_ssm.iter()))
        {
            g.conv_state
                .as_mut_slice::<u16>(conv.len())
                .copy_from_slice(conv);
            g.ssm_state
                .as_mut_slice::<f32>(ssm.len())
                .copy_from_slice(ssm);
        }
        for (q, (offset, n_pooled, tail_len, tail)) in
            state.qsa.iter_mut().zip(self.qsa_meta.iter())
        {
            q.offset = *offset;
            q.n_pooled = *n_pooled;
            q.tail_len = *tail_len;
            if !tail.is_empty() {
                q.idx_raw_tail
                    .as_mut_slice::<u16>(tail.len())
                    .copy_from_slice(tail);
            }
        }
        state.ple.ngram_ctx = self.ple_ngram_ctx;
        state
            .ple
            .conv_state
            .as_mut_slice::<u16>(self.ple_conv.len())
            .copy_from_slice(&self.ple_conv);
        state.seq_pos = self.seq_pos;
        state.pending_gdn_accept = None;
        if let Some(ref mut ds2) = state.dspine2 {
            ds2.gdn_eager_flushed = [false; 2];
        }
    }
}

/// Outcome of a Pack-of-Pups opt-in `--bulk-copy` 64–128-row prefill verification round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkCopyVerifyResult {
    /// Number of proposed draft tokens accepted (`0..=drafts.len()`).
    pub n_accepted: usize,
    /// Number of input tokens `[anchor, drafts[0..]]` committed in `ModelState` (`1..=1 + drafts.len()`).
    pub keep: usize,
    /// Bonus or correction token predicted after the last accepted draft token.
    pub next_token: u32,
    /// Total LM-head rows evaluated in 8-row batches before stopping at first mismatch/stop.
    pub lm_head_rows_computed: usize,
    /// `true` if a mid-chunk mismatch or stop triggered exact snapshot restore + prefix replay.
    pub replayed: bool,
    /// `true` if verification stopped early on a stop token or `max_emit` budget.
    pub stopped_early: bool,
}

/// Evaluate greedy speculative verification over `[anchor, drafts[0..L]]` in `batch_size`-row
/// LM-head batches (default `8`), stopping immediately upon the first rejected draft token so
/// no `lm_head` work is wasted on rows past the first mismatch.
///
/// Returns `(n_accepted, next_token, lm_head_rows_computed)`.
pub fn verify_bulk_batches_greedy<F>(
    drafts: &[u32],
    batch_size: usize,
    eval_batch: F,
) -> Result<(usize, u32, usize)>
where
    F: FnMut(usize, usize) -> Result<Vec<u32>>,
{
    let (n_acc, next_tok, rows, _) =
        verify_bulk_batches_greedy_with_stop(drafts, batch_size, usize::MAX, |_| false, eval_batch)?;
    Ok((n_acc, next_tok, rows))
}

/// Same as [`verify_bulk_batches_greedy`], also stopping immediately if an accepted draft hits
/// `is_stop(tok)` or reaches `max_emit` emitted tokens.
///
/// Returns `(n_accepted, next_token, lm_head_rows_computed, stopped_early)`.
pub fn verify_bulk_batches_greedy_with_stop<F, S>(
    drafts: &[u32],
    batch_size: usize,
    max_emit: usize,
    mut is_stop: S,
    mut eval_batch: F,
) -> Result<(usize, u32, usize, bool)>
where
    F: FnMut(usize, usize) -> Result<Vec<u32>>,
    S: FnMut(u32) -> bool,
{
    let total_rows = drafts.len() + 1;
    let step = batch_size.max(1);
    let mut row_start = 0usize;
    let mut n_accepted = 0usize;
    let mut rows_computed = 0usize;

    while row_start < total_rows {
        let batch = (total_rows - row_start).min(step);
        let preds = eval_batch(row_start, batch)?;
        if preds.len() < batch {
            bail!(
                "verify_bulk_batches_greedy: eval_batch returned {} preds < expected {batch}",
                preds.len()
            );
        }
        rows_computed += batch;

        for (i, &pred) in preds.iter().take(batch).enumerate() {
            let r = row_start + i;
            if r < drafts.len() {
                if pred == drafts[r] {
                    n_accepted += 1;
                    if n_accepted >= max_emit || is_stop(pred) {
                        return Ok((n_accepted, pred, rows_computed, true));
                    }
                } else {
                    return Ok((n_accepted, pred, rows_computed, false));
                }
            } else {
                return Ok((n_accepted, pred, rows_computed, false));
            }
        }
        row_start += batch;
    }

    unreachable!("verify_bulk_batches_greedy loop always terminates at row == drafts.len()")
}

/// Find a long verbatim continuation (up to `max_len`, typically `128`) for opt-in `--bulk-copy`
/// verification across `CopyOnlyFastPath`, in-context `propose_prompt_lookup_long`, and opt-in
/// `GlobalSamCache`. Returns `Some(continuation)` only if at least `BULK_COPY_SMALL_LEN` (`64`)
/// tokens are available.
pub fn propose_bulk_copy_continuation(
    fed_tokens: &[u32],
    cur_tok: u32,
    copy_fp: &crate::dflash::CopyOnlyFastPath,
    global_sam: Option<&GlobalSamCache>,
    max_len: usize,
) -> Option<Vec<u32>> {
    let cap = max_len.min(BULK_COPY_LARGE_LEN);
    if cap < BULK_COPY_SMALL_LEN || copy_fp.is_in_backoff() {
        return None;
    }

    let mut ctx = Vec::with_capacity(fed_tokens.len() + 1);
    ctx.extend_from_slice(fed_tokens);
    ctx.push(cur_tok);

    let mut best: Option<Vec<u32>> = None;
    let consider = |best: &mut Option<Vec<u32>>, cand: Option<Vec<u32>>| {
        if let Some(v) = cand
            && v.len() >= BULK_COPY_SMALL_LEN
            && best.as_ref().is_none_or(|b| v.len() > b.len())
        {
            *best = Some(v);
        }
    };

    consider(&mut best, copy_fp.propose_copy_only_window(&ctx, cap));
    if best.as_ref().is_some_and(|b| b.len() >= cap) {
        return best;
    }

    consider(
        &mut best,
        propose_prompt_lookup_long(fed_tokens, cur_tok, cap, PromptLookupConfig::default()),
    );
    if best.as_ref().is_some_and(|b| b.len() >= cap) {
        return best;
    }

    if let Some(gsam) = global_sam
        && gsam.is_enabled()
    {
        consider(&mut best, gsam.propose_suffix(&ctx, cap));
    }

    best
}

/// Full 40-layer `Pack-of-Pups` inference engine.
pub struct PupEngine {
    pub ctx: MetalContext,
    pub manifest: PupBinManifest,
    pub shared_buf: MtlBuffer,
    pub embed: EmbedTable,
    pub expert_store: ExpertStore,
    pub engram: Arc<EngramTable>,
    engram_prefetch: Option<AsyncEngramPrefetch>,
    pub dflash_buf: Option<MtlBuffer>,
    pub dflash_split: Option<DFlashSplitBufs>,
    pub default_max_seq: usize,
    /// Opt-in `--bulk-copy` 64–128-row prefill verification toggle (default: `false` unless `PEWTER_BULK_COPY=1`).
    pub bulk_copy: bool,
    use_gdn_wy16: bool,
    use_lazy_gdn: bool,
    use_qmv_m23: bool,
    use_q8_1sg: bool,
    use_moe_32row: bool,
    use_split_moe: bool,
    use_cauchy_lm_head: bool,
    use_adaptive_moe_tiles: bool,
    use_simd_ballot_dedup: bool,
    use_qsa_split_radix: bool,
    use_q8_prefill_opt: bool,
    use_wavefit_splitk: bool,
    use_progressive_ssd_moe: bool,
    use_short_prefill_moe: bool,
    use_nontemporal_loads: bool,
    qsa_topk: usize,
    ane_prefill: Option<PupAnePrefill>,
    ane_gdn: Option<PupAneGdn>,
    /// Precomputed `[valid_vocab, 16]` FP16 rounded-up Q8 `lm_head` segment L2 norms (~7.58 MB),
    /// built on GPU in ~3 ms at startup for exact 0-ULP T=1 Cauchy-Schwarz pruning.
    lm_head_norms_s16: Option<MtlBuffer>,
    /// Lazily allocated `[16, 16, 2048]` u32 per-TG coarse histogram buffer (2 MiB) used only
    /// when `qsa_indexer_score_topk_split_p1` / `_merge` activates (`n_blks >= 2048, T <= 16`).
    qsa_split_hist_buf: Option<MtlBuffer>,
    /// Lazily allocated extended `sel_blocks` scratch buffer used only when `PUPS_QSA_TOPK > 512`
    /// (e.g. `1024`) exceeds `state.scratch.sel_blocks` capacity (`0` extra RAM at default `512`).
    qsa_sel_blocks_ext: Option<MtlBuffer>,
    /// 32-byte shared buffer carrying the active layer's 256-bit SLRU residency mask when
    /// opt-in `PUPS_EXPERT_CACHE_BIAS > 0.0` is enabled.
    resident_mask_u64: MtlBuffer,
    /// Monotonic decode/verify step counter for staggered `RouterGapBiasAuto` sampling.
    router_bias_step: usize,
    /// Opt-in cache-line-isolated UMA completion sentinel (`PEWTER_UMA_SENTINEL=1`, default OFF)
    /// for Low-RAM per-layer router synchronization without Mach IPC wakeup latency.
    uma_sentinel: Option<UmaSentinel>,
    uma_sentinel_seq: u32,
    lazy_logits_tpl: Option<Arc<LazyFullLogitsTemplate>>,
    slot_map_pass2_u32: MtlBuffer,
    slot_map_gu_pass2_u32: MtlBuffer,
    slot_map_inflight_u32: MtlBuffer,
    /// Tiny 8 KiB (`[2048]` f32) progressive SSD MoE prefix accumulator scratch buffer for
    /// 0-ULP bit-exact `pup_moe_t1_reduce_prefix` -> `pup_moe_t1_reduce_resume_inject`.
    moe_prog_acc_f32: MtlBuffer,
    /// Separate Pass-2 `gate_up` FP32 output buffer (`<= MAX_VERIFY_LEN * 8 * 1024 * 4 = 256 KiB`)
    /// so Pass 2 `pup_moe_gu` never aliases Pass 1's `state.scratch.moe_dn_out` (`pool_a`).
    moe_gu_pass2_f32: MtlBuffer,
    shared: SharedWeights,
    layers: Vec<LayerWeights>,
    // Keep the backing `.pupbin` mmap alive for the lifetime of `shared_buf`, `embed`, `expert_store`, `dflash_buf`.
    _file: PupBinFile,
}

impl PupEngine {
    /// Open a `.pupbin` archive, compile all Metal shaders (cached in `~/.cache/pewter/`),
    /// bind zero-copy Metal buffers, and open the Layer-2 Engram table.
    pub fn new(
        pupbin_path: &Path,
        engram_mode: EngramMode,
        expert_cache_mib: Option<usize>,
        max_seq: usize,
    ) -> Result<Self> {
        Self::new_full(
            pupbin_path,
            engram_mode,
            EmbedMode::SsdStream,
            expert_cache_mib,
            max_seq,
            true,
        )
    }

    /// Open a `.pupbin` archive with explicit DFlash2 weight mapping control.
    pub fn new_with_options(
        pupbin_path: &Path,
        engram_mode: EngramMode,
        expert_cache_mib: Option<usize>,
        max_seq: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        Self::new_full(
            pupbin_path,
            engram_mode,
            EmbedMode::SsdStream,
            expert_cache_mib,
            max_seq,
            enable_dflash,
        )
    }

    /// Open a `.pupbin` archive with full control over Engram, Embed, SLRU expert cache, and DFlash2.
    pub fn new_full(
        pupbin_path: &Path,
        engram_mode: EngramMode,
        embed_mode: EmbedMode,
        expert_cache_mib: Option<usize>,
        max_seq: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        let mut ctx = MetalContext::new()?;
        let cache_dir = default_shader_cache_dir();
        ctx.compile_library(SHADER_SOURCES, cache_dir.as_deref())?;

        let file = PupBinFile::open(pupbin_path)?;
        let shared_buf = file.shared_metal_buf(&ctx.device)?;
        // When `.pupbin` v1 stores `embed` inline inside `shared_buf` (`embed_size == 0`),
        // `MetalResident` reuses `shared_buf` at zero extra RAM; for v2 (`embed_size > 0`),
        // `EmbedMode::SsdStream` skips mapping the ~516 MB embed section completely!
        let effective_embed_mode = if file.manifest.embed_size == 0 {
            EmbedMode::MetalResident
        } else {
            embed_mode
        };
        let embed = EmbedTable::open(&file, &shared_buf, effective_embed_mode, &ctx.device)?;
        let force_gpu_selector = std::env::var("PUPS_DFLASH_SELECTOR_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let (dflash_buf, dflash_split) = if enable_dflash {
            if force_gpu_selector {
                (file.dflash_metal_buf(&ctx.device)?, None)
            } else {
                match file.dflash_split_metal_bufs(&ctx.device)? {
                    Some(split) => (None, Some(split)),
                    None => (None, None),
                }
            }
        } else {
            (None, None)
        };

        let expert_store = match expert_cache_mib {
            Some(mib) => ExpertStore::open_bounded(pupbin_path, &file, mib, &ctx.device)?,
            None => ExpertStore::open_resident(&file, &ctx.device)?,
        };

        let engram_dir = resolve_engram_dir(pupbin_path, &file.manifest.engram_dir);
        let engram = Arc::new(EngramTable::open(
            &engram_dir,
            file.manifest.engram_rows_per_shard,
            file.manifest.engram_width,
            engram_mode,
            if engram_mode == EngramMode::MetalNocopy {
                Some(ctx.device.as_ref())
            } else {
                None
            },
        )?);
        let engram_prefetch = if engram.supports_gpu_gather() {
            None
        } else {
            Some(AsyncEngramPrefetch::start(Arc::clone(&engram)))
        };

        let (shared, layers) = resolve_weights(&file)?;
        if let Some(ple_w) = shared.ple {
            engram.set_ngram_params(ple_w.multipliers, ple_w.vocab_sizes, ple_w.offsets);
        }
        let manifest = file.manifest.clone();
        let bulk_copy = bulk_copy_env_enabled();
        let use_gdn_wy16 = std::env::var("PUPS_GDN_WY16")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
            .unwrap_or(false);
        // Lazy GDN commit saves a 62.9 MB DRAM round-trip per verify round in Resident mode,
        // whereas in BoundedSlru mode every layer stalls for NVMe experts — eager `rollback_async`
        // overlaps `gdn_replay_ssm` behind DFlash-2 drafting instead of delaying the MoE router.
        let use_lazy_gdn = std::env::var("PUPS_LAZY_GDN")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(expert_store.is_resident());
        let use_qmv_m23 = std::env::var("PUPS_QMV_M23")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(expert_cache_mib.is_some() || manifest.dense_bits < 8);
        // Single-SG zero-barrier Q8 AMX (`annul` PR #286) excels on Apple9+ Dynamic Caching
        // GPUs (M3/M4/M5), whereas Apple7/8 (M1/M2) achieves +5.5% higher throughput on our
        // 2-SG `q8_gemv_smallb_16` path (71.44 vs 67.72 tok/s on M1 Pro). Explicit
        // `PEWTER_Q8_1SG=0|1` overrides on any chip.
        let use_q8_1sg = std::env::var("PEWTER_Q8_1SG")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(ctx.metal_arch_gen() >= 15);
        // 2-tile (`32`-row / 2 rows per lane) routed expert decode (`ashhart/TensorFold` PR #12217):
        // default `0` on Apple7/8 (M1/M2) until A/B verified, `1` on Apple9+ (M3/M4/M5).
        // Explicit `PEWTER_MOE_32ROW=0|1` overrides on any chip.
        let use_moe_32row = std::env::var("PEWTER_MOE_32ROW")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(ctx.metal_arch_gen() >= 15);
        let use_split_moe = std::env::var("PUPS_SPLIT_MOE")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        let use_cauchy_lm_head = std::env::var("PEWTER_CAUCHY_LM_HEAD")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        let use_adaptive_moe_tiles = std::env::var("PUPS_ADAPTIVE_MOE_TILES")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let use_simd_ballot_dedup = std::env::var("PUPS_SIMD_BALLOT_DEDUP")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let use_qsa_split_radix = env_flag_default_on("PUPS_QSA_SPLIT_RADIX");
        let use_q8_prefill_opt = env_flag_default_on("PUPS_Q8_PREFILL_OPT");
        let use_wavefit_splitk = env_flag_default_on("PUPS_WAVEFIT_SPLITK");
        let use_progressive_ssd_moe = std::env::var("PUPS_PROGRESSIVE_SSD_MOE")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let use_short_prefill_moe = std::env::var("PUPS_SHORT_PREFILL_MOE")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let use_nontemporal_loads = std::env::var("PEWTER_NONTEMPORAL_LOADS")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        let qsa_topk = pups_qsa_topk_from_env();
        let lazy_logits_tpl = if use_cauchy_lm_head
            && manifest.lm_head_bits == 8
            && manifest.hidden_size == 2048
            && manifest.valid_vocab > 1024
        {
            let pso_lm_t1: Retained<ProtocolObject<dyn MTLComputePipelineState>> =
                ctx.pipeline(if use_nontemporal_loads {
                    "q8_lm_head_t1_shortk_nt"
                } else {
                    "q8_lm_head_t1_shortk"
                })?.into();
            Some(Arc::new(LazyFullLogitsTemplate {
                queue: ctx.queue.clone(),
                pso_lm_t1,
                shared_buf: shared_buf.clone(),
                q_off: shared.lm_head.q,
                s_off: shared.lm_head.s,
                vocab_size: manifest.vocab_size,
                hidden_size: manifest.hidden_size,
                is_resident: expert_store.is_resident(),
            }))
        } else {
            None
        };
        let ane_prefill = if manifest.dense_bits == 8 {
            PupAnePrefill::init(&mut ctx)
        } else {
            None
        };
        let ane_gdn = PupAneGdn::init(&mut ctx);
        let lm_head_norms_s16 = None;
        let qsa_split_hist_buf = None;
        let qsa_sel_blocks_ext = None;
        let resident_mask_u64 = MtlBuffer::alloc(&ctx.device, 4 * 8)?;
        let uma_sentinel = if uma_sentinel_enabled() && !expert_store.is_resident() {
            Some(UmaSentinel::new(&ctx.device)?)
        } else {
            None
        };
        let slot_map_pass2_u32 = MtlBuffer::alloc(&ctx.device, 256 * 4)?;
        let slot_map_aux_bytes = if expert_store.is_resident() { 16 } else { 256 * 4 };
        let slot_map_gu_pass2_u32 = MtlBuffer::alloc(&ctx.device, slot_map_aux_bytes)?;
        let slot_map_inflight_u32 = MtlBuffer::alloc(&ctx.device, slot_map_aux_bytes)?;
        let moe_prog_acc_bytes = if expert_store.is_resident() { 16 } else { 2048 * 4 };
        let moe_prog_acc_f32 = MtlBuffer::alloc(&ctx.device, moe_prog_acc_bytes)?;
        let moe_gu_pass2_bytes = if expert_store.is_resident() {
            16
        } else {
            MAX_VERIFY_LEN * 8 * 1024 * 4
        };
        let moe_gu_pass2_f32 = MtlBuffer::alloc(&ctx.device, moe_gu_pass2_bytes)?;

        Ok(Self {
            ctx,
            manifest,
            shared_buf,
            embed,
            expert_store,
            engram,
            engram_prefetch,
            dflash_buf,
            dflash_split,
            default_max_seq: max_seq,
            bulk_copy,
            use_gdn_wy16,
            use_lazy_gdn,
            use_qmv_m23,
            use_q8_1sg,
            use_moe_32row,
            use_split_moe,
            use_cauchy_lm_head,
            use_adaptive_moe_tiles,
            use_simd_ballot_dedup,
            use_qsa_split_radix,
            use_q8_prefill_opt,
            use_wavefit_splitk,
            use_progressive_ssd_moe,
            use_short_prefill_moe,
            use_nontemporal_loads,
            qsa_topk,
            ane_prefill,
            ane_gdn,
            lm_head_norms_s16,
            qsa_split_hist_buf,
            qsa_sel_blocks_ext,
            resident_mask_u64,
            router_bias_step: 0,
            uma_sentinel,
            uma_sentinel_seq: 0,
            lazy_logits_tpl,
            slot_map_pass2_u32,
            slot_map_gu_pass2_u32,
            slot_map_inflight_u32,
            moe_prog_acc_f32,
            moe_gu_pass2_f32,
            shared,
            layers,
            _file: file,
        })
    }

    /// Allocate a fresh, pre-sized static GPU `ModelState` for a generation sequence.
    pub fn new_state(&self, max_seq: usize) -> Result<ModelState> {
        ModelState::new(
            &self.ctx.device,
            self.manifest.num_layers,
            max_seq,
            self.manifest.vocab_size,
        )
    }

    /// Exact total resident Metal unified-memory bytes across shared weights, separate resident
    /// embeddings (if v2 `MetalResident`), routed experts, Metal-resident Engram shards, DFlash2
    /// weights, and `ModelState`.
    pub fn active_ram_bytes(&self, state: &ModelState) -> usize {
        let engram_bytes = self
            .engram
            .metal_buffers()
            .map(|(lo, hi, sc)| lo.len() + hi.len() + sc.len())
            .unwrap_or(0);
        let embed_bytes = if self.manifest.embed_size > 0 {
            self.embed.resident_bytes()
        } else {
            0
        };
        let dflash_bytes = self
            .dflash_split
            .as_ref()
            .map(|s| s.resident_bytes())
            .unwrap_or(0)
            + self.dflash_buf.as_ref().map(|b| b.len()).unwrap_or(0);
        let cauchy_norm_bytes = self
            .lm_head_norms_s16
            .as_ref()
            .map(|b| b.len())
            .unwrap_or(0);
        let qsa_split_bytes = self
            .qsa_split_hist_buf
            .as_ref()
            .map(|b| b.len())
            .unwrap_or(0);
        let qsa_sel_ext_bytes = self
            .qsa_sel_blocks_ext
            .as_ref()
            .map(|b| b.len())
            .unwrap_or(0);
        let sentinel_bytes = self
            .uma_sentinel
            .as_ref()
            .map(|s| s.buffer().len())
            .unwrap_or(0);
        let ane_scratch_bytes = self
            .ane_prefill
            .as_ref()
            .map(|a| a.scratch_bytes())
            .unwrap_or(0)
            + self.ane_gdn.as_ref().map(|g| g.scratch_bytes()).unwrap_or(0);
        self.shared_buf.len()
            + embed_bytes
            + self.expert_store.resident_bytes()
            + engram_bytes
            + dflash_bytes
            + cauchy_norm_bytes
            + qsa_split_bytes
            + qsa_sel_ext_bytes
            + sentinel_bytes
            + self.resident_mask_u64.len()
            + ane_scratch_bytes
            + self.slot_map_pass2_u32.len()
            + self.slot_map_gu_pass2_u32.len()
            + self.slot_map_inflight_u32.len()
            + self.moe_prog_acc_f32.len()
            + self.moe_gu_pass2_f32.len()
            + state.resident_bytes()
    }

    /// Guard checkpoint / snapshot writes against persisting state after a GPU command-buffer fault.
    pub fn check_gpu_health_for_checkpoint(&self) -> Result<()> {
        if self.ctx.had_gpu_error() {
            let detail = self
                .ctx
                .last_gpu_error()
                .unwrap_or_else(|| "unknown GPU error".to_string());
            bail!("Refusing checkpoint save after GPU fault: {detail}");
        }
        Ok(())
    }

    /// Return `(lm_head_bits, q_or_ql_off, qh_off, s_off)` in `shared_buf` for DFlash2 shortlist.
    pub fn lm_head_offsets(&self) -> (u8, usize, usize, usize) {
        (
            self.manifest.lm_head_bits,
            self.shared.lm_head.q,
            self.shared.lm_head.qh,
            self.shared.lm_head.s,
        )
    }

    /// Look up a `dflash.*` tensor's byte offset relative to `dflash_buf`.
    pub fn dflash_tensor_offset(&self, name: &str) -> Result<usize> {
        let loc = self
            .manifest
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("DFlash2 tensor '{name}' not found in manifest"))?;
        Ok(loc.offset as usize)
    }

    /// Encode single-stream (`tile4 = 0`) Q8 embedding lookup `[count, 2048]` BF16 onto an
    /// active compute command encoder (used by `dflash.rs` without extra command buffers).
    pub fn encode_embed_tokens_1stream(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        tokens_buf: &MtlBuffer,
        tokens_byte_off: usize,
        out_buf: &MtlBuffer,
        out_byte_off: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let Some(emb_buf) = self.embed.metal_buf() else {
            bail!("encode_embed_tokens_1stream requires EmbedMode::MetalResident");
        };
        let params = EmbedQ8Params {
            t: count as u32,
            d: self.manifest.hidden_size as u32,
            tile4: 0,
            vocab_size: self.manifest.vocab_size as u32,
        };
        if self.embed.embed_bits == 6 {
            let pso = self.ctx.pipeline("embed_q6_tile4")?;
            MetalContext::dispatch_2d(
                encoder,
                pso,
                &[
                    (tokens_buf.raw(), tokens_byte_off),
                    (emb_buf.raw(), self.embed.q_or_ql_offset()),
                    (emb_buf.raw(), self.embed.qh_offset()),
                    (emb_buf.raw(), self.embed.s_offset()),
                    (out_buf.raw(), out_byte_off),
                ],
                &[(5, bytemuck::bytes_of(&params))],
                (self.manifest.hidden_size.div_ceil(256), count, 1),
                (256, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("embed_q8_tile4")?;
            MetalContext::dispatch_2d(
                encoder,
                pso,
                &[
                    (tokens_buf.raw(), tokens_byte_off),
                    (emb_buf.raw(), self.embed.q_or_ql_offset()),
                    (emb_buf.raw(), self.embed.s_offset()),
                    (out_buf.raw(), out_byte_off),
                ],
                &[(4, bytemuck::bytes_of(&params))],
                (self.manifest.hidden_size.div_ceil(256), count, 1),
                (256, 1, 1),
            );
        }
        Ok(())
    }

    /// Synchronous helper for single-stream Q8 token embedding `[tokens.len(), 2048]` BF16.
    pub fn embed_tokens_1stream(&self, tokens: &[u32], out_buf: &MtlBuffer) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let tok_buf = MtlBuffer::from_slice(&self.ctx.device, tokens)?;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        self.encode_embed_tokens_1stream(&enc, &tok_buf, 0, out_buf, 0, tokens.len())?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, self.expert_store.is_resident());
        Ok(())
    }

    /// Encode zero-copy 16-row tile shortlist LM head onto an active compute command encoder
    /// (used by `dflash.rs` for fast shortlist drafting).
    pub fn encode_lm_head_shortlist(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_byte_off: usize,
        tile_ids_buf: &MtlBuffer,
        tile_ids_byte_off: usize,
        out_logits_buf: &MtlBuffer,
        out_byte_off: usize,
        batch: usize,
        m_active: usize,
    ) -> Result<()> {
        if batch == 0 || m_active == 0 {
            return Ok(());
        }
        let params = Q8ShortlistParams {
            b: batch as u32,
            n: self.manifest.hidden_size as u32,
            m_active: m_active as u32,
            valid_vocab: self.manifest.valid_vocab as u32,
        };
        let out_rows = m_active * 16;
        let grid_x = if batch == 1 {
            out_rows.div_ceil(4)
        } else {
            out_rows.div_ceil(32)
        };
        if self.manifest.lm_head_bits == 6 {
            let pso = self.ctx.pipeline("q6_lm_head_shortlist")?;
            MetalContext::dispatch_1d(
                encoder,
                pso,
                &[
                    (x_buf.raw(), x_byte_off),
                    (self.shared_buf.raw(), self.shared.lm_head.q),
                    (self.shared_buf.raw(), self.shared.lm_head.qh),
                    (self.shared_buf.raw(), self.shared.lm_head.s),
                    (tile_ids_buf.raw(), tile_ids_byte_off),
                    (out_logits_buf.raw(), out_byte_off),
                ],
                &[(6, bytemuck::bytes_of(&params))],
                (grid_x, 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("q8_lm_head_shortlist")?;
            MetalContext::dispatch_1d(
                encoder,
                pso,
                &[
                    (x_buf.raw(), x_byte_off),
                    (self.shared_buf.raw(), self.shared.lm_head.q),
                    (self.shared_buf.raw(), self.shared.lm_head.s),
                    (tile_ids_buf.raw(), tile_ids_byte_off),
                    (out_logits_buf.raw(), out_byte_off),
                ],
                &[(5, bytemuck::bytes_of(&params))],
                (grid_x, 1, 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    /// Synchronous helper for zero-copy 16-row tile shortlist LM head `[batch, m_active * 16]` FP32.
    pub fn lm_head_shortlist(
        &self,
        x_buf: &MtlBuffer,
        tile_ids_buf: &MtlBuffer,
        out_logits_buf: &MtlBuffer,
        batch: usize,
        m_active: usize,
    ) -> Result<()> {
        if batch == 0 || m_active == 0 {
            return Ok(());
        }
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        self.encode_lm_head_shortlist(
            &enc,
            x_buf,
            0,
            tile_ids_buf,
            0,
            out_logits_buf,
            0,
            batch,
            m_active,
        )?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, self.expert_store.is_resident());
        Ok(())
    }

    /// Encode full-vocabulary Q8 LM head `[batch, vocab_size]` FP32 onto an active compute encoder.
    pub fn encode_lm_head_full(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_byte_off: usize,
        out_logits_buf: &MtlBuffer,
        out_byte_off: usize,
        batch: usize,
    ) -> Result<()> {
        self.encode_lm_head_rows(
            encoder,
            x_buf,
            x_byte_off,
            out_logits_buf,
            out_byte_off,
            batch,
            self.manifest.vocab_size,
        )
    }

    /// Encode draft-path dense LM head guarded by [`crate::dflash::VocabPrefixGuard`]
    /// (`PUPS_DRAFT_PREFIX_ROWS`, default `98,304`, `=0` disables): scores ONLY contiguous
    /// `[0..prefix_rows)` when `< 2` of the last 32 committed non-delimiter tokens were OOV
    /// (~60% less draft LM-head BW, zero indirection), automatically reverting to full `vocab_size`
    /// on `>= 2` OOV while target verification always uses [`Self::encode_lm_head_full`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lm_head_prefix_guarded(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_byte_off: usize,
        out_logits_buf: &MtlBuffer,
        out_byte_off: usize,
        batch: usize,
        guard: &crate::dflash::VocabPrefixGuard,
    ) -> Result<usize> {
        let rows = guard.effective_rows().min(self.manifest.vocab_size);
        self.encode_lm_head_rows(
            encoder,
            x_buf,
            x_byte_off,
            out_logits_buf,
            out_byte_off,
            batch,
            rows,
        )?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_rows(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_byte_off: usize,
        out_logits_buf: &MtlBuffer,
        out_byte_off: usize,
        batch: usize,
        vocab_rows: usize,
    ) -> Result<()> {
        if batch == 0 || vocab_rows == 0 {
            return Ok(());
        }
        let m = vocab_rows.min(self.manifest.vocab_size);
        let n = self.manifest.hidden_size;
        let params = Q8GemvParams {
            m: m as u32,
            n: n as u32,
            b: batch as u32,
            out_f32: 1,
        };
        if self.manifest.lm_head_bits == 6 {
            if batch == 1 {
                let pso = self.ctx.pipeline("q6_lm_head_t1")?;
                MetalContext::dispatch_1d(
                    encoder,
                    pso,
                    &[
                        (x_buf.raw(), x_byte_off),
                        (self.shared_buf.raw(), self.shared.lm_head.q),
                        (self.shared_buf.raw(), self.shared.lm_head.qh),
                        (self.shared_buf.raw(), self.shared.lm_head.s),
                        (out_logits_buf.raw(), out_byte_off),
                    ],
                    &[(5, bytemuck::bytes_of(&params))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline("q6_lm_head_batch")?;
                MetalContext::dispatch_1d(
                    encoder,
                    pso,
                    &[
                        (x_buf.raw(), x_byte_off),
                        (self.shared_buf.raw(), self.shared.lm_head.q),
                        (self.shared_buf.raw(), self.shared.lm_head.qh),
                        (self.shared_buf.raw(), self.shared.lm_head.s),
                        (out_logits_buf.raw(), out_byte_off),
                    ],
                    &[(5, bytemuck::bytes_of(&params))],
                    (m.div_ceil(32), 1, 1),
                    (128, 1, 1),
                );
            }
        } else if batch == 1 {
            let pso = self.ctx.pipeline(if self.use_nontemporal_loads {
                "q8_lm_head_t1_shortk_nt"
            } else {
                "q8_lm_head_t1_shortk"
            })?;
            MetalContext::dispatch_1d(
                encoder,
                pso,
                &[
                    (x_buf.raw(), x_byte_off),
                    (self.shared_buf.raw(), self.shared.lm_head.q),
                    (self.shared_buf.raw(), self.shared.lm_head.s),
                    (out_logits_buf.raw(), out_byte_off),
                ],
                &[(4, bytemuck::bytes_of(&params))],
                (m.div_ceil(8), 1, 1),
                (32, 1, 1),
            );
        } else if (2..=4).contains(&batch) && (n & 255) == 0 {
            let pso = self.ctx.pipeline("q8_lm_head_skinny_m4_r1")?;
            MetalContext::dispatch_1d(
                encoder,
                pso,
                &[
                    (x_buf.raw(), x_byte_off),
                    (self.shared_buf.raw(), self.shared.lm_head.q),
                    (self.shared_buf.raw(), self.shared.lm_head.s),
                    (out_logits_buf.raw(), out_byte_off),
                ],
                &[(4, bytemuck::bytes_of(&params))],
                (m.div_ceil(16), 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("q8_lm_head_batch")?;
            MetalContext::dispatch_1d(
                encoder,
                pso,
                &[
                    (x_buf.raw(), x_byte_off),
                    (self.shared_buf.raw(), self.shared.lm_head.q),
                    (self.shared_buf.raw(), self.shared.lm_head.s),
                    (out_logits_buf.raw(), out_byte_off),
                ],
                &[(4, bytemuck::bytes_of(&params))],
                (m.div_ceil(32), 1, 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    /// Returns `true` when the Exact 0-ULP T=1 Segmented Cauchy-Schwarz Q8 LM head can safely run
    /// for a single-token decode step (`seq_pos > 0`, greedy/no-logits-yet sequence).
    #[inline]
    fn can_use_cauchy_t1(&self, state: &ModelState) -> bool {
        self.use_cauchy_lm_head
            && self.lazy_logits_tpl.is_some()
            && !state.scratch.prefer_full_logits.load(Ordering::Relaxed)
    }

    /// Lazily build `[valid_vocab, 16]` FP16 rounded-up segment L2 norms on GPU (~3 ms, 7.58 MB)
    /// on the first `T == 1` decode step, leaving `B >= 2` DFlash-2 runs at 0 extra RAM & 0 startup work.
    pub fn ensure_cauchy_norms_s16(&mut self) -> Result<()> {
        if self.lm_head_norms_s16.is_some() || self.lazy_logits_tpl.is_none() {
            return Ok(());
        }
        let norms_buf = MtlBuffer::alloc(&self.ctx.device, self.manifest.valid_vocab * 16 * 2)?;
        let build_params = Q8CauchyParams {
            valid_vocab: self.manifest.valid_vocab as u32,
            n: self.manifest.hidden_size as u32,
            seed_rows: 1024,
            prev_top1: u32::MAX,
            max_surv: CAUCHY_MAX_SURV as u32,
            count_segs: 0,
            pad0: 0,
            pad1: 0,
        };
        let pso_build = self.ctx.pipeline("q8_lm_head_build_norms_s16")?;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_1d(
            &enc,
            pso_build,
            &[
                (self.shared_buf.raw(), self.shared.lm_head.q),
                (self.shared_buf.raw(), self.shared.lm_head.s),
                (norms_buf.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&build_params))],
            (self.manifest.valid_vocab.div_ceil(4), 1, 1),
            (32, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;
        self.ctx.register_resident(&[&norms_buf]);
        self.lm_head_norms_s16 = Some(norms_buf);
        Ok(())
    }

    /// Encode the Exact 0-ULP Two-Phase 2-Row/SubWarp S=16 Sorted Progressive Cauchy-Schwarz Q8
    /// LM head (`T = 1`) onto an active compute encoder, writing the exact lowest-index-wins
    /// argmax token ID into `state.scratch.out_ids_u32[0]`.
    pub fn encode_lm_head_cauchy_t1(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        x_buf: &MtlBuffer,
        x_byte_off: usize,
        prev_top1: u32,
        count_segs: bool,
    ) -> Result<()> {
        let norms_buf = self
            .lm_head_norms_s16
            .as_ref()
            .ok_or_else(|| anyhow!("Cauchy-Schwarz S=16 norms not initialized"))?;
        let valid_vocab = self.manifest.valid_vocab;
        let seed_rows = 1024usize.min(valid_vocab);
        let params = Q8CauchyParams {
            valid_vocab: valid_vocab as u32,
            n: self.manifest.hidden_size as u32,
            seed_rows: seed_rows as u32,
            prev_top1,
            max_surv: CAUCHY_MAX_SURV as u32,
            count_segs: u32::from(count_segs),
            pad0: 0,
            pad1: 0,
        };
        let pso_prep = self.ctx.pipeline("q8_lm_head_cauchy_prep_s16")?;
        let pso_seed = self.ctx.pipeline("q8_lm_head_cauchy_seed_s16")?;
        let pso_sweep = self.ctx.pipeline("q8_lm_head_cauchy_t1_s16")?;
        let pso_fin = self.ctx.pipeline("q8_lm_head_cauchy_finalize_s16")?;

        // 1. Prep: segment L2 norms of x, descending sort, FP32 permute, reset atomics
        MetalContext::dispatch_1d(
            encoder,
            pso_prep,
            &[
                (x_buf.raw(), x_byte_off),
                (state.scratch.cauchy_x_sorted_f32.raw(), 0),
                (state.scratch.cauchy_h_norms_f32.raw(), 0),
                (state.scratch.cauchy_seg_order_u32.raw(), 0),
                (state.scratch.cauchy_meta_u32.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            (1, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_buffers(
            encoder,
            &[
                state.scratch.cauchy_x_sorted_f32.raw(),
                state.scratch.cauchy_h_norms_f32.raw(),
                state.scratch.cauchy_seg_order_u32.raw(),
                state.scratch.cauchy_meta_u32.raw(),
            ],
        );

        // 2. Seed monotonic tau from frequent rows [0..seed_rows) + prev_top1
        let seed_total = seed_rows
            + usize::from((prev_top1 as usize) >= seed_rows && (prev_top1 as usize) < valid_vocab);
        MetalContext::dispatch_1d(
            encoder,
            pso_seed,
            &[
                (x_buf.raw(), x_byte_off),
                (self.shared_buf.raw(), self.shared.lm_head.q),
                (self.shared_buf.raw(), self.shared.lm_head.s),
                (state.scratch.cauchy_meta_u32.raw(), 0),
                (state.scratch.cauchy_surv_id_u32.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            (seed_total.div_ceil(4), 1, 1),
            (32, 1, 1),
        );
        MetalContext::barrier_buffers(
            encoder,
            &[
                state.scratch.cauchy_meta_u32.raw(),
                state.scratch.cauchy_surv_id_u32.raw(),
            ],
        );

        // 3. Two-Phase 2-Row/SubWarp progressive Cauchy-Schwarz sweep over [seed_rows..valid_vocab)
        let rem = valid_vocab.saturating_sub(seed_rows);
        if rem > 0 {
            MetalContext::dispatch_1d(
                encoder,
                pso_sweep,
                &[
                    (state.scratch.cauchy_x_sorted_f32.raw(), 0),
                    (self.shared_buf.raw(), self.shared.lm_head.q),
                    (self.shared_buf.raw(), self.shared.lm_head.s),
                    (norms_buf.raw(), 0),
                    (state.scratch.cauchy_h_norms_f32.raw(), 0),
                    (state.scratch.cauchy_seg_order_u32.raw(), 0),
                    (state.scratch.cauchy_meta_u32.raw(), 0),
                    (state.scratch.cauchy_surv_id_u32.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&params))],
                (rem.div_ceil(8), 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(
                encoder,
                &[
                    state.scratch.cauchy_meta_u32.raw(),
                    state.scratch.cauchy_surv_id_u32.raw(),
                ],
            );
        }

        // 4. Canonical FP32 survivor finalizer -> out_ids_u32[0]
        MetalContext::dispatch_1d(
            encoder,
            pso_fin,
            &[
                (x_buf.raw(), x_byte_off),
                (self.shared_buf.raw(), self.shared.lm_head.q),
                (self.shared_buf.raw(), self.shared.lm_head.s),
                (state.scratch.cauchy_meta_u32.raw(), 0),
                (state.scratch.cauchy_surv_id_u32.raw(), 0),
                (state.scratch.out_ids_u32.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&params))],
            (1, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    /// Run a full 40-layer forward pass over `tokens` (seamlessly supporting `T == 1` decode,
    /// `2 <= T <= 8` DFlash2 verify, and arbitrary-length prompt prefill auto-chunked by `max_chunk`).
    ///
    /// - `compute_logits`: `None`, `LastTokenOnly` (prefill), or `AllTokens` (`T <= 8`).
    /// - `tap_out`: optional `(buf, base_byte_offset)` receiving `[tokens.len(), 10240]` BF16
    ///   DFlash2 taps (`post_next_hc_mix` at layers `[20, 24, 28, 32, 36]`).
    /// - `capture_snapshots`: when `true` (`T <= 8`), preserves GDN `ssm_state` untouched (`write_state=0`)
    ///   while recording replay `(k, v, g, beta)` + `conv_history`, QSA `idx_raw_tail` backup, and PLE
    ///   `conv_history` + `snap_ngram_hist` so [`PupEngine::rollback`] can commit exactly `keep` tokens.
    pub fn forward_step(
        &mut self,
        state: &mut ModelState,
        tokens: &[u32],
        compute_logits: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        capture_snapshots: bool,
    ) -> Result<ForwardOut> {
        if tokens.is_empty() {
            return Ok(ForwardOut {
                argmax_ids: Vec::new(),
                logits_rows: 0,
                lazy_logits: None,
            });
        }
        if capture_snapshots && tokens.len() > MAX_VERIFY_LEN {
            bail!(
                "capture_snapshots only supports <= {} tokens, got {}",
                MAX_VERIFY_LEN,
                tokens.len()
            );
        }
        if compute_logits == LogitsMode::AllTokens && tokens.len() > state.scratch.max_verify {
            bail!(
                "LogitsMode::AllTokens supports at most {} tokens, got {}",
                state.scratch.max_verify,
                tokens.len()
            );
        }
        if let Some(q0) = state.qsa.first() {
            let end_pos = state.seq_pos + tokens.len();
            if end_pos > q0.max_seq {
                bail!(
                    "Sequence length {} exceeds allocated max_seq {}",
                    end_pos,
                    q0.max_seq
                );
            }
        }

        if capture_snapshots {
            state.snap_seq_pos = state.seq_pos;
        }

        let base_max_chunk = state.scratch.max_chunk;
        let total_len = tokens.len();

        // Flush any lazily-deferred GDN acceptance before prefill (`T >= 16`) or when lazy GDN is disabled.
        if state.pending_gdn_accept.is_some() && (total_len >= 16 || !self.use_lazy_gdn) {
            self.flush_pending_gdn(state)?;
        }
        // In Low-RAM SLRU mode, allow up to 1024-token prefill chunks so long prompts stream
        // the 40 layers of NVMe experts half as many times, then immediately reclaim prefill scratch!
        let max_chunk = if !self.expert_store.is_resident() && total_len > base_max_chunk {
            crate::state::MAX_PREFILL_CHUNK.max(base_max_chunk)
        } else {
            base_max_chunk
        };
        let prefill_cap = total_len.min(max_chunk);
        if prefill_cap > MAX_VERIFY_LEN {
            state
                .scratch
                .ensure_prefill_capacity(&self.ctx.device, prefill_cap)?;
        }
        let mut last_out = ForwardOut {
            argmax_ids: Vec::new(),
            logits_rows: 0,
            lazy_logits: None,
        };
        let mut prefill_hist = if !self.expert_store.is_resident()
            && total_len >= DEFAULT_PREFILL_SEED_MIN_TOKENS
            && matches!(
                &self.expert_store,
                ExpertStore::BoundedSlru(cache) if cache.prefill_seed_enabled()
            )
        {
            Some(PrefillRoutingHistogram::new(self.manifest.num_layers))
        } else {
            None
        };

        let chunk_pipe_enabled = !capture_snapshots
            && state.dspine2.is_none()
            && self.manifest.dense_bits == 8
            && self.ane_prefill.as_ref().is_some_and(|a| a.chunk_pipe);
        let pipe_plan = plan_causal_chunk_pairs(total_len, max_chunk, chunk_pipe_enabled);

        let mut offset = 0usize;
        if pipe_plan.has_pairs() {
            let n_pairs = pipe_plan.pairs.len();
            for (pair_idx, pair) in pipe_plan.pairs.iter().copied().enumerate() {
                let is_last_pair = pair_idx + 1 == n_pairs && pipe_plan.tail_len == 0;
                let pair_logits = if is_last_pair {
                    compute_logits
                } else {
                    LogitsMode::None
                };
                let pair_tap = tap_out.map(|(buf, base_byte_off)| {
                    (buf, base_byte_off + pair.chunk0_start * 10240 * 2)
                });
                if let Some(ref mut hist) = prefill_hist {
                    hist.add_prefill_tokens(pair.chunk0_len + pair.chunk1_len);
                }
                last_out = self.forward_chunk_pair_ane_pipelined(
                    state,
                    &tokens[pair.chunk0_start..pair.chunk0_start + pair.chunk0_len],
                    &tokens[pair.chunk1_start..pair.chunk1_start + pair.chunk1_len],
                    pair_logits,
                    pair_tap,
                    prefill_hist.as_mut(),
                )?;
                offset = pair.chunk1_start + pair.chunk1_len;
            }
        }
        while offset < total_len {
            let chunk_len = (total_len - offset).min(max_chunk);
            let is_last = offset + chunk_len == total_len;
            let chunk_logits = if is_last {
                compute_logits
            } else {
                LogitsMode::None
            };
            let chunk_tap = tap_out.map(|(buf, base_byte_off)| {
                (buf, base_byte_off + offset * 10240 * 2)
            });
            if let Some(ref mut hist) = prefill_hist {
                hist.add_prefill_tokens(chunk_len);
            }
            last_out = self.forward_chunk(
                state,
                &tokens[offset..offset + chunk_len],
                chunk_logits,
                chunk_tap,
                capture_snapshots,
                prefill_hist.as_mut(),
            )?;
            offset += chunk_len;
        }

        // End-of-prefill SLRU expert seeding (`oy-ai/konyok` `e9b00b72`, `PUPS_PREFILL_SEED_SLOTS`):
        // seed top prompt-active experts into persistent SLRU slots after >= 512-tok prefills.
        if let Some(ref hist) = prefill_hist
            && let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
        {
            let _ = cache.seed_from_prefill_histogram(hist, DEFAULT_PREFILL_SEED_MIN_TOKENS);
        }

        // Ephemeral `two_scratch_` reclamation: immediately shrink prefill buffers back to
        // decode-only (`T <= 8`) capacity after prefill completes (frees ~71-144 MB!), and
        // release any ephemeral ANE IOSurface scratch so decode RAM stays 0 B overhead.
        if prefill_cap > MAX_VERIFY_LEN {
            state.scratch.reclaim_prefill_scratch(&self.ctx.device)?;
            if let Some(ref mut ane) = self.ane_prefill {
                ane.release_scratch();
            }
            if let Some(ref mut ane_gdn) = self.ane_gdn {
                ane_gdn.release_scratch();
            }
        }

        Ok(last_out)
    }

    /// Flush any lazily-deferred GDN speculative acceptance (`state.pending_gdn_accept`)
    /// into `state.gdn[*].ssm_state` synchronously.
    ///
    /// Called automatically inside [`Self::forward_step`] before any prefill (`T >= 16`);
    /// callers capturing a `ModelState` checkpoint after `rollback` / `rollback_async` can
    /// invoke this to ensure `ssm_state` is fully committed in DRAM.
    pub fn flush_pending_gdn(&self, state: &mut ModelState) -> Result<()> {
        let Some((bank, keep)) = state.pending_gdn_accept.take() else {
            return Ok(());
        };
        if keep == 0 {
            return Ok(());
        }
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        let pso_gdn_replay = self.ctx.pipeline("gdn_replay_ssm")?;
        let gdn_replay_p = GdnRecurrenceParams {
            t: keep as u32,
            write_state: 1,
            prev_keep: 0,
            pad1: 0,
        };
        let k_off = GdnLayerState::replay_k_bank_offset(bank);
        let v_off = GdnLayerState::replay_v_bank_offset(bank);
        let g_off = GdnLayerState::replay_g_bank_offset(bank);
        let b_off = GdnLayerState::replay_beta_bank_offset(bank);
        for (idx, gdn) in state.gdn.iter().enumerate() {
            if state
                .dspine2
                .as_ref()
                .is_some_and(|ds2| ds2.is_gdn_eager_flushed(idx))
            {
                continue;
            }
            MetalContext::dispatch_3d(
                &enc,
                pso_gdn_replay,
                &[
                    (gdn.replay_k.raw(), k_off),
                    (gdn.replay_v.raw(), v_off),
                    (gdn.replay_g.raw(), g_off),
                    (gdn.replay_beta.raw(), b_off),
                    (gdn.ssm_state.raw(), 0),
                    (gdn.ssm_state.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&gdn_replay_p))],
                (1, 8, 32),
                (32, 4, 1),
            );
        }
        if let Some(ref mut ds2) = state.dspine2 {
            ds2.gdn_eager_flushed = [false; 2];
        }
        enc.endEncoding();
        cb.commit();
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;
        Ok(())
    }

    /// Roll back all 30 GDN layers, 10 QSA layers, and Layer-1 PLE after a `capture_snapshots`
    /// verify pass of `verify_len` tokens, committing exactly `keep` accepted tokens (`0 <= keep <= verify_len`).
    pub fn rollback(
        &self,
        state: &mut ModelState,
        verify_len: usize,
        keep: usize,
    ) -> Result<()> {
        let cb = self.rollback_async(state, verify_len, keep)?;
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;
        Ok(())
    }

    /// Commit GPU rollback asynchronously and immediately restore CPU-side PLE/QSA cursors.
    /// Returns the committed `MTLCommandBuffer` so callers (e.g. DFlash2) can enqueue disjoint
    /// `append_and_propose` GPU work before waiting, eliminating an extra CPU-GPU sync stall.
    pub fn rollback_async(
        &self,
        state: &mut ModelState,
        verify_len: usize,
        keep: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        if verify_len > MAX_VERIFY_LEN || keep > verify_len {
            bail!(
                "Invalid rollback(verify_len={verify_len}, keep={keep}); max verify_len is {MAX_VERIFY_LEN}"
            );
        }

        // Defensive flush if a prior pending commit was never consumed before another rollback.
        if state.pending_gdn_accept.is_some() {
            self.flush_pending_gdn(state)?;
        }

        let cur_bank = state.gdn_log_bank;

        // 1. GPU rollback: all 30 GDN conv states + (eager only) SSM replays + Layer-1 PLE conv state in ONE CB!
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        let pso_gdn_conv_rb = self.ctx.pipeline("gdn_rollback_conv_state")?;
        let dspine2_active = state.dspine2.is_some();
        let pso_gdn_replay = if keep > 0 && (!self.use_lazy_gdn || dspine2_active) {
            Some(self.ctx.pipeline("gdn_replay_ssm")?)
        } else {
            None
        };
        let gdn_conv_p = GdnConvGatesParams {
            t: 0,
            qkv_stride: 0,
            apply_l2norm: 0,
            write_history: 0,
            keep: keep as u32,
            pad: 0,
        };
        let gdn_replay_p = GdnRecurrenceParams {
            t: keep as u32,
            write_state: 1,
            prev_keep: 0,
            pad1: 0,
        };
        let k_off = GdnLayerState::replay_k_bank_offset(cur_bank);
        let v_off = GdnLayerState::replay_v_bank_offset(cur_bank);
        let g_off = GdnLayerState::replay_g_bank_offset(cur_bank);
        let b_off = GdnLayerState::replay_beta_bank_offset(cur_bank);

        for (gdn_idx, gdn) in state.gdn.iter().enumerate() {
            MetalContext::dispatch_2d(
                &enc,
                pso_gdn_conv_rb,
                &[(gdn.conv_history.raw(), 0), (gdn.conv_state.raw(), 0)],
                &[(2, bytemuck::bytes_of(&gdn_conv_p))],
                (32, 3, 1),
                (256, 1, 1),
            );
            let replay_this_layer = !self.use_lazy_gdn
                || (dspine2_active && DSpine2TargetHooks::GDN_INDICES.contains(&gdn_idx));
            if replay_this_layer
                && let Some(pso_replay) = pso_gdn_replay
            {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_replay,
                    &[
                        (gdn.replay_k.raw(), k_off),
                        (gdn.replay_v.raw(), v_off),
                        (gdn.replay_g.raw(), g_off),
                        (gdn.replay_beta.raw(), b_off),
                        (gdn.ssm_state.raw(), 0),
                        (gdn.ssm_state.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&gdn_replay_p))],
                    (1, 8, 32),
                    (32, 4, 1),
                );
            }
        }

        if self.use_lazy_gdn {
            if keep > 0 {
                // Defer the 62.9 MB GDN state replay: fold `keep` tokens from `cur_bank` in
                // registers at the start of the next `gdn_recurrence_multi` / `gdn_step_t1_fused`,
                // and swap active log bank so the next verify round records into the other half!
                // When DSpine2 is active, `gdn[26]` and `gdn[29]` were already eagerly replayed
                // above (~0.04 ms), so mark them flushed to prevent double-applying `prev_keep`.
                state.pending_gdn_accept = Some((cur_bank, keep));
                state.gdn_log_bank = cur_bank ^ 1;
                if let Some(ref mut ds2) = state.dspine2 {
                    ds2.gdn_eager_flushed = [true, true];
                }
            } else {
                state.pending_gdn_accept = None;
                if let Some(ref mut ds2) = state.dspine2 {
                    ds2.gdn_eager_flushed = [false; 2];
                }
            }
        } else {
            state.pending_gdn_accept = None;
            if let Some(ref mut ds2) = state.dspine2 {
                ds2.gdn_eager_flushed = [false; 2];
            }
        }

        if self.shared.ple.is_some() {
            let pso_ple_rb = self.ctx.pipeline("ple_rollback_conv_state")?;
            let ple_p = PleConvParams {
                t: 0,
                write_history: 0,
                keep: keep as u32,
                pad: 0,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_ple_rb,
                &[
                    (state.ple.conv_history.raw(), 0),
                    (state.ple.conv_state.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&ple_p))],
                (32, 9, 1),
                (256, 1, 1),
            );
        }

        enc.endEncoding();
        cb.commit();

        // 2. CPU-side PLE n-gram context & QSA cursor / raw-tail restoration (overlaps GPU rollback!)
        if self.shared.ple.is_some() {
            if state.ple.snap_ngram_hist.len() < keep + 2 {
                bail!(
                    "PLE snap_ngram_hist length {} too short for keep={keep}",
                    state.ple.snap_ngram_hist.len()
                );
            }
            state.ple.ngram_ctx = [
                state.ple.snap_ngram_hist[keep],
                state.ple.snap_ngram_hist[keep + 1],
            ];
        }

        for qsa in &mut state.qsa {
            let new_offset = qsa.snap_offset + keep;
            let new_n_pooled = new_offset / 4;
            let new_tail_len = new_offset % 4;
            if new_tail_len > 0 {
                let start_tok = ((qsa.snap_tail_len + keep) / 4) * 4;
                let src_start = start_tok * 128;
                let src_end = (start_tok + new_tail_len) * 128;
                if src_end > qsa.snap_raw_tail_backup.len() {
                    bail!(
                        "QSA snap_raw_tail_backup too short: need {src_end}, have {}",
                        qsa.snap_raw_tail_backup.len()
                    );
                }
                let dst = qsa.idx_raw_tail.as_mut_slice::<u16>(new_tail_len * 128);
                dst.copy_from_slice(&qsa.snap_raw_tail_backup[src_start..src_end]);
            }
            qsa.offset = new_offset;
            qsa.n_pooled = new_n_pooled;
            qsa.tail_len = new_tail_len;
        }

        state.seq_pos = state.snap_seq_pos + keep;

        // DSpine2 CPU-side tap/boundary/query/h_prev rollback (overlaps GPU rollback!)
        if let Some(ref mut ds2) = state.dspine2 {
            if keep > 0 {
                let last_row = keep - 1;
                // 1. Committed aux_prev [5, 2048] from taps_buf[last_row]
                {
                    let src = &state.scratch.taps_buf.as_slice::<u16>(MAX_VERIFY_LEN * 10240)
                        [last_row * 10240..(last_row + 1) * 10240];
                    ds2.aux_prev.as_mut_slice::<u16>(10240).copy_from_slice(src);
                }
                // 2. Committed h_prev [2048] from h_prev_stage[last_row]
                {
                    let src = &ds2.h_prev_stage.as_slice::<u16>(MAX_VERIFY_LEN * 2048)
                        [last_row * 2048..(last_row + 1) * 2048];
                    ds2.h_prev.as_mut_slice::<u16>(2048).copy_from_slice(src);
                }
                // 3. Committed qsa_query_prev [5, 2048] from qsa_query_stage[slot, last_row]
                {
                    let stage = ds2.qsa_query_stage.as_slice::<u16>(5 * MAX_VERIFY_LEN * 2048);
                    let prev = ds2.qsa_query_prev.as_mut_slice::<u16>(5 * 2048);
                    for slot in 0..5usize {
                        let s0 = (slot * MAX_VERIFY_LEN + last_row) * 2048;
                        prev[slot * 2048..(slot + 1) * 2048]
                            .copy_from_slice(&stage[s0..s0 + 2048]);
                    }
                }
                // 4. Rolling GDN boundary history [2, 11, 2048]: shift [keep..keep+3) -> [0..3)
                {
                    let hist_stride = DSpine2TargetHooks::GDN_HIST_ROWS * 2048;
                    let hist = ds2.gdn_bnd_hist.as_mut_slice::<u16>(2 * hist_stride);
                    for slot in 0..2usize {
                        let base = slot * hist_stride;
                        hist.copy_within(base + keep * 2048..base + (keep + 3) * 2048, base);
                    }
                    ds2.gdn_bnd_valid_count = (ds2.snap_gdn_bnd_valid_count + keep).min(3);
                }
            } else {
                ds2.gdn_bnd_valid_count = ds2.snap_gdn_bnd_valid_count;
            }
        }

        Ok(cb)
    }

    // =========================================================================
    // Zero-Rollback Tree-GDN Delta Fold + Branching Speculative Tree Verify
    // (`PUPS_TREE_GDN=1`)
    // =========================================================================

    /// Returns `true` when `state` can safely verify a branching tree of `tree_len` nodes
    /// without exceeding `max_seq` or bounded-GPU QSA capacity.
    #[inline]
    pub fn can_tree_verify_state(&self, state: &ModelState, tree_len: usize) -> bool {
        if !(2..=crate::dflash::PUPS_TREE_MAX_NODES).contains(&tree_len) {
            return false;
        }
        let end_pos = state.seq_pos.saturating_add(tree_len);
        state
            .qsa
            .iter()
            .all(|q| end_pos <= q.max_seq && end_pos <= q.gpu_cap)
    }

    /// Run a full 40-layer branching tree verification pass over `tree` (`2 <= tree.len <= 12`)
    /// with **ZERO mutation** of GDN `ssm_state`, GDN `conv_state`, Layer-1 PLE `conv_state`/`ngram_ctx`,
    /// or committed QSA KV history `[0..seq_pos)`.
    ///
    /// Returns the target model's exact greedy argmax token ID for every tree node `0..tree.len`.
    /// Call [`Self::commit_tree_path_async`] or [`Self::commit_tree_path`] after walking `tree`
    /// with [`crate::dflash::verify_tree_greedy`] to fold ONLY the accepted path in-place!
    pub fn forward_tree_verify(
        &mut self,
        state: &mut ModelState,
        tree: &crate::dflash::PupDraftTree,
    ) -> Result<Vec<u32>> {
        let t_len = tree.len;
        if !(2..=crate::dflash::PUPS_TREE_MAX_NODES).contains(&t_len) {
            bail!(
                "forward_tree_verify requires tree.len in 2..={}, got {t_len}",
                crate::dflash::PUPS_TREE_MAX_NODES
            );
        }
        if !self.can_tree_verify_state(state, t_len) {
            bail!(
                "Tree verify of {t_len} nodes at seq_pos={} exceeds QSA max_seq/gpu_cap",
                state.seq_pos
            );
        }

        // Flush any prior lazy GDN commit so `ssm_state` is clean before read-only tree verify.
        if state.pending_gdn_accept.is_some() {
            self.flush_pending_gdn(state)?;
        }

        // Lazily allocate Tree-GDN scratch (`PUPS_TREE_GDN=1` only) and ensure chunk scratch >= t_len.
        state.ensure_tree_gdn(&self.ctx.device)?;
        state
            .scratch
            .ensure_prefill_capacity(&self.ctx.device, t_len)?;

        // Upload tree tokens [0..t_len] to unified-memory scratch buffer.
        state
            .scratch
            .tokens_u32
            .as_mut_slice::<u32>(t_len)
            .copy_from_slice(&tree.tokens[..t_len]);

        // 1. Ancestor-path Engram n-gram hashing (READ-ONLY on `state.ple.ngram_ctx`!).
        let has_ple = self.shared.ple.is_some();
        let engram_gpu_gather = self.engram.supports_gpu_gather();
        if let Some(ple_w) = self.shared.ple {
            if engram_gpu_gather {
                let dst = state.scratch.engram_idx.as_mut_slice::<u32>(t_len * 16);
                EngramTable::compute_ngram_indices_tree_into(
                    &tree.tokens[..t_len],
                    &tree.parent[..t_len],
                    &state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                    dst,
                );
            } else if let Some(ref prefetcher) = self.engram_prefetch {
                prefetcher.prefetch_tree_tokens(
                    &tree.tokens[..t_len],
                    &tree.parent[..t_len],
                    &state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                    state.scratch.engram_emb.clone(),
                    0,
                );
            } else {
                let mut indices = vec![0u32; t_len * 16];
                EngramTable::compute_ngram_indices_tree_into(
                    &tree.tokens[..t_len],
                    &tree.parent[..t_len],
                    &state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                    &mut indices,
                );
                let dst = state.scratch.engram_emb.as_mut_slice::<u16>(t_len * 2048);
                self.engram.gather_cpu_bf16(&indices, dst)?;
            }
        }

        // 2. Q8/Q6 Embedding + 4-Stream HC Tiling + Concurrent GPU Engram Gather
        if self.embed.metal_buf().is_none() {
            let _hp_nvme = crate::expert_cache::enter_high_prio_nvme_io();
            let h_dst = state
                .scratch
                .h_4stream
                .as_mut_slice::<u16>(t_len * self.manifest.hidden_size * 4);
            self.embed
                .gather_tile4_bf16(&tree.tokens[..t_len], h_dst)?;
        }

        let mut cb = self.ctx.new_command_buffer();
        let mut enc = MetalContext::new_concurrent_encoder(&cb);

        {
            if let Some(emb_buf) = self.embed.metal_buf() {
                let emb_p = EmbedQ8Params {
                    t: t_len as u32,
                    d: self.manifest.hidden_size as u32,
                    tile4: 1,
                    vocab_size: self.manifest.vocab_size as u32,
                };
                if self.embed.embed_bits == 6 {
                    let pso_emb = self.ctx.pipeline("embed_q6_tile4")?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_emb,
                        &[
                            (state.scratch.tokens_u32.raw(), 0),
                            (emb_buf.raw(), self.embed.q_or_ql_offset()),
                            (emb_buf.raw(), self.embed.qh_offset()),
                            (emb_buf.raw(), self.embed.s_offset()),
                            (state.scratch.h_4stream.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&emb_p))],
                        (self.manifest.hidden_size.div_ceil(256), t_len, 1),
                        (256, 1, 1),
                    );
                } else {
                    let pso_emb = self.ctx.pipeline("embed_q8_tile4")?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_emb,
                        &[
                            (state.scratch.tokens_u32.raw(), 0),
                            (emb_buf.raw(), self.embed.q_or_ql_offset()),
                            (emb_buf.raw(), self.embed.s_offset()),
                            (state.scratch.h_4stream.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&emb_p))],
                        (self.manifest.hidden_size.div_ceil(256), t_len, 1),
                        (256, 1, 1),
                    );
                }
            }

            if has_ple
                && engram_gpu_gather
                && let Some((trits_lo, trits_hi, scales_f16)) = self.engram.metal_buffers()
            {
                let pso_eng = self.ctx.pipeline("engram_ternary_gather")?;
                let eng_p = EngramGatherParams {
                    num_rows: (t_len * 16) as u32,
                    rows_per_shard: self.engram.rows_per_shard as u32,
                    trits_per_shard: self.engram.trits_bytes_per_shard as u32,
                    pad: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_eng,
                    &[
                        (trits_lo.raw(), 0),
                        (trits_hi.raw(), 0),
                        (scales_f16.raw(), 0),
                        (state.scratch.engram_idx.raw(), 0),
                        (state.scratch.engram_emb.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&eng_p))],
                    (t_len * 16, 1, 1),
                    (128, 1, 1),
                );
            }
            MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw()]);
        }

        // Keep BoundedSlru decode-mode sizing consistent for `t_len`.
        if let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store {
            cache.enter_decode_mode_for_batch(t_len);
        }

        // For resident mode (`--pups-fast`), `pup_moe_smallb_*` natively supports `2 <= T <= 16`
        // and is much faster than prefill MMA. In BoundedSlru mode with `t_len > 8`, use the
        // prefill MoE path so `moe_gu_pass2_f32` (sized for 8) is never exceeded.
        let moe_is_prefill = !self.expert_store.is_resident() && t_len > MAX_VERIFY_LEN;

        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            let lw = self.layers[layer_idx];

            // Layer-1 PLE (read-only conv_state, exact tree-ancestor dilated conv1d!)
            if layer_idx == 1
                && let Some(ple_w) = self.shared.ple
            {
                if !engram_gpu_gather && self.engram_prefetch.is_some() {
                    enc.endEncoding();
                    cb.commit();
                    if let Some(ref prefetcher) = self.engram_prefetch {
                        prefetcher.wait()?;
                    }
                    cb = self.ctx.new_command_buffer();
                    enc = MetalContext::new_concurrent_encoder(&cb);
                } else if engram_gpu_gather {
                    MetalContext::barrier_buffers(&enc, &[state.scratch.engram_emb.raw()]);
                }
                self.encode_layer1_ple_tree(&enc, state, ple_w, tree)?;
            }

            // A. `attn_hyper_connection`
            self.encode_hc_mix(&enc, state, lw.attn_hc, t_len, true, 0)?;

            // Capture DFlash2 `post_next_hc_mix` taps for all `t_len` tree nodes into `taps_tree`!
            if let Some(slot) = DFLASH_TAP_LAYERS.iter().position(|&l| l == layer_idx) {
                let taps_tree_raw = state
                    .tree_gdn
                    .as_ref()
                    .expect("tree_gdn initialized")
                    .taps_tree
                    .raw();
                enc.endEncoding();
                let blit = cb
                    .blitCommandEncoder()
                    .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                for t in 0..t_len {
                    let src_off = t * 2048 * 2;
                    let dst_off = (t * 10240 + slot * 2048) * 2;
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.x_mixed.raw(),
                            src_off,
                            taps_tree_raw,
                            dst_off,
                            2048 * 2,
                        );
                    }
                }
                blit.endEncoding();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }

            // B. Tree Sequence Mixing (GDN read-only delta verify OR QSA tree-masked attention)
            match lw.attn {
                AttnWeights::Gdn(gdn_w) => {
                    self.encode_gdn_layer_tree(&enc, state, gdn_w, tree)?;
                }
                AttnWeights::Qsa(qsa_w) => {
                    (cb, enc) = self.encode_qsa_layer_tree(cb, enc, state, qsa_w, tree)?;
                }
            }

            // C + D. Fused residual inject + `mlp_hyper_connection`
            self.encode_hc_inject_and_mix(&enc, state, lw.mlp_hc, t_len, true)?;

            // E. MoE (token-independent across tree nodes!)
            (cb, enc) = self.encode_moe_layer(
                cb,
                enc,
                state,
                layer_idx,
                lw.moe,
                t_len,
                false,
                moe_is_prefill,
                layer_idx + 1 < num_layers,
                None,
                None,
            )?;
        }

        // 3. Final HC Mixer + LM Head + 2-Stage GPU ArgMax across all `t_len` tree nodes
        self.encode_hc_mix(&enc, state, self.shared.hc_mixer, t_len, false, 0)?;
        {
            let tg = state.tree_gdn.as_ref().expect("tree_gdn initialized");
            self.encode_lm_head_full(
                &enc,
                &state.scratch.x_mixed,
                0,
                &tg.logits_f32,
                0,
                t_len,
            )?;
            MetalContext::barrier_buffers(&enc, &[tg.logits_f32.raw()]);
            self.encode_argmax_2stage_into(
                &enc,
                &tg.logits_f32,
                &tg.argmax_part_val,
                &tg.argmax_part_idx,
                &tg.out_ids_u32,
                t_len,
            )?;
        }

        enc.endEncoding();
        cb.commit();
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;

        let tg = state.tree_gdn.as_ref().expect("tree_gdn initialized");
        let ids = tg.out_ids_u32.as_slice::<u32>(t_len).to_vec();
        if let Some(&last_id) = ids.last() {
            state
                .scratch
                .cauchy_prev_top1
                .store(last_id, Ordering::Relaxed);
        }
        Ok(ids)
    }

    /// Commit ONLY the accepted tree `path` (`1 <= path.len() <= tree.len`, `path[0] == 0`)
    /// asynchronously on `ctx.queue` with **ZERO rollback**:
    /// - Folds `path` into all 30 GDN FP32 `ssm_state`s via `gdn_tree_fold_accepted_path`.
    /// - Updates all 30 GDN `conv_state`s via `gdn_conv_commit_path` (ping-pong swap).
    /// - Updates Layer-1 PLE `conv_state` via `ple_conv_commit_path` & advances `ngram_ctx`.
    /// - Compacts all 10 QSA TQ4 KV caches (`qsa_tree_kv_compact`) and updates sparse indexer keys.
    /// - Optionally gathers the `path.len()` accepted DFlash2 tap rows from `taps_tree` into
    ///   `copy_taps_to` BEFORE returning so `dflash_append_and_propose` on `aux_queue` overlaps!
    pub fn commit_tree_path_async(
        &self,
        state: &mut ModelState,
        tree: &crate::dflash::PupDraftTree,
        path: &[usize],
        copy_taps_to: Option<&MtlBuffer>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let n_acc = path.len();
        if n_acc == 0 || n_acc > tree.len {
            bail!(
                "Invalid commit_tree_path len {n_acc} for tree.len={}",
                tree.len
            );
        }
        if path[0] != 0 {
            bail!("commit_tree_path must start at root 0, got {}", path[0]);
        }
        for w in path.windows(2) {
            if w[1] <= w[0] || w[1] >= tree.len {
                bail!("commit_tree_path must be strictly increasing in 0..{}", tree.len);
            }
        }

        let tg = state
            .tree_gdn
            .as_ref()
            .ok_or_else(|| anyhow!("commit_tree_path called without initialized tree_gdn"))?;

        // 0. Gather accepted DFlash2 tap rows on CPU before committing GPU CB so `aux_queue`
        //    `dflash_append_and_propose` can start immediately without waiting for `cb`!
        if let Some(taps_dst) = copy_taps_to {
            let row_u16 = 10240usize;
            let src_all = tg.taps_tree.as_slice::<u16>(tree.len * row_u16);
            let dst_all = taps_dst.as_mut_slice::<u16>(n_acc * row_u16);
            for (m, &node) in path.iter().enumerate() {
                dst_all[m * row_u16..(m + 1) * row_u16]
                    .copy_from_slice(&src_all[node * row_u16..(node + 1) * row_u16]);
            }
        }

        // Prepare GPU param structs once.
        let mut path_u32 = [0u32; 12];
        for (m, &node) in path.iter().enumerate() {
            path_u32[m] = node as u32;
        }
        let fold_p = GdnTreeFoldParams {
            n_acc: n_acc as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            path: path_u32,
        };
        let gdn_conv_p = GdnConvCommitParams {
            src_sel: tree.gdn_conv_commit_sel(path),
            pad: 0,
        };

        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        // 1. All 30 GDN layers: zero-rollback FP32 delta fold + conv_state commit!
        let pso_fold = self.ctx.pipeline("gdn_tree_fold_accepted_path")?;
        let pso_gdn_conv = self.ctx.pipeline("gdn_conv_commit_path")?;
        for (gdn_idx, gdn) in state.gdn.iter_mut().enumerate() {
            MetalContext::dispatch_3d(
                &enc,
                pso_fold,
                &[
                    (tg.gdn_kh[gdn_idx].raw(), 0),
                    (tg.gdn_vn[gdn_idx].raw(), 0),
                    (tg.gdn_g[gdn_idx].raw(), 0),
                    (gdn.ssm_state.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&fold_p))],
                (1, 8, 32),
                (32, 4, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_gdn_conv,
                &[
                    (gdn.conv_state.raw(), 0),
                    (tg.gdn_qkv_raw[gdn_idx].raw(), 0),
                    (gdn.conv_state_alt.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&gdn_conv_p))],
                (32, 3, 1),
                (256, 1, 1),
            );
            std::mem::swap(&mut gdn.conv_state, &mut gdn.conv_state_alt);
        }

        // 2. Layer-1 PLE conv_state commit + CPU n-gram context advance
        if self.shared.ple.is_some() {
            let pso_ple_commit = self.ctx.pipeline("ple_conv_commit_path")?;
            let ple_p = PleTreeCommitParams {
                src_sel: tree.ple_conv_commit_sel(path),
                pad: [0; 3],
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_ple_commit,
                &[
                    (state.ple.conv_state.raw(), 0),
                    (tg.ple_gated_normed.raw(), 0),
                    (state.ple.conv_state_alt.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&ple_p))],
                (32, 9, 1),
                (256, 1, 1),
            );
            std::mem::swap(&mut state.ple.conv_state, &mut state.ple.conv_state_alt);
            EngramTable::advance_ngram_ctx_for_path(
                &tree.tokens[..tree.len],
                path,
                &mut state.ple.ngram_ctx,
            );
        }

        // 3. All 10 QSA layers: race-free TG-staged KV compaction + sparse indexer pooling!
        let pso_compact = self.ctx.pipeline("qsa_tree_kv_compact")?;
        let pso_pool = self.ctx.pipeline("qsa_indexer_pool_k")?;
        for lw in &self.layers {
            if let AttnWeights::Qsa(qsa_w) = lw.attn {
                let qsa_idx = qsa_w.qsa_idx;
                let qsa = &mut state.qsa[qsa_idx];
                let base_pos = qsa.offset;
                let comp_p = QsaTreeCompactParams {
                    pos0: base_pos as u32,
                    k_cap: qsa.gpu_cap as u32,
                    n_acc: n_acc as u32,
                    pad: 0,
                    path: path_u32,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_compact,
                    &[
                        (qsa.k_codes.raw(), 0),
                        (qsa.k_scales.raw(), 0),
                        (qsa.v_codes.raw(), 0),
                        (qsa.v_scales.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&comp_p))],
                    (2, 1, 1),
                    (128, 1, 1),
                );

                // Stage [old_tail ; path_raw_k] into `qsa_idx_pool_stage`, pool any newly completed
                // 4-token blocks into `idx_pooled_k`, and update `idx_raw_tail` directly on CPU!
                let old_tail = qsa.tail_len;
                let total_unpooled = old_tail + n_acc;
                let n_new_blks = total_unpooled / 4;
                let new_tail = total_unpooled % 4;
                let stage = &tg.qsa_idx_pool_stage[qsa_idx];
                {
                    let stage_u16 = stage.as_mut_slice::<u16>(total_unpooled * 128);
                    if old_tail > 0 {
                        let old_src = qsa.idx_raw_tail.as_slice::<u16>(old_tail * 128);
                        stage_u16[..old_tail * 128].copy_from_slice(old_src);
                    }
                    let raw_all = tg.qsa_idx_raw[qsa_idx].as_slice::<u16>(tree.len * 128);
                    for (m, &node) in path.iter().enumerate() {
                        let dst_row = old_tail + m;
                        stage_u16[dst_row * 128..(dst_row + 1) * 128]
                            .copy_from_slice(&raw_all[node * 128..(node + 1) * 128]);
                    }
                    if new_tail > 0 {
                        let tail_start = n_new_blks * 4 * 128;
                        let tail_dst = qsa.idx_raw_tail.as_mut_slice::<u16>(new_tail * 128);
                        tail_dst.copy_from_slice(
                            &stage_u16[tail_start..tail_start + new_tail * 128],
                        );
                    }
                }
                if n_new_blks > 0 {
                    let pool_p = QsaIdxPoolParams {
                        n_new_blks: n_new_blks as u32,
                        blk_off: qsa.n_pooled as u32,
                        raw_stride: 128,
                        raw_offset: 0,
                        eps: NORM_EPS,
                        neg_log2_step: QSA_NEG_LOG2_STEP,
                    };
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_pool,
                        &[
                            (stage.raw(), 0),
                            (self.shared_buf.raw(), qsa_w.idx_k_norm_p1),
                            (qsa.idx_pooled_k.raw(), 0),
                        ],
                        &[(3, bytemuck::bytes_of(&pool_p))],
                        (1, n_new_blks.div_ceil(4), 1),
                        (32, 4, 1),
                    );
                }

                qsa.offset = base_pos + n_acc;
                qsa.n_pooled += n_new_blks;
                qsa.tail_len = new_tail;
            }
        }

        enc.endEncoding();
        cb.commit();

        state.seq_pos += n_acc;
        state.pending_gdn_accept = None;
        Ok(cb)
    }

    /// Synchronous wrapper around [`Self::commit_tree_path_async`].
    #[allow(dead_code)]
    pub fn commit_tree_path(
        &self,
        state: &mut ModelState,
        tree: &crate::dflash::PupDraftTree,
        path: &[usize],
        copy_taps_to: Option<&MtlBuffer>,
    ) -> Result<()> {
        let cb = self.commit_tree_path_async(state, tree, path, copy_taps_to)?;
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;
        Ok(())
    }

    // =========================================================================
    // In-Flight DFlash-2 Anchor-Token Cold Engram/PLE Prefetch (`quench` #225)
    // =========================================================================

    /// Issue a bounded, best-effort cold Engram/PLE prefetch for the upcoming verification block's
    /// already-known anchor token (`token 0`) using `state.ple.ngram_ctx`.
    ///
    /// Invoke right BEFORE launching the 5-layer DFlash-2 GPU draft pass so macOS/NVMe fetches
    /// token 0's scattered Engram pages concurrently while the GPU drafts tokens `1..k`.
    pub fn prefetch_engram_anchor_token(&self, state: &ModelState, anchor_tok: u32) -> usize {
        if self.shared.ple.is_none() {
            return 0;
        }
        let prev2 = if state.ple.ngram_ctx[0] == ENGRAM_EOS_ID || state.ple.ngram_ctx[0] < 0 {
            None
        } else {
            Some(state.ple.ngram_ctx[0] as u32)
        };
        let prev1 = if state.ple.ngram_ctx[1] == ENGRAM_EOS_ID || state.ple.ngram_ctx[1] < 0 {
            None
        } else {
            Some(state.ple.ngram_ctx[1] as u32)
        };
        self.engram.prefetch_anchor_token(prev2, prev1, anchor_tok)
    }

    /// Run target QSA layer `23 + 4 * li` (`qsa_idx = 5 + li`)'s sparse indexer for a single
    /// query row `q_buf[q_byte_off..]` at position `query_pos = a - 1`, writing up to `QSA_K_SEL`
    /// (`512`) selected 4-token block IDs into `state.scratch.sel_blocks`. Returns `k_sel_out`.
    pub fn encode_dspine2_qsa_indexer(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        ds2_layer_idx: usize,
        q_buf: &MtlBuffer,
        q_byte_off: usize,
        query_pos: usize,
    ) -> Result<usize> {
        let target_layer = DSpine2TargetHooks::QSA_LAYERS
            .get(ds2_layer_idx)
            .copied()
            .ok_or_else(|| anyhow!("Invalid DSpine2 QSA layer index {ds2_layer_idx}"))?;
        let qsa_w = match self.layers[target_layer].attn {
            AttnWeights::Qsa(w) => w,
            AttnWeights::Gdn(_) => bail!("Target layer {target_layer} is not a QSA layer"),
        };
        let qsa = &state.qsa[qsa_w.qsa_idx];
        let n_blks = qsa.n_pooled;
        let k_sel_out = QSA_K_SEL.min(n_blks);
        if k_sel_out == 0 {
            return Ok(0);
        }

        // 1. Project q_buf -> idx_qk [1, 640] BF16
        let bf_p = Bf16MatmulParams {
            m: 640,
            n: 2048,
            b: 1,
            pad: 0,
        };
        let pso_bf = self.ctx.pipeline("bf16_gemv_small")?;
        MetalContext::dispatch_1d(
            enc,
            pso_bf,
            &[
                (q_buf.raw(), q_byte_off),
                (self.shared_buf.raw(), qsa_w.idx_qk),
                (state.scratch.idx_qk.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&bf_p))],
            (640usize.div_ceil(4), 1, 1),
            (128, 1, 1),
        );

        let idx_p = QsaIdxScoreTopkParams {
            t: 1,
            n_blks: n_blks as u32,
            k_sel: k_sel_out as u32,
            pos0: query_pos as i32,
            q_raw_stride: 640,
            eps: NORM_EPS,
            neg_log2_step: QSA_NEG_LOG2_STEP,
            pad: 0,
        };
        let pso_iq = self.ctx.pipeline("qsa_indexer_q_norm_rope")?;
        MetalContext::dispatch_2d(
            enc,
            pso_iq,
            &[
                (state.scratch.idx_qk.raw(), 0),
                (self.shared_buf.raw(), qsa_w.idx_q_norm_p1),
                (state.scratch.idx_q.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&idx_p))],
            (1, 1, 1),
            (32, 4, 1),
        );

        let pso_sc = self.ctx.pipeline("qsa_indexer_score")?;
        MetalContext::dispatch_2d(
            enc,
            pso_sc,
            &[
                (state.scratch.idx_q.raw(), 0),
                (qsa.idx_pooled_k.raw(), 0),
                (state.scratch.idx_scores.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&idx_p))],
            (n_blks.div_ceil(16), 1, 1),
            (128, 1, 1),
        );

        let pso_tk = self.ctx.pipeline("qsa_indexer_score_topk")?;
        MetalContext::dispatch_2d(
            enc,
            pso_tk,
            &[
                (state.scratch.idx_scores.raw(), 0),
                (state.scratch.sel_blocks.raw(), 0),
            ],
            &[(2, bytemuck::bytes_of(&idx_p))],
            (1, 1, 1),
            (256, 1, 1),
        );

        Ok(k_sel_out)
    }

    /// Launch DFlash-2 `propose_block` after firing best-effort in-flight cold Engram prefetch
    /// for `anchor_tok` so macOS/NVMe overlaps with the 5-layer DFlash-2 GPU pass.
    pub fn dflash_propose_block(
        &self,
        state: &ModelState,
        drafter: &crate::dflash::DFlashDrafter,
        ring: &mut crate::dflash::DFlashRingState,
        shortlist: &mut crate::dflash::DFlashShortlist,
        anchor_tok: u32,
    ) -> Result<[u32; crate::dflash::DFLASH_NUM_PROPOSALS]> {
        self.prefetch_engram_anchor_token(state, anchor_tok);
        let (lm_bits, lm_q, lm_qh, lm_s) = self.lm_head_offsets();
        drafter.propose_block(
            &self.ctx,
            &self.shared_buf,
            &self.embed,
            lm_bits,
            lm_q,
            lm_qh,
            lm_s,
            ring,
            shortlist,
            anchor_tok,
        )
    }

    /// Launch DFlash-2 `append_and_propose` after firing best-effort in-flight cold Engram prefetch
    /// for `anchor_tok` (using `state.ple.ngram_ctx`, which `rollback_async` already restored on CPU)
    /// so macOS/NVMe overlaps with the 5-layer DFlash-2 GPU pass.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_append_and_propose(
        &self,
        state: &ModelState,
        drafter: &crate::dflash::DFlashDrafter,
        ring: &mut crate::dflash::DFlashRingState,
        shortlist: &mut crate::dflash::DFlashShortlist,
        taps_buf: &MtlBuffer,
        keep: usize,
        anchor_tok: u32,
    ) -> Result<[u32; crate::dflash::DFLASH_NUM_PROPOSALS]> {
        self.prefetch_engram_anchor_token(state, anchor_tok);
        let (lm_bits, lm_q, lm_qh, lm_s) = self.lm_head_offsets();
        drafter.append_and_propose(
            &self.ctx,
            &self.shared_buf,
            &self.embed,
            lm_bits,
            lm_q,
            lm_qh,
            lm_s,
            ring,
            shortlist,
            taps_buf,
            keep,
            anchor_tok,
        )
    }

    // =========================================================================
    // Opt-In `--bulk-copy` 64–128-Row Prefill Verification & Exact Rollback
    // =========================================================================

    /// Returns `true` when `state` can safely execute a `bulk_total_tokens`-row bulk-copy chunk
    /// without exceeding `max_seq` or wrapping a bounded-GPU HorizonKV QSA ring buffer.
    #[inline]
    pub fn can_bulk_copy_state(&self, state: &ModelState, bulk_total_tokens: usize) -> bool {
        if bulk_total_tokens < 2 || bulk_total_tokens > crate::state::MAX_PREFILL_CHUNK {
            return false;
        }
        let end_pos = state.seq_pos.saturating_add(bulk_total_tokens);
        state
            .qsa
            .iter()
            .all(|q| end_pos <= q.max_seq && end_pos <= q.gpu_cap)
    }

    /// Evaluate `batch` (`<= 8`) rows of `hc_mixer + lm_head + 2-stage GPU argmax` starting at
    /// token row `row_start` in `state.scratch.h_4stream`, returning greedy argmax token IDs.
    fn eval_bulk_logits_batch(
        &self,
        state: &ModelState,
        row_start: usize,
        batch: usize,
    ) -> Result<Vec<u32>> {
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        let h_byte_off = row_start * 8192 * 2;
        self.encode_hc_mix(&enc, state, self.shared.hc_mixer, batch, false, h_byte_off)?;
        self.encode_lm_head_full(
            &enc,
            &state.scratch.x_mixed,
            0,
            &state.scratch.logits_f32,
            0,
            batch,
        )?;
        MetalContext::barrier_buffers(&enc, &[state.scratch.logits_f32.raw()]);
        self.encode_argmax_2stage(&enc, state, batch)?;
        enc.endEncoding();
        cb.commit();
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;
        Ok(state.scratch.out_ids_u32.as_slice::<u32>(batch).to_vec())
    }

    /// Verify a long verbatim copy candidate `[anchor_tok, drafts[0], ..., drafts[L-1]]` (`L` = 64
    /// or 128) through Pack-of-Pups's fast multi-token prefill forward path:
    /// 1. Flushes any pending lazy GDN commit and captures an exact [`BulkCopyStateSnapshot`].
    /// 2. Runs `[anchor_tok, drafts...]` through all 40 layers keeping full `[T, 8192]` hidden rows.
    /// 3. Computes `hc_mixer + lm_head + argmax` in 8-row batches, stopping immediately at the first
    ///    rejected draft token so no `lm_head` compute is wasted past the first mismatch.
    /// 4. If 100% accepted (`keep == T`), commits with 0 rollback and 0 replay; otherwise restores
    ///    the exact pre-chunk snapshot and replays ONLY the accepted prefix `[anchor, drafts[..n_acc]]`
    ///    so GDN, QSA, and Layer-1 PLE state remain 100% bit-exact.
    pub fn verify_bulk_copy_greedy(
        &mut self,
        state: &mut ModelState,
        anchor_tok: u32,
        drafts: &[u32],
        tap_out: Option<(&MtlBuffer, usize)>,
    ) -> Result<BulkCopyVerifyResult> {
        self.verify_bulk_copy_greedy_with_stop(
            state,
            anchor_tok,
            drafts,
            usize::MAX,
            |_| false,
            tap_out,
        )
    }

    /// Stop-aware variant of [`Self::verify_bulk_copy_greedy`] that also halts LM-head evaluation
    /// and state replay immediately if an accepted draft triggers `is_stop(tok)` or hits `max_emit`.
    pub fn verify_bulk_copy_greedy_with_stop<S>(
        &mut self,
        state: &mut ModelState,
        anchor_tok: u32,
        drafts: &[u32],
        max_emit: usize,
        is_stop: S,
        tap_out: Option<(&MtlBuffer, usize)>,
    ) -> Result<BulkCopyVerifyResult>
    where
        S: FnMut(u32) -> bool,
    {
        if drafts.is_empty() {
            bail!("verify_bulk_copy_greedy requires non-empty drafts");
        }
        let bulk_total = drafts.len() + 1;
        if !self.can_bulk_copy_state(state, bulk_total) {
            bail!(
                "Bulk-copy chunk of {bulk_total} tokens at seq_pos={} exceeds QSA capacity or MAX_PREFILL_CHUNK",
                state.seq_pos
            );
        }

        // 1. Flush any deferred GDN commit, verify GPU health, and capture exact pre-chunk snapshot.
        self.flush_pending_gdn(state)?;
        self.check_gpu_health_for_checkpoint()?;
        let snapshot = BulkCopyStateSnapshot::capture_checked(&self.ctx, state)?;

        let mut bulk_tokens = Vec::with_capacity(bulk_total);
        bulk_tokens.push(anchor_tok);
        bulk_tokens.extend_from_slice(drafts);

        // 2. Run all 40 layers on `bulk_tokens`, keeping final-layer `[T, 8192]` hidden rows.
        state
            .scratch
            .ensure_prefill_capacity(&self.ctx.device, bulk_total)?;
        let _ = self.forward_chunk_impl(
            state,
            &bulk_tokens,
            LogitsMode::None,
            tap_out,
            false,
            true,
            None,
        )?;

        // 3. Evaluate `hc_mixer + lm_head + argmax` in 8-row batches, stopping at first mismatch/stop.
        let batch_size = state.scratch.max_verify.min(MAX_VERIFY_LEN).max(1);
        let (n_accepted, next_token, lm_head_rows_computed, stopped_early) =
            verify_bulk_batches_greedy_with_stop(
                drafts,
                batch_size,
                max_emit,
                is_stop,
                |row_start, batch| self.eval_bulk_logits_batch(state, row_start, batch),
            )?;

        // When stopped early on an accepted EOS/limit draft, only `n_accepted` input tokens
        // (`[anchor, drafts[0..n_accepted-1]]`) should be committed, leaving `drafts[n_accepted-1]`
        // unfed just like standard speculative decode. Otherwise commit `n_accepted + 1` tokens.
        let keep = if stopped_early {
            n_accepted.max(1)
        } else {
            n_accepted + 1
        };

        // 4. Exact rollback: 0 work on 100% full acceptance; exact snapshot restore + prefix replay
        //    on mid-chunk mismatch or early stop.
        let replayed = if keep < bulk_total {
            snapshot.restore(state);
            let _ = self.forward_chunk_impl(
                state,
                &bulk_tokens[..keep],
                LogitsMode::None,
                None,
                false,
                false,
                None,
            )?;
            true
        } else {
            false
        };

        state.scratch.reclaim_prefill_scratch(&self.ctx.device)?;
        if let Some(ref mut ane) = self.ane_prefill {
            ane.release_scratch();
        }
        if let Some(ref mut ane_gdn) = self.ane_gdn {
            ane_gdn.release_scratch();
        }
        state
            .scratch
            .cauchy_prev_top1
            .store(next_token, Ordering::Relaxed);

        Ok(BulkCopyVerifyResult {
            n_accepted,
            keep,
            next_token,
            lm_head_rows_computed,
            replayed,
            stopped_early,
        })
    }

    /// High-level Pack-of-Pups decode-loop integration helper for opt-in `--bulk-copy`:
    ///
    /// Checks `self.bulk_copy && tracker.should_escalate(state.seq_pos, max_remaining)`, looks up
    /// a `>= 64`-token verbatim continuation from `copy_fp` / `prompt_lookup` / `GlobalSamCache`,
    /// chooses `128` or `64` via [`BulkCopyTracker::choose_bulk_len`], runs
    /// [`Self::verify_bulk_copy_greedy_with_stop`], updates `tracker`, and returns the verified
    /// `(drafts, BulkCopyVerifyResult)`. Returns `Ok(None)` when escalation does not trigger or
    /// the continuation is shorter than `64` tokens (caller falls back to normal 7-row copy).
    #[allow(clippy::too_many_arguments)]
    pub fn try_bulk_copy_step<S>(
        &mut self,
        state: &mut ModelState,
        tracker: &mut BulkCopyTracker,
        fed_tokens: &[u32],
        cur_tok: u32,
        max_remaining: usize,
        copy_fp: &crate::dflash::CopyOnlyFastPath,
        global_sam: Option<&GlobalSamCache>,
        is_stop: S,
        tap_out: Option<(&MtlBuffer, usize)>,
    ) -> Result<Option<(Vec<u32>, BulkCopyVerifyResult)>>
    where
        S: FnMut(u32) -> bool,
    {
        if !self.bulk_copy || !tracker.should_escalate(state.seq_pos, max_remaining) {
            return Ok(None);
        }
        let Some(cand) = propose_bulk_copy_continuation(
            fed_tokens,
            cur_tok,
            copy_fp,
            global_sam,
            BULK_COPY_LARGE_LEN.min(max_remaining),
        ) else {
            return Ok(None);
        };
        let bulk_len = tracker.choose_bulk_len(cand.len(), max_remaining);
        if bulk_len == 0 || !self.can_bulk_copy_state(state, bulk_len + 1) {
            return Ok(None);
        }
        let drafts = cand[..bulk_len].to_vec();
        let res = self.verify_bulk_copy_greedy_with_stop(
            state,
            cur_tok,
            &drafts,
            max_remaining,
            is_stop,
            tap_out,
        )?;
        tracker.record_copy_block(bulk_len, res.n_accepted);
        Ok(Some((drafts, res)))
    }

    // =========================================================================
    // Internal Chunk Forward Execution
    // =========================================================================

    fn forward_chunk(
        &mut self,
        state: &mut ModelState,
        tokens: &[u32],
        compute_logits: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        capture_snapshots: bool,
        prefill_hist: Option<&mut PrefillRoutingHistogram>,
    ) -> Result<ForwardOut> {
        self.forward_chunk_impl(
            state,
            tokens,
            compute_logits,
            tap_out,
            capture_snapshots,
            false,
            prefill_hist,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_impl(
        &mut self,
        state: &mut ModelState,
        tokens: &[u32],
        compute_logits: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        capture_snapshots: bool,
        keep_final_layer_hidden: bool,
        mut prefill_hist: Option<&mut PrefillRoutingHistogram>,
    ) -> Result<ForwardOut> {
        let t_len = tokens.len();
        let use_t1_fast = t_len == 1 && !capture_snapshots;
        let is_prefill = t_len > MAX_VERIFY_LEN;

        // Lazily build S=16 Cauchy-Schwarz segment norms once before opening the command buffer
        // on the very first T=1 decode step (0 ms / 0 bytes overhead for B>=2 DFlash-2 runs!).
        let want_cauchy_t1 = t_len == 1
            && state.seq_pos > 0
            && compute_logits != LogitsMode::None
            && self.can_use_cauchy_t1(state);
        if want_cauchy_t1 {
            self.ensure_cauchy_norms_s16()?;
        }

        // Keep `MTLResidencySet` warm at prefill chunk boundaries so macOS never unwires
        // resident weights during multi-second wide prompt prefills (TensorFold `#2725`).
        if is_prefill && self.expert_store.is_resident() {
            self.ctx.register_resident(&[&self.shared_buf]);
        }

        if t_len >= 16 && state.pending_gdn_accept.is_some() {
            self.flush_pending_gdn(state)?;
        }
        let pending_gdn = state.pending_gdn_accept;
        let cur_gdn_bank = state.gdn_log_bank;

        if let Some(ref mut ds2) = state.dspine2
            && capture_snapshots
        {
            ds2.snap_gdn_bnd_valid_count = ds2.gdn_bnd_valid_count;
        }

        // Upload token IDs into unified memory scratch buffer.
        state.scratch.tokens_u32.as_mut_slice::<u32>(t_len).copy_from_slice(tokens);

        // Prepare Layer-1 PLE n-gram indices & async Engram prefetch (runs during Layer 0!).
        let has_ple = self.shared.ple.is_some();
        let engram_gpu_gather = self.engram.supports_gpu_gather();
        if let Some(ple_w) = self.shared.ple {
            if capture_snapshots {
                state.ple.snap_ngram_hist.clear();
                state.ple.snap_ngram_hist.push(state.ple.ngram_ctx[0]);
                state.ple.snap_ngram_hist.push(state.ple.ngram_ctx[1]);
                for &tok in tokens {
                    state.ple.snap_ngram_hist.push(tok as i64);
                }
            }
            if engram_gpu_gather {
                let dst = state.scratch.engram_idx.as_mut_slice::<u32>(t_len * 16);
                EngramTable::compute_ngram_indices_into(
                    tokens,
                    &mut state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                    dst,
                );
            } else if let Some(ref prefetcher) = self.engram_prefetch {
                prefetcher.prefetch_tokens(
                    tokens,
                    &mut state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                    state.scratch.engram_emb.clone(),
                    0,
                );
            } else {
                let indices = EngramTable::compute_ngram_indices(
                    tokens,
                    &mut state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                );
                let dst = state.scratch.engram_emb.as_mut_slice::<u16>(t_len * 2048);
                self.engram.gather_cpu_bf16(&indices, dst)?;
            }
        }

        // ---------------------------------------------------------------------
        // 1. Q8/Q6 Embedding + 4-Stream HC Tiling (SSD stream OR Metal resident)
        //    + Concurrent GPU Engram gather
        // ---------------------------------------------------------------------
        if self.embed.metal_buf().is_none() {
            let _hp_nvme = crate::expert_cache::enter_high_prio_nvme_io();
            let h_dst = state
                .scratch
                .h_4stream
                .as_mut_slice::<u16>(t_len * self.manifest.hidden_size * 4);
            self.embed.gather_tile4_bf16(tokens, h_dst)?;
        }

        let mut cb = self.ctx.new_command_buffer();
        let mut enc = MetalContext::new_concurrent_encoder(&cb);

        {
            if let Some(emb_buf) = self.embed.metal_buf() {
                let emb_p = EmbedQ8Params {
                    t: t_len as u32,
                    d: self.manifest.hidden_size as u32,
                    tile4: 1,
                    vocab_size: self.manifest.vocab_size as u32,
                };
                if self.embed.embed_bits == 6 {
                    let pso_emb = self.ctx.pipeline("embed_q6_tile4")?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_emb,
                        &[
                            (state.scratch.tokens_u32.raw(), 0),
                            (emb_buf.raw(), self.embed.q_or_ql_offset()),
                            (emb_buf.raw(), self.embed.qh_offset()),
                            (emb_buf.raw(), self.embed.s_offset()),
                            (state.scratch.h_4stream.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&emb_p))],
                        (self.manifest.hidden_size.div_ceil(256), t_len, 1),
                        (256, 1, 1),
                    );
                } else {
                    let pso_emb = self.ctx.pipeline("embed_q8_tile4")?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_emb,
                        &[
                            (state.scratch.tokens_u32.raw(), 0),
                            (emb_buf.raw(), self.embed.q_or_ql_offset()),
                            (emb_buf.raw(), self.embed.s_offset()),
                            (state.scratch.h_4stream.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&emb_p))],
                        (self.manifest.hidden_size.div_ceil(256), t_len, 1),
                        (256, 1, 1),
                    );
                }
            }

            if has_ple
                && engram_gpu_gather
                && let Some((trits_lo, trits_hi, scales_f16)) = self.engram.metal_buffers()
            {
                let pso_eng = self.ctx.pipeline("engram_ternary_gather")?;
                let eng_p = EngramGatherParams {
                    num_rows: (t_len * 16) as u32,
                    rows_per_shard: self.engram.rows_per_shard as u32,
                    trits_per_shard: self.engram.trits_bytes_per_shard as u32,
                    pad: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_eng,
                    &[
                        (trits_lo.raw(), 0),
                        (trits_hi.raw(), 0),
                        (scales_f16.raw(), 0),
                        (state.scratch.engram_idx.raw(), 0),
                        (state.scratch.engram_emb.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&eng_p))],
                    (t_len * 16, 1, 1),
                    (128, 1, 1),
                );
            }
            MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw()]);
        }

        // ---------------------------------------------------------------------
        // 2. 40 Transformer Layers
        // ---------------------------------------------------------------------
        let prefill_stream_mode = t_len >= 64 && !self.expert_store.is_resident();
        if let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store {
            if prefill_stream_mode {
                cache.begin_prefill_stream();
                cache.start_prefill_layer_async(0);
            } else {
                // ninfer dynamic bypass absorption: absorb unused prefill bypass tail slots
                // into persistent SLRU capacity during small-T decode (`T <= 8`, +48..+80 slots
                // at 0 extra Metal RAM), and reclaim them automatically for `T > 8` chunks.
                cache.enter_decode_mode_for_batch(t_len);
            }
        }

        let bias_step = if !is_prefill
            && matches!(
                &self.expert_store,
                ExpertStore::BoundedSlru(cache) if cache.router_gap_bias().is_enabled()
            )
        {
            let s = self.router_bias_step;
            self.router_bias_step = self.router_bias_step.wrapping_add(1);
            Some(s)
        } else {
            None
        };

        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            let lw = self.layers[layer_idx];

            // Layer-1 PLE runs BEFORE `attn_hyper_connection`!
            if layer_idx == 1
                && let Some(ple_w) = self.shared.ple
            {
                if !engram_gpu_gather && self.engram_prefetch.is_some() {
                    // Commit Layer 0 asynchronously on GPU while waiting for CPU/NVMe Engram prefetch.
                    enc.endEncoding();
                    cb.commit();
                    if let Some(ref prefetcher) = self.engram_prefetch {
                        prefetcher.wait()?;
                    }
                    cb = self.ctx.new_command_buffer();
                    enc = MetalContext::new_concurrent_encoder(&cb);
                } else if engram_gpu_gather {
                    MetalContext::barrier_buffers(&enc, &[state.scratch.engram_emb.raw()]);
                }
                self.encode_layer1_ple(&enc, state, ple_w, t_len, capture_snapshots)?;
            }

            // A. `attn_hyper_connection`: h_4stream -> hc_normed, hc_inj_w, x_mixed
            self.encode_hc_mix(&enc, state, lw.attn_hc, t_len, true, 0)?;

            // Capture DFlash2 `post_next_hc_mix` tap right AFTER `attn_hyper_connection`!
            if let Some((taps_buf, base_byte_off)) = tap_out
                && let Some(slot) = DFLASH_TAP_LAYERS.iter().position(|&l| l == layer_idx)
            {
                enc.endEncoding();
                let blit = cb
                    .blitCommandEncoder()
                    .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                for t in 0..t_len {
                    let src_off = t * 2048 * 2;
                    let dst_off = base_byte_off + (t * 10240 + slot * 2048) * 2;
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.x_mixed.raw(),
                            src_off,
                            taps_buf.raw(),
                            dst_off,
                            2048 * 2,
                        );
                    }
                }
                blit.endEncoding();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }

            // Capture DSpine2 target state hooks (0 dispatches when `state.dspine2.is_none()`!)
            if let Some(ref ds2) = state.dspine2 {
                if !capture_snapshots
                    && compute_logits != LogitsMode::None
                    && let Some(slot) = DFLASH_TAP_LAYERS.iter().position(|&l| l == layer_idx)
                {
                    enc.endEncoding();
                    let blit = cb
                        .blitCommandEncoder()
                        .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.x_mixed.raw(),
                            (t_len - 1) * 2048 * 2,
                            ds2.aux_prev.raw(),
                            slot * 2048 * 2,
                            2048 * 2,
                        );
                    }
                    blit.endEncoding();
                    enc = MetalContext::new_concurrent_encoder(&cb);
                } else if let Some(slot) =
                    DSpine2TargetHooks::GDN_LAYERS.iter().position(|&l| l == layer_idx)
                {
                    let slot_base = slot * DSpine2TargetHooks::GDN_HIST_ROWS * 2048 * 2;
                    let (src_row, n_rows) = if capture_snapshots {
                        (0usize, t_len)
                    } else {
                        let k = t_len.min(3);
                        (t_len - k, k)
                    };
                    enc.endEncoding();
                    let blit = cb
                        .blitCommandEncoder()
                        .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.x_mixed.raw(),
                            src_row * 2048 * 2,
                            ds2.gdn_bnd_hist.raw(),
                            slot_base + 3 * 2048 * 2,
                            n_rows * 2048 * 2,
                        );
                    }
                    blit.endEncoding();
                    enc = MetalContext::new_concurrent_encoder(&cb);
                } else if let Some(qslot) =
                    DSpine2TargetHooks::QSA_LAYERS.iter().position(|&l| l == layer_idx)
                {
                    if capture_snapshots {
                        enc.endEncoding();
                        let blit = cb
                            .blitCommandEncoder()
                            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                        unsafe {
                            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                state.scratch.x_mixed.raw(),
                                0,
                                ds2.qsa_query_stage.raw(),
                                qslot * MAX_VERIFY_LEN * 2048 * 2,
                                t_len * 2048 * 2,
                            );
                        }
                        blit.endEncoding();
                        enc = MetalContext::new_concurrent_encoder(&cb);
                    } else if compute_logits != LogitsMode::None {
                        enc.endEncoding();
                        let blit = cb
                            .blitCommandEncoder()
                            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                        unsafe {
                            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                state.scratch.x_mixed.raw(),
                                (t_len - 1) * 2048 * 2,
                                ds2.qsa_query_prev.raw(),
                                qslot * 2048 * 2,
                                2048 * 2,
                            );
                        }
                        blit.endEncoding();
                        enc = MetalContext::new_concurrent_encoder(&cb);
                    }
                }
            }

            // B. Sequence Mixing: GDN (30 layers) or QSA (10 layers) -> sub_out
            let skip_post_kv = !keep_final_layer_hidden
                && should_skip_final_layer_post_kv(
                    layer_idx,
                    num_layers,
                    compute_logits,
                    tap_out.is_some(),
                    capture_snapshots,
                );
            match lw.attn {
                AttnWeights::Gdn(gdn_w) => {
                    (cb, enc) = self.encode_gdn_layer(
                        cb,
                        enc,
                        state,
                        gdn_w,
                        t_len,
                        use_t1_fast,
                        is_prefill,
                        capture_snapshots,
                        cur_gdn_bank,
                        pending_gdn,
                        skip_post_kv,
                        true,
                        false,
                    )?;
                }
                AttnWeights::Qsa(qsa_w) => {
                    (cb, enc) = self.encode_qsa_layer(
                        cb,
                        enc,
                        state,
                        qsa_w,
                        t_len,
                        is_prefill,
                        capture_snapshots,
                        skip_post_kv,
                        true,
                        false,
                    )?;
                }
            }

            // TensorFold `#11820`: on non-final prefill chunks (`LogitsMode::None`), after
            // layer `num_layers - 1` has committed its KV/GDN state, its post-KV residual
            // and MoE FFN are never read by any subsequent layer or LM head — skip with 0-ULP!
            if skip_post_kv {
                continue;
            }

            // C + D. Fused residual inject (`h_4stream += hc_inj_w * sub_out`) + `mlp_hyper_connection`
            // prologue (RMSNorm + next `hc_inj_w`) in ONE dispatch (eliminating 40 launches & DRAM round-trips!)
            self.encode_hc_inject_and_mix(&enc, state, lw.mlp_hc, t_len, true)?;

            // E. MoE (8 routed 9-bit LUT experts || Q8 shared expert) + fused 4-stream HC inject!
            let prefetch_next_moe = layer_idx + 1 < num_layers
                && !(!keep_final_layer_hidden
                    && should_skip_final_layer_post_kv(
                        layer_idx + 1,
                        num_layers,
                        compute_logits,
                        tap_out.is_some(),
                        capture_snapshots,
                    ));
            (cb, enc) = self.encode_moe_layer(
                cb,
                enc,
                state,
                layer_idx,
                lw.moe,
                t_len,
                use_t1_fast,
                is_prefill,
                prefetch_next_moe,
                bias_step,
                prefill_hist.as_deref_mut(),
            )?;
        }

        // ---------------------------------------------------------------------
        // 3. Final HC Mixer + LM Head + GPU ArgMax (Cauchy-Schwarz fast path for T == 1 decode)
        // ---------------------------------------------------------------------
        let mut used_cauchy_t1 = false;
        let logits_rows = match compute_logits {
            LogitsMode::None => 0usize,
            LogitsMode::LastTokenOnly => {
                let last_h_byte_off = (t_len - 1) * 8192 * 2;
                self.encode_hc_mix(&enc, state, self.shared.hc_mixer, 1, false, last_h_byte_off)?;
                if want_cauchy_t1 && self.lm_head_norms_s16.is_some() {
                    let prev_top1 = state.scratch.cauchy_prev_top1.load(Ordering::Relaxed);
                    self.encode_lm_head_cauchy_t1(
                        &enc,
                        state,
                        &state.scratch.x_mixed,
                        0,
                        prev_top1,
                        false,
                    )?;
                    used_cauchy_t1 = true;
                } else {
                    self.encode_lm_head_full(
                        &enc,
                        &state.scratch.x_mixed,
                        0,
                        &state.scratch.logits_f32,
                        0,
                        1,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.logits_f32.raw()]);
                    self.encode_argmax_2stage(&enc, state, 1)?;
                }
                1usize
            }
            LogitsMode::AllTokens => {
                self.encode_hc_mix(&enc, state, self.shared.hc_mixer, t_len, false, 0)?;
                if want_cauchy_t1 && self.lm_head_norms_s16.is_some() {
                    let prev_top1 = state.scratch.cauchy_prev_top1.load(Ordering::Relaxed);
                    self.encode_lm_head_cauchy_t1(
                        &enc,
                        state,
                        &state.scratch.x_mixed,
                        0,
                        prev_top1,
                        false,
                    )?;
                    used_cauchy_t1 = true;
                } else {
                    self.encode_lm_head_full(
                        &enc,
                        &state.scratch.x_mixed,
                        0,
                        &state.scratch.logits_f32,
                        0,
                        t_len,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.logits_f32.raw()]);
                    self.encode_argmax_2stage(&enc, state, t_len)?;
                }
                t_len
            }
        };

        enc.endEncoding();
        cb.commit();
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;

        // Soundness guard: if Cauchy-Schwarz encountered non-finite `x` or survivor overflow
        // (`meta[1] > CAUCHY_MAX_SURV`), transparently fall back to full `lm_head` + 2-stage argmax.
        if used_cauchy_t1
            && state.scratch.cauchy_meta_u32.as_slice::<u32>(4)[1] > CAUCHY_MAX_SURV as u32
        {
            let fb_cb = self.ctx.new_command_buffer();
            let fb_enc = MetalContext::new_serial_encoder(&fb_cb);
            self.encode_lm_head_full(
                &fb_enc,
                &state.scratch.x_mixed,
                0,
                &state.scratch.logits_f32,
                0,
                1,
            )?;
            MetalContext::barrier_buffers(&fb_enc, &[state.scratch.logits_f32.raw()]);
            self.encode_argmax_2stage(&fb_enc, state, 1)?;
            fb_enc.endEncoding();
            fb_cb.commit();
            self.ctx
                .wait_completed_if_checked(&fb_cb, self.expert_store.is_resident())
                .map_err(|e| anyhow!(e))?;
            used_cauchy_t1 = false;
        }

        if pending_gdn.is_some() {
            state.pending_gdn_accept = None;
            if let Some(ref mut ds2) = state.dspine2 {
                ds2.gdn_eager_flushed = [false; 2];
            }
        }

        // Update DSpine2 rolling GDN boundary history (non-verify) and final `h_prev` from `x_mixed`!
        if let Some(ref mut ds2) = state.dspine2 {
            if !capture_snapshots {
                let k = t_len.min(3);
                let hist_stride = DSpine2TargetHooks::GDN_HIST_ROWS * 2048;
                let hist = ds2.gdn_bnd_hist.as_mut_slice::<u16>(2 * hist_stride);
                for slot in 0..2usize {
                    let base = slot * hist_stride;
                    hist.copy_within(base + k * 2048..base + (3 + k) * 2048, base);
                }
                ds2.gdn_bnd_valid_count = (ds2.gdn_bnd_valid_count + t_len).min(3);
            }
            match compute_logits {
                LogitsMode::None => {}
                LogitsMode::LastTokenOnly => {
                    let src = state.scratch.x_mixed.as_slice::<u16>(2048);
                    ds2.h_prev.as_mut_slice::<u16>(2048).copy_from_slice(src);
                }
                LogitsMode::AllTokens => {
                    if capture_snapshots {
                        let src = state.scratch.x_mixed.as_slice::<u16>(t_len * 2048);
                        ds2.h_prev_stage
                            .as_mut_slice::<u16>(t_len * 2048)
                            .copy_from_slice(src);
                    } else {
                        let src = &state.scratch.x_mixed.as_slice::<u16>(t_len * 2048)
                            [(t_len - 1) * 2048..t_len * 2048];
                        ds2.h_prev.as_mut_slice::<u16>(2048).copy_from_slice(src);
                    }
                }
            }
        }

        if prefill_stream_mode
            && let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
        {
            cache.end_prefill_stream();
        }

        // Finalize QSA snapshot tail backups on CPU after verify GPU completion.
        if capture_snapshots {
            for qsa in &mut state.qsa {
                let total_rows = qsa.snap_tail_len + t_len;
                let total_elems = total_rows * 128;
                qsa.snap_raw_tail_backup.clear();
                qsa.snap_raw_tail_backup
                    .extend_from_slice(qsa.idx_raw_tail.as_slice::<u16>(total_elems));
                let n_new_blks = total_rows / 4;
                let new_tail = total_rows % 4;
                if n_new_blks > 0 && new_tail > 0 {
                    let src_start = n_new_blks * 4 * 128;
                    let dst = qsa.idx_raw_tail.as_mut_slice::<u16>(new_tail * 128);
                    dst.copy_from_slice(&qsa.snap_raw_tail_backup[src_start..total_elems]);
                }
            }
        }

        state.seq_pos += t_len;

        let argmax_ids = if logits_rows > 0 {
            let ids = state.scratch.out_ids_u32.as_slice::<u32>(logits_rows).to_vec();
            if let Some(&last_id) = ids.last() {
                state.scratch.cauchy_prev_top1.store(last_id, Ordering::Relaxed);
            }
            ids
        } else {
            Vec::new()
        };

        let lazy_logits = if used_cauchy_t1 {
            self.lazy_logits_tpl.as_ref().map(|tpl| LazyLogitsHandle {
                tpl: Arc::clone(tpl),
                materialized: Arc::new(AtomicBool::new(false)),
            })
        } else {
            None
        };

        Ok(ForwardOut {
            argmax_ids,
            logits_rows,
            lazy_logits,
        })
    }

    /// Causal Chunk-Pair ANE/GPU Pipeline (`PEWTER_ANE_CHUNK_PIPE=1`, `jundot/omlx` `2b73d25a` / PR #6808).
    ///
    /// Executes two equal-length ANE-bucketed chunks `(tokens_0, tokens_1)` layer-by-layer in
    /// strict causal order while overlapping the fused ANE attention-input projections
    /// (`in_proj_qkvz` on GDN; `in_proj_qkv` on QSA) for `chunk_1` asynchronously on the Neural
    /// Engine while Metal GPU executes attention/GDN/MoE for `chunk_0`.
    ///
    /// Reuses existing `PupAnePrefill` dynamic-weight MIL programs (zero static-weight RAM bloat)
    /// and releases the ephemeral `chunk_1` activation scratch immediately upon return.
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_pair_ane_pipelined(
        &mut self,
        state: &mut ModelState,
        tokens_0: &[u32],
        tokens_1: &[u32],
        compute_logits: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        mut prefill_hist: Option<&mut PrefillRoutingHistogram>,
    ) -> Result<ForwardOut> {
        let chunk_len = tokens_0.len();
        if chunk_len != tokens_1.len() || !PupAnePrefill::is_bucket(chunk_len) {
            bail!(
                "forward_chunk_pair_ane_pipelined requires equal ANE-bucket chunk lengths, got {} and {}",
                tokens_0.len(),
                tokens_1.len()
            );
        }

        if self.expert_store.is_resident() {
            self.ctx.register_resident(&[&self.shared_buf]);
        }
        if state.pending_gdn_accept.is_some() {
            self.flush_pending_gdn(state)?;
        }

        let hidden = self.manifest.hidden_size;
        let has_ple = self.shared.ple.is_some();
        let engram_gpu_gather = self.engram.supports_gpu_gather();

        // Ephemeral `chunk_1` buffers (dropped on exit: 0 B steady-state decode RAM).
        let mut h_4stream_c1 = MtlBuffer::alloc(&self.ctx.device, chunk_len * hidden * 4 * 2)?;
        let mut engram_emb_c1 = if has_ple {
            Some(MtlBuffer::alloc(&self.ctx.device, chunk_len * 2048 * 2)?)
        } else {
            None
        };
        let tokens_c1_buf = MtlBuffer::from_slice(&self.ctx.device, tokens_1)?;
        let engram_idx_c1 = if has_ple && engram_gpu_gather {
            Some(MtlBuffer::alloc(&self.ctx.device, chunk_len * 16 * 4)?)
        } else {
            None
        };

        // Upload `chunk_0` tokens and compute Layer-1 PLE n-gram indices causally (`chunk_0` then `chunk_1`).
        state
            .scratch
            .tokens_u32
            .as_mut_slice::<u32>(chunk_len)
            .copy_from_slice(tokens_0);
        if let Some(ple_w) = self.shared.ple {
            if engram_gpu_gather {
                let dst0 = state.scratch.engram_idx.as_mut_slice::<u32>(chunk_len * 16);
                EngramTable::compute_ngram_indices_into(
                    tokens_0,
                    &mut state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                    dst0,
                );
                if let Some(ref idx1_buf) = engram_idx_c1 {
                    let dst1 = idx1_buf.as_mut_slice::<u32>(chunk_len * 16);
                    EngramTable::compute_ngram_indices_into(
                        tokens_1,
                        &mut state.ple.ngram_ctx,
                        &ple_w.multipliers,
                        &ple_w.vocab_sizes,
                        &ple_w.offsets,
                        dst1,
                    );
                }
            } else {
                let idx0 = EngramTable::compute_ngram_indices(
                    tokens_0,
                    &mut state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                );
                let dst0 = state.scratch.engram_emb.as_mut_slice::<u16>(chunk_len * 2048);
                self.engram.gather_cpu_bf16(&idx0, dst0)?;

                let idx1 = EngramTable::compute_ngram_indices(
                    tokens_1,
                    &mut state.ple.ngram_ctx,
                    &ple_w.multipliers,
                    &ple_w.vocab_sizes,
                    &ple_w.offsets,
                );
                if let Some(ref mut emb1) = engram_emb_c1 {
                    let dst1 = emb1.as_mut_slice::<u16>(chunk_len * 2048);
                    self.engram.gather_cpu_bf16(&idx1, dst1)?;
                }
            }
        }

        // Gather embeddings for BOTH `chunk_0` (`state.scratch.h_4stream`) and `chunk_1` (`h_4stream_c1`).
        if self.embed.metal_buf().is_none() {
            let _hp_nvme = crate::expert_cache::enter_high_prio_nvme_io();
            let h0_dst = state
                .scratch
                .h_4stream
                .as_mut_slice::<u16>(chunk_len * hidden * 4);
            self.embed.gather_tile4_bf16(tokens_0, h0_dst)?;
            let h1_dst = h_4stream_c1.as_mut_slice::<u16>(chunk_len * hidden * 4);
            self.embed.gather_tile4_bf16(tokens_1, h1_dst)?;
        }

        let mut cb = self.ctx.new_command_buffer();
        let mut enc = MetalContext::new_concurrent_encoder(&cb);
        if let Some(emb_buf) = self.embed.metal_buf() {
            let emb_p = EmbedQ8Params {
                t: chunk_len as u32,
                d: hidden as u32,
                tile4: 1,
                vocab_size: self.manifest.vocab_size as u32,
            };
            if self.embed.embed_bits == 6 {
                let pso_emb = self.ctx.pipeline("embed_q6_tile4")?;
                for (tok_b, h_b) in [
                    (&state.scratch.tokens_u32, &state.scratch.h_4stream),
                    (&tokens_c1_buf, &h_4stream_c1),
                ] {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_emb,
                        &[
                            (tok_b.raw(), 0),
                            (emb_buf.raw(), self.embed.q_or_ql_offset()),
                            (emb_buf.raw(), self.embed.qh_offset()),
                            (emb_buf.raw(), self.embed.s_offset()),
                            (h_b.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&emb_p))],
                        (hidden.div_ceil(256), chunk_len, 1),
                        (256, 1, 1),
                    );
                }
            } else {
                let pso_emb = self.ctx.pipeline("embed_q8_tile4")?;
                for (tok_b, h_b) in [
                    (&state.scratch.tokens_u32, &state.scratch.h_4stream),
                    (&tokens_c1_buf, &h_4stream_c1),
                ] {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_emb,
                        &[
                            (tok_b.raw(), 0),
                            (emb_buf.raw(), self.embed.q_or_ql_offset()),
                            (emb_buf.raw(), self.embed.s_offset()),
                            (h_b.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&emb_p))],
                        (hidden.div_ceil(256), chunk_len, 1),
                        (256, 1, 1),
                    );
                }
            }
        }
        if has_ple
            && engram_gpu_gather
            && let Some((trits_lo, trits_hi, scales_f16)) = self.engram.metal_buffers()
        {
            let pso_eng = self.ctx.pipeline("engram_ternary_gather")?;
            let eng_p = EngramGatherParams {
                num_rows: (chunk_len * 16) as u32,
                rows_per_shard: self.engram.rows_per_shard as u32,
                trits_per_shard: self.engram.trits_bytes_per_shard as u32,
                pad: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_eng,
                &[
                    (trits_lo.raw(), 0),
                    (trits_hi.raw(), 0),
                    (scales_f16.raw(), 0),
                    (state.scratch.engram_idx.raw(), 0),
                    (state.scratch.engram_emb.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&eng_p))],
                (chunk_len * 16, 1, 1),
                (128, 1, 1),
            );
            if let (Some(idx1), Some(emb1)) = (engram_idx_c1.as_ref(), engram_emb_c1.as_ref()) {
                MetalContext::dispatch_1d(
                    &enc,
                    pso_eng,
                    &[
                        (trits_lo.raw(), 0),
                        (trits_hi.raw(), 0),
                        (scales_f16.raw(), 0),
                        (idx1.raw(), 0),
                        (emb1.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&eng_p))],
                    (chunk_len * 16, 1, 1),
                    (128, 1, 1),
                );
            }
        }
        MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw(), h_4stream_c1.raw()]);

        let prefill_stream_mode = !self.expert_store.is_resident();
        if let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
            && prefill_stream_mode
        {
            cache.begin_prefill_stream();
            cache.start_prefill_layer_async(0);
        }

        let num_layers = self.layers.len();
        for layer_idx in 0..num_layers {
            let lw = self.layers[layer_idx];

            // Layer-1 PLE runs causally for `chunk_0` then `chunk_1` BEFORE Layer 1's `attn_hc`.
            if layer_idx == 1
                && let Some(ple_w) = self.shared.ple
            {
                if engram_gpu_gather {
                    MetalContext::barrier_buffers(&enc, &[state.scratch.engram_emb.raw()]);
                }
                self.encode_layer1_ple(&enc, state, ple_w, chunk_len, false)?;
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
                if let Some(ref mut emb1) = engram_emb_c1 {
                    std::mem::swap(&mut state.scratch.engram_emb, emb1);
                }
                if engram_gpu_gather {
                    MetalContext::barrier_buffers(&enc, &[state.scratch.engram_emb.raw()]);
                }
                self.encode_layer1_ple(&enc, state, ple_w, chunk_len, false)?;
                if let Some(ref mut emb1) = engram_emb_c1 {
                    std::mem::swap(&mut state.scratch.engram_emb, emb1);
                }
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
            }

            // 1. Compute `chunk_1`'s `attn_hc` (`x_mixed`) and prepare `chunk_1`'s fused attention-input
            //    projection (`in_proj_qkvz` on GDN; `in_proj_qkv` on QSA) for async ANE execution!
            let (qkv_m, qkv_w) = match lw.attn {
                AttnWeights::Gdn(g) => (12288usize, g.qkvz),
                AttnWeights::Qsa(q) => (9216usize, q.qkv),
            };
            let (ane_slot, ane_frame, ane_rows, gpu_rows) = {
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
                self.encode_hc_mix(&enc, state, lw.attn_hc, chunk_len, true, 0)?;
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);

                let ane = self
                    .ane_prefill
                    .as_mut()
                    .ok_or_else(|| anyhow!("PupAnePrefill missing in chunk-pair pipeline"))?;
                let ane_rows = ane.qkv_ane_rows();
                let gpu_rows = qkv_m - ane_rows;
                let (slot, x_surf_buf, w_surf_buf) = match &mut ane.pool_qkv {
                    PupAnePool::DoubleBuf(db) => {
                        let (s, pref) = db.prepare_next_slot(
                            &self.ctx.device,
                            chunk_len,
                            2048,
                            ane_rows,
                            1,
                            1,
                        )?;
                        (
                            Some(s),
                            pref.x_surfs()[0].mtl_buf().clone(),
                            pref.w_surfs()[0].mtl_buf().clone(),
                        )
                    }
                    PupAnePool::Single(p) => {
                        p.prepare(&self.ctx.device, chunk_len, 2048, ane_rows, 1, 1)?;
                        (
                            None,
                            p.x_surfs()[0].mtl_buf().clone(),
                            p.w_surfs()[0].mtl_buf().clone(),
                        )
                    }
                };
                ane.bridge.encode_bf16_to_fp16_tile(
                    &enc,
                    &state.scratch.x_mixed,
                    0,
                    &x_surf_buf,
                    chunk_len,
                    2048,
                    0,
                    2048,
                );
                ane.bridge.encode_dequant_q8_tile(
                    &enc,
                    &self.shared_buf,
                    qkv_w.q,
                    &self.shared_buf,
                    qkv_w.s,
                    &w_surf_buf,
                    qkv_m,
                    2048,
                    gpu_rows,
                    0,
                    ane_rows,
                    2048,
                )?;
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();

                let frame = if let Some(s) = slot {
                    let ane = self.ane_prefill.as_mut().unwrap();
                    match &mut ane.pool_qkv {
                        PupAnePool::DoubleBuf(db) => Some((s, db.submit_eval_async(s, 1))),
                        PupAnePool::Single(_) => unreachable!(),
                    }
                } else {
                    None
                };
                (slot, frame, ane_rows, gpu_rows)
            };

            // 2. CONCURRENTLY while ANE evaluates `chunk_1`'s fused attention-input projection,
            //    Metal GPU runs the ENTIRE Layer `layer_idx` (`attn_hc`, GDN/QSA, `mlp_hc`, MoE) for `chunk_0`!
            cb = self.ctx.new_command_buffer();
            enc = MetalContext::new_concurrent_encoder(&cb);
            self.encode_hc_mix(&enc, state, lw.attn_hc, chunk_len, true, 0)?;

            if let Some((taps_buf, base_byte_off)) = tap_out
                && let Some(slot_i) = DFLASH_TAP_LAYERS.iter().position(|&l| l == layer_idx)
            {
                enc.endEncoding();
                let blit = cb
                    .blitCommandEncoder()
                    .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                for t in 0..chunk_len {
                    let src_off = t * 2048 * 2;
                    let dst_off = base_byte_off + (t * 10240 + slot_i * 2048) * 2;
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.x_mixed.raw(),
                            src_off,
                            taps_buf.raw(),
                            dst_off,
                            2048 * 2,
                        );
                    }
                }
                blit.endEncoding();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }

            let skip_c0_post_kv = should_skip_final_layer_post_kv(
                layer_idx,
                num_layers,
                LogitsMode::None,
                tap_out.is_some(),
                false,
            );
            match lw.attn {
                AttnWeights::Gdn(gdn_w) => {
                    (cb, enc) = self.encode_gdn_layer(
                        cb,
                        enc,
                        state,
                        gdn_w,
                        chunk_len,
                        false,
                        true,
                        false,
                        0,
                        None,
                        skip_c0_post_kv,
                        false,
                        false,
                    )?;
                }
                AttnWeights::Qsa(qsa_w) => {
                    (cb, enc) = self.encode_qsa_layer(
                        cb,
                        enc,
                        state,
                        qsa_w,
                        chunk_len,
                        true,
                        false,
                        skip_c0_post_kv,
                        false,
                        false,
                    )?;
                }
            }
            if !skip_c0_post_kv {
                self.encode_hc_inject_and_mix(&enc, state, lw.mlp_hc, chunk_len, true)?;
                (cb, enc) = self.encode_moe_layer(
                    cb,
                    enc,
                    state,
                    layer_idx,
                    lw.moe,
                    chunk_len,
                    false,
                    true,
                    false,
                    None,
                    prefill_hist.as_deref_mut(),
                )?;
            }
            // Commit `chunk_0` asynchronously so GPU continues finishing `chunk_0` while we sync ANE!
            enc.endEncoding();
            cb.commit();

            // 3. Synchronize `chunk_1`'s already-overlapped ANE projection (`gpu_rows..qkv_m`).
            let y_ane_buf = {
                let ane = self.ane_prefill.as_ref().unwrap();
                match (&ane.pool_qkv, ane_slot, ane_frame) {
                    (PupAnePool::DoubleBuf(db), Some(s), Some((_, target_frame))) => {
                        let _snap = db.wait_eval(target_frame)?;
                        db.slot(s).y_surfs()[0].mtl_buf().clone()
                    }
                    (PupAnePool::Single(p), None, None) => {
                        p.eval_tiles(1)?;
                        p.y_surfs()[0].mtl_buf().clone()
                    }
                    _ => unreachable!(),
                }
            };

            // 4. Execute `chunk_1` for Layer `layer_idx` (strictly after `chunk_0` on the same FIFO queue!):
            //    recompute `chunk_1`'s `x_mixed` + GPU `0..gpu_rows` + companion (`ab`/`idx_qk`) + scatter ANE rows,
            //    then run `chunk_1`'s causal GDN/QSA + `mlp_hc` + MoE!
            cb = self.ctx.new_command_buffer();
            enc = MetalContext::new_concurrent_encoder(&cb);
            std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
            self.encode_hc_mix(&enc, state, lw.attn_hc, chunk_len, true, 0)?;

            if let Some((taps_buf, base_byte_off)) = tap_out
                && let Some(slot_i) = DFLASH_TAP_LAYERS.iter().position(|&l| l == layer_idx)
            {
                let c1_tap_base = base_byte_off + chunk_len * 10240 * 2;
                enc.endEncoding();
                let blit = cb
                    .blitCommandEncoder()
                    .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                for t in 0..chunk_len {
                    let src_off = t * 2048 * 2;
                    let dst_off = c1_tap_base + (t * 10240 + slot_i * 2048) * 2;
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.x_mixed.raw(),
                            src_off,
                            taps_buf.raw(),
                            dst_off,
                            2048 * 2,
                        );
                    }
                }
                blit.endEncoding();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }

            self.encode_q8_prefill_strided(
                &enc,
                &state.scratch.x_mixed,
                0,
                qkv_w,
                &state.scratch.qkvz,
                0,
                gpu_rows,
                qkv_m,
                2048,
                chunk_len,
            )?;
            let ane_bridge_ref = &self.ane_prefill.as_ref().unwrap().bridge;
            ane_bridge_ref.encode_accum_fp16_to_bf16(
                &enc,
                &y_ane_buf,
                &state.scratch.qkvz,
                0,
                chunk_len,
                qkv_m,
                gpu_rows,
                ane_rows,
                ane_rows,
                false,
            );
            match lw.attn {
                AttnWeights::Gdn(gdn_w) => {
                    self.encode_bf16_linear(
                        &enc,
                        &state.scratch.x_mixed,
                        gdn_w.ab,
                        &state.scratch.gdn_ab,
                        64,
                        2048,
                        chunk_len,
                        false,
                    )?;
                    MetalContext::barrier_buffers(
                        &enc,
                        &[state.scratch.qkvz.raw(), state.scratch.gdn_ab.raw()],
                    );
                }
                AttnWeights::Qsa(qsa_w) => {
                    self.encode_bf16_linear(
                        &enc,
                        &state.scratch.x_mixed,
                        qsa_w.idx_qk,
                        &state.scratch.idx_qk,
                        640,
                        2048,
                        chunk_len,
                        false,
                    )?;
                    MetalContext::barrier_buffers(
                        &enc,
                        &[state.scratch.qkvz.raw(), state.scratch.idx_qk.raw()],
                    );
                }
            }

            let skip_c1_post_kv = should_skip_final_layer_post_kv(
                layer_idx,
                num_layers,
                compute_logits,
                tap_out.is_some(),
                false,
            );
            match lw.attn {
                AttnWeights::Gdn(gdn_w) => {
                    (cb, enc) = self.encode_gdn_layer(
                        cb,
                        enc,
                        state,
                        gdn_w,
                        chunk_len,
                        false,
                        true,
                        false,
                        0,
                        None,
                        skip_c1_post_kv,
                        false,
                        true,
                    )?;
                }
                AttnWeights::Qsa(qsa_w) => {
                    (cb, enc) = self.encode_qsa_layer(
                        cb,
                        enc,
                        state,
                        qsa_w,
                        chunk_len,
                        true,
                        false,
                        skip_c1_post_kv,
                        false,
                        true,
                    )?;
                }
            }
            if !skip_c1_post_kv {
                self.encode_hc_inject_and_mix(&enc, state, lw.mlp_hc, chunk_len, true)?;
                let prefetch_next = layer_idx + 1 < num_layers;
                (cb, enc) = self.encode_moe_layer(
                    cb,
                    enc,
                    state,
                    layer_idx,
                    lw.moe,
                    chunk_len,
                    false,
                    true,
                    prefetch_next,
                    None,
                    prefill_hist.as_deref_mut(),
                )?;
            }
            std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
        }

        // Final HC mixer + LM head on `chunk_1` (the causal tail of the pair) when logits requested.
        let logits_rows = match compute_logits {
            LogitsMode::None => 0usize,
            LogitsMode::LastTokenOnly => {
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
                let last_h_byte_off = (chunk_len - 1) * 8192 * 2;
                self.encode_hc_mix(&enc, state, self.shared.hc_mixer, 1, false, last_h_byte_off)?;
                self.encode_lm_head_full(
                    &enc,
                    &state.scratch.x_mixed,
                    0,
                    &state.scratch.logits_f32,
                    0,
                    1,
                )?;
                MetalContext::barrier_buffers(&enc, &[state.scratch.logits_f32.raw()]);
                self.encode_argmax_2stage(&enc, state, 1)?;
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
                1usize
            }
            LogitsMode::AllTokens => {
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
                self.encode_hc_mix(&enc, state, self.shared.hc_mixer, chunk_len, false, 0)?;
                self.encode_lm_head_full(
                    &enc,
                    &state.scratch.x_mixed,
                    0,
                    &state.scratch.logits_f32,
                    0,
                    chunk_len,
                )?;
                MetalContext::barrier_buffers(&enc, &[state.scratch.logits_f32.raw()]);
                self.encode_argmax_2stage(&enc, state, chunk_len)?;
                std::mem::swap(&mut state.scratch.h_4stream, &mut h_4stream_c1);
                chunk_len
            }
        };

        enc.endEncoding();
        cb.commit();
        self.ctx
            .wait_completed_if_checked(&cb, self.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;

        if prefill_stream_mode
            && let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
        {
            cache.end_prefill_stream();
        }

        state.seq_pos += chunk_len * 2;
        let argmax_ids = if logits_rows > 0 {
            let ids = state.scratch.out_ids_u32.as_slice::<u32>(logits_rows).to_vec();
            if let Some(&last_id) = ids.last() {
                state.scratch.cauchy_prev_top1.store(last_id, Ordering::Relaxed);
            }
            ids
        } else {
            Vec::new()
        };

        Ok(ForwardOut {
            argmax_ids,
            logits_rows,
            lazy_logits: None,
        })
    }

    /// Cold-DRAM per-component GPU breakdown across all 40 layers for `t_len` in {1, 8, 512}.
    pub fn profile_breakdown(&mut self, state: &mut ModelState, t_len: usize) -> Result<()> {
        if t_len > MAX_VERIFY_LEN {
            state
                .scratch
                .ensure_prefill_capacity(&self.ctx.device, t_len)?;
        }
        let is_prefill = t_len > MAX_VERIFY_LEN;
        let use_t1 = t_len == 1;

        let time_op = |f: &mut dyn FnMut(&mut Self, &mut ModelState) -> Result<()>,
                       eng: &mut Self,
                       st: &mut ModelState,
                       iters: usize|
         -> Result<f64> {
            f(eng, st)?; // warmup
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f(eng, st)?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64))
        };

        let iters = if t_len >= 64 { 2 } else { 4 };

        // 1. 81x HC
        let hc_ms = time_op(
            &mut |eng, st| {
                let cb = eng.ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                for l in 0..eng.layers.len() {
                    let lw = eng.layers[l];
                    eng.encode_hc_mix(&enc, st, lw.attn_hc, t_len, true, 0)?;
                    eng.encode_hc_mix(&enc, st, lw.mlp_hc, t_len, true, 0)?;
                }
                eng.encode_hc_mix(&enc, st, eng.shared.hc_mixer, t_len.min(1), false, 0)?;
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer_if(&cb, eng.expert_store.is_resident());
                Ok(())
            },
            self,
            state,
            iters,
        )?;

        // 2. 30x GDN
        self.flush_pending_gdn(state)?;
        let gdn_ms = time_op(
            &mut |eng, st| {
                let mut cb = eng.ctx.new_command_buffer();
                let mut enc = MetalContext::new_concurrent_encoder(&cb);
                for l in 0..eng.layers.len() {
                    if let AttnWeights::Gdn(gdn_w) = eng.layers[l].attn {
                        (cb, enc) = eng.encode_gdn_layer(
                            cb, enc, st, gdn_w, t_len, use_t1, is_prefill, false, 0, None, false,
                            true, false,
                        )?;
                    }
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer_if(&cb, eng.expert_store.is_resident());
                Ok(())
            },
            self,
            state,
            iters,
        )?;

        // 3. 10x QSA (reset offsets each iter so KV cache doesn't overflow)
        let qsa_ms = time_op(
            &mut |eng, st| {
                for q in &mut st.qsa {
                    q.offset = 64;
                    q.n_pooled = 16;
                    q.tail_len = 0;
                }
                let mut cb = eng.ctx.new_command_buffer();
                let mut enc = MetalContext::new_concurrent_encoder(&cb);
                for l in 0..eng.layers.len() {
                    if let AttnWeights::Qsa(qsa_w) = eng.layers[l].attn {
                        (cb, enc) = eng.encode_qsa_layer(
                            cb, enc, st, qsa_w, t_len, is_prefill, false, false, true, false,
                        )?;
                    }
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer_if(&cb, eng.expert_store.is_resident());
                Ok(())
            },
            self,
            state,
            iters,
        )?;

        // 4. 40x MoE
        let moe_ms = time_op(
            &mut |eng, st| {
                let mut cb = eng.ctx.new_command_buffer();
                let mut enc = MetalContext::new_concurrent_encoder(&cb);
                for l in 0..eng.layers.len() {
                    let moe_w = eng.layers[l].moe;
                    (cb, enc) = eng.encode_moe_layer(
                        cb,
                        enc,
                        st,
                        l,
                        moe_w,
                        t_len,
                        use_t1,
                        is_prefill,
                        l + 1 < eng.layers.len(),
                        None,
                        None,
                    )?;
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer_if(&cb, eng.expert_store.is_resident());
                Ok(())
            },
            self,
            state,
            iters,
        )?;

        // 5. LM head (1 row for prefill/T=1, 8 rows for T=8)
        let lm_b = if is_prefill { 1 } else { t_len };
        let lm_ms = time_op(
            &mut |eng, st| {
                let cb = eng.ctx.new_command_buffer();
                let enc = MetalContext::new_concurrent_encoder(&cb);
                eng.encode_lm_head_full(
                    &enc,
                    &st.scratch.x_mixed,
                    0,
                    &st.scratch.logits_f32,
                    0,
                    lm_b,
                )?;
                MetalContext::barrier_buffers(&enc, &[st.scratch.logits_f32.raw()]);
                eng.encode_argmax_2stage(&enc, st, lm_b)?;
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer_if(&cb, eng.expert_store.is_resident());
                Ok(())
            },
            self,
            state,
            iters,
        )?;

        if let Some(ref mut ane) = self.ane_prefill {
            ane.release_scratch();
        }
        if let Some(ref mut ane_gdn) = self.ane_gdn {
            ane_gdn.release_scratch();
        }
        let sum = hc_ms + gdn_ms + qsa_ms + moe_ms + lm_ms;
        println!(
            "PROFILE T={:<3}: sum={:6.2}ms | 81xHC={:5.2}ms | 30xGDN={:6.2}ms | 10xQSA={:5.2}ms | 40xMoE={:6.2}ms | LM(B={})={:5.2}ms",
            t_len, sum, hc_ms, gdn_ms, qsa_ms, moe_ms, lm_b, lm_ms
        );
        Ok(())
    }

    // =========================================================================
    // Helper: Dense Linear Dispatch (Q8 / Q6_0 / Hadamard-Q4_0; T=1, 2..8, >8)
    // =========================================================================

    fn encode_wht128_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        y_buf: &MtlBuffer,
        y_off: usize,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let pso = self.ctx.pipeline("wht128_sign_bf16")?;
        let wp = Wht128Params {
            rows: rows as u32,
            dim: dim as u32,
            pad0: 0,
            pad1: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[
                (x_buf.raw(), x_off),
                (self.shared_buf.raw(), self.shared.signs_128),
                (y_buf.raw(), y_off),
            ],
            &[(3, bytemuck::bytes_of(&wp))],
            (dim / 128, rows, 1),
            (32, 1, 1),
        );
        Ok(())
    }

    fn encode_wht128_f32(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        y_buf: &MtlBuffer,
        y_off: usize,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let pso = self.ctx.pipeline("wht128_sign_f32")?;
        let wp = Wht128Params {
            rows: rows as u32,
            dim: dim as u32,
            pad0: 0,
            pad1: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[
                (x_buf.raw(), x_off),
                (self.shared_buf.raw(), self.shared.signs_128),
                (y_buf.raw(), y_off),
            ],
            &[(3, bytemuck::bytes_of(&wp))],
            (dim / 128, rows, 1),
            (32, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q8_linear(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        w: QuantOff,
        y_buf: &MtlBuffer,
        y_off: usize,
        m: usize,
        n: usize,
        t_len: usize,
    ) -> Result<()> {
        let params = Q8GemvParams {
            m: m as u32,
            n: n as u32,
            b: t_len as u32,
            out_f32: 0,
        };
        match self.manifest.dense_bits {
            6 => {
                if t_len == 1 {
                    let (kname, tg_x) = if n <= 2048 && m <= 2048 {
                        (
                            if self.use_nontemporal_loads {
                                "q6_gemv_t1_shortk_nt"
                            } else {
                                "q6_gemv_t1_shortk"
                            },
                            64,
                        )
                    } else {
                        (
                            if self.use_nontemporal_loads {
                                "q6_gemv_t1_nt"
                            } else {
                                "q6_gemv_t1"
                            },
                            128,
                        )
                    };
                    let pso = self.ctx.pipeline(kname)?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.qh),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(5, bytemuck::bytes_of(&params))],
                        (m.div_ceil(8), 1, 1),
                        (tg_x, 1, 1),
                    );
                } else if (2..=3).contains(&t_len) && self.use_qmv_m23 {
                    let pso = self.ctx.pipeline("q6_gemv_m23")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.qh),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(5, bytemuck::bytes_of(&params))],
                        (m.div_ceil(16), 1, 1),
                        (128, 1, 1),
                    );
                } else if t_len <= MAX_VERIFY_LEN {
                    let pso = self.ctx.pipeline("q6_gemv_smallb")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.qh),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(5, bytemuck::bytes_of(&params))],
                        (m.div_ceil(32), 1, 1),
                        (128, 1, 1),
                    );
                } else {
                    let pso = self.ctx.pipeline("q6_gemm_prefill")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.qh),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(5, bytemuck::bytes_of(&params))],
                        (m.div_ceil(64), t_len.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            }
            4 => {
                if t_len == 1 {
                    let pso = self.ctx.pipeline(if self.use_nontemporal_loads {
                        "q4_gemv_t1_shortk_nt"
                    } else {
                        "q4_gemv_t1_shortk"
                    })?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(8), 1, 1),
                        (64, 1, 1),
                    );
                } else if (2..=3).contains(&t_len) && self.use_qmv_m23 {
                    let pso = self.ctx.pipeline("q4_gemv_m23")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(16), 1, 1),
                        (128, 1, 1),
                    );
                } else if t_len <= MAX_VERIFY_LEN {
                    let pso = self.ctx.pipeline("q4_gemv_smallb")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(32), 1, 1),
                        (128, 1, 1),
                    );
                } else {
                    let pso = self.ctx.pipeline("q4_gemm_prefill")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(64), t_len.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            }
            _ => {
                if t_len == 1 {
                    if should_use_q8_gemv_2row_m3(self.ctx.metal_arch_gen(), m, n) {
                        let pso = self.ctx.pipeline("q8_gemv_2row_m3")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(2), 1, 1),
                            (128, 1, 1),
                        );
                    } else if m <= 512 && n >= 2048 {
                        let pso = self.ctx.pipeline(if self.use_nontemporal_loads {
                            "q8_gemv_t1_32l1r_nt"
                        } else {
                            "q8_gemv_t1_32l1r"
                        })?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(4), 1, 1),
                            (128, 1, 1),
                        );
                    } else {
                        let (kname, tg_x) = if n <= 2048 {
                            (
                                if self.use_nontemporal_loads {
                                    "q8_gemv_t1_shortk_nt"
                                } else {
                                    "q8_gemv_t1_shortk"
                                },
                                32,
                            )
                        } else {
                            (
                                if self.use_nontemporal_loads {
                                    "q8_gemv_t1_nt"
                                } else {
                                    "q8_gemv_t1"
                                },
                                128,
                            )
                        };
                        let pso = self.ctx.pipeline(kname)?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(8), 1, 1),
                            (tg_x, 1, 1),
                        );
                    }
                } else if (2..=4).contains(&t_len) && m <= 512 && n >= 2048 {
                    let pso = self.ctx.pipeline("q8_gemv_m4_32l1r")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(4), 1, 1),
                        (128, 1, 1),
                    );
                } else if t_len == 2 && (n & 255) == 0 {
                    let pso = self.ctx.pipeline("q8_gemv_m2_1rq")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(16), 1, 1),
                        (128, 1, 1),
                    );
                } else if (3..=4).contains(&t_len) && (n & 255) == 0 {
                    let pso = self.ctx.pipeline("q8_gemv_skinny_m4_r1")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(16), 1, 1),
                        (128, 1, 1),
                    );
                } else if (2..=3).contains(&t_len) && self.use_qmv_m23 {
                    let pso = self.ctx.pipeline("q8_gemv_m23")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(16), 1, 1),
                        (128, 1, 1),
                    );
                } else if t_len <= MAX_VERIFY_LEN {
                    if m <= 512 && n >= 2048 {
                        let pso = self.ctx.pipeline("q8_gemm_yt_m8_n8_wk4")?;
                        MetalContext::dispatch_2d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(8), t_len.div_ceil(8), 1),
                            (128, 1, 1),
                        );
                    } else if self.ctx.metal_arch_gen() >= 16
                        && m >= 4096
                        && let Ok(pso) = self.ctx.pipeline("q8_gemm_yt_m8_n64_bf16")
                    {
                        MetalContext::dispatch_2d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(64), t_len.div_ceil(8), 1),
                            (128, 1, 1),
                        );
                    } else if self.use_q8_1sg {
                        let pso = self.ctx.pipeline("q8_gemv_1sg_smallb")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(8), 1, 1),
                            (32, 1, 1),
                        );
                    } else {
                        let pso = self.ctx.pipeline("q8_gemv_smallb_16")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso,
                            &[
                                (x_buf.raw(), x_off),
                                (self.shared_buf.raw(), w.q),
                                (self.shared_buf.raw(), w.s),
                                (y_buf.raw(), y_off),
                            ],
                            &[(4, bytemuck::bytes_of(&params))],
                            (m.div_ceil(16), 1, 1),
                            (64, 1, 1),
                        );
                    }
                } else if t_len <= 16 {
                    let pso = if self.ctx.metal_arch_gen() >= 16
                        && let Ok(p_bf16) = self.ctx.pipeline("q8_gemm_yt_m16_n64_bf16")
                    {
                        p_bf16
                    } else {
                        self.ctx.pipeline("q8_gemm_yt_m16_n64")?
                    };
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(64), t_len.div_ceil(16), 1),
                        (128, 1, 1),
                    );
                } else {
                    let pso = self.ctx.pipeline(self.q8_prefill_kernel_name())?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso,
                        &[
                            (x_buf.raw(), x_off),
                            (self.shared_buf.raw(), w.q),
                            (self.shared_buf.raw(), w.s),
                            (y_buf.raw(), y_off),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(64), t_len.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn q8_prefill_kernel_name(&self) -> &'static str {
        if self.use_q8_prefill_opt {
            "q8_gemm_prefill_opt"
        } else {
            "q8_gemm_prefill"
        }
    }

    /// Dispatch `q8_gemm_prefill` / `q8_gemm_prefill_opt` for `m_gpu` rows (`0..m_gpu`) writing
    /// directly into a `y_stride`-wide output matrix `Y[t_len, y_stride]` (zero scatter copy).
    #[allow(clippy::too_many_arguments)]
    fn encode_q8_prefill_strided(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        w: QuantOff,
        y_buf: &MtlBuffer,
        y_off: usize,
        m_gpu: usize,
        y_stride: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        let params = Q8GemvParams {
            m: m_gpu as u32,
            n: k as u32,
            b: t_len as u32,
            out_f32: y_stride as u32,
        };
        let pso = self.ctx.pipeline(self.q8_prefill_kernel_name())?;
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[
                (x_buf.raw(), x_off),
                (self.shared_buf.raw(), w.q),
                (self.shared_buf.raw(), w.s),
                (y_buf.raw(), y_off),
            ],
            &[(4, bytemuck::bytes_of(&params))],
            (m_gpu.div_ceil(64), t_len.div_ceil(32), 1),
            (128, 1, 1),
        );
        Ok(())
    }

    /// Execute one Q8 dense prefill projection (`Y[t_len, m_full] = X[t_len, k_full] @ W^T`)
    /// concurrently across Metal GPU (`rows 0..gpu_rows` via strided `q8_gemm_prefill`) and
    /// Apple Neural Engine (`rows gpu_rows..m_full` via zero-copy `AneTilePool`), optionally
    /// overlapping a companion BF16 projection (`gdn.ab` or `qsa.idx_qk`) on the GPU half.
    ///
    /// Zero-bubble FIFO handoff:
    /// 1. Prep `X -> FP16` & `W_ane -> FP16` on current CB, commit & wait.
    /// 2. Commit `cb_gpu` (`gpu_rows` + companion) WITHOUT waiting.
    /// 3. Execute ANE `eval_tiles(1)` synchronously on current thread in parallel with `cb_gpu`.
    /// 4. Immediately open `cb_next` on the same FIFO `MTLCommandQueue` and encode
    ///    `accum_fp16_to_bf16` (executes strictly after `cb_gpu` completes with zero CPU sync stall!).
    #[allow(clippy::too_many_arguments)]
    fn execute_hybrid_q8_linear(
        &mut self,
        cb: Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        x_buf: &MtlBuffer,
        w_q8: QuantOff,
        y_buf: &MtlBuffer,
        m_full: usize,
        k_full: usize,
        t_len: usize,
        pool_kind: PupAnePoolKind,
        companion_bf16: Option<(&MtlBuffer, usize, &MtlBuffer, usize)>,
    ) -> Result<(
        Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    )> {
        let ane = self
            .ane_prefill
            .as_mut()
            .ok_or_else(|| anyhow!("execute_hybrid_q8_linear called without active PupAnePrefill"))?;
        let ane_rows = match pool_kind {
            PupAnePoolKind::Qkv => ane.qkv_ane_rows(),
            PupAnePoolKind::Out => ane.out_ane_rows(),
        };
        let gpu_rows = m_full - ane_rows;

        // 1. Prepare zero-copy IOSurfaces (reused with 0 allocs across all 40 layers).
        //    In `PEWTER_ANE_SEQLOCK=1` mode, ping-pong between slots 0 and 1 via `AneDoubleBufPool`.
        let seqlock_slot: Option<usize> = {
            let pool = match pool_kind {
                PupAnePoolKind::Qkv => &mut ane.pool_qkv,
                PupAnePoolKind::Out => &mut ane.pool_out,
            };
            let (slot_opt, pool_ref): (Option<usize>, &AneTilePool) = match pool {
                PupAnePool::Single(p) => {
                    p.prepare(&self.ctx.device, t_len, k_full, ane_rows, 1, 1)?;
                    (None, &*p)
                }
                PupAnePool::DoubleBuf(db) => {
                    let (slot, pref) =
                        db.prepare_next_slot(&self.ctx.device, t_len, k_full, ane_rows, 1, 1)?;
                    (Some(slot), pref)
                }
            };
            ane.bridge.encode_bf16_to_fp16_tile(
                &enc,
                x_buf,
                0,
                pool_ref.x_surfs()[0].mtl_buf(),
                t_len,
                k_full,
                0,
                k_full,
            );
            ane.bridge.encode_dequant_q8_tile(
                &enc,
                &self.shared_buf,
                w_q8.q,
                &self.shared_buf,
                w_q8.s,
                pool_ref.w_surfs()[0].mtl_buf(),
                m_full,
                k_full,
                gpu_rows,
                0,
                ane_rows,
                k_full,
            )?;
            slot_opt
        };
        enc.endEncoding();
        cb.commit();
        // Sleep-wait instead of CPU spin-waiting during multi-millisecond prefill CBs
        // so the CPU P-core doesn't compete for SoC power/thermal headroom with GPU + ANE!
        cb.waitUntilCompleted();

        // 2. If `PEWTER_ANE_SEQLOCK=1`, wake the persistent ANE worker thread asynchronously
        //    before encoding `cb_gpu` so ANE and Metal GPU overlap cleanly.
        let seqlock_frame: Option<(usize, u64)> = if let Some(slot) = seqlock_slot {
            let ane = self
                .ane_prefill
                .as_mut()
                .ok_or_else(|| anyhow!("PupAnePrefill missing"))?;
            let pool = match pool_kind {
                PupAnePoolKind::Qkv => &mut ane.pool_qkv,
                PupAnePoolKind::Out => &mut ane.pool_out,
            };
            match pool {
                PupAnePool::DoubleBuf(db) => Some((slot, db.submit_eval_async(slot, 1))),
                PupAnePool::Single(_) => unreachable!(),
            }
        } else {
            None
        };

        // 3. Launch Metal GPU slice (`0..gpu_rows`) + optional companion BF16 asynchronously!
        let cb_gpu = self.ctx.new_command_buffer();
        let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
        self.encode_q8_prefill_strided(
            &enc_gpu, x_buf, 0, w_q8, y_buf, 0, gpu_rows, m_full, k_full, t_len,
        )?;
        if let Some((comp_x, comp_w, comp_y, comp_m)) = companion_bf16 {
            self.encode_bf16_linear(&enc_gpu, comp_x, comp_w, comp_y, comp_m, k_full, t_len, false)?;
        }
        enc_gpu.endEncoding();
        cb_gpu.commit();

        // 4. Execute or synchronize ANE slice (`gpu_rows..m_full`) while GPU executes `cb_gpu`!
        let ane = self
            .ane_prefill
            .as_ref()
            .ok_or_else(|| anyhow!("PupAnePrefill missing"))?;
        let pool = match pool_kind {
            PupAnePoolKind::Qkv => &ane.pool_qkv,
            PupAnePoolKind::Out => &ane.pool_out,
        };
        let y_ane_buf = match (pool, seqlock_frame) {
            (PupAnePool::Single(p), None) => {
                p.eval_tiles(1)?;
                p.y_surfs()[0].mtl_buf()
            }
            (PupAnePool::DoubleBuf(db), Some((slot, target_frame))) => {
                let _snap = db.wait_eval(target_frame)?;
                db.slot(slot).y_surfs()[0].mtl_buf()
            }
            _ => unreachable!(),
        };

        // 5. Open next CB on the same FIFO queue: GPU writes ANE rows into `y_buf[gpu_rows..m_full]`
        //    strictly after `cb_gpu` completes, with zero CPU wait on `cb_gpu`.
        let cb_next = self.ctx.new_command_buffer();
        let enc_next = MetalContext::new_concurrent_encoder(&cb_next);
        ane.bridge.encode_accum_fp16_to_bf16(
            &enc_next,
            y_ane_buf,
            y_buf,
            0,
            t_len,
            m_full,
            gpu_rows,
            ane_rows,
            ane_rows,
            false,
        );
        if let Some((_, _, comp_y, _)) = companion_bf16 {
            MetalContext::barrier_buffers(&enc_next, &[y_buf.raw(), comp_y.raw()]);
        } else {
            MetalContext::barrier_buffers(&enc_next, &[y_buf.raw()]);
        }
        Ok((cb_next, enc_next))
    }

    // =========================================================================
    // Helper: BF16 Linear Dispatch (BF16 out or FP32 out)
    // =========================================================================

    fn encode_bf16_linear(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        w_off: usize,
        y_buf: &MtlBuffer,
        m: usize,
        n: usize,
        t_len: usize,
        out_f32: bool,
    ) -> Result<()> {
        let params = Bf16MatmulParams {
            m: m as u32,
            n: n as u32,
            b: t_len as u32,
            pad: 0,
        };
        if (2..=16).contains(&t_len) {
            let tile_b: usize = if m <= 64 { 1 } else { 4 };
            let smalln_p = Bf16MatmulParams {
                m: m as u32,
                n: n as u32,
                b: t_len as u32,
                pad: tile_b as u32,
            };
            let pso = self.ctx.pipeline(if out_f32 {
                "bf16_gemv_smalln_1sg_f32"
            } else {
                "bf16_gemv_smalln_1sg"
            })?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[
                    (x_buf.raw(), 0),
                    (self.shared_buf.raw(), w_off),
                    (y_buf.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&smalln_p))],
                (m, t_len.div_ceil(tile_b), 1),
                (32, 1, 1),
            );
        } else if out_f32 {
            let pso = self.ctx.pipeline("bf16_gemv_small_f32")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[
                    (x_buf.raw(), 0),
                    (self.shared_buf.raw(), w_off),
                    (y_buf.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&params))],
                (m.div_ceil(4), 1, 1),
                (128, 1, 1),
            );
        } else if t_len <= MAX_VERIFY_LEN {
            let pso = self.ctx.pipeline("bf16_gemv_small")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[
                    (x_buf.raw(), 0),
                    (self.shared_buf.raw(), w_off),
                    (y_buf.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&params))],
                (m.div_ceil(4), 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("bf16_gemm_prefill")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[
                    (x_buf.raw(), 0),
                    (self.shared_buf.raw(), w_off),
                    (y_buf.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&params))],
                (m.div_ceil(64), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    // =========================================================================
    // Helper: 4-Stream HyperConnection Mix (Prologue + Down + Up + Mix)
    // =========================================================================

    fn encode_hc_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        hc: HcOff,
        t_len: usize,
        has_inj: bool,
        h_byte_off: usize,
    ) -> Result<()> {
        let pso_pro = self.ctx.pipeline("hc_prologue_8192")?;
        let pro_p = HcPrologueParams {
            t: t_len as u32,
            has_inj: has_inj as u32,
            eps: NORM_EPS,
            pad: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_pro,
            &[
                (state.scratch.h_4stream.raw(), h_byte_off),
                (self.shared_buf.raw(), hc.norm_p1),
                (self.shared_buf.raw(), hc.inj),
                (state.scratch.hc_normed.raw(), 0),
                (state.scratch.hc_inj_w.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&pro_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        if has_inj {
            MetalContext::barrier_buffers(
                enc,
                &[state.scratch.hc_normed.raw(), state.scratch.hc_inj_w.raw()],
            );
        } else {
            MetalContext::barrier_buffers(enc, &[state.scratch.hc_normed.raw()]);
        }

        self.encode_hc_down_up_mix(enc, state, hc, t_len)
    }

    /// Fused `hc_residual_inject_8192` + `hc_prologue_8192` + down/up/mix (saves 1 dispatch + 1 DRAM pass).
    fn encode_hc_inject_and_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        hc: HcOff,
        t_len: usize,
        has_inj: bool,
    ) -> Result<()> {
        let pso_fused = self.ctx.pipeline("hc_inject_and_prologue_8192")?;
        let pro_p = HcPrologueParams {
            t: t_len as u32,
            has_inj: has_inj as u32,
            eps: NORM_EPS,
            pad: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_fused,
            &[
                (state.scratch.h_4stream.raw(), 0),
                (state.scratch.sub_out.raw(), 0),
                (state.scratch.hc_inj_w.raw(), 0),
                (self.shared_buf.raw(), hc.norm_p1),
                (self.shared_buf.raw(), hc.inj),
                (state.scratch.hc_normed.raw(), 0),
                (state.scratch.hc_inj_w.raw(), 0),
            ],
            &[(7, bytemuck::bytes_of(&pro_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        if has_inj {
            MetalContext::barrier_buffers(
                enc,
                &[
                    state.scratch.h_4stream.raw(),
                    state.scratch.hc_normed.raw(),
                    state.scratch.hc_inj_w.raw(),
                ],
            );
        } else {
            MetalContext::barrier_buffers(
                enc,
                &[state.scratch.h_4stream.raw(), state.scratch.hc_normed.raw()],
            );
        }

        self.encode_hc_down_up_mix(enc, state, hc, t_len)
    }

    fn encode_hc_down_up_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        hc: HcOff,
        t_len: usize,
    ) -> Result<()> {
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        // When Hadamard-Q4 is active, rotate `hc_normed -> hc_up` (pool_a, disjoint from pool_b `hc_normed`)
        // so `hc_normed` stays unrotated for `hc_up_mix` / `hc_epilogue_mix`!
        let down_in = if use_hadamard {
            self.encode_wht128_bf16(
                enc,
                &state.scratch.hc_normed,
                0,
                &state.scratch.hc_up,
                0,
                t_len,
                8192,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.hc_up.raw()]);
            &state.scratch.hc_up
        } else {
            &state.scratch.hc_normed
        };

        if t_len <= MAX_VERIFY_LEN {
            let bp = HcBatchParams {
                b: t_len as u32,
                apply_silu_div4: 0,
                pad0: 0,
                pad1: 0,
            };
            match self.manifest.dense_bits {
                6 => {
                    if t_len == 1 {
                        let pso_dn = self.ctx.pipeline("hc_down_silu_q6")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso_dn,
                            &[
                                (down_in.raw(), 0),
                                (self.shared_buf.raw(), hc.down.q),
                                (self.shared_buf.raw(), hc.down.qh),
                                (self.shared_buf.raw(), hc.down.s),
                                (state.scratch.hc_down_f32.raw(), 0),
                            ],
                            &[(5, bytemuck::bytes_of(&bp))],
                            (64, 1, 1),
                            (128, 1, 1),
                        );
                    } else {
                        let pso_dn = self.ctx.pipeline("hc_down_silu_q6_smallb")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso_dn,
                            &[
                                (down_in.raw(), 0),
                                (self.shared_buf.raw(), hc.down.q),
                                (self.shared_buf.raw(), hc.down.qh),
                                (self.shared_buf.raw(), hc.down.s),
                                (state.scratch.hc_down_f32.raw(), 0),
                            ],
                            &[(5, bytemuck::bytes_of(&bp))],
                            (32, 1, 1),
                            (128, 1, 1),
                        );
                    }
                    MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_f32.raw()]);

                    let pso_up = self.ctx.pipeline("hc_up_mix_q6")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_up,
                        &[
                            (state.scratch.hc_down_f32.raw(), 0),
                            (state.scratch.hc_normed.raw(), 0),
                            (self.shared_buf.raw(), hc.up.q),
                            (self.shared_buf.raw(), hc.up.qh),
                            (self.shared_buf.raw(), hc.up.s),
                            (state.scratch.x_mixed.raw(), 0),
                        ],
                        &[(6, bytemuck::bytes_of(&bp))],
                        (512, 1, 1),
                        (128, 1, 1),
                    );
                }
                4 => {
                    if t_len == 1 {
                        let pso_dn = self.ctx.pipeline("hc_down_silu_q4")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso_dn,
                            &[
                                (down_in.raw(), 0),
                                (self.shared_buf.raw(), hc.down.q),
                                (self.shared_buf.raw(), hc.down.s),
                                (state.scratch.hc_down_f32.raw(), 0),
                            ],
                            &[(4, bytemuck::bytes_of(&bp))],
                            (64, 1, 1),
                            (128, 1, 1),
                        );
                    } else {
                        let pso_dn = self.ctx.pipeline("hc_down_silu_q4_smallb")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso_dn,
                            &[
                                (down_in.raw(), 0),
                                (self.shared_buf.raw(), hc.down.q),
                                (self.shared_buf.raw(), hc.down.s),
                                (state.scratch.hc_down_f32.raw(), 0),
                            ],
                            &[(4, bytemuck::bytes_of(&bp))],
                            (32, 1, 1),
                            (128, 1, 1),
                        );
                    }
                    MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_f32.raw()]);

                    if use_hadamard {
                        self.encode_wht128_f32(
                            enc,
                            &state.scratch.hc_down_f32,
                            0,
                            &state.scratch.hc_down_f32,
                            0,
                            t_len,
                            256,
                        )?;
                        MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_f32.raw()]);
                    }

                    let pso_up = self.ctx.pipeline("hc_up_mix_q4")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_up,
                        &[
                            (state.scratch.hc_down_f32.raw(), 0),
                            (state.scratch.hc_normed.raw(), 0),
                            (self.shared_buf.raw(), hc.up.q),
                            (self.shared_buf.raw(), hc.up.s),
                            (state.scratch.x_mixed.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&bp))],
                        (512, 1, 1),
                        (128, 1, 1),
                    );
                }
                _ => {
                    if t_len == 1 {
                        let pso_dn = self.ctx.pipeline("hc_down_silu_q8")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso_dn,
                            &[
                                (down_in.raw(), 0),
                                (self.shared_buf.raw(), hc.down.q),
                                (self.shared_buf.raw(), hc.down.s),
                                (state.scratch.hc_down_f32.raw(), 0),
                            ],
                            &[(4, bytemuck::bytes_of(&bp))],
                            (64, 1, 1),
                            (128, 1, 1),
                        );
                    } else {
                        let pso_dn = self.ctx.pipeline("hc_down_silu_q8_smallb")?;
                        MetalContext::dispatch_1d(
                            enc,
                            pso_dn,
                            &[
                                (down_in.raw(), 0),
                                (self.shared_buf.raw(), hc.down.q),
                                (self.shared_buf.raw(), hc.down.s),
                                (state.scratch.hc_down_f32.raw(), 0),
                            ],
                            &[(4, bytemuck::bytes_of(&bp))],
                            (32, 1, 1),
                            (128, 1, 1),
                        );
                    }
                    MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_f32.raw()]);

                    let pso_up = self.ctx.pipeline("hc_up_mix_q8")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_up,
                        &[
                            (state.scratch.hc_down_f32.raw(), 0),
                            (state.scratch.hc_normed.raw(), 0),
                            (self.shared_buf.raw(), hc.up.q),
                            (self.shared_buf.raw(), hc.up.s),
                            (state.scratch.x_mixed.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&bp))],
                        (512, 1, 1),
                        (128, 1, 1),
                    );
                }
            }
        } else {
            // Prefill (T > 8): MMA GEMM down -> silu(x*0.25) -> [opt WHT-128] -> MMA GEMM up -> epilogue mix
            self.encode_q8_linear(
                enc,
                down_in,
                0,
                hc.down,
                &state.scratch.hc_down_bf16,
                0,
                256,
                8192,
                t_len,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_bf16.raw()]);

            let pso_silu = self.ctx.pipeline("hc_silu_div4_bf16")?;
            let sp = HcBatchParams {
                b: (t_len * 256) as u32,
                apply_silu_div4: 0,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                enc,
                pso_silu,
                &[(state.scratch.hc_down_bf16.raw(), 0)],
                &[(1, bytemuck::bytes_of(&sp))],
                ((t_len * 256).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_bf16.raw()]);

            if use_hadamard {
                self.encode_wht128_bf16(
                    enc,
                    &state.scratch.hc_down_bf16,
                    0,
                    &state.scratch.hc_down_bf16,
                    0,
                    t_len,
                    256,
                )?;
                MetalContext::barrier_buffers(enc, &[state.scratch.hc_down_bf16.raw()]);
            }

            self.encode_q8_linear(
                enc,
                &state.scratch.hc_down_bf16,
                0,
                hc.up,
                &state.scratch.hc_up,
                0,
                8192,
                256,
                t_len,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.hc_up.raw()]);

            let pso_epi = self.ctx.pipeline("hc_epilogue_mix_8192")?;
            let epi_p = HcEpilogueParams {
                t: t_len as u32,
                is_permuted_2048x4: 1,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_2d(
                enc,
                pso_epi,
                &[
                    (state.scratch.hc_up.raw(), 0),
                    (state.scratch.hc_normed.raw(), 0),
                    (state.scratch.x_mixed.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&epi_p))],
                (8, t_len, 1),
                (256, 1, 1),
            );
        }

        MetalContext::barrier_buffers(&enc, &[state.scratch.x_mixed.raw()]);
        Ok(())
    }

    // =========================================================================
    // Helper: Layer-1 PLE (Engram Key/Value + Gated Value + Dilated Conv1d Inject)
    // =========================================================================

    fn encode_layer1_ple(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &mut ModelState,
        ple: PleWeights,
        t_len: usize,
        capture_snapshots: bool,
    ) -> Result<()> {
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        if use_hadamard {
            self.encode_wht128_bf16(
                enc,
                &state.scratch.engram_emb,
                0,
                &state.scratch.engram_emb,
                0,
                t_len,
                2048,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.engram_emb.raw()]);
        }

        let (val_buf, val_off) = if t_len == 1 {
            // Single fused [10240, 2048] GEMV into `qkvz`: [0..8192]=key_raw, [8192..10240]=value!
            self.encode_q8_linear(
                enc,
                &state.scratch.engram_emb,
                0,
                ple.kv,
                &state.scratch.qkvz,
                0,
                10240,
                2048,
                1,
            )?;
            MetalContext::barrier_buffers(&enc, &[state.scratch.qkvz.raw()]);
            (&state.scratch.qkvz, 8192 * 2)
        } else {
            // Concurrent split key_proj [8192, 2048] -> qkvz and value_proj [2048, 2048] -> ple_val
            // so `ple_gated_value` gets contiguous [T, 8192] key_raw and [T, 2048] value!
            let key_w = ple.kv;
            let val_w = match self.manifest.dense_bits {
                6 => QuantOff {
                    q: ple.kv.q + 8192 * (2048 / 2),
                    qh: ple.kv.qh + 8192 * (2048 / 4),
                    s: ple.kv.s + 8192 * 16 * 2,
                },
                4 => QuantOff {
                    q: ple.kv.q + 8192 * (2048 / 2),
                    qh: 0,
                    s: ple.kv.s + 8192 * 16 * 2,
                },
                _ => QuantOff {
                    q: ple.kv.q + 8192 * 2048,
                    qh: 0,
                    s: ple.kv.s + 8192 * 16 * 2,
                },
            };
            self.encode_q8_linear(
                enc,
                &state.scratch.engram_emb,
                0,
                key_w,
                &state.scratch.qkvz,
                0,
                8192,
                2048,
                t_len,
            )?;
            self.encode_q8_linear(
                enc,
                &state.scratch.engram_emb,
                0,
                val_w,
                &state.scratch.ple_val,
                0,
                2048,
                2048,
                t_len,
            )?;
            MetalContext::barrier_buffers(
                &enc,
                &[state.scratch.qkvz.raw(), state.scratch.ple_val.raw()],
            );
            (&state.scratch.ple_val, 0)
        };

        let pso_gv = self.ctx.pipeline("ple_gated_value")?;
        let gv_p = PleGatedParams {
            t: t_len as u32,
            eps: NORM_EPS,
            pad0: 0,
            pad1: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_gv,
            &[
                (state.scratch.qkvz.raw(), 0),
                (state.scratch.h_4stream.raw(), 0),
                (val_buf.raw(), val_off),
                (self.shared_buf.raw(), ple.norm_key_p1),
                (self.shared_buf.raw(), ple.norm_query_p1),
                (self.shared_buf.raw(), ple.norm_conv_p1),
                (state.scratch.ple_gated.raw(), 0),
                (state.scratch.ple_gated_normed.raw(), 0),
            ],
            &[(8, bytemuck::bytes_of(&gv_p))],
            (t_len * 4, 1, 1),
            (512, 1, 1),
        );
        MetalContext::barrier_buffers(
            &enc,
            &[
                state.scratch.ple_gated.raw(),
                state.scratch.ple_gated_normed.raw(),
            ],
        );

        let pso_conv = self.ctx.pipeline("ple_norm_conv_inject")?;
        let conv_p = PleConvParams {
            t: t_len as u32,
            write_history: capture_snapshots as u32,
            keep: 0,
            pad: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_conv,
            &[
                (state.ple.conv_state.raw(), 0),
                (state.scratch.ple_gated_normed.raw(), 0),
                (self.shared_buf.raw(), ple.conv_w),
                (state.scratch.ple_gated.raw(), 0),
                (state.scratch.h_4stream.raw(), 0),
                (state.ple.conv_state_alt.raw(), 0),
                (state.ple.conv_history.raw(), 0),
            ],
            &[(7, bytemuck::bytes_of(&conv_p))],
            (32, t_len, 1),
            (256, 1, 1),
        );
        std::mem::swap(&mut state.ple.conv_state, &mut state.ple.conv_state_alt);
        MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw()]);
        Ok(())
    }

    fn encode_layer1_ple_tree(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        ple: PleWeights,
        tree: &crate::dflash::PupDraftTree,
    ) -> Result<()> {
        let t_len = tree.len;
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        if use_hadamard {
            self.encode_wht128_bf16(
                enc,
                &state.scratch.engram_emb,
                0,
                &state.scratch.engram_emb,
                0,
                t_len,
                2048,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.engram_emb.raw()]);
        }

        let key_w = ple.kv;
        let val_w = match self.manifest.dense_bits {
            6 => QuantOff {
                q: ple.kv.q + 8192 * (2048 / 2),
                qh: ple.kv.qh + 8192 * (2048 / 4),
                s: ple.kv.s + 8192 * 16 * 2,
            },
            4 => QuantOff {
                q: ple.kv.q + 8192 * (2048 / 2),
                qh: 0,
                s: ple.kv.s + 8192 * 16 * 2,
            },
            _ => QuantOff {
                q: ple.kv.q + 8192 * 2048,
                qh: 0,
                s: ple.kv.s + 8192 * 16 * 2,
            },
        };
        self.encode_q8_linear(
            enc,
            &state.scratch.engram_emb,
            0,
            key_w,
            &state.scratch.qkvz,
            0,
            8192,
            2048,
            t_len,
        )?;
        self.encode_q8_linear(
            enc,
            &state.scratch.engram_emb,
            0,
            val_w,
            &state.scratch.ple_val,
            0,
            2048,
            2048,
            t_len,
        )?;
        MetalContext::barrier_buffers(
            enc,
            &[state.scratch.qkvz.raw(), state.scratch.ple_val.raw()],
        );

        let pso_gv = self.ctx.pipeline("ple_gated_value")?;
        let gv_p = PleGatedParams {
            t: t_len as u32,
            eps: NORM_EPS,
            pad0: 0,
            pad1: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_gv,
            &[
                (state.scratch.qkvz.raw(), 0),
                (state.scratch.h_4stream.raw(), 0),
                (state.scratch.ple_val.raw(), 0),
                (self.shared_buf.raw(), ple.norm_key_p1),
                (self.shared_buf.raw(), ple.norm_query_p1),
                (self.shared_buf.raw(), ple.norm_conv_p1),
                (state.scratch.ple_gated.raw(), 0),
                (state.scratch.ple_gated_normed.raw(), 0),
            ],
            &[(8, bytemuck::bytes_of(&gv_p))],
            (t_len * 4, 1, 1),
            (512, 1, 1),
        );
        MetalContext::barrier_buffers(
            enc,
            &[
                state.scratch.ple_gated.raw(),
                state.scratch.ple_gated_normed.raw(),
            ],
        );

        let mut ple_sel_flat = [[0i32; 3]; 12];
        for i in 0..t_len {
            ple_sel_flat[i] = [
                tree.ple_sel[i][0] as i32,
                tree.ple_sel[i][1] as i32,
                tree.ple_sel[i][2] as i32,
            ];
        }
        let tg = state.tree_gdn.as_ref().expect("tree_gdn initialized");
        let pso_conv = self.ctx.pipeline("ple_norm_conv_inject_tree")?;
        let conv_p = PleTreeConvParams {
            t: t_len as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            ple_sel: ple_sel_flat,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_conv,
            &[
                (state.ple.conv_state.raw(), 0),
                (state.scratch.ple_gated_normed.raw(), 0),
                (self.shared_buf.raw(), ple.conv_w),
                (state.scratch.ple_gated.raw(), 0),
                (state.scratch.h_4stream.raw(), 0),
                (tg.ple_gated_normed.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&conv_p))],
            (32, t_len, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_buffers(enc, &[state.scratch.h_4stream.raw()]);
        Ok(())
    }

    // =========================================================================
    // Helper: Gated DeltaNet (GDN) Layer (30 layers)
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_layer(
        &mut self,
        mut cb: Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        mut enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        state: &mut ModelState,
        w: GdnWeights,
        t_len: usize,
        use_t1_fast: bool,
        _is_prefill: bool,
        capture_snapshots: bool,
        cur_gdn_bank: usize,
        pending_gdn: Option<(usize, usize)>,
        kv_only: bool,
        allow_ane_qkv: bool,
        skip_qkv_proj: bool,
    ) -> Result<(
        Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    )> {
        // 1. Concurrent `in_proj_qkvz [12288, 2048]` || `in_proj_ab [64, 2048]` BF16
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        if !skip_qkv_proj {
            let use_ane_qkv = allow_ane_qkv
                && self.ane_prefill.is_some()
                && self.manifest.dense_bits == 8
                && PupAnePrefill::is_bucket(t_len);
            if use_ane_qkv {
                (cb, enc) = self.execute_hybrid_q8_linear(
                    cb,
                    enc,
                    &state.scratch.x_mixed,
                    w.qkvz,
                    &state.scratch.qkvz,
                    12288,
                    2048,
                    t_len,
                    PupAnePoolKind::Qkv,
                    Some((&state.scratch.x_mixed, w.ab, &state.scratch.gdn_ab, 64)),
                )?;
            } else {
                let qkvz_in = if use_hadamard {
                    // Rotate `x_mixed -> moe_x_rot` (pool_c, free during qkvz||ab) while `ab` reads unrotated `x_mixed`!
                    self.encode_wht128_bf16(
                        &enc,
                        &state.scratch.x_mixed,
                        0,
                        &state.scratch.moe_x_rot,
                        0,
                        t_len,
                        2048,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_x_rot.raw()]);
                    &state.scratch.moe_x_rot
                } else {
                    &state.scratch.x_mixed
                };
                self.encode_q8_linear(
                    &enc,
                    qkvz_in,
                    0,
                    w.qkvz,
                    &state.scratch.qkvz,
                    0,
                    12288,
                    2048,
                    t_len,
                )?;
                self.encode_bf16_linear(
                    &enc,
                    &state.scratch.x_mixed,
                    w.ab,
                    &state.scratch.gdn_ab,
                    64,
                    2048,
                    t_len,
                    false,
                )?;
                MetalContext::barrier_buffers(
                    &enc,
                    &[state.scratch.qkvz.raw(), state.scratch.gdn_ab.raw()],
                );
            }
        }

        let gdn = &mut state.gdn[w.gdn_idx];

        // When `capture_snapshots` is active, write K/V/g/beta directly into active replay bank!
        let (k_buf, k_off, v_buf, v_off, g_buf, g_off, b_buf, b_off) = if capture_snapshots {
            (
                &gdn.replay_k,
                GdnLayerState::replay_k_bank_offset(cur_gdn_bank),
                &gdn.replay_v,
                GdnLayerState::replay_v_bank_offset(cur_gdn_bank),
                &gdn.replay_g,
                GdnLayerState::replay_g_bank_offset(cur_gdn_bank),
                &gdn.replay_beta,
                GdnLayerState::replay_beta_bank_offset(cur_gdn_bank),
            )
        } else {
            (
                &state.scratch.gdn_k,
                0usize,
                &state.scratch.gdn_v,
                0usize,
                &state.scratch.gdn_g,
                0usize,
                &state.scratch.gdn_beta,
                0usize,
            )
        };

        let skip_pending_for_layer = state
            .dspine2
            .as_ref()
            .is_some_and(|ds2| ds2.is_gdn_eager_flushed(w.gdn_idx));
        let (prev_keep, pk_off, pv_off, pg_off, pb_off) = if skip_pending_for_layer {
            (0u32, 0usize, 0usize, 0usize, 0usize)
        } else {
            match pending_gdn {
                Some((pb, pk)) if pk > 0 => (
                    pk as u32,
                    GdnLayerState::replay_k_bank_offset(pb),
                    GdnLayerState::replay_v_bank_offset(pb),
                    GdnLayerState::replay_g_bank_offset(pb),
                    GdnLayerState::replay_beta_bank_offset(pb),
                ),
                _ => (0u32, 0usize, 0usize, 0usize, 0usize),
            }
        };

        // Super-fused single-dispatch T=1 path (`use_t1_fast` => `t_len == 1 && !capture_snapshots`):
        // collapses conv1d + SiLU + Q/K L2-norm + FP32 g/beta + conv_state update + lazy prev_keep
        // fold + Delta-Rule SSM + Gated RMSNorm*Sigmoid into ONE dispatch (0 intermediate scratch RTs).
        if use_t1_fast {
            let pso_fused = self.ctx.pipeline("gdn_fused_step_1")?;
            let t1_p = GdnStepT1Params {
                z_offset: 8192,
                eps: NORM_EPS,
                prev_keep,
                pad: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_fused,
                &[
                    (state.scratch.qkvz.raw(), 0),
                    (gdn.conv_state.raw(), 0),
                    (self.shared_buf.raw(), w.conv_w),
                    (state.scratch.gdn_ab.raw(), 0),
                    (self.shared_buf.raw(), w.a_log),
                    (self.shared_buf.raw(), w.dt_bias),
                    (self.shared_buf.raw(), w.norm_w),
                    (gdn.ssm_state.raw(), 0),
                    (state.scratch.attn_y.raw(), 0),
                    (gdn.conv_state_alt.raw(), 0),
                    (gdn.replay_k.raw(), pk_off),
                    (gdn.replay_v.raw(), pv_off),
                    (gdn.replay_g.raw(), pg_off),
                    (gdn.replay_beta.raw(), pb_off),
                ],
                &[(14, bytemuck::bytes_of(&t1_p))],
                (32, 1, 1),
                (128, 1, 1),
            );
            std::mem::swap(&mut gdn.conv_state, &mut gdn.conv_state_alt);
            MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
        } else {
            // 2. Causal conv1d + SiLU + in-register L2-norm on Q & K + FP32 g/beta gates
            let (pso_cg, cg_grid, cg_tg) = if t_len >= 16 {
                (
                    self.ctx.pipeline("gdn_conv_and_gates_prefill")?,
                    (1, t_len.div_ceil(16), 16),
                    (32, 4, 1),
                )
            } else {
                (
                    self.ctx.pipeline("gdn_conv_and_gates")?,
                    (1, t_len.div_ceil(4), 64),
                    (32, 1, 1),
                )
            };
            let cg_p = GdnConvGatesParams {
                t: t_len as u32,
                qkv_stride: 12288,
                apply_l2norm: 1,
                write_history: capture_snapshots as u32,
                keep: 0,
                pad: 0,
            };
            MetalContext::dispatch_3d(
                &enc,
                pso_cg,
                &[
                    (state.scratch.qkvz.raw(), 0),
                    (gdn.conv_state.raw(), 0),
                    (self.shared_buf.raw(), w.conv_w),
                    (state.scratch.gdn_ab.raw(), 0),
                    (self.shared_buf.raw(), w.a_log),
                    (self.shared_buf.raw(), w.dt_bias),
                    (state.scratch.gdn_q.raw(), 0),
                    (k_buf.raw(), k_off),
                    (v_buf.raw(), v_off),
                    (g_buf.raw(), g_off),
                    (b_buf.raw(), b_off),
                    (gdn.conv_state_alt.raw(), 0),
                    (gdn.conv_history.raw(), 0),
                ],
                &[(13, bytemuck::bytes_of(&cg_p))],
                cg_grid,
                cg_tg,
            );
            std::mem::swap(&mut gdn.conv_state, &mut gdn.conv_state_alt);
            MetalContext::barrier_buffers(
                &enc,
                &[
                    state.scratch.gdn_q.raw(),
                    k_buf.raw(),
                    v_buf.raw(),
                    g_buf.raw(),
                    b_buf.raw(),
                ],
            );

            // 3. Delta-Rule Recurrence + Gated RMSNorm (raw `norm_w`, NO +1.0!)
            let use_ane_gdn = t_len >= 64
                && t_len.is_multiple_of(16)
                && !capture_snapshots
                && self.ane_gdn.is_some();
            if use_ane_gdn {
                let n_chunks = t_len / 16;
                {
                    let ane_gdn = self
                        .ane_gdn
                        .as_mut()
                        .ok_or_else(|| anyhow!("PupAneGdn missing"))?;
                    ane_gdn.program.prepare_chunks(&self.ctx.device, n_chunks)?;
                    ane_gdn.bridge.encode_gdn_pack_state(
                        &enc,
                        &gdn.ssm_state,
                        ane_gdn.program.state_a().unwrap().mtl_buf(),
                        0,
                        32,
                        128,
                    );
                    for c in 0..n_chunks {
                        ane_gdn.bridge.encode_gdn_pack_chunk16(
                            &enc,
                            &state.scratch.gdn_q,
                            k_buf,
                            k_off,
                            v_buf,
                            v_off,
                            g_buf,
                            g_off,
                            b_buf,
                            b_off,
                            ane_gdn.program.q_surfs()[c].mtl_buf(),
                            ane_gdn.program.k_surfs()[c].mtl_buf(),
                            ane_gdn.program.v_surfs()[c].mtl_buf(),
                            ane_gdn.program.gb_surfs()[c].mtl_buf(),
                            c * 16,
                            0,
                            32,
                            128,
                        );
                    }
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();

                let ane_gdn = self
                    .ane_gdn
                    .as_ref()
                    .ok_or_else(|| anyhow!("PupAneGdn missing"))?;
                let final_state = ane_gdn.program.eval_chunks(n_chunks)?;

                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
                ane_gdn.bridge.encode_gdn_unpack_state(
                    &enc,
                    final_state.mtl_buf(),
                    &gdn.ssm_state,
                    0,
                    32,
                    128,
                );
                if !kv_only {
                    for c in 0..n_chunks {
                        ane_gdn.bridge.encode_gdn_unpack_chunk16(
                            &enc,
                            ane_gdn.program.y_surfs()[c].mtl_buf(),
                            &state.scratch.attn_y,
                            c * 16,
                            0,
                            32,
                            128,
                        );
                    }
                    MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);

                    let pso_norm = self.ctx.pipeline("gdn_norm_sigmoid_128")?;
                    let norm_p = GdnNormGatedParams {
                        t: t_len as u32,
                        z_stride: 12288,
                        z_offset: 8192,
                        eps: NORM_EPS,
                    };
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_norm,
                        &[
                            (state.scratch.attn_y.raw(), 0),
                            (state.scratch.qkvz.raw(), 0),
                            (self.shared_buf.raw(), w.norm_w),
                            (state.scratch.attn_y.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&norm_p))],
                        (t_len * 32, 1, 1),
                        (32, 1, 1),
                    );
                    MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
                }
            } else if t_len >= 16 {
                let (pso_rec, rec_grid, rec_tg) = if t_len >= 32 && self.use_gdn_wy16 {
                    (
                        self.ctx.pipeline("gdn_recurrence_prefill_wy16")?,
                        (1, 8, 32),
                        (32, 8, 1),
                    )
                } else {
                    (
                        self.ctx.pipeline("gdn_recurrence_prefill_4lane")?,
                        (1, 4, 32),
                        (32, 4, 1),
                    )
                };
                let rec_p = GdnRecurrenceParams {
                    t: t_len as u32,
                    write_state: (!capture_snapshots) as u32,
                    prev_keep: 0,
                    pad1: 0,
                };
                MetalContext::dispatch_3d(
                    &enc,
                    pso_rec,
                    &[
                        (state.scratch.gdn_q.raw(), 0),
                        (k_buf.raw(), k_off),
                        (v_buf.raw(), v_off),
                        (g_buf.raw(), g_off),
                        (b_buf.raw(), b_off),
                        (gdn.ssm_state.raw(), 0),
                        (state.scratch.attn_y.raw(), 0),
                        (gdn.ssm_state.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&rec_p))],
                    rec_grid,
                    rec_tg,
                );
                if !kv_only {
                    MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);

                    let pso_norm = self.ctx.pipeline("gdn_norm_sigmoid_128")?;
                    let norm_p = GdnNormGatedParams {
                        t: t_len as u32,
                        z_stride: 12288,
                        z_offset: 8192,
                        eps: NORM_EPS,
                    };
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_norm,
                        &[
                            (state.scratch.attn_y.raw(), 0),
                            (state.scratch.qkvz.raw(), 0),
                            (self.shared_buf.raw(), w.norm_w),
                            (state.scratch.attn_y.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&norm_p))],
                        (t_len * 32, 1, 1),
                        (32, 1, 1),
                    );
                    MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
                }
            } else if t_len <= 8 {
                // Fused T=1..8 recurrence + lazy commit + Gated RMSNorm (1 dispatch instead of 2).
                let pso_multi = self.ctx.pipeline("gdn_step_multi_fused")?;
                let multi_p = GdnStepMultiParams {
                    t: t_len as u32,
                    write_state: (!capture_snapshots) as u32,
                    prev_keep,
                    z_stride: 12288,
                    z_offset: 8192,
                    eps: NORM_EPS,
                    pad0: 0,
                    pad1: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_multi,
                    &[
                        (state.scratch.gdn_q.raw(), 0),
                        (k_buf.raw(), k_off),
                        (v_buf.raw(), v_off),
                        (g_buf.raw(), g_off),
                        (b_buf.raw(), b_off),
                        (state.scratch.qkvz.raw(), 0),
                        (self.shared_buf.raw(), w.norm_w),
                        (gdn.ssm_state.raw(), 0),
                        (state.scratch.attn_y.raw(), 0),
                        (gdn.ssm_state.raw(), 0),
                        (gdn.replay_k.raw(), pk_off),
                        (gdn.replay_v.raw(), pv_off),
                        (gdn.replay_g.raw(), pg_off),
                        (gdn.replay_beta.raw(), pb_off),
                    ],
                    &[(14, bytemuck::bytes_of(&multi_p))],
                    (32, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
            } else {
                let pso_rec = self.ctx.pipeline("gdn_recurrence_multi")?;
                let rec_p = GdnRecurrenceParams {
                    t: t_len as u32,
                    write_state: (!capture_snapshots) as u32,
                    prev_keep,
                    pad1: 0,
                };
                MetalContext::dispatch_3d(
                    &enc,
                    pso_rec,
                    &[
                        (state.scratch.gdn_q.raw(), 0),
                        (k_buf.raw(), k_off),
                        (v_buf.raw(), v_off),
                        (g_buf.raw(), g_off),
                        (b_buf.raw(), b_off),
                        (gdn.ssm_state.raw(), 0),
                        (state.scratch.attn_y.raw(), 0),
                        (gdn.ssm_state.raw(), 0),
                        (gdn.replay_k.raw(), pk_off),
                        (gdn.replay_v.raw(), pv_off),
                        (gdn.replay_g.raw(), pg_off),
                        (gdn.replay_beta.raw(), pb_off),
                    ],
                    &[(12, bytemuck::bytes_of(&rec_p))],
                    (1, 8, 32),
                    (32, 4, 1),
                );
                if !kv_only {
                    MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);

                    let pso_norm = self.ctx.pipeline("gdn_norm_sigmoid_128")?;
                    let norm_p = GdnNormGatedParams {
                        t: t_len as u32,
                        z_stride: 12288,
                        z_offset: 8192,
                        eps: NORM_EPS,
                    };
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_norm,
                        &[
                            (state.scratch.attn_y.raw(), 0),
                            (state.scratch.qkvz.raw(), 0),
                            (self.shared_buf.raw(), w.norm_w),
                            (state.scratch.attn_y.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&norm_p))],
                        (t_len * 32, 1, 1),
                        (32, 1, 1),
                    );
                    MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
                }
            }
        }

        // 4. `out_proj [2048, 4096]` -> `sub_out` (skipped when `kv_only`)
        if kv_only {
            return Ok((cb, enc));
        }
        let use_ane_out = self
            .ane_prefill
            .as_ref()
            .is_some_and(|a| a.enable_out_proj)
            && self.manifest.dense_bits == 8
            && PupAnePrefill::is_bucket(t_len);
        if use_ane_out {
            (cb, enc) = self.execute_hybrid_q8_linear(
                cb,
                enc,
                &state.scratch.attn_y,
                w.out,
                &state.scratch.sub_out,
                2048,
                4096,
                t_len,
                PupAnePoolKind::Out,
                None,
            )?;
        } else {
            if use_hadamard {
                self.encode_wht128_bf16(
                    &enc,
                    &state.scratch.attn_y,
                    0,
                    &state.scratch.attn_y,
                    0,
                    t_len,
                    4096,
                )?;
                MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
            }
            self.encode_q8_linear(
                &enc,
                &state.scratch.attn_y,
                0,
                w.out,
                &state.scratch.sub_out,
                0,
                2048,
                4096,
                t_len,
            )?;
            MetalContext::barrier_buffers(&enc, &[state.scratch.sub_out.raw()]);
        }
        Ok((cb, enc))
    }

    fn encode_gdn_layer_tree(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        w: GdnWeights,
        tree: &crate::dflash::PupDraftTree,
    ) -> Result<()> {
        let t_len = tree.len;
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        let qkvz_in = if use_hadamard {
            self.encode_wht128_bf16(
                enc,
                &state.scratch.x_mixed,
                0,
                &state.scratch.moe_x_rot,
                0,
                t_len,
                2048,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.moe_x_rot.raw()]);
            &state.scratch.moe_x_rot
        } else {
            &state.scratch.x_mixed
        };

        // 1. Concurrent `in_proj_qkvz [12288, 2048]` || `in_proj_ab [64, 2048]`
        self.encode_q8_linear(
            enc,
            qkvz_in,
            0,
            w.qkvz,
            &state.scratch.qkvz,
            0,
            12288,
            2048,
            t_len,
        )?;
        self.encode_bf16_linear(
            enc,
            &state.scratch.x_mixed,
            w.ab,
            &state.scratch.gdn_ab,
            64,
            2048,
            t_len,
            false,
        )?;
        MetalContext::barrier_buffers(
            enc,
            &[state.scratch.qkvz.raw(), state.scratch.gdn_ab.raw()],
        );

        let gdn = &state.gdn[w.gdn_idx];
        let tg = state.tree_gdn.as_ref().expect("tree_gdn initialized");

        // 2. Read-only tree causal conv1d + SiLU + Q/K L2-norm + FP32 g/beta + save raw QKV
        let mut conv_sel_flat = [[0i32; 3]; 12];
        for i in 0..t_len {
            conv_sel_flat[i] = [
                tree.conv_sel[i][0] as i32,
                tree.conv_sel[i][1] as i32,
                tree.conv_sel[i][2] as i32,
            ];
        }
        let cg_p = GdnTreeConvParams {
            t: t_len as u32,
            qkv_stride: 12288,
            apply_l2norm: 1,
            pad: 0,
            conv_sel: conv_sel_flat,
        };
        let pso_cg = self.ctx.pipeline("gdn_conv_and_gates_tree")?;
        MetalContext::dispatch_3d(
            enc,
            pso_cg,
            &[
                (state.scratch.qkvz.raw(), 0),
                (gdn.conv_state.raw(), 0),
                (self.shared_buf.raw(), w.conv_w),
                (state.scratch.gdn_ab.raw(), 0),
                (self.shared_buf.raw(), w.a_log),
                (self.shared_buf.raw(), w.dt_bias),
                (state.scratch.gdn_q.raw(), 0),
                (state.scratch.gdn_k.raw(), 0),
                (state.scratch.gdn_v.raw(), 0),
                (tg.gdn_g[w.gdn_idx].raw(), 0),
                (state.scratch.gdn_beta.raw(), 0),
                (tg.gdn_qkv_raw[w.gdn_idx].raw(), 0),
            ],
            &[(12, bytemuck::bytes_of(&cg_p))],
            (1, t_len, 64),
            (32, 1, 1),
        );
        MetalContext::barrier_buffers(
            enc,
            &[
                state.scratch.gdn_q.raw(),
                state.scratch.gdn_k.raw(),
                state.scratch.gdn_v.raw(),
                tg.gdn_g[w.gdn_idx].raw(),
                state.scratch.gdn_beta.raw(),
            ],
        );

        // 3. Read-only exact tree chunkwise Gated DeltaNet verify + fused Gated RMSNorm*sigmoid
        let mut parent_i32 = [-1i32; 12];
        let mut anc_u32 = [0u32; 12];
        for i in 0..t_len {
            parent_i32[i] = tree.parent[i] as i32;
            anc_u32[i] = tree.anc_mask[i] as u32;
        }
        let step_p = GdnTreeStepParams {
            t: t_len as u32,
            z_stride: 12288,
            z_offset: 8192,
            eps: NORM_EPS,
            parent: parent_i32,
            anc_mask: anc_u32,
        };
        let pso_step = self.ctx.pipeline("gdn_step_tree_verify")?;
        MetalContext::dispatch_1d(
            enc,
            pso_step,
            &[
                (state.scratch.gdn_q.raw(), 0),
                (state.scratch.gdn_k.raw(), 0),
                (state.scratch.gdn_v.raw(), 0),
                (tg.gdn_g[w.gdn_idx].raw(), 0),
                (state.scratch.gdn_beta.raw(), 0),
                (state.scratch.qkvz.raw(), 0),
                (self.shared_buf.raw(), w.norm_w),
                (gdn.ssm_state.raw(), 0),
                (state.scratch.attn_y.raw(), 0),
                (tg.gdn_kh[w.gdn_idx].raw(), 0),
                (tg.gdn_vn[w.gdn_idx].raw(), 0),
                (tg.gdn_cum[w.gdn_idx].raw(), 0),
            ],
            &[(12, bytemuck::bytes_of(&step_p))],
            (32, 1, 1),
            (128, 1, 1),
        );
        MetalContext::barrier_buffers(enc, &[state.scratch.attn_y.raw()]);

        // 4. `out_proj [2048, 4096]` -> `sub_out`
        if use_hadamard {
            self.encode_wht128_bf16(
                enc,
                &state.scratch.attn_y,
                0,
                &state.scratch.attn_y,
                0,
                t_len,
                4096,
            )?;
            MetalContext::barrier_buffers(enc, &[state.scratch.attn_y.raw()]);
        }
        self.encode_q8_linear(
            enc,
            &state.scratch.attn_y,
            0,
            w.out,
            &state.scratch.sub_out,
            0,
            2048,
            4096,
            t_len,
        )?;
        MetalContext::barrier_buffers(enc, &[state.scratch.sub_out.raw()]);
        Ok(())
    }

    /// Ensure a `sel_blocks` buffer large enough for `t_len * k_sel` `i32` entries:
    /// reuses `state.scratch.sel_blocks` with 0 extra RAM whenever `k_sel <= 512`, or lazily
    /// allocates/grows `self.qsa_sel_blocks_ext` when `PUPS_QSA_TOPK > 512` (e.g. `1024`).
    fn ensure_qsa_sel_blocks_ext(
        &mut self,
        state: &ModelState,
        t_len: usize,
        k_sel: usize,
    ) -> Result<bool> {
        let need_bytes = t_len.saturating_mul(k_sel).saturating_mul(4);
        if need_bytes <= state.scratch.sel_blocks.len() {
            return Ok(false);
        }
        let cur_len = self.qsa_sel_blocks_ext.as_ref().map_or(0, MtlBuffer::len);
        if cur_len < need_bytes {
            let alloc_bytes = need_bytes.max(16 * k_sel * 4);
            self.qsa_sel_blocks_ext = Some(MtlBuffer::alloc(&self.ctx.device, alloc_bytes)?);
        }
        Ok(true)
    }

    fn encode_qsa_layer_tree(
        &mut self,
        cb: Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        mut enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        state: &ModelState,
        w: QsaWeights,
        tree: &crate::dflash::PupDraftTree,
    ) -> Result<(
        Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    )> {
        let t_len = tree.len;
        let k_sel = self.qsa_topk;
        let use_ext_sel = self.ensure_qsa_sel_blocks_ext(state, t_len, k_sel)?;
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        let qkv_in = if use_hadamard {
            self.encode_wht128_bf16(
                &enc,
                &state.scratch.x_mixed,
                0,
                &state.scratch.moe_x_rot,
                0,
                t_len,
                2048,
            )?;
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_x_rot.raw()]);
            &state.scratch.moe_x_rot
        } else {
            &state.scratch.x_mixed
        };

        // 1. Concurrent `in_proj_qkv [9216, 2048]` || `index_qk_proj [640, 2048]`
        self.encode_q8_linear(
            &enc,
            qkv_in,
            0,
            w.qkv,
            &state.scratch.qkvz,
            0,
            9216,
            2048,
            t_len,
        )?;
        self.encode_bf16_linear(
            &enc,
            &state.scratch.x_mixed,
            w.idx_qk,
            &state.scratch.idx_qk,
            640,
            2048,
            t_len,
            false,
        )?;
        MetalContext::barrier_buffers(
            &enc,
            &[state.scratch.qkvz.raw(), state.scratch.idx_qk.raw()],
        );

        let qsa = &state.qsa[w.qsa_idx];
        let tg = state.tree_gdn.as_ref().expect("tree_gdn initialized");
        let base_pos = qsa.offset;

        let mut depth_u32 = [0u32; 12];
        let mut anc_u32 = [0u32; 12];
        for i in 0..t_len {
            depth_u32[i] = tree.depth[i] as u32;
            anc_u32[i] = tree.anc_mask[i] as u32;
        }

        // 2. Per-node depth RoPE + write tree K/V to scratch slots base_pos..base_pos+t_len-1
        {
            let pso_prep = self.ctx.pipeline("qsa_qk_norm_rope_tq4_pack_tree")?;
            let prep_p = QsaTreePrepPackParams {
                t: t_len as u32,
                pos0: base_pos as u32,
                k_cap: qsa.gpu_cap as u32,
                q_row_stride: 9216,
                k_row_stride: 9216,
                v_row_stride: 9216,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                depth: depth_u32,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_prep,
                &[
                    (state.scratch.qkvz.raw(), 0),
                    (state.scratch.qkvz.raw(), 8192 * 2),
                    (state.scratch.qkvz.raw(), (8192 + 512) * 2),
                    (self.shared_buf.raw(), w.q_norm_p1),
                    (self.shared_buf.raw(), w.k_norm_p1),
                    (state.scratch.qsa_q_rot.raw(), 0),
                    (state.scratch.qsa_gate.raw(), 0),
                    (qsa.k_codes.raw(), 0),
                    (qsa.k_scales.raw(), 0),
                    (qsa.v_codes.raw(), 0),
                    (qsa.v_scales.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&prep_p))],
                (20, t_len, 1),
                (128, 1, 1),
            );
        }

        // 3. Save raw indexer K rows [0..t_len] into `tg.qsa_idx_raw[w.qsa_idx]` for accepted-path commit!
        enc.endEncoding();
        {
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for t in 0..t_len {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        state.scratch.idx_qk.raw(),
                        (t * 640 + 512) * 2,
                        tg.qsa_idx_raw[w.qsa_idx].raw(),
                        t * 128 * 2,
                        128 * 2,
                    );
                }
            }
            blit.endEncoding();
        }
        enc = MetalContext::new_concurrent_encoder(&cb);

        // 4. Optional Sparse Indexer block selection over committed history [0..qsa.n_pooled)
        let sel_blocks_raw = if use_ext_sel {
            self.qsa_sel_blocks_ext
                .as_ref()
                .expect("qsa_sel_blocks_ext initialized")
                .raw()
        } else {
            state.scratch.sel_blocks.raw()
        };
        let has_sparse = qsa.n_pooled > k_sel;
        if has_sparse {
            let idx_q_p = QsaTreeIdxQParams {
                t: t_len as u32,
                pos0: base_pos as i32,
                q_raw_stride: 640,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                depth: depth_u32,
            };
            let pso_iq = self.ctx.pipeline("qsa_indexer_q_norm_rope_tree")?;
            MetalContext::dispatch_2d(
                &enc,
                pso_iq,
                &[
                    (state.scratch.idx_qk.raw(), 0),
                    (self.shared_buf.raw(), w.idx_q_norm_p1),
                    (state.scratch.idx_q.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&idx_q_p))],
                (1, t_len, 1),
                (32, 4, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.idx_q.raw()]);

            let idx_p = QsaIdxScoreTopkParams {
                t: t_len as u32,
                n_blks: qsa.n_pooled as u32,
                k_sel: k_sel as u32,
                pos0: (qsa.n_pooled * 4) as i32,
                q_raw_stride: 640,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                pad: 0,
            };
            let pso_sc = self.ctx.pipeline("qsa_indexer_score_t4")?;
            MetalContext::dispatch_2d(
                &enc,
                pso_sc,
                &[
                    (state.scratch.idx_q.raw(), 0),
                    (qsa.idx_pooled_k.raw(), 0),
                    (state.scratch.idx_scores.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&idx_p))],
                (qsa.n_pooled.div_ceil(16), t_len.div_ceil(4), 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.idx_scores.raw()]);

            let pso_tk = self.ctx.pipeline("qsa_indexer_score_topk")?;
            MetalContext::dispatch_2d(
                &enc,
                pso_tk,
                &[
                    (state.scratch.idx_scores.raw(), 0),
                    (sel_blocks_raw, 0),
                ],
                &[(2, bytemuck::bytes_of(&idx_p))],
                (1, t_len, 1),
                (256, 1, 1),
            );
        }

        MetalContext::barrier_buffers(
            &enc,
            &[
                state.scratch.qsa_q_rot.raw(),
                state.scratch.qsa_gate.raw(),
                qsa.k_codes.raw(),
                qsa.k_scales.raw(),
                qsa.v_codes.raw(),
                qsa.v_scales.raw(),
                sel_blocks_raw,
            ],
        );

        // 5. Tree-Masked Hadamard-Domain TQ4 GQA-8 Attention + Fused `sigmoid(gate)`
        let active_blks = if has_sparse {
            k_sel
        } else {
            base_pos / 4
        };
        let max_splits_cap = (state.scratch.qsa_part_m.len() / (16 * 4 * t_len))
            .min(state.scratch.qsa_part_l.len() / (16 * 4 * t_len))
            .min(state.scratch.qsa_part_o.len() / (16 * 256 * 4 * t_len))
            .max(1);
        let splits = qsa_decode_splits(t_len, active_blks, max_splits_cap, false);

        let tree_attn_p = QsaTreeAttnParams {
            l_q: t_len as u32,
            k_cap: qsa.gpu_cap as u32,
            k_sel: k_sel as i32,
            past_len: base_pos as i32,
            splits,
            has_sparse: has_sparse as u32,
            has_gate: 1,
            scale: QSA_ATTN_SCALE,
            anc_mask: anc_u32,
        };
        let pso_tree_attn = self.ctx.pipeline("qsa_tq4_attn_decode_tree")?;
        MetalContext::dispatch_3d(
            &enc,
            pso_tree_attn,
            &[
                (state.scratch.qsa_q_rot.raw(), 0),
                (qsa.k_codes.raw(), 0),
                (qsa.k_scales.raw(), 0),
                (qsa.v_codes.raw(), 0),
                (qsa.v_scales.raw(), 0),
                (sel_blocks_raw, 0),
                (state.scratch.qsa_gate.raw(), 0),
                (state.scratch.attn_y.raw(), 0),
                (state.scratch.qsa_part_o.raw(), 0),
                (state.scratch.qsa_part_m.raw(), 0),
                (state.scratch.qsa_part_l.raw(), 0),
            ],
            &[(11, bytemuck::bytes_of(&tree_attn_p))],
            (1, 2, t_len * (splits as usize)),
            (32, 8, 1),
        );
        if splits > 1 {
            MetalContext::barrier_buffers(
                &enc,
                &[
                    state.scratch.qsa_part_o.raw(),
                    state.scratch.qsa_part_m.raw(),
                    state.scratch.qsa_part_l.raw(),
                ],
            );
            let p2_p = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: qsa.gpu_cap as u32,
                k_sel: k_sel as i32,
                past_len: base_pos as i32,
                splits,
                has_sparse: has_sparse as u32,
                has_gate: 1,
                scale: QSA_ATTN_SCALE,
            };
            let pso_p2 = self.ctx.pipeline("qsa_tq4_attn_decode_p2")?;
            MetalContext::dispatch_3d(
                &enc,
                pso_p2,
                &[
                    (state.scratch.qsa_part_o.raw(), 0),
                    (state.scratch.qsa_part_m.raw(), 0),
                    (state.scratch.qsa_part_l.raw(), 0),
                    (state.scratch.qsa_gate.raw(), 0),
                    (state.scratch.attn_y.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&p2_p))],
                (1, 16, t_len),
                (32, 4, 1),
            );
        }
        MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);

        // 6. `o_proj [2048, 4096]` -> `sub_out`
        if use_hadamard {
            self.encode_wht128_bf16(
                &enc,
                &state.scratch.attn_y,
                0,
                &state.scratch.attn_y,
                0,
                t_len,
                4096,
            )?;
            MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
        }
        self.encode_q8_linear(
            &enc,
            &state.scratch.attn_y,
            0,
            w.o,
            &state.scratch.sub_out,
            0,
            2048,
            4096,
            t_len,
        )?;
        MetalContext::barrier_buffers(&enc, &[state.scratch.sub_out.raw()]);

        Ok((cb, enc))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_layer(
        &mut self,
        mut cb: Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        mut enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        state: &mut ModelState,
        w: QsaWeights,
        t_len: usize,
        is_prefill: bool,
        capture_snapshots: bool,
        kv_only: bool,
        allow_ane_qkv: bool,
        skip_qkv_proj: bool,
    ) -> Result<(
        Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    )> {
        // 1. Concurrent `in_proj_qkv [9216, 2048]` || `index_qk_proj [640, 2048]` BF16
        let k_sel = self.qsa_topk;
        let use_ext_sel = self.ensure_qsa_sel_blocks_ext(state, t_len, k_sel)?;
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        if !skip_qkv_proj {
            let use_ane_qkv = allow_ane_qkv
                && self.ane_prefill.is_some()
                && self.manifest.dense_bits == 8
                && PupAnePrefill::is_bucket(t_len);
            if use_ane_qkv {
                (cb, enc) = self.execute_hybrid_q8_linear(
                    cb,
                    enc,
                    &state.scratch.x_mixed,
                    w.qkv,
                    &state.scratch.qkvz,
                    9216,
                    2048,
                    t_len,
                    PupAnePoolKind::Qkv,
                    Some((&state.scratch.x_mixed, w.idx_qk, &state.scratch.idx_qk, 640)),
                )?;
            } else {
                let qkv_in = if use_hadamard {
                    self.encode_wht128_bf16(
                        &enc,
                        &state.scratch.x_mixed,
                        0,
                        &state.scratch.moe_x_rot,
                        0,
                        t_len,
                        2048,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_x_rot.raw()]);
                    &state.scratch.moe_x_rot
                } else {
                    &state.scratch.x_mixed
                };
                self.encode_q8_linear(
                    &enc,
                    qkv_in,
                    0,
                    w.qkv,
                    &state.scratch.qkvz,
                    0,
                    9216,
                    2048,
                    t_len,
                )?;
                self.encode_bf16_linear(
                    &enc,
                    &state.scratch.x_mixed,
                    w.idx_qk,
                    &state.scratch.idx_qk,
                    640,
                    2048,
                    t_len,
                    false,
                )?;
                MetalContext::barrier_buffers(
                    &enc,
                    &[state.scratch.qkvz.raw(), state.scratch.idx_qk.raw()],
                );
            }
        }

        let qsa = &mut state.qsa[w.qsa_idx];
        let pos0 = qsa.offset;
        if capture_snapshots {
            qsa.snap_offset = qsa.offset;
            qsa.snap_n_pooled = qsa.n_pooled;
            qsa.snap_tail_len = qsa.tail_len;
        }

        // 2. Q/gate split + Q/K zero-centered norm + Partial NeoX RoPE + direct TQ4 KV pack!
        {
            let pso_prep = self.ctx.pipeline("qsa_qk_norm_rope_tq4_pack")?;
            let prep_p = QsaPrepPackParams {
                t: t_len as u32,
                pos0: pos0 as u32,
                k_cap: qsa.gpu_cap as u32,
                q_row_stride: 9216,
                k_row_stride: 9216,
                v_row_stride: 9216,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_prep,
                &[
                    (state.scratch.qkvz.raw(), 0),
                    (state.scratch.qkvz.raw(), 8192 * 2),
                    (state.scratch.qkvz.raw(), (8192 + 512) * 2),
                    (self.shared_buf.raw(), w.q_norm_p1),
                    (self.shared_buf.raw(), w.k_norm_p1),
                    (state.scratch.qsa_q_rot.raw(), 0),
                    (state.scratch.qsa_gate.raw(), 0),
                    (qsa.k_codes.raw(), 0),
                    (qsa.k_scales.raw(), 0),
                    (qsa.v_codes.raw(), 0),
                    (qsa.v_scales.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&prep_p))],
                (20, t_len, 1),
                (128, 1, 1),
            );
        }

        // 3. Maintain Sparse Indexer Pooled K (`idx_raw_tail` + `qsa_indexer_pool_k`)
        let old_tail = qsa.tail_len;
        let total_unpooled = old_tail + t_len;
        let pso_pool = self.ctx.pipeline("qsa_indexer_pool_k")?;

        if capture_snapshots {
            // Preserve all `old_tail + t_len` raw K rows contiguously in `idx_raw_tail` for rollback!
            enc.endEncoding();
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for t in 0..t_len {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        state.scratch.idx_qk.raw(),
                        (t * 640 + 512) * 2,
                        qsa.idx_raw_tail.raw(),
                        (old_tail + t) * 128 * 2,
                        128 * 2,
                    );
                }
            }
            blit.endEncoding();
            enc = MetalContext::new_concurrent_encoder(&cb);

            let n_new_blks = total_unpooled / 4;
            if n_new_blks > 0 {
                let pool_p = QsaIdxPoolParams {
                    n_new_blks: n_new_blks as u32,
                    blk_off: qsa.n_pooled as u32,
                    raw_stride: 128,
                    raw_offset: 0,
                    eps: NORM_EPS,
                    neg_log2_step: QSA_NEG_LOG2_STEP,
                };
                MetalContext::dispatch_2d(
                    &enc,
                    pso_pool,
                    &[
                        (qsa.idx_raw_tail.raw(), 0),
                        (self.shared_buf.raw(), w.idx_k_norm_p1),
                        (qsa.idx_pooled_k.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&pool_p))],
                    (1, n_new_blks.div_ceil(4), 1),
                    (32, 4, 1),
                );
            }
            qsa.n_pooled += n_new_blks;
            qsa.tail_len = total_unpooled % 4;
        } else if total_unpooled < 4 {
            // Append `t_len` (1..3) rows into `idx_raw_tail[old_tail..old_tail+t_len]`
            enc.endEncoding();
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for t in 0..t_len {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        state.scratch.idx_qk.raw(),
                        (t * 640 + 512) * 2,
                        qsa.idx_raw_tail.raw(),
                        (old_tail + t) * 128 * 2,
                        128 * 2,
                    );
                }
            }
            blit.endEncoding();
            enc = MetalContext::new_concurrent_encoder(&cb);
            qsa.tail_len = total_unpooled;
        } else if old_tail == 0 {
            // Pool complete 4-token blocks directly from `idx_qk` (0 extra copy!)
            let n_new_blks = t_len / 4;
            let new_tail = t_len % 4;
            let pool_p = QsaIdxPoolParams {
                n_new_blks: n_new_blks as u32,
                blk_off: qsa.n_pooled as u32,
                raw_stride: 640,
                raw_offset: 512,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_pool,
                &[
                    (state.scratch.idx_qk.raw(), 0),
                    (self.shared_buf.raw(), w.idx_k_norm_p1),
                    (qsa.idx_pooled_k.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&pool_p))],
                (1, n_new_blks.div_ceil(4), 1),
                (32, 4, 1),
            );
            if new_tail > 0 {
                enc.endEncoding();
                let blit = cb
                    .blitCommandEncoder()
                    .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                for j in 0..new_tail {
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.idx_qk.raw(),
                            ((n_new_blks * 4 + j) * 640 + 512) * 2,
                            qsa.idx_raw_tail.raw(),
                            j * 128 * 2,
                            128 * 2,
                        );
                    }
                }
                blit.endEncoding();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }
            qsa.n_pooled += n_new_blks;
            qsa.tail_len = new_tail;
        } else {
            // Complete the pending 4-token block using `fill = 4 - old_tail` rows, pool it,
            // then pool any remaining full blocks directly from `idx_qk` and save new tail.
            let fill = 4 - old_tail;
            enc.endEncoding();
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for j in 0..fill {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        state.scratch.idx_qk.raw(),
                        (j * 640 + 512) * 2,
                        qsa.idx_raw_tail.raw(),
                        (old_tail + j) * 128 * 2,
                        128 * 2,
                    );
                }
            }
            blit.endEncoding();
            enc = MetalContext::new_concurrent_encoder(&cb);

            let pool_first = QsaIdxPoolParams {
                n_new_blks: 1,
                blk_off: qsa.n_pooled as u32,
                raw_stride: 128,
                raw_offset: 0,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_pool,
                &[
                    (qsa.idx_raw_tail.raw(), 0),
                    (self.shared_buf.raw(), w.idx_k_norm_p1),
                    (qsa.idx_pooled_k.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&pool_first))],
                (1, 1, 1),
                (32, 4, 1),
            );

            let rem = t_len - fill;
            let more_blks = rem / 4;
            let new_tail = rem % 4;
            if more_blks > 0 {
                let pool_rest = QsaIdxPoolParams {
                    n_new_blks: more_blks as u32,
                    blk_off: (qsa.n_pooled + 1) as u32,
                    raw_stride: 640,
                    raw_offset: 512,
                    eps: NORM_EPS,
                    neg_log2_step: QSA_NEG_LOG2_STEP,
                };
                MetalContext::dispatch_2d(
                    &enc,
                    pso_pool,
                    &[
                        (state.scratch.idx_qk.raw(), fill * 640 * 2),
                        (self.shared_buf.raw(), w.idx_k_norm_p1),
                        (qsa.idx_pooled_k.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&pool_rest))],
                    (1, more_blks.div_ceil(4), 1),
                    (32, 4, 1),
                );
            }
            if new_tail > 0 {
                // Separate blit encoder automatically waits for `pool_first` reading `idx_raw_tail`.
                enc.endEncoding();
                let blit = cb
                    .blitCommandEncoder()
                    .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
                for j in 0..new_tail {
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            state.scratch.idx_qk.raw(),
                            ((fill + more_blks * 4 + j) * 640 + 512) * 2,
                            qsa.idx_raw_tail.raw(),
                            j * 128 * 2,
                            128 * 2,
                        );
                    }
                }
                blit.endEncoding();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }
            qsa.n_pooled += 1 + more_blks;
            qsa.tail_len = new_tail;
        }

        qsa.offset = pos0 + t_len;

        // TensorFold `#11820`: KV cache (`k_codes/k_scales/v_codes/v_scales`) and sparse
        // indexer pooled K (`idx_pooled_k`, `idx_raw_tail`, `n_pooled`, `tail_len`, `offset`)
        // are fully committed. When `kv_only`, skip query-side indexer/attention/`o_proj`.
        if kv_only {
            return Ok((cb, enc));
        }

        // 4. Sparse Indexer Block Selection (activates automatically once `n_pooled > k_sel`)
        let has_sparse = qsa.n_pooled > k_sel;
        if has_sparse {
            MetalContext::barrier_buffers(&enc, &[qsa.idx_pooled_k.raw()]);
            let idx_p = QsaIdxScoreTopkParams {
                t: t_len as u32,
                n_blks: qsa.n_pooled as u32,
                k_sel: k_sel as u32,
                pos0: pos0 as i32,
                q_raw_stride: 640,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                pad: 0,
            };
            let pso_iq = self.ctx.pipeline("qsa_indexer_q_norm_rope")?;
            MetalContext::dispatch_2d(
                &enc,
                pso_iq,
                &[
                    (state.scratch.idx_qk.raw(), 0),
                    (self.shared_buf.raw(), w.idx_q_norm_p1),
                    (state.scratch.idx_q.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&idx_p))],
                (1, t_len, 1),
                (32, 4, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.idx_q.raw()]);

            if qsa_indexer_use_t4(t_len) {
                let pso_sc = self.ctx.pipeline("qsa_indexer_score_t4")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_sc,
                    &[
                        (state.scratch.idx_q.raw(), 0),
                        (qsa.idx_pooled_k.raw(), 0),
                        (state.scratch.idx_scores.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&idx_p))],
                    (qsa.n_pooled.div_ceil(16), t_len.div_ceil(4), 1),
                    (128, 1, 1),
                );
            } else {
                let pso_sc = self.ctx.pipeline("qsa_indexer_score")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_sc,
                    &[
                        (state.scratch.idx_q.raw(), 0),
                        (qsa.idx_pooled_k.raw(), 0),
                        (state.scratch.idx_scores.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&idx_p))],
                    (qsa.n_pooled.div_ceil(16), t_len, 1),
                    (128, 1, 1),
                );
            }
            MetalContext::barrier_buffers(&enc, &[state.scratch.idx_scores.raw()]);

            if qsa_indexer_use_sampled_floor(qsa.n_pooled, k_sel) {
                let sel_raw = if use_ext_sel {
                    self.qsa_sel_blocks_ext
                        .as_ref()
                        .expect("qsa_sel_blocks_ext initialized")
                        .raw()
                } else {
                    state.scratch.sel_blocks.raw()
                };
                let pso_tk = self.ctx.pipeline("qsa_indexer_score_topk_sampled_floor")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_tk,
                    &[
                        (state.scratch.idx_scores.raw(), 0),
                        (sel_raw, 0),
                    ],
                    &[(2, bytemuck::bytes_of(&idx_p))],
                    (1, t_len, 1),
                    (256, 1, 1),
                );
            } else if qsa_indexer_use_split_radix(
                qsa.n_pooled,
                t_len,
                k_sel,
                self.use_qsa_split_radix,
            ) {
                // 16-TG Split Exact MSD Radix-Select (`PUPS_QSA_SPLIT_RADIX`, default ON):
                // saturates all 14 M1 Pro cores in parallel on long contexts (`n_blks >= 2048`).
                if self.qsa_split_hist_buf.is_none() {
                    self.qsa_split_hist_buf =
                        Some(MtlBuffer::alloc(&self.ctx.device, 16 * 16 * 2048 * 4)?);
                }
                let hist_buf = self
                    .qsa_split_hist_buf
                    .as_ref()
                    .expect("qsa_split_hist_buf initialized");
                let sel_raw = if use_ext_sel {
                    self.qsa_sel_blocks_ext
                        .as_ref()
                        .expect("qsa_sel_blocks_ext initialized")
                        .raw()
                } else {
                    state.scratch.sel_blocks.raw()
                };
                let pso_p1 = self.ctx.pipeline("qsa_indexer_score_topk_split_p1")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_p1,
                    &[(state.scratch.idx_scores.raw(), 0), (hist_buf.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&idx_p))],
                    (16, t_len, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_buffers(&enc, &[hist_buf.raw()]);
                let pso_p2 = self.ctx.pipeline("qsa_indexer_score_topk_split_merge")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_p2,
                    &[
                        (state.scratch.idx_scores.raw(), 0),
                        (hist_buf.raw(), 0),
                        (sel_raw, 0),
                    ],
                    &[(3, bytemuck::bytes_of(&idx_p))],
                    (1, t_len, 1),
                    (256, 1, 1),
                );
            } else {
                let sel_raw = if use_ext_sel {
                    self.qsa_sel_blocks_ext
                        .as_ref()
                        .expect("qsa_sel_blocks_ext initialized")
                        .raw()
                } else {
                    state.scratch.sel_blocks.raw()
                };
                let pso_tk = self.ctx.pipeline("qsa_indexer_score_topk")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_tk,
                    &[
                        (state.scratch.idx_scores.raw(), 0),
                        (sel_raw, 0),
                    ],
                    &[(2, bytemuck::bytes_of(&idx_p))],
                    (1, t_len, 1),
                    (256, 1, 1),
                );
            }
        }

        let sel_blocks_raw = if use_ext_sel {
            self.qsa_sel_blocks_ext
                .as_ref()
                .expect("qsa_sel_blocks_ext initialized")
                .raw()
        } else {
            state.scratch.sel_blocks.raw()
        };

        // Sync before attention reads Q, gate, TQ4 KV, and (if sparse) `sel_blocks`.
        MetalContext::barrier_buffers(
            &enc,
            &[
                state.scratch.qsa_q_rot.raw(),
                state.scratch.qsa_gate.raw(),
                qsa.k_codes.raw(),
                qsa.k_scales.raw(),
                qsa.v_codes.raw(),
                qsa.v_scales.raw(),
                sel_blocks_raw,
            ],
        );

        // 5. Hadamard-Domain TQ4 GQA-8 Attention + Fused `sigmoid(gate)` -> `attn_y [T, 4096]`
        if qsa_use_split_kv_decode(is_prefill, t_len, pos0, qsa.gpu_cap, qsa.max_seq) {
            let active_blks = if has_sparse {
                k_sel
            } else {
                (pos0 + t_len) / 4
            };
            let use_gqa8 = qsa_decode_use_gqa8(t_len, active_blks);
            let max_splits_cap = (state.scratch.qsa_part_m.len() / (16 * 4 * t_len))
                .min(state.scratch.qsa_part_l.len() / (16 * 4 * t_len))
                .min(state.scratch.qsa_part_o.len() / (16 * 256 * 4 * t_len));
            let splits = if self.use_wavefit_splitk {
                qsa_decode_splits_wavefit(
                    self.ctx.gpu_core_count,
                    t_len,
                    active_blks,
                    max_splits_cap,
                    use_gqa8,
                )
            } else {
                qsa_decode_splits(t_len, active_blks, max_splits_cap, use_gqa8)
            };
            let attn_p = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: qsa.gpu_cap as u32,
                k_sel: k_sel as i32,
                past_len: pos0 as i32,
                splits,
                has_sparse: has_sparse as u32,
                has_gate: 1,
                scale: QSA_ATTN_SCALE,
            };
            let (pso_dec, tg_dec) = if use_gqa8 {
                (self.ctx.pipeline("qsa_tq4_attn_decode_gqa8")?, (32, 4, 1))
            } else if self.use_nontemporal_loads {
                (self.ctx.pipeline("qsa_tq4_attn_decode_nt")?, (32, 8, 1))
            } else {
                (self.ctx.pipeline("qsa_tq4_attn_decode")?, (32, 8, 1))
            };
            MetalContext::dispatch_3d(
                &enc,
                pso_dec,
                &[
                    (state.scratch.qsa_q_rot.raw(), 0),
                    (qsa.k_codes.raw(), 0),
                    (qsa.k_scales.raw(), 0),
                    (qsa.v_codes.raw(), 0),
                    (qsa.v_scales.raw(), 0),
                    (sel_blocks_raw, 0),
                    (state.scratch.qsa_gate.raw(), 0),
                    (state.scratch.attn_y.raw(), 0),
                    (state.scratch.qsa_part_o.raw(), 0),
                    (state.scratch.qsa_part_m.raw(), 0),
                    (state.scratch.qsa_part_l.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&attn_p))],
                (1, 2, t_len * (splits as usize)),
                tg_dec,
            );
            if splits > 1 {
                MetalContext::barrier_buffers(
                    &enc,
                    &[
                        state.scratch.qsa_part_o.raw(),
                        state.scratch.qsa_part_m.raw(),
                        state.scratch.qsa_part_l.raw(),
                    ],
                );
                let pso_p2 = self.ctx.pipeline("qsa_tq4_attn_decode_p2")?;
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2,
                    &[
                        (state.scratch.qsa_part_o.raw(), 0),
                        (state.scratch.qsa_part_m.raw(), 0),
                        (state.scratch.qsa_part_l.raw(), 0),
                        (state.scratch.qsa_gate.raw(), 0),
                        (state.scratch.attn_y.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&attn_p))],
                    (1, 16, t_len),
                    (32, 4, 1),
                );
            }
        } else {
            let attn_p = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: qsa.gpu_cap as u32,
                k_sel: k_sel as i32,
                past_len: pos0 as i32,
                splits: 1,
                has_sparse: has_sparse as u32,
                has_gate: 1,
                scale: QSA_ATTN_SCALE,
            };
            let pso_pre = self.ctx.pipeline("qsa_tq4_attn_prefill")?;
            MetalContext::dispatch_3d(
                &enc,
                pso_pre,
                &[
                    (state.scratch.qsa_q_rot.raw(), 0),
                    (qsa.k_codes.raw(), 0),
                    (qsa.k_scales.raw(), 0),
                    (qsa.v_codes.raw(), 0),
                    (qsa.v_scales.raw(), 0),
                    (sel_blocks_raw, 0),
                    (state.scratch.qsa_gate.raw(), 0),
                    (state.scratch.attn_y.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&attn_p))],
                (1, 2, t_len),
                (32, 4, 1),
            );
        }
        MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);

        // 6. `o_proj [2048, 4096]` -> `sub_out`
        let use_ane_out = self
            .ane_prefill
            .as_ref()
            .is_some_and(|a| a.enable_out_proj)
            && self.manifest.dense_bits == 8
            && PupAnePrefill::is_bucket(t_len);
        if use_ane_out {
            (cb, enc) = self.execute_hybrid_q8_linear(
                cb,
                enc,
                &state.scratch.attn_y,
                w.o,
                &state.scratch.sub_out,
                2048,
                4096,
                t_len,
                PupAnePoolKind::Out,
                None,
            )?;
        } else {
            if use_hadamard {
                self.encode_wht128_bf16(
                    &enc,
                    &state.scratch.attn_y,
                    0,
                    &state.scratch.attn_y,
                    0,
                    t_len,
                    4096,
                )?;
                MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
            }
            self.encode_q8_linear(
                &enc,
                &state.scratch.attn_y,
                0,
                w.o,
                &state.scratch.sub_out,
                0,
                2048,
                4096,
                t_len,
            )?;
            MetalContext::barrier_buffers(&enc, &[state.scratch.sub_out.raw()]);
        }

        Ok((cb, enc))
    }

    // =========================================================================
    // Helper: MoE Layer (T=1, Small-B 2..8, Prefill >8; Resident & BoundedSlru)
    // =========================================================================

    /// Commit and synchronize a Low-RAM SLRU mid-layer router command buffer.
    ///
    /// When `PEWTER_UMA_SENTINEL=1` (opt-in, default OFF), appends a buffer barrier + 1-thread
    /// `pup_write_sentinel_u32` stamp and spin-waits lock-free on `UmaSentinel` (avoiding Mach
    /// IPC wakeup latency on short router CBs), falling back to `wait_completed_if_checked` if
    /// the timeout elapses. When disabled (default), delegates directly to
    /// `wait_completed_if_checked` with zero overhead.
    fn wait_router_cb(
        &mut self,
        cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    ) -> Result<()> {
        if let Some(ref sentinel) = self.uma_sentinel {
            let mut next_stamp = self.uma_sentinel_seq.wrapping_add(1);
            if next_stamp == 0 {
                next_stamp = 1;
            }
            self.uma_sentinel_seq = next_stamp;
            let pso = self.ctx.pipeline("pup_write_sentinel_u32")?;
            let params = PupSentinelParams {
                stamp: next_stamp,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_1d(
                &enc,
                pso,
                &[(sentinel.raw_buffer(), 0)],
                &[(1, bytemuck::bytes_of(&params))],
                (1, 1, 1),
                (1, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            let timeout_ms = crate::metal::gpu_timeout_duration()
                .map(|d| (d.as_millis() as u64).max(1))
                .unwrap_or(5_000);
            if !sentinel.spin_wait_at_least(next_stamp, timeout_ms) {
                self.ctx
                    .wait_completed_if_checked(&cb, false)
                    .map_err(|e| anyhow!(e))?;
            }
            Ok(())
        } else {
            enc.endEncoding();
            cb.commit();
            self.ctx
                .wait_completed_if_checked(&cb, self.expert_store.is_resident())
                .map_err(|e| anyhow!(e))
        }
    }

    /// Opt-in `RouterGapBiasAuto` (`PUPS_EXPERT_CACHE_BIAS > 0.0`, default `0.0` = disabled/bit-exact):
    /// adds the per-layer adaptive resident bias to `state.scratch.moe_router` in-place before
    /// top-K selection ONLY in `BoundedSlru` mode when `cache.router_gap_bias().is_enabled()`.
    /// Returns `Some((applied_bias, resident_mask, should_sample))` when active, else `None`.
    fn encode_optional_resident_router_bias(
        &mut self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        layer_idx: usize,
        t_len: usize,
        bias_step: Option<usize>,
    ) -> Result<Option<(f32, [u64; 4], bool)>> {
        let Some(step) = bias_step else {
            return Ok(None);
        };
        let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store else {
            return Ok(None);
        };
        if !cache.router_gap_bias().is_enabled() {
            return Ok(None);
        }
        let bias = cache.resident_logit_bias_for_layer(layer_idx);
        let should_sample = cache.router_gap_bias().should_sample(step, layer_idx);
        if bias > 0.0 {
            let mask = cache.cached_mask_for_layer(layer_idx as u16);
            if mask.iter().any(|&w| w != 0) {
                self.resident_mask_u64
                    .as_mut_slice::<u64>(4)
                    .copy_from_slice(&mask);
                let pso_bias = self.ctx.pipeline("pup_apply_resident_logit_bias")?;
                let bias_p = PupResidentBiasParams {
                    t: t_len as u32,
                    bias,
                    pad0: 0,
                    pad1: 0,
                };
                MetalContext::dispatch_2d(
                    enc,
                    pso_bias,
                    &[
                        (state.scratch.moe_router.raw(), 0),
                        (self.resident_mask_u64.raw(), 0),
                    ],
                    &[(2, bytemuck::bytes_of(&bias_p))],
                    (1, t_len, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_buffers(enc, &[state.scratch.moe_router.raw()]);
                return Ok(Some((bias, mask, should_sample)));
            }
        }
        if should_sample {
            Ok(Some((0.0, [0u64; 4], true)))
        } else {
            Ok(None)
        }
    }

    /// Record an unbiased critical flip-gap sample (`l_7 - l_8`) into `RouterGapBiasAuto` on
    /// staggered `(step + layer) % 8 == 0` steps after the router CB completes.
    fn record_optional_router_gap_sample(
        &mut self,
        state: &ModelState,
        layer_idx: usize,
        bias_step: Option<usize>,
        applied: Option<(f32, [u64; 4], bool)>,
    ) {
        let (Some(step), Some((applied_bias, mask, true))) = (bias_step, applied) else {
            return;
        };
        let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store else {
            return;
        };
        let logits = state.scratch.moe_router.as_slice::<f32>(256);
        let mut raw_logits = [0.0f32; 256];
        for (e, dst) in raw_logits.iter_mut().enumerate() {
            let mut v = logits[e];
            if applied_bias > 0.0 && (mask[e >> 6] & (1u64 << (e & 63))) != 0 {
                v -= applied_bias;
            }
            *dst = v;
        }
        cache
            .router_gap_bias_mut()
            .record_from_logits(step, layer_idx, &raw_logits, 8);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_layer(
        &mut self,
        mut cb: Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        mut enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        state: &ModelState,
        layer_idx: usize,
        w: MoeWeights,
        t_len: usize,
        use_t1_fast: bool,
        is_prefill: bool,
        prefetch_next_moe: bool,
        bias_step: Option<usize>,
        prefill_hist: Option<&mut PrefillRoutingHistogram>,
    ) -> Result<(
        Retained<ProtocolObject<dyn objc2_metal::MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    )> {
        let use_slot_map = !self.expert_store.is_resident();
        let use_hadamard = self.manifest.dense_bits == 4 && self.manifest.hadamard_q4;
        // For Hadamard-Q4 `shared_gu`, rotate `x_mixed -> attn_y` (pool_d, free until `shared_dn` writes `moe_sh_out`).
        let sh_gu_in = if use_hadamard {
            self.encode_wht128_bf16(
                &enc,
                &state.scratch.x_mixed,
                0,
                &state.scratch.attn_y,
                0,
                t_len,
                2048,
            )?;
            MetalContext::barrier_buffers(&enc, &[state.scratch.attn_y.raw()]);
            &state.scratch.attn_y
        } else {
            &state.scratch.x_mixed
        };

        let (moe_gu_t1_name, moe_gu_t1_tg) = match (self.use_moe_32row, self.use_nontemporal_loads)
        {
            (true, true) => ("pup_moe_gu_t1_32row_nt", (64, 1, 1)),
            (true, false) => ("pup_moe_gu_t1_32row", (64, 1, 1)),
            (false, true) => ("pup_moe_gu_t1_nt", (128, 1, 1)),
            (false, false) => ("pup_moe_gu_t1", (128, 1, 1)),
        };
        let (moe_dn_t1_name, moe_dn_t1_tg) = match (self.use_moe_32row, self.use_nontemporal_loads)
        {
            (true, true) => ("pup_moe_dn2d_t1_32row_nt", (128, 1, 1)),
            (true, false) => ("pup_moe_dn2d_t1_32row", (128, 1, 1)),
            (false, true) => ("pup_moe_dn2d_t1_nt", (256, 1, 1)),
            (false, false) => ("pup_moe_dn2d_t1", (256, 1, 1)),
        };

        if use_t1_fast {
            let mut progressive_prefix_len: Option<usize> = None;
            // --- T == 1 Ultra-Fast Path (Shared Expert || Multi-TG Router GEMV || WHT512!) ---
            // Schedule `shared_expert` `gate`/`up` immediately on the concurrent compute encoder
            // alongside the MoE router GEMV (`ashhart/TensorFold` PR #12217).
            self.encode_q8_linear(
                &enc,
                sh_gu_in,
                0,
                w.shared_gu,
                &state.scratch.moe_sh_gu,
                0,
                1024,
                2048,
                1,
            )?;

            let pso_rt_gemv = self.ctx.pipeline("pup_router_gemv_t1")?;
            MetalContext::dispatch_1d(
                &enc,
                pso_rt_gemv,
                &[
                    (state.scratch.x_mixed.raw(), 0),
                    (self.shared_buf.raw(), w.router),
                    (self.shared_buf.raw(), w.shared_gate),
                    (state.scratch.moe_router.raw(), 0),
                    (state.scratch.moe_sgate.raw(), 0),
                ],
                &[],
                (33, 1, 1),
                (256, 1, 1),
            );

            let pso_wht = self.ctx.pipeline("pup_wht512_signs")?;
            let wht_p = PupWhtParams {
                rows: 1,
                in_dim: 2048,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_wht,
                &[
                    (state.scratch.x_mixed.raw(), 0),
                    (self.shared_buf.raw(), self.shared.signs_2048),
                    (state.scratch.moe_x_rot.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&wht_p))],
                (4, 1, 1),
                (32, 1, 1),
            );

            if use_slot_map {
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_router.raw()]);
                let applied_bias = self.encode_optional_resident_router_bias(
                    &enc, state, layer_idx, 1, bias_step,
                )?;

                let pso_rt_fin = self.ctx.pipeline("pup_router_topk8_finish")?;
                let rt_p = PupRouterT1Params {
                    norm_topk: 1,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_rt_fin,
                    &[
                        (state.scratch.moe_router.raw(), 0),
                        (state.scratch.moe_exp_ids.raw(), 0),
                        (state.scratch.moe_exp_w.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rt_p))],
                    (1, 1, 1),
                    (256, 1, 1),
                );

                self.wait_router_cb(cb, enc)?;
                self.record_optional_router_gap_sample(state, layer_idx, bias_step, applied_bias);

                let raw_ids = state.scratch.moe_exp_ids.as_slice::<u32>(8);
                let mut uniq = [0u16; 8];
                let mut n_uniq = 0usize;
                for &id in raw_ids {
                    let e = id as u16;
                    if !uniq[..n_uniq].contains(&e) {
                        uniq[n_uniq] = e;
                        n_uniq += 1;
                    }
                }

                let exec_p = PupMoeExecParams {
                    top_k: 8,
                    use_slot_map: 1,
                    do_inject: 0,
                    t: 1,
                    apply_sgate_sigmoid: 0,
                };
                let mid_p = PupWhtParams {
                    rows: 8,
                    in_dim: 512,
                };
                let sh_act_p = PupSwigluParams {
                    rows: 1,
                    inter: 512,
                };

                if self.use_split_moe {
                    let mut slot_map_hit = [0u32; 256];
                    let miss_plan = {
                        let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store else {
                            unreachable!("use_slot_map is only true for BoundedSlru");
                        };
                        cache.plan_split_experts(
                            layer_idx as u16,
                            &uniq[..n_uniq],
                            &mut slot_map_hit,
                        )?
                    };

                    if !miss_plan.has_misses {
                        // 100% resident/prefetched hit: single GPU pass (`shared_expert` || routed MoE),
                        // then immediately trigger Layer-(L+1) router lookahead!
                        state
                            .scratch
                            .slot_map_u32
                            .as_mut_slice::<u32>(256)
                            .copy_from_slice(&slot_map_hit);
                        if let Some(next_layer) = self.layers.get(layer_idx + 1)
                            && let ExpertStore::BoundedSlru(ref cache) = self.expert_store
                        {
                            let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(2048);
                            cache.trigger_router_lookahead_batch(
                                (layer_idx + 1) as u16,
                                x_bf16,
                                1,
                                &self.shared_buf,
                                next_layer.moe.router,
                            );
                        }

                        cb = self.ctx.new_command_buffer();
                        enc = MetalContext::new_concurrent_encoder(&cb);
                        let experts_buf = self.layer_experts_buf(layer_idx);
                        let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
                        MetalContext::dispatch_2d(
                            &enc,
                            pso_sh_act,
                            &[
                                (state.scratch.moe_sh_gu.raw(), 0),
                                (state.scratch.moe_sh_mid.raw(), 0),
                            ],
                            &[(2, bytemuck::bytes_of(&sh_act_p))],
                            (2, 1, 1),
                            (256, 1, 1),
                        );
                        let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                        MetalContext::dispatch_2d(
                            &enc,
                            pso_gu,
                            &[
                                (state.scratch.moe_x_rot.raw(), 0),
                                (state.scratch.moe_exp_ids.raw(), 0),
                                (experts_buf.raw(), 0),
                                (self.shared_buf.raw(), self.shared.lut_f16),
                                (state.scratch.slot_map_u32.raw(), 0),
                                (state.scratch.moe_gu_out.raw(), 0),
                            ],
                            &[(6, bytemuck::bytes_of(&exec_p))],
                            (8, 8, 1),
                            moe_gu_t1_tg,
                        );
                        MetalContext::barrier_buffers(
                            &enc,
                            &[state.scratch.moe_sh_mid.raw(), state.scratch.moe_gu_out.raw()],
                        );

                        let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                        MetalContext::dispatch_1d(
                            &enc,
                            pso_mid,
                            &[
                                (state.scratch.moe_gu_out.raw(), 0),
                                (self.shared_buf.raw(), self.shared.signs_512),
                                (state.scratch.moe_mid_rot.raw(), 0),
                            ],
                            &[(3, bytemuck::bytes_of(&mid_p))],
                            (8, 1, 1),
                            (32, 1, 1),
                        );
                        if use_hadamard {
                            self.encode_wht128_bf16(
                                &enc,
                                &state.scratch.moe_sh_mid,
                                0,
                                &state.scratch.moe_sh_mid,
                                0,
                                1,
                                512,
                            )?;
                            MetalContext::barrier_buffers(
                                &enc,
                                &[state.scratch.moe_sh_mid.raw(), state.scratch.moe_mid_rot.raw()],
                            );
                            self.encode_q8_linear(
                                &enc,
                                &state.scratch.moe_sh_mid,
                                0,
                                w.shared_dn,
                                &state.scratch.moe_sh_out,
                                0,
                                2048,
                                512,
                                1,
                            )?;
                        } else {
                            self.encode_q8_linear(
                                &enc,
                                &state.scratch.moe_sh_mid,
                                0,
                                w.shared_dn,
                                &state.scratch.moe_sh_out,
                                0,
                                2048,
                                512,
                                1,
                            )?;
                            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_mid_rot.raw()]);
                        }

                        let pso_dn = self.ctx.pipeline(moe_dn_t1_name)?;
                        MetalContext::dispatch_2d(
                            &enc,
                            pso_dn,
                            &[
                                (state.scratch.moe_mid_rot.raw(), 0),
                                (state.scratch.moe_exp_ids.raw(), 0),
                                (experts_buf.raw(), 0),
                                (self.shared_buf.raw(), self.shared.lut_f16),
                                (state.scratch.slot_map_u32.raw(), 0),
                                (state.scratch.moe_dn_out.raw(), 0),
                            ],
                            &[(6, bytemuck::bytes_of(&exec_p))],
                            (8, 8, 1),
                            moe_dn_t1_tg,
                        );
                    } else {
                        // Split-Pass Overlap (+ Progressive SSD MoE Overlap when `PUPS_PROGRESSIVE_SSD_MOE=1`):
                        // 1. Commit Pass 1 (`shared_expert` + resident/prefetched hits + progressive
                        //    contiguous resident-prefix FP32 reduce into 8 KiB `moe_prog_acc_f32`)
                        //    WITHOUT waiting!
                        // 2. When `PUPS_PROGRESSIVE_SSD_MOE` is enabled and cold misses exist:
                        //    Stage 1 NVMe reads ONLY 606 KB `gate+up`, wakes GPU Pass 2a (`gu` / `gu+mid`)
                        //    immediately, while Stage 2 NVMe concurrently streams the disjoint 303 KB
                        //    `down_proj` suffix!
                        // 3. Pass 2b finishes `dn2d` on cold misses and resumes reduction at `prefix_len..8`
                        //    in exact router order (0-ULP bit-exact!).
                        let prefix_len = if self.use_progressive_ssd_moe {
                            raw_ids
                                .iter()
                                .take_while(|&&id| {
                                    let eu = id as usize;
                                    eu < 256
                                        && slot_map_hit[eu] != crate::expert_cache::UNMAPPED_SLOT
                                })
                                .count()
                        } else {
                            0
                        };

                        if miss_plan.has_hits {
                            state
                                .scratch
                                .slot_map_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_hit);
                            let cb_hit = self.ctx.new_command_buffer();
                            let enc_hit = MetalContext::new_concurrent_encoder(&cb_hit);
                            let experts_buf = self.layer_experts_buf(layer_idx);
                            let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
                            MetalContext::dispatch_2d(
                                &enc_hit,
                                pso_sh_act,
                                &[
                                    (state.scratch.moe_sh_gu.raw(), 0),
                                    (state.scratch.moe_sh_mid.raw(), 0),
                                ],
                                &[(2, bytemuck::bytes_of(&sh_act_p))],
                                (2, 1, 1),
                                (256, 1, 1),
                            );
                            let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                            MetalContext::dispatch_2d(
                                &enc_hit,
                                pso_gu,
                                &[
                                    (state.scratch.moe_x_rot.raw(), 0),
                                    (state.scratch.moe_exp_ids.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (state.scratch.slot_map_u32.raw(), 0),
                                    (state.scratch.moe_gu_out.raw(), 0),
                                ],
                                &[(6, bytemuck::bytes_of(&exec_p))],
                                (8, 8, 1),
                                moe_gu_t1_tg,
                            );
                            MetalContext::barrier_buffers(
                                &enc_hit,
                                &[state.scratch.moe_sh_mid.raw(), state.scratch.moe_gu_out.raw()],
                            );

                            let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                            MetalContext::dispatch_1d(
                                &enc_hit,
                                pso_mid,
                                &[
                                    (state.scratch.moe_gu_out.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.signs_512),
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                ],
                                &[(3, bytemuck::bytes_of(&mid_p))],
                                (8, 1, 1),
                                (32, 1, 1),
                            );
                            if use_hadamard {
                                self.encode_wht128_bf16(
                                    &enc_hit,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    1,
                                    512,
                                )?;
                                MetalContext::barrier_buffers(
                                    &enc_hit,
                                    &[
                                        state.scratch.moe_sh_mid.raw(),
                                        state.scratch.moe_mid_rot.raw(),
                                    ],
                                );
                                self.encode_q8_linear(
                                    &enc_hit,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    w.shared_dn,
                                    &state.scratch.moe_sh_out,
                                    0,
                                    2048,
                                    512,
                                    1,
                                )?;
                            } else {
                                self.encode_q8_linear(
                                    &enc_hit,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    w.shared_dn,
                                    &state.scratch.moe_sh_out,
                                    0,
                                    2048,
                                    512,
                                    1,
                                )?;
                                MetalContext::barrier_buffers(
                                    &enc_hit,
                                    &[state.scratch.moe_mid_rot.raw()],
                                );
                            }

                            let pso_dn = self.ctx.pipeline(moe_dn_t1_name)?;
                            MetalContext::dispatch_2d(
                                &enc_hit,
                                pso_dn,
                                &[
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                    (state.scratch.moe_exp_ids.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (state.scratch.slot_map_u32.raw(), 0),
                                    (state.scratch.moe_dn_out.raw(), 0),
                                ],
                                &[(6, bytemuck::bytes_of(&exec_p))],
                                (8, 8, 1),
                                moe_dn_t1_tg,
                            );
                            if self.use_progressive_ssd_moe {
                                MetalContext::barrier_buffers(
                                    &enc_hit,
                                    &[
                                        state.scratch.moe_dn_out.raw(),
                                        state.scratch.moe_sh_out.raw(),
                                        state.scratch.moe_exp_w.raw(),
                                        state.scratch.moe_sgate.raw(),
                                    ],
                                );
                                let prog_p = PupMoeProgReduceParams {
                                    prefix_len: prefix_len as u32,
                                    do_inject: 0,
                                    pad0: 0,
                                    pad1: 0,
                                };
                                let pso_prog = self.ctx.pipeline("pup_moe_t1_reduce_prefix")?;
                                MetalContext::dispatch_1d(
                                    &enc_hit,
                                    pso_prog,
                                    &[
                                        (state.scratch.moe_dn_out.raw(), 0),
                                        (state.scratch.moe_exp_w.raw(), 0),
                                        (state.scratch.moe_sh_out.raw(), 0),
                                        (state.scratch.moe_sgate.raw(), 0),
                                        (self.moe_prog_acc_f32.raw(), 0),
                                    ],
                                    &[(5, bytemuck::bytes_of(&prog_p))],
                                    (8, 1, 1),
                                    (256, 1, 1),
                                );
                                progressive_prefix_len = Some(prefix_len);
                            }
                            enc_hit.endEncoding();
                            cb_hit.commit();
                        } else {
                            // 0% hits: commit `shared_expert` (+ prefix_len=0 sh_out*s_gate init)
                            // behind CPU/NVMe miss loads.
                            let cb_sh = self.ctx.new_command_buffer();
                            let enc_sh = MetalContext::new_concurrent_encoder(&cb_sh);
                            let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
                            MetalContext::dispatch_2d(
                                &enc_sh,
                                pso_sh_act,
                                &[
                                    (state.scratch.moe_sh_gu.raw(), 0),
                                    (state.scratch.moe_sh_mid.raw(), 0),
                                ],
                                &[(2, bytemuck::bytes_of(&sh_act_p))],
                                (2, 1, 1),
                                (256, 1, 1),
                            );
                            MetalContext::barrier_buffers(
                                &enc_sh,
                                &[state.scratch.moe_sh_mid.raw()],
                            );
                            if use_hadamard {
                                self.encode_wht128_bf16(
                                    &enc_sh,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    1,
                                    512,
                                )?;
                                MetalContext::barrier_buffers(
                                    &enc_sh,
                                    &[state.scratch.moe_sh_mid.raw()],
                                );
                            }
                            self.encode_q8_linear(
                                &enc_sh,
                                &state.scratch.moe_sh_mid,
                                0,
                                w.shared_dn,
                                &state.scratch.moe_sh_out,
                                0,
                                2048,
                                512,
                                1,
                            )?;
                            if self.use_progressive_ssd_moe {
                                MetalContext::barrier_buffers(
                                    &enc_sh,
                                    &[state.scratch.moe_sh_out.raw(), state.scratch.moe_sgate.raw()],
                                );
                                let prog_p = PupMoeProgReduceParams {
                                    prefix_len: 0,
                                    do_inject: 0,
                                    pad0: 0,
                                    pad1: 0,
                                };
                                let pso_prog = self.ctx.pipeline("pup_moe_t1_reduce_prefix")?;
                                MetalContext::dispatch_1d(
                                    &enc_sh,
                                    pso_prog,
                                    &[
                                        (state.scratch.moe_dn_out.raw(), 0),
                                        (state.scratch.moe_exp_w.raw(), 0),
                                        (state.scratch.moe_sh_out.raw(), 0),
                                        (state.scratch.moe_sgate.raw(), 0),
                                        (self.moe_prog_acc_f32.raw(), 0),
                                    ],
                                    &[(5, bytemuck::bytes_of(&prog_p))],
                                    (8, 1, 1),
                                    (256, 1, 1),
                                );
                                progressive_prefix_len = Some(0);
                            }
                            enc_sh.endEncoding();
                            cb_sh.commit();
                        }

                        // Concurrently on CPU/NVMe: progressive 2-stage GU -> early GPU Pass 2a -> DN
                        // when `PUPS_PROGRESSIVE_SSD_MOE=1` and cold `to_load` misses exist,
                        // otherwise single-stage `load_split_misses`.
                        let slot_map_miss = miss_plan.slot_map_miss;
                        if self.use_progressive_ssd_moe && miss_plan.has_cold_to_load() {
                            let has_inflight = miss_plan.has_inflight();
                            let slot_map_to_load = miss_plan.slot_map_to_load();
                            let slot_map_inflight = miss_plan.slot_map_inflight();

                            // Stage 1 NVMe: read ONLY 606 KB `gate+up` prefix per cold miss.
                            let dn_stage = {
                                let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
                                else {
                                    unreachable!("use_slot_map is only true for BoundedSlru");
                                };
                                cache.load_split_misses_gu(miss_plan)?
                            };

                            // Pass 2a on serial queue (ordered after `cb_hit` / `cb_sh`):
                            // wakes GPU immediately on cold-miss `gate+up` while CPU streams `dn`!
                            self.slot_map_gu_pass2_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_to_load);
                            {
                                let cb_gu2 = self.ctx.new_command_buffer();
                                let enc_gu2 = MetalContext::new_concurrent_encoder(&cb_gu2);
                                let experts_buf = self.layer_experts_buf(layer_idx);
                                let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                                MetalContext::dispatch_2d(
                                    &enc_gu2,
                                    pso_gu,
                                    &[
                                        (state.scratch.moe_x_rot.raw(), 0),
                                        (state.scratch.moe_exp_ids.raw(), 0),
                                        (experts_buf.raw(), 0),
                                        (self.shared_buf.raw(), self.shared.lut_f16),
                                        (self.slot_map_gu_pass2_u32.raw(), 0),
                                        (self.moe_gu_pass2_f32.raw(), 0),
                                    ],
                                    &[(6, bytemuck::bytes_of(&exec_p))],
                                    (8, 8, 1),
                                    moe_gu_t1_tg,
                                );
                                if !has_inflight {
                                    MetalContext::barrier_buffers(
                                        &enc_gu2,
                                        &[self.moe_gu_pass2_f32.raw()],
                                    );
                                    let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                                    MetalContext::dispatch_1d(
                                        &enc_gu2,
                                        pso_mid,
                                        &[
                                            (self.moe_gu_pass2_f32.raw(), 0),
                                            (self.shared_buf.raw(), self.shared.signs_512),
                                            (state.scratch.moe_mid_rot.raw(), 0),
                                        ],
                                        &[(3, bytemuck::bytes_of(&mid_p))],
                                        (8, 1, 1),
                                        (32, 1, 1),
                                    );
                                }
                                enc_gu2.endEncoding();
                                cb_gu2.commit();
                            }

                            // Stage 2 NVMe concurrently: read disjoint 303 KB `dn` suffix + drain inflight.
                            {
                                let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
                                else {
                                    unreachable!("use_slot_map is only true for BoundedSlru");
                                };
                                cache.load_split_misses_dn(dn_stage)?;
                                if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                                    let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(2048);
                                    cache.trigger_router_lookahead_batch(
                                        (layer_idx + 1) as u16,
                                        x_bf16,
                                        1,
                                        &self.shared_buf,
                                        next_layer.moe.router,
                                    );
                                }
                            }

                            // Pass 2b on primary serial queue (strictly ordered after `cb_gu2`).
                            self.slot_map_pass2_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_miss);
                            cb = self.ctx.new_command_buffer();
                            enc = MetalContext::new_concurrent_encoder(&cb);
                            let experts_buf = self.layer_experts_buf(layer_idx);

                            if has_inflight {
                                self.slot_map_inflight_u32
                                    .as_mut_slice::<u32>(256)
                                    .copy_from_slice(&slot_map_inflight);
                                let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                                MetalContext::dispatch_2d(
                                    &enc,
                                    pso_gu,
                                    &[
                                        (state.scratch.moe_x_rot.raw(), 0),
                                        (state.scratch.moe_exp_ids.raw(), 0),
                                        (experts_buf.raw(), 0),
                                        (self.shared_buf.raw(), self.shared.lut_f16),
                                        (self.slot_map_inflight_u32.raw(), 0),
                                        (self.moe_gu_pass2_f32.raw(), 0),
                                    ],
                                    &[(6, bytemuck::bytes_of(&exec_p))],
                                    (8, 8, 1),
                                    moe_gu_t1_tg,
                                );
                                MetalContext::barrier_buffers(&enc, &[self.moe_gu_pass2_f32.raw()]);
                                let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                                MetalContext::dispatch_1d(
                                    &enc,
                                    pso_mid,
                                    &[
                                        (self.moe_gu_pass2_f32.raw(), 0),
                                        (self.shared_buf.raw(), self.shared.signs_512),
                                        (state.scratch.moe_mid_rot.raw(), 0),
                                    ],
                                    &[(3, bytemuck::bytes_of(&mid_p))],
                                    (8, 1, 1),
                                    (32, 1, 1),
                                );
                                MetalContext::barrier_buffers(
                                    &enc,
                                    &[state.scratch.moe_mid_rot.raw()],
                                );
                            }

                            let pso_dn = self.ctx.pipeline(moe_dn_t1_name)?;
                            MetalContext::dispatch_2d(
                                &enc,
                                pso_dn,
                                &[
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                    (state.scratch.moe_exp_ids.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (self.slot_map_pass2_u32.raw(), 0),
                                    (state.scratch.moe_dn_out.raw(), 0),
                                ],
                                &[(6, bytemuck::bytes_of(&exec_p))],
                                (8, 8, 1),
                                moe_dn_t1_tg,
                            );
                        } else {
                            {
                                let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
                                else {
                                    unreachable!("use_slot_map is only true for BoundedSlru");
                                };
                                cache.load_split_misses(miss_plan)?;
                                if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                                    let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(2048);
                                    cache.trigger_router_lookahead_batch(
                                        (layer_idx + 1) as u16,
                                        x_bf16,
                                        1,
                                        &self.shared_buf,
                                        next_layer.moe.router,
                                    );
                                }
                            }

                            // Pass 2 on primary serial queue (strictly ordered after `cb_hit` / `cb_sh`):
                            // writes `pup_moe_gu_t1` to separate `self.moe_gu_pass2_f32` so Pass 1's
                            // `state.scratch.moe_dn_out` (`pool_a`) rows remain completely untouched!
                            self.slot_map_pass2_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_miss);
                            cb = self.ctx.new_command_buffer();
                            enc = MetalContext::new_concurrent_encoder(&cb);
                            let experts_buf = self.layer_experts_buf(layer_idx);
                            let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                            MetalContext::dispatch_2d(
                                &enc,
                                pso_gu,
                                &[
                                    (state.scratch.moe_x_rot.raw(), 0),
                                    (state.scratch.moe_exp_ids.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (self.slot_map_pass2_u32.raw(), 0),
                                    (self.moe_gu_pass2_f32.raw(), 0),
                                ],
                                &[(6, bytemuck::bytes_of(&exec_p))],
                                (8, 8, 1),
                                moe_gu_t1_tg,
                            );
                            MetalContext::barrier_buffers(&enc, &[self.moe_gu_pass2_f32.raw()]);

                            let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                            MetalContext::dispatch_1d(
                                &enc,
                                pso_mid,
                                &[
                                    (self.moe_gu_pass2_f32.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.signs_512),
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                ],
                                &[(3, bytemuck::bytes_of(&mid_p))],
                                (8, 1, 1),
                                (32, 1, 1),
                            );
                            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_mid_rot.raw()]);

                            let pso_dn = self.ctx.pipeline(moe_dn_t1_name)?;
                            MetalContext::dispatch_2d(
                                &enc,
                                pso_dn,
                                &[
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                    (state.scratch.moe_exp_ids.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (self.slot_map_pass2_u32.raw(), 0),
                                    (state.scratch.moe_dn_out.raw(), 0),
                                ],
                                &[(6, bytemuck::bytes_of(&exec_p))],
                                (8, 8, 1),
                                moe_dn_t1_tg,
                            );
                        }
                    }
                } else {
                    // Single-pass fallback (`PUPS_SPLIT_MOE=0`): overlap GPU shared expert behind
                    // CPU/NVMe `ensure_experts_no_auto_prefetch()` on the primary serial queue.
                    {
                        let cb_sh = self.ctx.new_command_buffer();
                        let enc_sh = MetalContext::new_concurrent_encoder(&cb_sh);
                        let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
                        MetalContext::dispatch_2d(
                            &enc_sh,
                            pso_sh_act,
                            &[
                                (state.scratch.moe_sh_gu.raw(), 0),
                                (state.scratch.moe_sh_mid.raw(), 0),
                            ],
                            &[(2, bytemuck::bytes_of(&sh_act_p))],
                            (2, 1, 1),
                            (256, 1, 1),
                        );
                        MetalContext::barrier_buffers(&enc_sh, &[state.scratch.moe_sh_mid.raw()]);
                        if use_hadamard {
                            self.encode_wht128_bf16(
                                &enc_sh,
                                &state.scratch.moe_sh_mid,
                                0,
                                &state.scratch.moe_sh_mid,
                                0,
                                1,
                                512,
                            )?;
                            MetalContext::barrier_buffers(
                                &enc_sh,
                                &[state.scratch.moe_sh_mid.raw()],
                            );
                        }
                        self.encode_q8_linear(
                            &enc_sh,
                            &state.scratch.moe_sh_mid,
                            0,
                            w.shared_dn,
                            &state.scratch.moe_sh_out,
                            0,
                            2048,
                            512,
                            1,
                        )?;
                        enc_sh.endEncoding();
                        cb_sh.commit();
                    }

                    let mut slot_map = [0u32; 256];
                    if let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store {
                        cache.ensure_experts_no_auto_prefetch(
                            layer_idx as u16,
                            &uniq[..n_uniq],
                            &mut slot_map,
                        )?;
                        if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                            let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(2048);
                            cache.trigger_router_lookahead_batch(
                                (layer_idx + 1) as u16,
                                x_bf16,
                                1,
                                &self.shared_buf,
                                next_layer.moe.router,
                            );
                        }
                    }
                    state
                        .scratch
                        .slot_map_u32
                        .as_mut_slice::<u32>(256)
                        .copy_from_slice(&slot_map);
                    cb = self.ctx.new_command_buffer();
                    enc = MetalContext::new_concurrent_encoder(&cb);

                    let experts_buf = self.layer_experts_buf(layer_idx);
                    let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_gu,
                        &[
                            (state.scratch.moe_x_rot.raw(), 0),
                            (state.scratch.moe_exp_ids.raw(), 0),
                            (experts_buf.raw(), 0),
                            (self.shared_buf.raw(), self.shared.lut_f16),
                            (state.scratch.slot_map_u32.raw(), 0),
                            (state.scratch.moe_gu_out.raw(), 0),
                        ],
                        &[(6, bytemuck::bytes_of(&exec_p))],
                        (8, 8, 1),
                        moe_gu_t1_tg,
                    );
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_gu_out.raw()]);

                    let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_mid,
                        &[
                            (state.scratch.moe_gu_out.raw(), 0),
                            (self.shared_buf.raw(), self.shared.signs_512),
                            (state.scratch.moe_mid_rot.raw(), 0),
                        ],
                        &[(3, bytemuck::bytes_of(&mid_p))],
                        (8, 1, 1),
                        (32, 1, 1),
                    );
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_mid_rot.raw()]);

                    let pso_dn = self.ctx.pipeline(moe_dn_t1_name)?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_dn,
                        &[
                            (state.scratch.moe_mid_rot.raw(), 0),
                            (state.scratch.moe_exp_ids.raw(), 0),
                            (experts_buf.raw(), 0),
                            (self.shared_buf.raw(), self.shared.lut_f16),
                            (state.scratch.slot_map_u32.raw(), 0),
                            (state.scratch.moe_dn_out.raw(), 0),
                        ],
                        &[(6, bytemuck::bytes_of(&exec_p))],
                        (8, 8, 1),
                        moe_dn_t1_tg,
                    );
                }
            } else {
                // Resident Concurrent MoE (`ashhart/TensorFold` PR #12217, 0-ULP bit-exact):
                // Decouple the `shared_expert` sub-chain (`moe_sh_gu -> moe_sh_mid -> moe_sh_out`)
                // completely from the router + routed-expert chain (`moe_router -> moe_exp_ids ->
                // moe_gu_out -> moe_mid_rot -> moe_dn_out`) using fine-grained resource barriers
                // so neither path stalls on the other until the final combine!

                // 1. Router top-K selection waits ONLY on `moe_router` (not `moe_sh_gu`!).
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_router.raw()]);
                let pso_rt_fin = self.ctx.pipeline("pup_router_topk8_finish")?;
                let rt_p = PupRouterT1Params {
                    norm_topk: 1,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_rt_fin,
                    &[
                        (state.scratch.moe_router.raw(), 0),
                        (state.scratch.moe_exp_ids.raw(), 0),
                        (state.scratch.moe_exp_w.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rt_p))],
                    (1, 1, 1),
                    (256, 1, 1),
                );

                // 2. Shared-expert SwiGLU + down_proj waits ONLY on `moe_sh_gu` / `moe_sh_mid`
                //    (ZERO router dependency barrier on `shared_expert`'s critical path!).
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_gu.raw()]);
                let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
                let sh_act_p = PupSwigluParams {
                    rows: 1,
                    inter: 512,
                };
                MetalContext::dispatch_2d(
                    &enc,
                    pso_sh_act,
                    &[
                        (state.scratch.moe_sh_gu.raw(), 0),
                        (state.scratch.moe_sh_mid.raw(), 0),
                    ],
                    &[(2, bytemuck::bytes_of(&sh_act_p))],
                    (2, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_mid.raw()]);
                if use_hadamard {
                    self.encode_wht128_bf16(
                        &enc,
                        &state.scratch.moe_sh_mid,
                        0,
                        &state.scratch.moe_sh_mid,
                        0,
                        1,
                        512,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_mid.raw()]);
                }
                self.encode_q8_linear(
                    &enc,
                    &state.scratch.moe_sh_mid,
                    0,
                    w.shared_dn,
                    &state.scratch.moe_sh_out,
                    0,
                    2048,
                    512,
                    1,
                )?;

                // 3. Routed-expert chain waits ONLY on router/routed buffers (`moe_exp_ids`, `moe_x_rot`).
                MetalContext::barrier_buffers(
                    &enc,
                    &[state.scratch.moe_exp_ids.raw(), state.scratch.moe_x_rot.raw()],
                );
                let experts_buf = self.layer_experts_buf(layer_idx);
                let exec_p = PupMoeExecParams {
                    top_k: 8,
                    use_slot_map: 0,
                    do_inject: 0,
                    t: 1,
                    apply_sgate_sigmoid: 0,
                };

                let pso_gu = self.ctx.pipeline(moe_gu_t1_name)?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_gu,
                    &[
                        (state.scratch.moe_x_rot.raw(), 0),
                        (state.scratch.moe_exp_ids.raw(), 0),
                        (experts_buf.raw(), 0),
                        (self.shared_buf.raw(), self.shared.lut_f16),
                        (state.scratch.slot_map_u32.raw(), 0),
                        (state.scratch.moe_gu_out.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&exec_p))],
                    (8, 8, 1),
                    moe_gu_t1_tg,
                );
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_gu_out.raw()]);

                let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                let mid_p = PupWhtParams {
                    rows: 8,
                    in_dim: 512,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_mid,
                    &[
                        (state.scratch.moe_gu_out.raw(), 0),
                        (self.shared_buf.raw(), self.shared.signs_512),
                        (state.scratch.moe_mid_rot.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&mid_p))],
                    (8, 1, 1),
                    (32, 1, 1),
                );
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_mid_rot.raw()]);

                let pso_dn = self.ctx.pipeline(moe_dn_t1_name)?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_dn,
                    &[
                        (state.scratch.moe_mid_rot.raw(), 0),
                        (state.scratch.moe_exp_ids.raw(), 0),
                        (experts_buf.raw(), 0),
                        (self.shared_buf.raw(), self.shared.lut_f16),
                        (state.scratch.slot_map_u32.raw(), 0),
                        (state.scratch.moe_dn_out.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&exec_p))],
                    (8, 8, 1),
                    moe_dn_t1_tg,
                );
            }
            if let Some(prefix_len) = progressive_prefix_len {
                MetalContext::barrier_buffers(
                    &enc,
                    &[
                        state.scratch.moe_dn_out.raw(),
                        state.scratch.moe_exp_w.raw(),
                        self.moe_prog_acc_f32.raw(),
                    ],
                );
                let pso_res = self.ctx.pipeline("pup_moe_t1_reduce_resume_inject")?;
                let res_p = PupMoeProgReduceParams {
                    prefix_len: prefix_len as u32,
                    do_inject: 1,
                    pad0: 0,
                    pad1: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_res,
                    &[
                        (state.scratch.moe_dn_out.raw(), 0),
                        (state.scratch.moe_exp_w.raw(), 0),
                        (self.moe_prog_acc_f32.raw(), 0),
                        (state.scratch.hc_inj_w.raw(), 0),
                        (state.scratch.h_4stream.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&res_p))],
                    (8, 1, 1),
                    (256, 1, 1),
                );
            } else {
                MetalContext::barrier_buffers(
                    &enc,
                    &[
                        state.scratch.moe_dn_out.raw(),
                        state.scratch.moe_sh_out.raw(),
                        state.scratch.moe_exp_w.raw(),
                        state.scratch.moe_sgate.raw(),
                    ],
                );

                let pso_comb = self.ctx.pipeline("pup_moe_t1_reduce_combine_inject")?;
                let comb_p = PupMoeExecParams {
                    top_k: 8,
                    use_slot_map: use_slot_map as u32,
                    do_inject: 1,
                    t: 1,
                    apply_sgate_sigmoid: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_comb,
                    &[
                        (state.scratch.moe_dn_out.raw(), 0),
                        (state.scratch.moe_exp_w.raw(), 0),
                        (state.scratch.moe_sh_out.raw(), 0),
                        (state.scratch.moe_sgate.raw(), 0),
                        (state.scratch.hc_inj_w.raw(), 0),
                        (state.scratch.h_4stream.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&comb_p))],
                    (8, 1, 1),
                    (256, 1, 1),
                );
            }
            MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw()]);
        } else if !is_prefill {
            // --- Small-Batch (1 <= T <= 8, DFlash2 verify!) ---
            // Launch `shared_expert` `gate`/`up` immediately alongside the MoE router GEMV!
            self.encode_q8_linear(
                &enc,
                sh_gu_in,
                0,
                w.shared_gu,
                &state.scratch.moe_sh_gu,
                0,
                1024,
                2048,
                t_len,
            )?;
            self.encode_bf16_linear(
                &enc,
                &state.scratch.x_mixed,
                w.router,
                &state.scratch.moe_router,
                256,
                2048,
                t_len,
                true,
            )?;
            self.encode_bf16_linear(
                &enc,
                &state.scratch.x_mixed,
                w.shared_gate,
                &state.scratch.moe_sgate,
                1,
                2048,
                t_len,
                true,
            )?;
            let pso_wht = self.ctx.pipeline("pup_wht512_signs")?;
            let wht_p = PupWhtParams {
                rows: t_len as u32,
                in_dim: 2048,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_wht,
                &[
                    (state.scratch.x_mixed.raw(), 0),
                    (self.shared_buf.raw(), self.shared.signs_2048),
                    (state.scratch.moe_x_rot.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&wht_p))],
                (t_len * 4, 1, 1),
                (32, 1, 1),
            );
            // Resource-scoped barriers: route_bucket waits ONLY on `moe_router`,
            // `shared_expert` SwiGLU waits ONLY on `moe_sh_gu` (zero router barrier!).
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_router.raw()]);
            let applied_bias = if use_slot_map {
                self.encode_optional_resident_router_bias(
                    &enc, state, layer_idx, t_len, bias_step,
                )?
            } else {
                None
            };

            let rb_name = if moe_should_use_simd_ballot_dedup(
                t_len,
                8,
                256,
                self.use_simd_ballot_dedup,
            ) {
                "pup_moe_smallb_route_bucket_ballot"
            } else {
                "pup_moe_smallb_route_bucket"
            };
            let pso_rb = self.ctx.pipeline(rb_name)?;
            let route_p = PupRouteParams {
                t: t_len as u32,
                norm_topk: 1,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_rb,
                &[
                    (state.scratch.moe_router.raw(), 0),
                    (state.scratch.moe_exp_w.raw(), 0),
                    (state.scratch.moe_smallb_n_active.raw(), 0),
                    (state.scratch.moe_smallb_slot_e.raw(), 0),
                    (state.scratch.moe_smallb_slot_off.raw(), 0),
                    (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                    (state.scratch.moe_smallb_sorted_tok.raw(), 0),
                    (state.scratch.moe_smallb_tok_row_map.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&route_p))],
                (1, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_gu.raw()]);
            let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
            let sh_act_p = PupSwigluParams {
                rows: t_len as u32,
                inter: 512,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_sh_act,
                &[
                    (state.scratch.moe_sh_gu.raw(), 0),
                    (state.scratch.moe_sh_mid.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&sh_act_p))],
                (2, t_len, 1),
                (256, 1, 1),
            );

            let exec_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: use_slot_map as u32,
                do_inject: 0,
                t: t_len as u32,
                apply_sgate_sigmoid: 0,
            };
            let mid_p = PupWhtParams {
                rows: (t_len * 8) as u32,
                in_dim: 512,
            };

            let (use_pass2_bufs, encode_shared_dn_in_cb, skip_gu_mid) = if use_slot_map {
                self.wait_router_cb(cb, enc)?;
                self.record_optional_router_gap_sample(state, layer_idx, bias_step, applied_bias);

                let n_active = state.scratch.moe_smallb_n_active.as_slice::<u32>(1)[0] as usize;
                let uniq = state.scratch.moe_smallb_slot_e.as_slice::<u16>(n_active);

                if self.use_split_moe {
                    let mut slot_map_hit = [0u32; 256];
                    let miss_plan = {
                        let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store else {
                            unreachable!("use_slot_map is only true for BoundedSlru");
                        };
                        cache.plan_split_experts(layer_idx as u16, uniq, &mut slot_map_hit)?
                    };

                    if !miss_plan.has_misses {
                        // 100% resident/prefetched hit: single GPU pass (`shared_dn` || routed MoE),
                        // then immediately trigger Layer-(L+1) router lookahead!
                        state
                            .scratch
                            .slot_map_u32
                            .as_mut_slice::<u32>(256)
                            .copy_from_slice(&slot_map_hit);
                        if let Some(next_layer) = self.layers.get(layer_idx + 1)
                            && let ExpertStore::BoundedSlru(ref cache) = self.expert_store
                        {
                            let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(t_len * 2048);
                            cache.trigger_router_lookahead_batch(
                                (layer_idx + 1) as u16,
                                x_bf16,
                                t_len,
                                &self.shared_buf,
                                next_layer.moe.router,
                            );
                        }
                        cb = self.ctx.new_command_buffer();
                        enc = MetalContext::new_concurrent_encoder(&cb);
                        (false, true, false)
                    } else {
                        if miss_plan.has_hits {
                            // Split-Pass Overlap: commit Pass 1 (`shared_dn` + resident/prefetched
                            // routed hits) on the serial queue WITHOUT waiting!
                            state
                                .scratch
                                .slot_map_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_hit);
                            let cb_hit = self.ctx.new_command_buffer();
                            let enc_hit = MetalContext::new_concurrent_encoder(&cb_hit);
                            let experts_buf = self.layer_experts_buf(layer_idx);
                            let pso_gu = self.ctx.pipeline("pup_moe_smallb_gu")?;
                            MetalContext::dispatch_2d(
                                &enc_hit,
                                pso_gu,
                                &[
                                    (state.scratch.moe_x_rot.raw(), 0),
                                    (state.scratch.moe_smallb_n_active.raw(), 0),
                                    (state.scratch.moe_smallb_slot_e.raw(), 0),
                                    (state.scratch.moe_smallb_slot_off.raw(), 0),
                                    (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                                    (state.scratch.moe_smallb_sorted_tok.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (state.scratch.slot_map_u32.raw(), 0),
                                    (state.scratch.moe_gu_out.raw(), 0),
                                ],
                                &[(10, bytemuck::bytes_of(&exec_p))],
                                (8, t_len * 8, 1),
                                (128, 1, 1),
                            );
                            if use_hadamard {
                                self.encode_wht128_bf16(
                                    &enc_hit,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    t_len,
                                    512,
                                )?;
                                MetalContext::barrier_buffers(
                                    &enc_hit,
                                    &[
                                        state.scratch.moe_gu_out.raw(),
                                        state.scratch.moe_sh_mid.raw(),
                                    ],
                                );
                            } else {
                                self.encode_q8_linear(
                                    &enc_hit,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    w.shared_dn,
                                    &state.scratch.moe_sh_out,
                                    0,
                                    2048,
                                    512,
                                    t_len,
                                )?;
                                MetalContext::barrier_buffers(
                                    &enc_hit,
                                    &[state.scratch.moe_gu_out.raw()],
                                );
                            }

                            let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                            MetalContext::dispatch_1d(
                                &enc_hit,
                                pso_mid,
                                &[
                                    (state.scratch.moe_gu_out.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.signs_512),
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                ],
                                &[(3, bytemuck::bytes_of(&mid_p))],
                                (t_len * 8, 1, 1),
                                (32, 1, 1),
                            );
                            if use_hadamard {
                                self.encode_q8_linear(
                                    &enc_hit,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    w.shared_dn,
                                    &state.scratch.moe_sh_out,
                                    0,
                                    2048,
                                    512,
                                    t_len,
                                )?;
                            }
                            MetalContext::barrier_buffers(
                                &enc_hit,
                                &[state.scratch.moe_mid_rot.raw()],
                            );

                            let pso_dn = self.ctx.pipeline("pup_moe_smallb_dn")?;
                            MetalContext::dispatch_2d(
                                &enc_hit,
                                pso_dn,
                                &[
                                    (state.scratch.moe_mid_rot.raw(), 0),
                                    (state.scratch.moe_smallb_n_active.raw(), 0),
                                    (state.scratch.moe_smallb_slot_e.raw(), 0),
                                    (state.scratch.moe_smallb_slot_off.raw(), 0),
                                    (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                                    (experts_buf.raw(), 0),
                                    (self.shared_buf.raw(), self.shared.lut_f16),
                                    (state.scratch.slot_map_u32.raw(), 0),
                                    (state.scratch.moe_dn_out.raw(), 0),
                                ],
                                &[(9, bytemuck::bytes_of(&exec_p))],
                                (16, t_len * 8, 1),
                                (128, 1, 1),
                            );
                            enc_hit.endEncoding();
                            cb_hit.commit();
                        } else {
                            // 0% hits: commit `shared_dn` only behind CPU/NVMe miss loads.
                            let cb_sh = self.ctx.new_command_buffer();
                            let enc_sh = MetalContext::new_concurrent_encoder(&cb_sh);
                            if use_hadamard {
                                self.encode_wht128_bf16(
                                    &enc_sh,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    &state.scratch.moe_sh_mid,
                                    0,
                                    t_len,
                                    512,
                                )?;
                                MetalContext::barrier_buffers(
                                    &enc_sh,
                                    &[state.scratch.moe_sh_mid.raw()],
                                );
                            }
                            self.encode_q8_linear(
                                &enc_sh,
                                &state.scratch.moe_sh_mid,
                                0,
                                w.shared_dn,
                                &state.scratch.moe_sh_out,
                                0,
                                2048,
                                512,
                                t_len,
                            )?;
                            enc_sh.endEncoding();
                            cb_sh.commit();
                        }

                        // Concurrently on CPU/NVMe: progressive 2-stage GU -> early GPU Pass 2a -> DN
                        // when `PUPS_PROGRESSIVE_SSD_MOE=1` and cold misses exist.
                        let slot_map_miss = miss_plan.slot_map_miss;
                        if self.use_progressive_ssd_moe && miss_plan.has_cold_to_load() {
                            let has_inflight = miss_plan.has_inflight();
                            let slot_map_to_load = miss_plan.slot_map_to_load();
                            let slot_map_inflight = miss_plan.slot_map_inflight();

                            // Stage 1 NVMe: read ONLY 606 KB `gate+up` prefix per cold miss.
                            let dn_stage = {
                                let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
                                else {
                                    unreachable!("use_slot_map is only true for BoundedSlru");
                                };
                                cache.load_split_misses_gu(miss_plan)?
                            };

                            // Pass 2a on serial queue: wake GPU immediately on cold-miss `gate+up`!
                            self.slot_map_gu_pass2_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_to_load);
                            {
                                let cb_gu2 = self.ctx.new_command_buffer();
                                let enc_gu2 = MetalContext::new_concurrent_encoder(&cb_gu2);
                                let experts_buf = self.layer_experts_buf(layer_idx);
                                let pso_gu = self.ctx.pipeline("pup_moe_smallb_gu")?;
                                MetalContext::dispatch_2d(
                                    &enc_gu2,
                                    pso_gu,
                                    &[
                                        (state.scratch.moe_x_rot.raw(), 0),
                                        (state.scratch.moe_smallb_n_active.raw(), 0),
                                        (state.scratch.moe_smallb_slot_e.raw(), 0),
                                        (state.scratch.moe_smallb_slot_off.raw(), 0),
                                        (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                                        (state.scratch.moe_smallb_sorted_tok.raw(), 0),
                                        (experts_buf.raw(), 0),
                                        (self.shared_buf.raw(), self.shared.lut_f16),
                                        (self.slot_map_gu_pass2_u32.raw(), 0),
                                        (self.moe_gu_pass2_f32.raw(), 0),
                                    ],
                                    &[(10, bytemuck::bytes_of(&exec_p))],
                                    (8, t_len * 8, 1),
                                    (128, 1, 1),
                                );
                                if !has_inflight {
                                    MetalContext::barrier_buffers(
                                        &enc_gu2,
                                        &[self.moe_gu_pass2_f32.raw()],
                                    );
                                    let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                                    MetalContext::dispatch_1d(
                                        &enc_gu2,
                                        pso_mid,
                                        &[
                                            (self.moe_gu_pass2_f32.raw(), 0),
                                            (self.shared_buf.raw(), self.shared.signs_512),
                                            (state.scratch.moe_mid_rot.raw(), 0),
                                        ],
                                        &[(3, bytemuck::bytes_of(&mid_p))],
                                        (t_len * 8, 1, 1),
                                        (32, 1, 1),
                                    );
                                }
                                enc_gu2.endEncoding();
                                cb_gu2.commit();
                            }

                            // Stage 2 NVMe concurrently: stream disjoint 303 KB `dn` + L+1 lookahead.
                            {
                                let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
                                else {
                                    unreachable!("use_slot_map is only true for BoundedSlru");
                                };
                                cache.load_split_misses_dn(dn_stage)?;
                                if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                                    let x_bf16 =
                                        state.scratch.x_mixed.as_slice::<u16>(t_len * 2048);
                                    cache.trigger_router_lookahead_batch(
                                        (layer_idx + 1) as u16,
                                        x_bf16,
                                        t_len,
                                        &self.shared_buf,
                                        next_layer.moe.router,
                                    );
                                }
                            }

                            // Pass 2b on primary serial queue (ordered after `cb_gu2`).
                            self.slot_map_pass2_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_miss);
                            cb = self.ctx.new_command_buffer();
                            enc = MetalContext::new_concurrent_encoder(&cb);
                            if has_inflight {
                                self.slot_map_inflight_u32
                                    .as_mut_slice::<u32>(256)
                                    .copy_from_slice(&slot_map_inflight);
                                let experts_buf = self.layer_experts_buf(layer_idx);
                                let pso_gu = self.ctx.pipeline("pup_moe_smallb_gu")?;
                                MetalContext::dispatch_2d(
                                    &enc,
                                    pso_gu,
                                    &[
                                        (state.scratch.moe_x_rot.raw(), 0),
                                        (state.scratch.moe_smallb_n_active.raw(), 0),
                                        (state.scratch.moe_smallb_slot_e.raw(), 0),
                                        (state.scratch.moe_smallb_slot_off.raw(), 0),
                                        (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                                        (state.scratch.moe_smallb_sorted_tok.raw(), 0),
                                        (experts_buf.raw(), 0),
                                        (self.shared_buf.raw(), self.shared.lut_f16),
                                        (self.slot_map_inflight_u32.raw(), 0),
                                        (self.moe_gu_pass2_f32.raw(), 0),
                                    ],
                                    &[(10, bytemuck::bytes_of(&exec_p))],
                                    (8, t_len * 8, 1),
                                    (128, 1, 1),
                                );
                                MetalContext::barrier_buffers(&enc, &[self.moe_gu_pass2_f32.raw()]);
                                let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                                MetalContext::dispatch_1d(
                                    &enc,
                                    pso_mid,
                                    &[
                                        (self.moe_gu_pass2_f32.raw(), 0),
                                        (self.shared_buf.raw(), self.shared.signs_512),
                                        (state.scratch.moe_mid_rot.raw(), 0),
                                    ],
                                    &[(3, bytemuck::bytes_of(&mid_p))],
                                    (t_len * 8, 1, 1),
                                    (32, 1, 1),
                                );
                                MetalContext::barrier_buffers(
                                    &enc,
                                    &[state.scratch.moe_mid_rot.raw()],
                                );
                            }
                            (true, false, true)
                        } else {
                            {
                                let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store
                                else {
                                    unreachable!("use_slot_map is only true for BoundedSlru");
                                };
                                cache.load_split_misses(miss_plan)?;
                                if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                                    let x_bf16 =
                                        state.scratch.x_mixed.as_slice::<u16>(t_len * 2048);
                                    cache.trigger_router_lookahead_batch(
                                        (layer_idx + 1) as u16,
                                        x_bf16,
                                        t_len,
                                        &self.shared_buf,
                                        next_layer.moe.router,
                                    );
                                }
                            }

                            // Pass 2 on primary serial queue (strictly ordered after `cb_hit` / `cb_sh`).
                            self.slot_map_pass2_u32
                                .as_mut_slice::<u32>(256)
                                .copy_from_slice(&slot_map_miss);
                            cb = self.ctx.new_command_buffer();
                            enc = MetalContext::new_concurrent_encoder(&cb);
                            (true, false, false)
                        }
                    }
                } else {
                    // Single-pass fallback (`PUPS_SPLIT_MOE=0`): overlap GPU `shared_dn` behind
                    // CPU/NVMe `ensure_experts_no_auto_prefetch()`.
                    {
                        let cb_sh = self.ctx.new_command_buffer();
                        let enc_sh = MetalContext::new_concurrent_encoder(&cb_sh);
                        if use_hadamard {
                            self.encode_wht128_bf16(
                                &enc_sh,
                                &state.scratch.moe_sh_mid,
                                0,
                                &state.scratch.moe_sh_mid,
                                0,
                                t_len,
                                512,
                            )?;
                            MetalContext::barrier_buffers(
                                &enc_sh,
                                &[state.scratch.moe_sh_mid.raw()],
                            );
                        }
                        self.encode_q8_linear(
                            &enc_sh,
                            &state.scratch.moe_sh_mid,
                            0,
                            w.shared_dn,
                            &state.scratch.moe_sh_out,
                            0,
                            2048,
                            512,
                            t_len,
                        )?;
                        enc_sh.endEncoding();
                        cb_sh.commit();
                    }

                    let mut slot_map = [0u32; 256];
                    if let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store {
                        cache.ensure_experts_no_auto_prefetch(
                            layer_idx as u16,
                            uniq,
                            &mut slot_map,
                        )?;
                        if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                            let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(t_len * 2048);
                            cache.trigger_router_lookahead_batch(
                                (layer_idx + 1) as u16,
                                x_bf16,
                                t_len,
                                &self.shared_buf,
                                next_layer.moe.router,
                            );
                        }
                    }
                    state
                        .scratch
                        .slot_map_u32
                        .as_mut_slice::<u32>(256)
                        .copy_from_slice(&slot_map);
                    cb = self.ctx.new_command_buffer();
                    enc = MetalContext::new_concurrent_encoder(&cb);
                    (false, false, false)
                }
            } else {
                // Resident mode: finish `shared_expert` `down_proj` behind `moe_sh_mid` only
                // (ZERO router/bucket dependency barrier!), then sync routed buffers separately.
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_mid.raw()]);
                if use_hadamard {
                    self.encode_wht128_bf16(
                        &enc,
                        &state.scratch.moe_sh_mid,
                        0,
                        &state.scratch.moe_sh_mid,
                        0,
                        t_len,
                        512,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_mid.raw()]);
                }
                self.encode_q8_linear(
                    &enc,
                    &state.scratch.moe_sh_mid,
                    0,
                    w.shared_dn,
                    &state.scratch.moe_sh_out,
                    0,
                    2048,
                    512,
                    t_len,
                )?;
                MetalContext::barrier_buffers(
                    &enc,
                    &[
                        state.scratch.moe_smallb_n_active.raw(),
                        state.scratch.moe_smallb_slot_e.raw(),
                        state.scratch.moe_smallb_slot_off.raw(),
                        state.scratch.moe_smallb_slot_cnt.raw(),
                        state.scratch.moe_smallb_sorted_tok.raw(),
                        state.scratch.moe_smallb_tok_row_map.raw(),
                        state.scratch.moe_x_rot.raw(),
                    ],
                );
                (false, false, false)
            };

            let experts_buf = self.layer_experts_buf(layer_idx);
            let final_slot_map = if use_pass2_bufs {
                &self.slot_map_pass2_u32
            } else {
                &state.scratch.slot_map_u32
            };
            let final_gu_out = if use_pass2_bufs {
                debug_assert!(t_len <= MAX_VERIFY_LEN);
                &self.moe_gu_pass2_f32
            } else {
                &state.scratch.moe_gu_out
            };

            if !skip_gu_mid {
                let pso_gu = self.ctx.pipeline("pup_moe_smallb_gu")?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_gu,
                    &[
                        (state.scratch.moe_x_rot.raw(), 0),
                        (state.scratch.moe_smallb_n_active.raw(), 0),
                        (state.scratch.moe_smallb_slot_e.raw(), 0),
                        (state.scratch.moe_smallb_slot_off.raw(), 0),
                        (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                        (state.scratch.moe_smallb_sorted_tok.raw(), 0),
                        (experts_buf.raw(), 0),
                        (self.shared_buf.raw(), self.shared.lut_f16),
                        (final_slot_map.raw(), 0),
                        (final_gu_out.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&exec_p))],
                    (8, t_len * 8, 1),
                    (128, 1, 1),
                );
                if encode_shared_dn_in_cb {
                    if use_hadamard {
                        self.encode_wht128_bf16(
                            &enc,
                            &state.scratch.moe_sh_mid,
                            0,
                            &state.scratch.moe_sh_mid,
                            0,
                            t_len,
                            512,
                        )?;
                        MetalContext::barrier_buffers(
                            &enc,
                            &[final_gu_out.raw(), state.scratch.moe_sh_mid.raw()],
                        );
                    } else {
                        self.encode_q8_linear(
                            &enc,
                            &state.scratch.moe_sh_mid,
                            0,
                            w.shared_dn,
                            &state.scratch.moe_sh_out,
                            0,
                            2048,
                            512,
                            t_len,
                        )?;
                        MetalContext::barrier_buffers(&enc, &[final_gu_out.raw()]);
                    }
                } else {
                    MetalContext::barrier_buffers(&enc, &[final_gu_out.raw()]);
                }

                let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
                MetalContext::dispatch_1d(
                    &enc,
                    pso_mid,
                    &[
                        (final_gu_out.raw(), 0),
                        (self.shared_buf.raw(), self.shared.signs_512),
                        (state.scratch.moe_mid_rot.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&mid_p))],
                    (t_len * 8, 1, 1),
                    (32, 1, 1),
                );
                if encode_shared_dn_in_cb && use_hadamard {
                    self.encode_q8_linear(
                        &enc,
                        &state.scratch.moe_sh_mid,
                        0,
                        w.shared_dn,
                        &state.scratch.moe_sh_out,
                        0,
                        2048,
                        512,
                        t_len,
                    )?;
                }
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_mid_rot.raw()]);
            }

            let pso_dn = self.ctx.pipeline("pup_moe_smallb_dn")?;
            MetalContext::dispatch_2d(
                &enc,
                pso_dn,
                &[
                    (state.scratch.moe_mid_rot.raw(), 0),
                    (state.scratch.moe_smallb_n_active.raw(), 0),
                    (state.scratch.moe_smallb_slot_e.raw(), 0),
                    (state.scratch.moe_smallb_slot_off.raw(), 0),
                    (state.scratch.moe_smallb_slot_cnt.raw(), 0),
                    (experts_buf.raw(), 0),
                    (self.shared_buf.raw(), self.shared.lut_f16),
                    (final_slot_map.raw(), 0),
                    (state.scratch.moe_dn_out.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (16, t_len * 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(
                &enc,
                &[
                    state.scratch.moe_dn_out.raw(),
                    state.scratch.moe_sh_out.raw(),
                    state.scratch.moe_sgate.raw(),
                    state.scratch.moe_exp_w.raw(),
                    state.scratch.moe_smallb_tok_row_map.raw(),
                ],
            );

            let pso_comb = self.ctx.pipeline("pup_moe_smallb_combine_inject")?;
            let comb_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: use_slot_map as u32,
                do_inject: 1,
                t: t_len as u32,
                apply_sgate_sigmoid: 1, // `bf16_gemv_small_f32` outputs raw pre-sigmoid logits!
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_comb,
                &[
                    (state.scratch.moe_dn_out.raw(), 0),
                    (state.scratch.moe_smallb_tok_row_map.raw(), 0),
                    (state.scratch.moe_exp_w.raw(), 0),
                    (state.scratch.moe_sh_out.raw(), 0),
                    (state.scratch.moe_sgate.raw(), 0),
                    (state.scratch.hc_inj_w.raw(), 0),
                    (state.scratch.h_4stream.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&comb_p))],
                (8, t_len, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw()]);
        } else {
            // --- Prefill (T > 8): Counting Sort + Zero-Expansion simdgroup_half8x8 MMA ---
            // Launch `shared_expert` `gate`/`up` immediately alongside MoE router GEMM!
            self.encode_q8_linear(
                &enc,
                sh_gu_in,
                0,
                w.shared_gu,
                &state.scratch.moe_sh_gu,
                0,
                1024,
                2048,
                t_len,
            )?;
            self.encode_bf16_linear(
                &enc,
                &state.scratch.x_mixed,
                w.router,
                &state.scratch.moe_router,
                256,
                2048,
                t_len,
                true,
            )?;
            self.encode_bf16_linear(
                &enc,
                &state.scratch.x_mixed,
                w.shared_gate,
                &state.scratch.moe_sgate_bf16,
                1,
                2048,
                t_len,
                false,
            )?;
            let pso_wht = self.ctx.pipeline("pup_wht512_signs")?;
            let wht_p = PupWhtParams {
                rows: t_len as u32,
                in_dim: 2048,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_wht,
                &[
                    (state.scratch.x_mixed.raw(), 0),
                    (self.shared_buf.raw(), self.shared.signs_2048),
                    (state.scratch.moe_x_rot.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&wht_p))],
                (t_len * 4, 1, 1),
                (32, 1, 1),
            );
            // Resource-scoped barriers: `softmax_topk` waits ONLY on `moe_router`,
            // `shared_expert` waits ONLY on `moe_sh_gu` (zero router dependency!).
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_router.raw()]);

            let route_p = PupRouteParams {
                t: t_len as u32,
                norm_topk: 1,
                pad0: 0,
                pad1: 0,
            };
            let pso_st = self.ctx.pipeline("pup_moe_prefill_softmax_topk")?;
            MetalContext::dispatch_2d(
                &enc,
                pso_st,
                &[
                    (state.scratch.moe_router.raw(), 0),
                    (state.scratch.moe_exp_ids.raw(), 0),
                    (state.scratch.moe_exp_w.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&route_p))],
                (1, t_len.div_ceil(4), 1),
                (32, 4, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_gu.raw()]);
            let pso_sh_act = self.ctx.pipeline("pup_swiglu_split")?;
            let sh_act_p = PupSwigluParams {
                rows: t_len as u32,
                inter: 512,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_sh_act,
                &[
                    (state.scratch.moe_sh_gu.raw(), 0),
                    (state.scratch.moe_sh_mid.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&sh_act_p))],
                (2, t_len, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_exp_ids.raw()]);

            let cs_name = if self.use_adaptive_moe_tiles {
                "pup_moe_prefill_counting_sort_tiles_adaptive"
            } else {
                "pup_moe_prefill_counting_sort_tiles"
            };
            let pso_cs = self.ctx.pipeline(cs_name)?;
            MetalContext::dispatch_1d(
                &enc,
                pso_cs,
                &[
                    (state.scratch.moe_exp_ids.raw(), 0),
                    (state.scratch.moe_prefill_sorted_tok.raw(), 0),
                    (state.scratch.moe_prefill_inv_perm.raw(), 0),
                    (state.scratch.moe_prefill_n_tiles.raw(), 0),
                    (state.scratch.moe_prefill_tile_e.raw(), 0),
                    (state.scratch.moe_prefill_tile_off.raw(), 0),
                    (state.scratch.moe_prefill_tile_cnt.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&route_p))],
                (1, 1, 1),
                (512, 1, 1),
            );

            let dispatch_tiles = if use_slot_map {
                self.wait_router_cb(cb, enc)?;

                // Overlap GPU `shared_dn` GEMM behind CPU/NVMe `wait_prefill_layer` / `ensure_experts`!
                {
                    let cb_sh = self.ctx.new_command_buffer();
                    let enc_sh = MetalContext::new_concurrent_encoder(&cb_sh);
                    if use_hadamard {
                        self.encode_wht128_bf16(
                            &enc_sh,
                            &state.scratch.moe_sh_mid,
                            0,
                            &state.scratch.moe_sh_mid,
                            0,
                            t_len,
                            512,
                        )?;
                        MetalContext::barrier_buffers(&enc_sh, &[state.scratch.moe_sh_mid.raw()]);
                    }
                    self.encode_q8_linear(
                        &enc_sh,
                        &state.scratch.moe_sh_mid,
                        0,
                        w.shared_dn,
                        &state.scratch.moe_sh_out,
                        0,
                        2048,
                        512,
                        t_len,
                    )?;
                    enc_sh.endEncoding();
                    cb_sh.commit();
                }

                let n_tiles = state.scratch.moe_prefill_n_tiles.as_slice::<u32>(3)[2] as usize;
                if let Some(hist) = prefill_hist {
                    let tile_es = state.scratch.moe_prefill_tile_e.as_slice::<u16>(n_tiles);
                    let tile_cnts = state.scratch.moe_prefill_tile_cnt.as_slice::<u16>(n_tiles);
                    hist.record_tiles(layer_idx, tile_es, tile_cnts);
                }
                let mut slot_map = [0u32; 256];
                if let ExpertStore::BoundedSlru(ref mut cache) = self.expert_store {
                    if t_len >= 64 {
                        cache.wait_prefill_layer(layer_idx as u16, &mut slot_map)?;
                        if prefetch_next_moe {
                            cache.start_prefill_layer_async((layer_idx + 1) as u16);
                        }
                    } else {
                        // Medium prompt (`9 <= t_len < 64`, `incoai/splash` `359368b898`):
                        // track per-layer `prompt_loads[256]`, prioritize high-frequency experts,
                        // and trigger HUSH/HighPrioIoGuard-aware frequency-ordered next-layer prefetch!
                        let tile_es = state.scratch.moe_prefill_tile_e.as_slice::<u16>(n_tiles);
                        let tile_cnts = state.scratch.moe_prefill_tile_cnt.as_slice::<u16>(n_tiles);
                        let mut exp_counts = [0u32; 256];
                        let mut uniq: Vec<u16> = Vec::with_capacity(256);
                        for (&e, &cnt) in tile_es.iter().zip(tile_cnts.iter()) {
                            let eu = e as usize;
                            if eu < 256 {
                                if exp_counts[eu] == 0 {
                                    uniq.push(e);
                                }
                                exp_counts[eu] = exp_counts[eu].saturating_add(cnt as u32);
                            }
                        }
                        uniq.sort_unstable_by(|&a, &b| {
                            exp_counts[b as usize]
                                .cmp(&exp_counts[a as usize])
                                .then_with(|| a.cmp(&b))
                        });
                        cache.record_prompt_loads(layer_idx as u16, tile_es, tile_cnts);
                        cache.ensure_experts_no_auto_prefetch(
                            layer_idx as u16,
                            &uniq,
                            &mut slot_map,
                        )?;
                        if prefetch_next_moe {
                            cache.trigger_medium_prompt_prefetch(layer_idx as u16, &uniq);
                        }
                    }
                }
                state
                    .scratch
                    .slot_map_u32
                    .as_mut_slice::<u32>(256)
                    .copy_from_slice(&slot_map);
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
                n_tiles.max(1)
            } else {
                // Resident mode: finish `shared_expert` `down_proj` behind `moe_sh_mid` only
                // (ZERO router/counting-sort dependency barrier!), then sync routed buffers.
                MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_mid.raw()]);
                if use_hadamard {
                    self.encode_wht128_bf16(
                        &enc,
                        &state.scratch.moe_sh_mid,
                        0,
                        &state.scratch.moe_sh_mid,
                        0,
                        t_len,
                        512,
                    )?;
                    MetalContext::barrier_buffers(&enc, &[state.scratch.moe_sh_mid.raw()]);
                }
                self.encode_q8_linear(
                    &enc,
                    &state.scratch.moe_sh_mid,
                    0,
                    w.shared_dn,
                    &state.scratch.moe_sh_out,
                    0,
                    2048,
                    512,
                    t_len,
                )?;
                MetalContext::barrier_buffers(
                    &enc,
                    &[
                        state.scratch.moe_prefill_sorted_tok.raw(),
                        state.scratch.moe_prefill_inv_perm.raw(),
                        state.scratch.moe_prefill_n_tiles.raw(),
                        state.scratch.moe_prefill_tile_e.raw(),
                        state.scratch.moe_prefill_tile_off.raw(),
                        state.scratch.moe_prefill_tile_cnt.raw(),
                        state.scratch.moe_x_rot.raw(),
                    ],
                );
                let max_tiles_bound = if self.use_adaptive_moe_tiles {
                    256 + (t_len * 8) / 64
                } else {
                    256 + (t_len * 8) / 32
                };
                (t_len * 8)
                    .min(max_tiles_bound)
                    .min(state.scratch.max_prefill_tiles)
            };

            let experts_buf = self.layer_experts_buf(layer_idx);
            let exec_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: use_slot_map as u32,
                do_inject: 0,
                t: t_len as u32,
                apply_sgate_sigmoid: 0,
            };

            // Grouped short-prefill MoE (`9 <= T <= 64`, `PUPS_SHORT_PREFILL_MOE=1`,
            // `antirez/ds4` `ea6a2584` / `c901e30f`): reuses each expert weight load across
            // up to 4 token pairs in exact per-row dot order without MMA tile-padding overhead.
            let (gu_name, gu_grid_x, dn_name, dn_grid_x) = if self.use_adaptive_moe_tiles {
                (
                    "pup_moe_prefill_mma_gu_adaptive",
                    16usize,
                    "pup_moe_prefill_mma_dn_adaptive",
                    32usize,
                )
            } else if self.use_short_prefill_moe && (17..=64).contains(&t_len) {
                (
                    "pup_moe_short_prefill_gu",
                    8usize,
                    "pup_moe_short_prefill_dn",
                    16usize,
                )
            } else {
                ("pup_moe_prefill_mma_gu", 16usize, "pup_moe_prefill_mma_dn", 32usize)
            };
            let pso_gu = self.ctx.pipeline(gu_name)?;
            MetalContext::dispatch_2d(
                &enc,
                pso_gu,
                &[
                    (state.scratch.moe_x_rot.raw(), 0),
                    (state.scratch.moe_prefill_n_tiles.raw(), 0),
                    (state.scratch.moe_prefill_tile_e.raw(), 0),
                    (state.scratch.moe_prefill_tile_off.raw(), 0),
                    (state.scratch.moe_prefill_tile_cnt.raw(), 0),
                    (state.scratch.moe_prefill_sorted_tok.raw(), 0),
                    (experts_buf.raw(), 0),
                    (self.shared_buf.raw(), self.shared.lut_f16),
                    (state.scratch.slot_map_u32.raw(), 0),
                    (state.scratch.moe_gu_out.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&exec_p))],
                (gu_grid_x, dispatch_tiles, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_gu_out.raw()]);

            let pso_mid = self.ctx.pipeline("pup_swiglu_wht512_signs")?;
            let mid_p = PupWhtParams {
                rows: (t_len * 8) as u32,
                in_dim: 512,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_mid,
                &[
                    (state.scratch.moe_gu_out.raw(), 0),
                    (self.shared_buf.raw(), self.shared.signs_512),
                    (state.scratch.moe_mid_rot.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (t_len * 8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.moe_mid_rot.raw()]);

            let pso_dn = self.ctx.pipeline(dn_name)?;
            MetalContext::dispatch_2d(
                &enc,
                pso_dn,
                &[
                    (state.scratch.moe_mid_rot.raw(), 0),
                    (state.scratch.moe_prefill_n_tiles.raw(), 0),
                    (state.scratch.moe_prefill_tile_e.raw(), 0),
                    (state.scratch.moe_prefill_tile_off.raw(), 0),
                    (state.scratch.moe_prefill_tile_cnt.raw(), 0),
                    (experts_buf.raw(), 0),
                    (self.shared_buf.raw(), self.shared.lut_f16),
                    (state.scratch.slot_map_u32.raw(), 0),
                    (state.scratch.moe_dn_out.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (dn_grid_x, dispatch_tiles, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(
                &enc,
                &[
                    state.scratch.moe_dn_out.raw(),
                    state.scratch.moe_sh_out.raw(),
                    state.scratch.moe_sgate_bf16.raw(),
                    state.scratch.moe_exp_w.raw(),
                    state.scratch.moe_prefill_inv_perm.raw(),
                ],
            );

            let pso_comb = self.ctx.pipeline("pup_moe_prefill_combine")?;
            let comb_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: use_slot_map as u32,
                do_inject: 1,
                t: t_len as u32,
                apply_sgate_sigmoid: 1,
            };
            MetalContext::dispatch_2d(
                &enc,
                pso_comb,
                &[
                    (state.scratch.moe_dn_out.raw(), 0),
                    (state.scratch.moe_prefill_inv_perm.raw(), 0),
                    (state.scratch.moe_exp_w.raw(), 0),
                    (state.scratch.moe_sh_out.raw(), 0),
                    (state.scratch.moe_sgate_bf16.raw(), 0),
                    (state.scratch.hc_inj_w.raw(), 0),
                    (state.scratch.h_4stream.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&comb_p))],
                (8, t_len, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[state.scratch.h_4stream.raw()]);
        }

        Ok((cb, enc))
    }

    // =========================================================================
    // Helper: 2-Stage Parallel GPU Vocabulary ArgMax (`valid_vocab = 248077`)
    // =========================================================================

    fn encode_argmax_2stage(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &ModelState,
        batch: usize,
    ) -> Result<()> {
        self.encode_argmax_2stage_into(
            enc,
            &state.scratch.logits_f32,
            &state.scratch.argmax_part_val,
            &state.scratch.argmax_part_idx,
            &state.scratch.out_ids_u32,
            batch,
        )
    }

    fn encode_argmax_2stage_into(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        logits_f32: &MtlBuffer,
        argmax_part_val: &MtlBuffer,
        argmax_part_idx: &MtlBuffer,
        out_ids_u32: &MtlBuffer,
        batch: usize,
    ) -> Result<()> {
        let valid_vocab = self.manifest.valid_vocab;
        let parts = valid_vocab.div_ceil(8192);
        let params = ArgmaxVocabParams {
            b: batch as u32,
            vocab_stride: self.manifest.vocab_size as u32,
            valid_vocab: valid_vocab as u32,
            parts: parts as u32,
        };
        let pso_p1 = self.ctx.pipeline("argmax_vocab_f32_p1")?;
        MetalContext::dispatch_2d(
            enc,
            pso_p1,
            &[
                (logits_f32.raw(), 0),
                (argmax_part_val.raw(), 0),
                (argmax_part_idx.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&params))],
            (parts, batch, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_buffers(
            enc,
            &[argmax_part_val.raw(), argmax_part_idx.raw()],
        );
        let pso_p2 = self.ctx.pipeline("argmax_vocab_f32_p2")?;
        MetalContext::dispatch_1d(
            enc,
            pso_p2,
            &[
                (argmax_part_val.raw(), 0),
                (argmax_part_idx.raw(), 0),
                (out_ids_u32.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&params))],
            (batch, 1, 1),
            (32, 1, 1),
        );
        Ok(())
    }

    /// Encode in-CB GPU grammar bitmask + exact lowest-index argmax (`pups_grammar_mask_argmax_f32`).
    ///
    /// - `logits_f32`: `[batch, vocab_stride]` FP32 logits buffer.
    /// - `bitmask_u32`: `[batch, ceil(valid_vocab / 32)]` compact bitmask (`bit (i & 31)` of word `i >> 5` = 1 if token `i` is allowed).
    /// - `out_ids_u32`: `[batch]` output winning token IDs (`0xFFFFFFFF` if no token is allowed).
    #[allow(dead_code)]
    pub fn encode_grammar_mask_argmax(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        logits_f32: &MtlBuffer,
        bitmask_u32: &MtlBuffer,
        out_ids_u32: &MtlBuffer,
        batch: usize,
    ) -> Result<()> {
        let valid_vocab = self.manifest.valid_vocab;
        let params = GrammarMaskArgmaxParams {
            b: batch as u32,
            vocab_stride: self.manifest.vocab_size as u32,
            valid_vocab: valid_vocab as u32,
            mask_words: valid_vocab.div_ceil(32) as u32,
        };
        let pso = self.ctx.pipeline("pups_grammar_mask_argmax_f32")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[
                (logits_f32.raw(), 0),
                (bitmask_u32.raw(), 0),
                (out_ids_u32.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&params))],
            (batch, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[inline]
    fn layer_experts_buf(&self, layer_idx: usize) -> &MtlBuffer {
        match &self.expert_store {
            ExpertStore::Resident { layer_bufs } => &layer_bufs[layer_idx],
            ExpertStore::BoundedSlru(cache) => cache.slab_buf(),
        }
    }
}

/// Route decode/verify (`!is_prefill`) AND short follow-up prompt chunks
/// (`2 <= t_len <= 16 && pos0 >= 256`) through Split-KV `qsa_tq4_attn_decode_gqa8`
/// (`jundot/omlx` PR #7133), unless HorizonKV bounded-GPU cold-spill is active
/// (`gpu_cap < max_seq`).
#[inline]
pub(crate) fn qsa_use_split_kv_decode(
    is_prefill: bool,
    t_len: usize,
    pos0: usize,
    gpu_cap: usize,
    max_seq: usize,
) -> bool {
    if !is_prefill {
        return true;
    }
    let hkv_cold_spill = gpu_cap < max_seq;
    !hkv_cold_spill && (2..=16).contains(&t_len) && pos0 >= 256
}

/// Choose whether to dispatch the grouped 8-Q-head-per-KV-tile MMA decode kernel
/// (`qsa_tq4_attn_decode_gqa8`) over the Direct-L1 4-token unrolled kernel
/// (`qsa_tq4_attn_decode`).
///
/// M1 Pro GPU A/B crossover:
/// - `T == 1` & `kv < 128` (`active_blks < 32`): Direct-L1 wins (`39.3us` vs `41.9us`).
/// - `T == 1` & `kv >= 128` (`active_blks >= 32`): `gqa8` wins (`1.10x..2.16x`).
/// - `T >= 2` (DFlash-2 verify): `gqa8` wins across all KV lengths (`1.31x..2.43x`).
#[inline]
pub(crate) fn qsa_decode_use_gqa8(t_len: usize, active_blks: usize) -> bool {
    t_len >= 2 || active_blks >= 32
}

/// Choose Split-KV count for QSA decode bounded by `max_splits_cap` (the pre-allocated
/// `qsa_part_o` / `qsa_part_m` / `qsa_part_l` slot capacity divided by `t_len`).
#[inline]
pub(crate) fn qsa_decode_splits(
    t_len: usize,
    active_blks: usize,
    max_splits_cap: usize,
    use_gqa8: bool,
) -> u32 {
    let cap = max_splits_cap.max(1) as u32;
    let desired = if t_len == 1 {
        if use_gqa8 && active_blks >= 256 && cap >= 16 {
            16
        } else if active_blks >= 256 {
            8
        } else if active_blks >= 64 {
            4
        } else {
            1
        }
    } else if (use_gqa8 && active_blks >= 128) || active_blks >= 256 {
        4
    } else {
        1
    };
    desired.min(cap).max(1)
}

/// Wave-Fit Split-K QSA decode split planner (`ashhart/HKV` PR #59; `PUPS_WAVEFIT_SPLITK`):
/// uses `wavefit_split_k_for_cores` on `n_groups = 2 * t_len` KV-head*query threadgroups
/// so total launched threadgroups target `2 * gpu_core_count` without sparse straggler
/// tail waves (e.g. `14` splits = `28` TGs = 2 exact waves on 14-core M1 Pro at `T=1`,
/// vs legacy `16` splits = `32` TGs with a 4-TG tail wave).
#[inline]
pub(crate) fn qsa_decode_splits_wavefit(
    gpu_core_count: u32,
    t_len: usize,
    active_blks: usize,
    max_splits_cap: usize,
    use_gqa8: bool,
) -> u32 {
    let cap = max_splits_cap.max(1);
    let kv_len = active_blks.saturating_mul(4);
    let min_kv_per_split = if use_gqa8 { 64 } else { 256 };
    let n_groups = t_len.max(1).saturating_mul(2);
    let splits = wavefit_split_k_for_cores(gpu_core_count, n_groups, kv_len, min_kv_per_split);
    splits.min(cap).max(1) as u32
}

/// Gate 16-TG split exact MSD radix-select (`qsa_indexer_score_topk_split_p1` + `_merge`;
/// `PUPS_QSA_SPLIT_RADIX`, default ON) to long contexts (`n_blks >= 2048` / `kv_len >= 8192`)
/// with `1 <= t_len <= 16` and `1 <= k_sel <= 2048` so all 14 M1 Pro cores saturate in parallel.
#[inline]
pub(crate) fn qsa_indexer_use_split_radix(
    n_blks: usize,
    t_len: usize,
    k_sel: usize,
    enabled: bool,
) -> bool {
    enabled
        && n_blks >= 2048
        && n_blks > k_sel
        && (1..=16).contains(&t_len)
        && (1..=2048).contains(&k_sel)
}

/// Collision-density gate for spill-free scalar `uint64_t` 128-slot `simd_ballot` expert dedup
/// (`KyaniteLabs/SandRunes` PR #502 `3d365adc`; `PUPS_SIMD_BALLOT_DEDUP`, default ON).
///
/// Triggers on `2 <= t_len <= 16` (`top_k * t_len <= 128`) whenever expected slot collision
/// density is non-trivial (`2 * top_k * t_len >= 64` or `2 * top_k * t_len >= n_experts`,
/// i.e. `T >= 4` for Pack-of-Pups `top_k = 8, n_experts = 256`).
#[inline]
pub(crate) fn moe_should_use_simd_ballot_dedup(
    t_len: usize,
    top_k: usize,
    n_experts: usize,
    enabled: bool,
) -> bool {
    if !enabled || !(2..=16).contains(&t_len) || top_k == 0 || n_experts == 0 {
        return false;
    }
    let total_slots = top_k.saturating_mul(t_len);
    if total_slots > 128 {
        return false;
    }
    let double_slots = total_slots.saturating_mul(2);
    double_slots >= 64 || double_slots >= n_experts
}

/// Choose whether to dispatch the shared 4-query MMA QSA index-scorer
/// (`qsa_indexer_score_t4`) over the single-query `qsa_indexer_score`.
///
/// M1 Pro GPU A/B crossover:
/// - `T == 1`: single-query `qsa_indexer_score` wins (`5.3..13.7us` vs `5.7..20.4us`).
/// - `T >= 2`: `qsa_indexer_score_t4` wins across all KV lengths (`1.06x..2.43x`).
#[inline]
pub(crate) fn qsa_indexer_use_t4(t_len: usize) -> bool {
    t_len >= 2
}

/// Gate `qsa_indexer_score_topk_sampled_floor` (`jundot/omlx` PR #7134) to `>= 64K` context
/// (`n_blks >= 16384`, `k_sel <= 2048`), overridable via `PEWTER_QSA_SAMPLED_FLOOR=0|1`.
#[inline]
pub(crate) fn qsa_indexer_use_sampled_floor(n_blks: usize, k_sel: usize) -> bool {
    if k_sel == 0 || k_sel > 2048 {
        return false;
    }
    if let Ok(v) = std::env::var("PEWTER_QSA_SAMPLED_FLOOR") {
        let s = v.trim();
        if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
            return false;
        }
        if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") {
            return n_blks > k_sel;
        }
    }
    n_blks >= 16384
}

// =============================================================================
// Weight Resolution & Path Helpers
// =============================================================================

fn env_flag_default_on(name: &str) -> bool {
    std::env::var(name)
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

/// Default QSA sparse block top-K (`512` blocks = `2,048` selected tokens).
pub const PUPS_QSA_TOPK_DEFAULT: usize = QSA_K_SEL;

/// Maximum supported QSA sparse block top-K (`2,048` blocks = `8,192` selected tokens),
/// bounded by the Metal indexer bitonic/radix scratch capacity (`CAND_CAP = 3072`).
pub const PUPS_QSA_TOPK_MAX: usize = 2048;

/// Parse `PUPS_QSA_TOPK` (`Kryzern/ember-engine` `qwen4_128k_kv.cuh`: `1024` lifts 6K–76K needle
/// recall `93/108 -> 105/108`), safely clamping into `[1..=PUPS_QSA_TOPK_MAX]`.
#[inline]
pub fn parse_pups_qsa_topk_env(raw: &str) -> Option<usize> {
    let v = raw.trim().parse::<usize>().ok()?;
    if v == 0 {
        return None;
    }
    Some(v.clamp(1, PUPS_QSA_TOPK_MAX))
}

/// Resolve active QSA sparse block top-K from `PUPS_QSA_TOPK` (default `512`).
#[inline]
pub fn pups_qsa_topk_from_env() -> usize {
    std::env::var("PUPS_QSA_TOPK")
        .ok()
        .and_then(|s| parse_pups_qsa_topk_env(&s))
        .unwrap_or(PUPS_QSA_TOPK_DEFAULT)
}

fn default_shader_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/pewter"))
}

fn resolve_engram_dir(pupbin_path: &Path, manifest_dir: &str) -> PathBuf {
    let candidate = PathBuf::from(manifest_dir);
    if candidate.join("lookup").is_dir() {
        return candidate;
    }
    if let Some(parent) = pupbin_path.parent()
        && parent.join("lookup").is_dir()
    {
        return parent.to_path_buf();
    }
    candidate
}

fn off(file: &PupBinFile, name: &str) -> Result<usize> {
    Ok(file.tensor(name)?.offset as usize)
}

fn quant_off(file: &PupBinFile, prefix: &str, bits: u8) -> Result<QuantOff> {
    if bits == 6 {
        Ok(QuantOff {
            q: off(file, &format!("{prefix}.ql"))?,
            qh: off(file, &format!("{prefix}.qh"))?,
            s: off(file, &format!("{prefix}.s"))?,
        })
    } else {
        Ok(QuantOff {
            q: off(file, &format!("{prefix}.q"))?,
            qh: 0,
            s: off(file, &format!("{prefix}.s"))?,
        })
    }
}

fn hc_off(file: &PupBinFile, prefix: &str, has_inj: bool, dense_bits: u8) -> Result<HcOff> {
    Ok(HcOff {
        norm_p1: off(file, &format!("{prefix}.norm_p1"))?,
        inj: if has_inj {
            off(file, &format!("{prefix}.inj"))?
        } else {
            0
        },
        down: quant_off(file, &format!("{prefix}.down"), dense_bits)?,
        up: quant_off(file, &format!("{prefix}.up"), dense_bits)?,
    })
}

fn read_i64_array<const N: usize>(file: &PupBinFile, name: &str) -> Result<[i64; N]> {
    let bytes = file.tensor_bytes(name)?;
    if bytes.len() != N * 8 {
        bail!(
            "Tensor '{name}' expected {} bytes ({N} i64s), got {}",
            N * 8,
            bytes.len()
        );
    }
    let mut out = [0i64; N];
    for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *dst = i64::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(out)
}

fn resolve_weights(file: &PupBinFile) -> Result<(SharedWeights, Vec<LayerWeights>)> {
    let num_layers = file.manifest.num_layers;
    let dense_bits = file.manifest.dense_bits;
    let lm_head_bits = file.manifest.lm_head_bits;

    let ple_key = if dense_bits == 6 {
        "l1.ple.kv.ql"
    } else {
        "l1.ple.kv.q"
    };
    let ple = if num_layers > 1 && file.manifest.tensors.contains_key(ple_key) {
        Some(PleWeights {
            kv: quant_off(file, "l1.ple.kv", dense_bits)?,
            norm_key_p1: off(file, "l1.ple.norm_key_p1")?,
            norm_query_p1: off(file, "l1.ple.norm_query_p1")?,
            norm_conv_p1: off(file, "l1.ple.norm_conv_p1")?,
            conv_w: off(file, "l1.ple.conv_w")?,
            multipliers: read_i64_array::<3>(file, "l1.ple.multipliers")?,
            vocab_sizes: read_i64_array::<16>(file, "l1.ple.vocab_sizes")?,
            offsets: read_i64_array::<16>(file, "l1.ple.offsets")?,
        })
    } else {
        None
    };

    let signs_128 = if dense_bits == 4 && file.manifest.hadamard_q4 {
        off(file, "signs_128")?
    } else {
        0
    };

    let shared = SharedWeights {
        lut_f16: off(file, "lut_f16")?,
        signs_2048: off(file, "signs_2048")?,
        signs_512: off(file, "signs_512")?,
        signs_128,
        lm_head: quant_off(file, "lm_head", lm_head_bits)?,
        hc_mixer: hc_off(file, "hc_mixer", false, dense_bits)?,
        ple,
    };

    let mut layers = Vec::with_capacity(num_layers);
    let mut gdn_idx = 0usize;
    let mut qsa_idx = 0usize;

    for i in 0..num_layers {
        let attn_hc = hc_off(file, &format!("l{i}.attn_hc"), true, dense_bits)?;
        let mlp_hc = hc_off(file, &format!("l{i}.mlp_hc"), true, dense_bits)?;
        let attn = if !(i + 1).is_multiple_of(4) {
            let g = GdnWeights {
                gdn_idx,
                qkvz: quant_off(file, &format!("l{i}.gdn.qkvz"), dense_bits)?,
                out: quant_off(file, &format!("l{i}.gdn.out"), dense_bits)?,
                ab: off(file, &format!("l{i}.gdn.ab"))?,
                conv_w: off(file, &format!("l{i}.gdn.conv_w"))?,
                a_log: off(file, &format!("l{i}.gdn.a_log"))?,
                dt_bias: off(file, &format!("l{i}.gdn.dt_bias"))?,
                norm_w: off(file, &format!("l{i}.gdn.norm_w"))?,
            };
            gdn_idx += 1;
            AttnWeights::Gdn(g)
        } else {
            let q = QsaWeights {
                qsa_idx,
                qkv: quant_off(file, &format!("l{i}.qsa.qkv"), dense_bits)?,
                o: quant_off(file, &format!("l{i}.qsa.o"), dense_bits)?,
                q_norm_p1: off(file, &format!("l{i}.qsa.q_norm_p1"))?,
                k_norm_p1: off(file, &format!("l{i}.qsa.k_norm_p1"))?,
                idx_qk: off(file, &format!("l{i}.qsa.idx_qk"))?,
                idx_q_norm_p1: off(file, &format!("l{i}.qsa.idx_q_norm_p1"))?,
                idx_k_norm_p1: off(file, &format!("l{i}.qsa.idx_k_norm_p1"))?,
            };
            qsa_idx += 1;
            AttnWeights::Qsa(q)
        };

        let moe = MoeWeights {
            router: off(file, &format!("l{i}.moe.router"))?,
            shared_gate: off(file, &format!("l{i}.moe.shared_gate"))?,
            shared_gu: quant_off(file, &format!("l{i}.moe.shared_gu"), dense_bits)?,
            shared_dn: quant_off(file, &format!("l{i}.moe.shared_dn"), dense_bits)?,
        };

        layers.push(LayerWeights {
            attn_hc,
            attn,
            mlp_hc,
            moe,
        });
    }

    Ok((shared, layers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::DFlashRingState;
    use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
    use half::f16;

    fn test_metal_ctx() -> Option<MetalContext> {
        let mut ctx = MetalContext::new().ok()?;
        ctx.compile_library(SHADER_SOURCES, None)
            .expect("Metal shader compilation must succeed");
        Some(ctx)
    }

    fn lcg_next(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn make_norm_qk(seed: &mut u64, t: usize, scale: f32) -> Vec<u16> {
        let mut out = vec![0u16; t * 16 * 128];
        for tok in 0..t {
            for hk in 0..16 {
                let mut v = [0.0f32; 128];
                let mut ss = 0.0f32;
                for x in &mut v {
                    *x = lcg_next(seed);
                    ss += *x * *x;
                }
                let inv = scale / (ss + 1e-6).sqrt();
                let base = (tok * 16 + hk) * 128;
                for d in 0..128 {
                    out[base + d] = f32_to_bf16_rne(v[d] * inv);
                }
            }
        }
        out
    }

    #[test]
    fn gdn_wy16_matches_prefill_4lane_exact() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("gdn_recurrence_prefill_4lane").unwrap();
        let pso_wy = ctx.pipeline("gdn_recurrence_prefill_wy16").unwrap();

        let mut seed = 0x5A17_1234_5678_9ABCu64;
        for &t_len in &[32usize, 37, 64] {
            let q_host = make_norm_qk(&mut seed, t_len, 0.088_388_35);
            let k_host = make_norm_qk(&mut seed, t_len, 1.0);
            let mut v_host = vec![0u16; t_len * 32 * 128];
            for x in &mut v_host {
                *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
            }
            let mut g_host = vec![0.0f32; t_len * 32];
            let mut b_host = vec![0.0f32; t_len * 32];
            for i in 0..g_host.len() {
                // Inject exact zero decay on one token to test division-free G[i, j]!
                g_host[i] = if i % 211 == 17 {
                    0.0
                } else {
                    0.5 + 0.48 * (lcg_next(&mut seed) * 0.5 + 0.5)
                };
                b_host[i] = 0.05 + 0.9 * (lcg_next(&mut seed) * 0.5 + 0.5);
            }
            let mut s_init = vec![0.0f32; 32 * 128 * 128];
            for x in &mut s_init {
                *x = lcg_next(&mut seed) * 0.25;
            }

            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
            let k_buf = MtlBuffer::from_slice(&ctx.device, &k_host).unwrap();
            let v_buf = MtlBuffer::from_slice(&ctx.device, &v_host).unwrap();
            let g_buf = MtlBuffer::from_slice(&ctx.device, &g_host).unwrap();
            let b_buf = MtlBuffer::from_slice(&ctx.device, &b_host).unwrap();

            let s_ref = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
            let s_wy = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
            let y_ref = MtlBuffer::alloc(&ctx.device, t_len * 32 * 128 * 2).unwrap();
            let y_wy = MtlBuffer::alloc(&ctx.device, t_len * 32 * 128 * 2).unwrap();

            let p = GdnRecurrenceParams {
                t: t_len as u32,
                write_state: 1,
                prev_keep: 0,
                pad1: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_ref,
                &[
                    (q_buf.raw(), 0),
                    (k_buf.raw(), 0),
                    (v_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (b_buf.raw(), 0),
                    (s_ref.raw(), 0),
                    (y_ref.raw(), 0),
                    (s_ref.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&p))],
                (1, 4, 32),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_wy,
                &[
                    (q_buf.raw(), 0),
                    (k_buf.raw(), 0),
                    (v_buf.raw(), 0),
                    (g_buf.raw(), 0),
                    (b_buf.raw(), 0),
                    (s_wy.raw(), 0),
                    (y_wy.raw(), 0),
                    (s_wy.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&p))],
                (1, 8, 32),
                (32, 8, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let yr = y_ref.as_slice::<u16>(t_len * 32 * 128);
            let yw = y_wy.as_slice::<u16>(t_len * 32 * 128);
            let mut max_y_err = 0.0f32;
            for (&a, &b) in yr.iter().zip(yw.iter()) {
                let d = (bf16_to_f32(a) - bf16_to_f32(b)).abs();
                assert!(d.is_finite(), "NaN/Inf in WY16 y_out for T={t_len}");
                if d > max_y_err {
                    max_y_err = d;
                }
            }
            let sr = s_ref.as_slice::<f32>(32 * 128 * 128);
            let sw = s_wy.as_slice::<f32>(32 * 128 * 128);
            let mut max_s_err = 0.0f32;
            for (&a, &b) in sr.iter().zip(sw.iter()) {
                let d = (a - b).abs();
                assert!(d.is_finite(), "NaN/Inf in WY16 state_out for T={t_len}");
                if d > max_s_err {
                    max_s_err = d;
                }
            }
            assert!(
                max_y_err < 2e-2 && max_s_err < 1e-4,
                "WY16 parity failed for T={t_len}: max_y_err={max_y_err:.3e}, max_s_err={max_s_err:.3e}"
            );
        }
    }

    #[test]
    fn gdn_lazy_commit_and_t1_algebraic_fusion_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_replay = ctx.pipeline("gdn_replay_ssm").unwrap();
        let pso_multi = ctx.pipeline("gdn_recurrence_multi").unwrap();
        let pso_norm = ctx.pipeline("gdn_norm_sigmoid_128").unwrap();
        let pso_t1 = ctx.pipeline("gdn_step_t1_fused").unwrap();

        let mut seed = 0x1A2B_3C4D_5E6F_7788u64;
        let prev_keep = 4usize;
        let cur_t = 5usize;

        let pk = make_norm_qk(&mut seed, prev_keep, 1.0);
        let mut pv = vec![0u16; prev_keep * 32 * 128];
        for x in &mut pv {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
        }
        let mut pg = vec![0.0f32; prev_keep * 32];
        let mut pb = vec![0.0f32; prev_keep * 32];
        for i in 0..pg.len() {
            pg[i] = 0.7 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5);
            pb[i] = 0.1 + 0.8 * (lcg_next(&mut seed) * 0.5 + 0.5);
        }

        let cq = make_norm_qk(&mut seed, cur_t, 0.088_388_35);
        let ck = make_norm_qk(&mut seed, cur_t, 1.0);
        let mut cv = vec![0u16; cur_t * 32 * 128];
        for x in &mut cv {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
        }
        let mut cg = vec![0.0f32; cur_t * 32];
        let mut cb_vec = vec![0.0f32; cur_t * 32];
        for i in 0..cg.len() {
            cg[i] = 0.7 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5);
            cb_vec[i] = 0.1 + 0.8 * (lcg_next(&mut seed) * 0.5 + 0.5);
        }
        let mut s_init = vec![0.0f32; 32 * 128 * 128];
        for x in &mut s_init {
            *x = lcg_next(&mut seed) * 0.2;
        }

        let pk_buf = MtlBuffer::from_slice(&ctx.device, &pk).unwrap();
        let pv_buf = MtlBuffer::from_slice(&ctx.device, &pv).unwrap();
        let pg_buf = MtlBuffer::from_slice(&ctx.device, &pg).unwrap();
        let pb_buf = MtlBuffer::from_slice(&ctx.device, &pb).unwrap();
        let cq_buf = MtlBuffer::from_slice(&ctx.device, &cq).unwrap();
        let ck_buf = MtlBuffer::from_slice(&ctx.device, &ck).unwrap();
        let cv_buf = MtlBuffer::from_slice(&ctx.device, &cv).unwrap();
        let cg_buf = MtlBuffer::from_slice(&ctx.device, &cg).unwrap();
        let cb_buf = MtlBuffer::from_slice(&ctx.device, &cb_vec).unwrap();

        // 1. Compare eager (replay + multi(write_state=0)) vs lazy multi(prev_keep=4, write_state=0)
        //    Must be 100% BIT-EXACT on BOTH y_out and committed ssm_state!
        for write_state in [0u32, 1u32] {
            let s_eager = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
            let s_lazy = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
            let y_eager = MtlBuffer::alloc(&ctx.device, cur_t * 32 * 128 * 2).unwrap();
            let y_lazy = MtlBuffer::alloc(&ctx.device, cur_t * 32 * 128 * 2).unwrap();

            let p_rep = GdnRecurrenceParams {
                t: prev_keep as u32,
                write_state: 1,
                prev_keep: 0,
                pad1: 0,
            };
            let p_eager = GdnRecurrenceParams {
                t: cur_t as u32,
                write_state,
                prev_keep: 0,
                pad1: 0,
            };
            let p_lazy = GdnRecurrenceParams {
                t: cur_t as u32,
                write_state,
                prev_keep: prev_keep as u32,
                pad1: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_replay,
                &[
                    (pk_buf.raw(), 0),
                    (pv_buf.raw(), 0),
                    (pg_buf.raw(), 0),
                    (pb_buf.raw(), 0),
                    (s_eager.raw(), 0),
                    (s_eager.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&p_rep))],
                (1, 8, 32),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_multi,
                &[
                    (cq_buf.raw(), 0),
                    (ck_buf.raw(), 0),
                    (cv_buf.raw(), 0),
                    (cg_buf.raw(), 0),
                    (cb_buf.raw(), 0),
                    (s_eager.raw(), 0),
                    (y_eager.raw(), 0),
                    (s_eager.raw(), 0),
                    (pk_buf.raw(), 0),
                    (pv_buf.raw(), 0),
                    (pg_buf.raw(), 0),
                    (pb_buf.raw(), 0),
                ],
                &[(12, bytemuck::bytes_of(&p_eager))],
                (1, 8, 32),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_multi,
                &[
                    (cq_buf.raw(), 0),
                    (ck_buf.raw(), 0),
                    (cv_buf.raw(), 0),
                    (cg_buf.raw(), 0),
                    (cb_buf.raw(), 0),
                    (s_lazy.raw(), 0),
                    (y_lazy.raw(), 0),
                    (s_lazy.raw(), 0),
                    (pk_buf.raw(), 0),
                    (pv_buf.raw(), 0),
                    (pg_buf.raw(), 0),
                    (pb_buf.raw(), 0),
                ],
                &[(12, bytemuck::bytes_of(&p_lazy))],
                (1, 8, 32),
                (32, 4, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            assert_eq!(
                y_eager.as_slice::<u16>(cur_t * 32 * 128),
                y_lazy.as_slice::<u16>(cur_t * 32 * 128),
                "Lazy GDN y_out not bit-exact (write_state={write_state})"
            );
            let se = s_eager.as_slice::<u32>(32 * 128 * 128);
            let sl = s_lazy.as_slice::<u32>(32 * 128 * 128);
            assert_eq!(
                se, sl,
                "Lazy GDN ssm_state not bit-exact (write_state={write_state})"
            );
        }

        // 2. Compare gdn_step_t1_fused (algebraic single-reduction + lazy prev_keep=4) vs
        //    gdn_replay_ssm(4) + gdn_recurrence_multi(T=1) + gdn_norm_sigmoid_128!
        let mut z_host = vec![0u16; 12288];
        for x in &mut z_host[8192..] {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 1.5);
        }
        let mut nw_host = vec![0u16; 128];
        for x in &mut nw_host {
            *x = f32_to_bf16_rne(0.8 + 0.4 * lcg_next(&mut seed));
        }
        let z_buf = MtlBuffer::from_slice(&ctx.device, &z_host).unwrap();
        let nw_buf = MtlBuffer::from_slice(&ctx.device, &nw_host).unwrap();

        let s_ref = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
        let s_t1 = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
        let y_ref = MtlBuffer::alloc(&ctx.device, 4096 * 2).unwrap();
        let y_t1 = MtlBuffer::alloc(&ctx.device, 4096 * 2).unwrap();

        let p_rep = GdnRecurrenceParams {
            t: prev_keep as u32,
            write_state: 1,
            prev_keep: 0,
            pad1: 0,
        };
        let p_m1 = GdnRecurrenceParams {
            t: 1,
            write_state: 1,
            prev_keep: 0,
            pad1: 0,
        };
        let p_norm = GdnNormGatedParams {
            t: 1,
            z_stride: 12288,
            z_offset: 8192,
            eps: NORM_EPS,
        };
        let p_t1 = GdnStepT1Params {
            z_offset: 8192,
            eps: NORM_EPS,
            prev_keep: prev_keep as u32,
            pad: 0,
        };

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_3d(
            &enc,
            pso_replay,
            &[
                (pk_buf.raw(), 0),
                (pv_buf.raw(), 0),
                (pg_buf.raw(), 0),
                (pb_buf.raw(), 0),
                (s_ref.raw(), 0),
                (s_ref.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&p_rep))],
            (1, 8, 32),
            (32, 4, 1),
        );
        MetalContext::dispatch_3d(
            &enc,
            pso_multi,
            &[
                (cq_buf.raw(), 0),
                (ck_buf.raw(), 0),
                (cv_buf.raw(), 0),
                (cg_buf.raw(), 0),
                (cb_buf.raw(), 0),
                (s_ref.raw(), 0),
                (y_ref.raw(), 0),
                (s_ref.raw(), 0),
                (pk_buf.raw(), 0),
                (pv_buf.raw(), 0),
                (pg_buf.raw(), 0),
                (pb_buf.raw(), 0),
            ],
            &[(12, bytemuck::bytes_of(&p_m1))],
            (1, 8, 32),
            (32, 4, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_norm,
            &[
                (y_ref.raw(), 0),
                (z_buf.raw(), 0),
                (nw_buf.raw(), 0),
                (y_ref.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&p_norm))],
            (32, 1, 1),
            (32, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_t1,
            &[
                (cq_buf.raw(), 0),
                (ck_buf.raw(), 0),
                (cv_buf.raw(), 0),
                (cg_buf.raw(), 0),
                (cb_buf.raw(), 0),
                (z_buf.raw(), 0),
                (nw_buf.raw(), 0),
                (s_t1.raw(), 0),
                (y_t1.raw(), 0),
                (pk_buf.raw(), 0),
                (pv_buf.raw(), 0),
                (pg_buf.raw(), 0),
                (pb_buf.raw(), 0),
            ],
            &[(13, bytemuck::bytes_of(&p_t1))],
            (32, 1, 1),
            (128, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let mut max_y = 0.0f32;
        for (&a, &b) in y_ref.as_slice::<u16>(4096).iter().zip(y_t1.as_slice::<u16>(4096).iter()) {
            max_y = max_y.max((bf16_to_f32(a) - bf16_to_f32(b)).abs());
        }
        let mut max_s = 0.0f32;
        for (&a, &b) in s_ref.as_slice::<f32>(32 * 128 * 128).iter().zip(s_t1.as_slice::<f32>(32 * 128 * 128).iter()) {
            max_s = max_s.max((a - b).abs());
        }
        assert!(
            max_y < 1e-2 && max_s < 1e-5,
            "gdn_step_t1_fused parity failed: max_y={max_y:.3e}, max_s={max_s:.3e}"
        );
    }

    #[test]
    fn gdn_fused_step_1_and_multi_fused_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_cg = ctx.pipeline("gdn_conv_and_gates").unwrap();
        let pso_t1 = ctx.pipeline("gdn_step_t1_fused").unwrap();
        let pso_fused1 = ctx.pipeline("gdn_fused_step_1").unwrap();
        let pso_multi = ctx.pipeline("gdn_recurrence_multi").unwrap();
        let pso_norm = ctx.pipeline("gdn_norm_sigmoid_128").unwrap();
        let pso_multi_fused = ctx.pipeline("gdn_step_multi_fused").unwrap();

        let mut seed = 0x5A3C_91E7_42B8_1009u64;
        let prev_keep = 4usize;

        let pk = make_norm_qk(&mut seed, prev_keep, 1.0);
        let mut pv = vec![0u16; prev_keep * 32 * 128];
        for x in &mut pv {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
        }
        let mut pg = vec![0.0f32; prev_keep * 32];
        let mut pb = vec![0.0f32; prev_keep * 32];
        for i in 0..pg.len() {
            pg[i] = 0.7 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5);
            pb[i] = 0.1 + 0.8 * (lcg_next(&mut seed) * 0.5 + 0.5);
        }

        let mut qkvz = vec![0u16; 12288];
        for x in &mut qkvz {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 1.2);
        }
        let mut conv_state_init = vec![0u16; 3 * 8192];
        for x in &mut conv_state_init {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.6);
        }
        let mut conv_w = vec![0u16; 8192 * 4];
        for x in &mut conv_w {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }
        let mut ab_in = vec![0u16; 64];
        for x in &mut ab_in {
            *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.8);
        }
        let mut a_log = vec![0.0f32; 32];
        let mut dt_bias = vec![0.0f32; 32];
        for i in 0..32 {
            a_log[i] = -1.5 + 0.8 * lcg_next(&mut seed);
            dt_bias[i] = 0.3 * lcg_next(&mut seed);
        }
        let mut norm_w = vec![0u16; 128];
        for x in &mut norm_w {
            *x = f32_to_bf16_rne(0.8 + 0.4 * lcg_next(&mut seed));
        }
        let mut s_init = vec![0.0f32; 32 * 128 * 128];
        for x in &mut s_init {
            *x = lcg_next(&mut seed) * 0.2;
        }

        let pk_buf = MtlBuffer::from_slice(&ctx.device, &pk).unwrap();
        let pv_buf = MtlBuffer::from_slice(&ctx.device, &pv).unwrap();
        let pg_buf = MtlBuffer::from_slice(&ctx.device, &pg).unwrap();
        let pb_buf = MtlBuffer::from_slice(&ctx.device, &pb).unwrap();
        let qkvz_buf = MtlBuffer::from_slice(&ctx.device, &qkvz).unwrap();
        let cs_in_buf = MtlBuffer::from_slice(&ctx.device, &conv_state_init).unwrap();
        let cw_buf = MtlBuffer::from_slice(&ctx.device, &conv_w).unwrap();
        let ab_buf = MtlBuffer::from_slice(&ctx.device, &ab_in).unwrap();
        let alog_buf = MtlBuffer::from_slice(&ctx.device, &a_log).unwrap();
        let dtb_buf = MtlBuffer::from_slice(&ctx.device, &dt_bias).unwrap();
        let nw_buf = MtlBuffer::from_slice(&ctx.device, &norm_w).unwrap();

        // 1. Compare gdn_fused_step_1 vs gdn_conv_and_gates + gdn_step_t1_fused (prev_keep = 0 and 4).
        for &pk_cnt in &[0u32, prev_keep as u32] {
            let q_tmp = MtlBuffer::alloc(&ctx.device, 16 * 128 * 2).unwrap();
            let k_tmp = MtlBuffer::alloc(&ctx.device, 16 * 128 * 2).unwrap();
            let v_tmp = MtlBuffer::alloc(&ctx.device, 32 * 128 * 2).unwrap();
            let g_tmp = MtlBuffer::alloc(&ctx.device, 32 * 4).unwrap();
            let b_tmp = MtlBuffer::alloc(&ctx.device, 32 * 4).unwrap();
            let hist_tmp = MtlBuffer::alloc(&ctx.device, 4 * 8192 * 2).unwrap();

            let cs_ref = MtlBuffer::alloc(&ctx.device, 3 * 8192 * 2).unwrap();
            let cs_fus = MtlBuffer::alloc(&ctx.device, 3 * 8192 * 2).unwrap();
            let s_ref = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
            let s_fus = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
            let y_ref = MtlBuffer::alloc(&ctx.device, 4096 * 2).unwrap();
            let y_fus = MtlBuffer::alloc(&ctx.device, 4096 * 2).unwrap();

            let cg_p = GdnConvGatesParams {
                t: 1,
                qkv_stride: 12288,
                apply_l2norm: 1,
                write_history: 0,
                keep: 0,
                pad: 0,
            };
            let t1_p = GdnStepT1Params {
                z_offset: 8192,
                eps: NORM_EPS,
                prev_keep: pk_cnt,
                pad: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_cg,
                &[
                    (qkvz_buf.raw(), 0),
                    (cs_in_buf.raw(), 0),
                    (cw_buf.raw(), 0),
                    (ab_buf.raw(), 0),
                    (alog_buf.raw(), 0),
                    (dtb_buf.raw(), 0),
                    (q_tmp.raw(), 0),
                    (k_tmp.raw(), 0),
                    (v_tmp.raw(), 0),
                    (g_tmp.raw(), 0),
                    (b_tmp.raw(), 0),
                    (cs_ref.raw(), 0),
                    (hist_tmp.raw(), 0),
                ],
                &[(13, bytemuck::bytes_of(&cg_p))],
                (1, 1, 64),
                (32, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_t1,
                &[
                    (q_tmp.raw(), 0),
                    (k_tmp.raw(), 0),
                    (v_tmp.raw(), 0),
                    (g_tmp.raw(), 0),
                    (b_tmp.raw(), 0),
                    (qkvz_buf.raw(), 0),
                    (nw_buf.raw(), 0),
                    (s_ref.raw(), 0),
                    (y_ref.raw(), 0),
                    (pk_buf.raw(), 0),
                    (pv_buf.raw(), 0),
                    (pg_buf.raw(), 0),
                    (pb_buf.raw(), 0),
                ],
                &[(13, bytemuck::bytes_of(&t1_p))],
                (32, 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_fused1,
                &[
                    (qkvz_buf.raw(), 0),
                    (cs_in_buf.raw(), 0),
                    (cw_buf.raw(), 0),
                    (ab_buf.raw(), 0),
                    (alog_buf.raw(), 0),
                    (dtb_buf.raw(), 0),
                    (nw_buf.raw(), 0),
                    (s_fus.raw(), 0),
                    (y_fus.raw(), 0),
                    (cs_fus.raw(), 0),
                    (pk_buf.raw(), 0),
                    (pv_buf.raw(), 0),
                    (pg_buf.raw(), 0),
                    (pb_buf.raw(), 0),
                ],
                &[(14, bytemuck::bytes_of(&t1_p))],
                (32, 1, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

            assert_eq!(
                cs_ref.as_slice::<u16>(3 * 8192),
                cs_fus.as_slice::<u16>(3 * 8192),
                "gdn_fused_step_1 conv_state_out not bit-exact (prev_keep={pk_cnt})"
            );
            assert_eq!(
                y_ref.as_slice::<u16>(4096),
                y_fus.as_slice::<u16>(4096),
                "gdn_fused_step_1 y_norm not bit-exact (prev_keep={pk_cnt})"
            );
            assert_eq!(
                s_ref.as_slice::<u32>(32 * 128 * 128),
                s_fus.as_slice::<u32>(32 * 128 * 128),
                "gdn_fused_step_1 ssm_state not bit-exact (prev_keep={pk_cnt})"
            );
        }

        // 2. Compare gdn_step_multi_fused vs gdn_recurrence_multi + gdn_norm_sigmoid_128
        //    across T in {1, 2, 4, 8}, write_state in {0, 1}, prev_keep in {0, 4}.
        for &t_len in &[1usize, 2, 4, 8] {
            let cq = make_norm_qk(&mut seed, t_len, 0.088_388_35);
            let ck = make_norm_qk(&mut seed, t_len, 1.0);
            let mut cv = vec![0u16; t_len * 32 * 128];
            for x in &mut cv {
                *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
            }
            let mut cg = vec![0.0f32; t_len * 32];
            let mut cb_vec = vec![0.0f32; t_len * 32];
            for i in 0..cg.len() {
                cg[i] = 0.7 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5);
                cb_vec[i] = 0.1 + 0.8 * (lcg_next(&mut seed) * 0.5 + 0.5);
            }
            let mut z_multi = vec![0u16; t_len * 12288];
            for x in &mut z_multi {
                *x = f32_to_bf16_rne(lcg_next(&mut seed) * 1.5);
            }

            let cq_buf = MtlBuffer::from_slice(&ctx.device, &cq).unwrap();
            let ck_buf = MtlBuffer::from_slice(&ctx.device, &ck).unwrap();
            let cv_buf = MtlBuffer::from_slice(&ctx.device, &cv).unwrap();
            let cg_buf = MtlBuffer::from_slice(&ctx.device, &cg).unwrap();
            let cb_buf = MtlBuffer::from_slice(&ctx.device, &cb_vec).unwrap();
            let zm_buf = MtlBuffer::from_slice(&ctx.device, &z_multi).unwrap();

            for &write_state in &[0u32, 1u32] {
                for &pk_cnt in &[0u32, prev_keep as u32] {
                    let s_ref = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
                    let s_fus = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
                    let y_ref = MtlBuffer::alloc(&ctx.device, t_len * 4096 * 2).unwrap();
                    let y_fus = MtlBuffer::alloc(&ctx.device, t_len * 4096 * 2).unwrap();

                    let rec_p = GdnRecurrenceParams {
                        t: t_len as u32,
                        write_state,
                        prev_keep: pk_cnt,
                        pad1: 0,
                    };
                    let norm_p = GdnNormGatedParams {
                        t: t_len as u32,
                        z_stride: 12288,
                        z_offset: 8192,
                        eps: NORM_EPS,
                    };
                    let multi_p = GdnStepMultiParams {
                        t: t_len as u32,
                        write_state,
                        prev_keep: pk_cnt,
                        z_stride: 12288,
                        z_offset: 8192,
                        eps: NORM_EPS,
                        pad0: 0,
                        pad1: 0,
                    };

                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_serial_encoder(&cb);
                    MetalContext::dispatch_3d(
                        &enc,
                        pso_multi,
                        &[
                            (cq_buf.raw(), 0),
                            (ck_buf.raw(), 0),
                            (cv_buf.raw(), 0),
                            (cg_buf.raw(), 0),
                            (cb_buf.raw(), 0),
                            (s_ref.raw(), 0),
                            (y_ref.raw(), 0),
                            (s_ref.raw(), 0),
                            (pk_buf.raw(), 0),
                            (pv_buf.raw(), 0),
                            (pg_buf.raw(), 0),
                            (pb_buf.raw(), 0),
                        ],
                        &[(12, bytemuck::bytes_of(&rec_p))],
                        (1, 8, 32),
                        (32, 4, 1),
                    );
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_norm,
                        &[
                            (y_ref.raw(), 0),
                            (zm_buf.raw(), 0),
                            (nw_buf.raw(), 0),
                            (y_ref.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&norm_p))],
                        (t_len * 32, 1, 1),
                        (32, 1, 1),
                    );
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_multi_fused,
                        &[
                            (cq_buf.raw(), 0),
                            (ck_buf.raw(), 0),
                            (cv_buf.raw(), 0),
                            (cg_buf.raw(), 0),
                            (cb_buf.raw(), 0),
                            (zm_buf.raw(), 0),
                            (nw_buf.raw(), 0),
                            (s_fus.raw(), 0),
                            (y_fus.raw(), 0),
                            (s_fus.raw(), 0),
                            (pk_buf.raw(), 0),
                            (pv_buf.raw(), 0),
                            (pg_buf.raw(), 0),
                            (pb_buf.raw(), 0),
                        ],
                        &[(14, bytemuck::bytes_of(&multi_p))],
                        (32, 1, 1),
                        (256, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    assert!(cb.error().is_none(), "Metal error: {:?}", cb.error());

                    assert_eq!(
                        y_ref.as_slice::<u16>(t_len * 4096),
                        y_fus.as_slice::<u16>(t_len * 4096),
                        "gdn_step_multi_fused y_norm not bit-exact (T={t_len}, ws={write_state}, pk={pk_cnt})"
                    );
                    assert_eq!(
                        s_ref.as_slice::<u32>(32 * 128 * 128),
                        s_fus.as_slice::<u32>(32 * 128 * 128),
                        "gdn_step_multi_fused ssm_state not bit-exact (T={t_len}, ws={write_state}, pk={pk_cnt})"
                    );
                }
            }
        }
    }

    #[test]
    fn qmv_m23_q8_q4_q6_matches_t1_exact() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_q8_t1 = ctx.pipeline("q8_gemv_t1").unwrap();
        let pso_q8_m23 = ctx.pipeline("q8_gemv_m23").unwrap();
        let pso_q4_t1 = ctx.pipeline("q4_gemv_t1").unwrap();
        let pso_q4_m23 = ctx.pipeline("q4_gemv_m23").unwrap();
        let pso_q6_t1 = ctx.pipeline("q6_gemv_t1").unwrap();
        let pso_q6_m23 = ctx.pipeline("q6_gemv_m23").unwrap();

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for &(m, n, b_cnt) in &[(19usize, 256usize, 2usize), (64, 512, 3), (51, 384, 3)] {
            let n_groups = n / 128;
            let mut x_host = vec![0u16; b_cnt * n];
            for x in &mut x_host {
                *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
            }
            let mut s_host = vec![0u16; m * n_groups];
            for sc in &mut s_host {
                *sc = f16::from_f32(0.01 + 0.05 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
            }
            let mut q8_host = vec![0u8; m * n];
            for q in &mut q8_host {
                *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
            }
            let mut q4_host = vec![0u8; m * (n / 2)];
            for q in &mut q4_host {
                *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            let mut q6h_host = vec![0u8; m * (n / 4)];
            for q in &mut q6h_host {
                *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
            }

            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
            let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
            let q8_buf = MtlBuffer::from_slice(&ctx.device, &q8_host).unwrap();
            let q4_buf = MtlBuffer::from_slice(&ctx.device, &q4_host).unwrap();
            let q6h_buf = MtlBuffer::from_slice(&ctx.device, &q6h_host).unwrap();

            let y_q8_ref = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2).unwrap();
            let y_q8_m23 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2).unwrap();
            let y_q4_ref = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2).unwrap();
            let y_q4_m23 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2).unwrap();
            let y_q6_ref = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2).unwrap();
            let y_q6_m23 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2).unwrap();

            let p1 = Q8GemvParams {
                m: m as u32,
                n: n as u32,
                b: 1,
                out_f32: 0,
            };
            let pm = Q8GemvParams {
                m: m as u32,
                n: n as u32,
                b: b_cnt as u32,
                out_f32: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            for bi in 0..b_cnt {
                let x_off = bi * n * 2;
                let y_off = bi * m * 2;
                MetalContext::dispatch_1d(
                    &enc,
                    pso_q8_t1,
                    &[(x_buf.raw(), x_off), (q8_buf.raw(), 0), (s_buf.raw(), 0), (y_q8_ref.raw(), y_off)],
                    &[(4, bytemuck::bytes_of(&p1))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_q4_t1,
                    &[(x_buf.raw(), x_off), (q4_buf.raw(), 0), (s_buf.raw(), 0), (y_q4_ref.raw(), y_off)],
                    &[(4, bytemuck::bytes_of(&p1))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_q6_t1,
                    &[(x_buf.raw(), x_off), (q4_buf.raw(), 0), (q6h_buf.raw(), 0), (s_buf.raw(), 0), (y_q6_ref.raw(), y_off)],
                    &[(5, bytemuck::bytes_of(&p1))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
            }
            MetalContext::dispatch_1d(
                &enc,
                pso_q8_m23,
                &[(x_buf.raw(), 0), (q8_buf.raw(), 0), (s_buf.raw(), 0), (y_q8_m23.raw(), 0)],
                &[(4, bytemuck::bytes_of(&pm))],
                (m.div_ceil(16), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_q4_m23,
                &[(x_buf.raw(), 0), (q4_buf.raw(), 0), (s_buf.raw(), 0), (y_q4_m23.raw(), 0)],
                &[(4, bytemuck::bytes_of(&pm))],
                (m.div_ceil(16), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_q6_m23,
                &[(x_buf.raw(), 0), (q4_buf.raw(), 0), (q6h_buf.raw(), 0), (s_buf.raw(), 0), (y_q6_m23.raw(), 0)],
                &[(5, bytemuck::bytes_of(&pm))],
                (m.div_ceil(16), 1, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            for (label, r_buf, m_buf, tol) in [
                ("q8_m23", &y_q8_ref, &y_q8_m23, 1e-2f32),
                ("q4_m23", &y_q4_ref, &y_q4_m23, 2e-2f32),
                ("q6_m23", &y_q6_ref, &y_q6_m23, 2e-2f32),
            ] {
                let mut max_err = 0.0f32;
                for (&a, &b) in r_buf
                    .as_slice::<u16>(b_cnt * m)
                    .iter()
                    .zip(m_buf.as_slice::<u16>(b_cnt * m).iter())
                {
                    max_err = max_err.max((bf16_to_f32(a) - bf16_to_f32(b)).abs());
                }
                assert!(
                    max_err < tol,
                    "{label} (M={m}, N={n}, B={b_cnt}) max_err={max_err:.3e} >= {tol:.3e}"
                );
            }
        }
    }

    #[test]
    fn qsa_indexer_topk_nan_inf_negative_guard() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_tk = ctx.pipeline("qsa_indexer_score_topk").unwrap();
        let n_blks = 600usize;
        let k_sel = 8usize;
        let mut scores = vec![-1.0f32; n_blks];
        // Poison with NaN, +Inf, -Inf, -FLT_MAX
        scores[0] = f32::NAN;
        scores[1] = f32::INFINITY;
        scores[2] = f32::NEG_INFINITY;
        scores[3] = f32::from_bits(0xFF7F_FFFF);
        scores[4] = -0.0001;
        // 8 valid non-negative finite blocks (including +0.0f!)
        let expected_valid: [usize; 8] = [10, 42, 100, 200, 300, 400, 500, 550];
        scores[10] = 0.0; // +0.0f must strictly outrank negative/NaN/Inf!
        scores[42] = 0.25;
        scores[100] = 1.5;
        scores[200] = 2.5;
        scores[300] = 3.5;
        scores[400] = 4.5;
        scores[500] = 5.5;
        scores[550] = 6.5;

        let sc_buf = MtlBuffer::from_slice(&ctx.device, &scores).unwrap();
        let sel_buf = MtlBuffer::alloc(&ctx.device, k_sel * 4).unwrap();
        let p = QsaIdxScoreTopkParams {
            t: 1,
            n_blks: n_blks as u32,
            k_sel: k_sel as u32,
            pos0: (n_blks * 4) as i32,
            q_raw_stride: 640,
            eps: NORM_EPS,
            neg_log2_step: QSA_NEG_LOG2_STEP,
            pad: 0,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso_tk,
            &[(sc_buf.raw(), 0), (sel_buf.raw(), 0)],
            &[(2, bytemuck::bytes_of(&p))],
            (1, 1, 1),
            (256, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let got = sel_buf.as_slice::<i32>(k_sel);
        let expected_i32: Vec<i32> = expected_valid.iter().map(|&x| x as i32).collect();
        assert_eq!(got, &expected_i32[..]);
    }

    #[test]
    fn dflash_ring_state_caps_ubatch_at_128() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let ring_default = DFlashRingState::new(&ctx.device).unwrap();
        assert_eq!(ring_default.max_chunk, 128);
        let ring_capped = DFlashRingState::with_max_chunk(&ctx.device, 512).unwrap();
        assert_eq!(ring_capped.max_chunk, 128);
        let ring_small = DFlashRingState::with_max_chunk(&ctx.device, 32).unwrap();
        assert_eq!(ring_small.max_chunk, 32);
    }

    #[test]
    fn split_moe_pass1_pass2_bit_exact_t1_and_smallb() {
        use crate::expert_cache::UNMAPPED_SLOT;
        use crate::format::EXPERT_STRIDE_BYTES;

        let Some(ctx) = test_metal_ctx() else {
            return;
        };

        let mut seed = 0x517C_C1B7_2722_0A95u64;

        // 1. Build 16 synthetic packed experts with valid 9-bit LUT indices (< 328) & f16 scales.
        let n_slots = 16usize;
        let mut experts_host = vec![0u8; n_slots * EXPERT_STRIDE_BYTES];
        for s in 0..n_slots {
            let base = s * EXPERT_STRIDE_BYTES;
            // gu_lo [0..524288) & dn_lo [606208..868352): random u8 low bits
            // gu_hi [524288..589824) & dn_hi [868352..901120): keep 9-bit index < 328 -> hi=0
            //   whenever lo >= 72, or simply set all lo in [0..71] so any hi bit keeps idx < 328!
            for b in &mut experts_host[base..base + 524_288] {
                *b = (((lcg_next(&mut seed) * 0.5 + 0.5) * 71.0) as u8).min(71);
            }
            for b in &mut experts_host[base + 524_288..base + 589_824] {
                *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            for chunk in experts_host[base + 589_824..base + 606_208].chunks_exact_mut(2) {
                let bits = f16::from_f32(0.02 + 0.08 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
            for b in &mut experts_host[base + 606_208..base + 868_352] {
                *b = (((lcg_next(&mut seed) * 0.5 + 0.5) * 71.0) as u8).min(71);
            }
            for b in &mut experts_host[base + 868_352..base + 901_120] {
                *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            for chunk in experts_host[base + 901_120..base + EXPERT_STRIDE_BYTES].chunks_exact_mut(2) {
                let bits = f16::from_f32(0.02 + 0.08 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
        }

        // Synthetic LUT [328, 4] f16 & signs_512 [512] f32.
        let mut lut_host = vec![0u16; 328 * 4];
        for v in &mut lut_host {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
        }
        let mut signs_host = vec![1.0f32; 512];
        for s in &mut signs_host {
            *s = if lcg_next(&mut seed) >= 0.0 { 1.0 } else { -1.0 };
        }

        let experts_buf = MtlBuffer::from_slice(&ctx.device, &experts_host).unwrap();
        let lut_buf = MtlBuffer::from_slice(&ctx.device, &lut_host).unwrap();
        let signs_buf = MtlBuffer::from_slice(&ctx.device, &signs_host).unwrap();

        let pso_gu_t1 = ctx.pipeline("pup_moe_gu_t1").unwrap();
        let pso_dn_t1 = ctx.pipeline("pup_moe_dn2d_t1").unwrap();
        let pso_gu_sb = ctx.pipeline("pup_moe_smallb_gu").unwrap();
        let pso_dn_sb = ctx.pipeline("pup_moe_smallb_dn").unwrap();
        let pso_mid = ctx.pipeline("pup_swiglu_wht512_signs").unwrap();

        // ---------------------------------------------------------------------
        // Part A: T == 1 (`pup_moe_gu_t1` + `pup_swiglu_wht512_signs` + `pup_moe_dn2d_t1`)
        // ---------------------------------------------------------------------
        {
            let exp_ids_host: [u32; 8] = [3, 19, 44, 71, 102, 155, 200, 241];
            let mut sm_full = [UNMAPPED_SLOT; 256];
            let mut sm_hit = [UNMAPPED_SLOT; 256];
            let mut sm_miss = [UNMAPPED_SLOT; 256];
            for (i, &e) in exp_ids_host.iter().enumerate() {
                let slot = (15 - i) as u32;
                sm_full[e as usize] = slot;
                if i % 2 == 0 {
                    sm_hit[e as usize] = slot;
                } else {
                    sm_miss[e as usize] = slot;
                }
            }

            let mut x_rot_host = vec![0u16; 2048];
            for v in &mut x_rot_host {
                *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
            }

            let x_rot_buf = MtlBuffer::from_slice(&ctx.device, &x_rot_host).unwrap();
            let exp_ids_buf = MtlBuffer::from_slice(&ctx.device, &exp_ids_host).unwrap();
            let sm_full_buf = MtlBuffer::from_slice(&ctx.device, &sm_full).unwrap();
            let sm_hit_buf = MtlBuffer::from_slice(&ctx.device, &sm_hit).unwrap();
            let sm_miss_buf = MtlBuffer::from_slice(&ctx.device, &sm_miss).unwrap();

            let exec_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: 1,
                do_inject: 0,
                t: 1,
                apply_sgate_sigmoid: 0,
            };
            let mid_p = PupWhtParams {
                rows: 8,
                in_dim: 512,
            };

            // Reference single-pass (aliasing gu_out & dn_out on pool_ref just like ScratchArena!).
            let pool_ref = MtlBuffer::from_slice(&ctx.device, &vec![f32::NAN; 8 * 2048]).unwrap();
            let mid_ref = MtlBuffer::alloc(&ctx.device, 8 * 512 * 2).unwrap();
            let cb_ref = ctx.new_command_buffer();
            let enc_ref = MetalContext::new_concurrent_encoder(&cb_ref);
            MetalContext::dispatch_2d(
                &enc_ref,
                pso_gu_t1,
                &[
                    (x_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_full_buf.raw(), 0),
                    (pool_ref.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc_ref, &[pool_ref.raw()]);
            MetalContext::dispatch_1d(
                &enc_ref,
                pso_mid,
                &[(pool_ref.raw(), 0), (signs_buf.raw(), 0), (mid_ref.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc_ref, &[mid_ref.raw()]);
            MetalContext::dispatch_2d(
                &enc_ref,
                pso_dn_t1,
                &[
                    (mid_ref.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_full_buf.raw(), 0),
                    (pool_ref.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (256, 1, 1),
            );
            enc_ref.endEncoding();
            cb_ref.commit();
            cb_ref.waitUntilCompleted();

            // Split-pass: Pass 1 on pool_split (`gu_out` aliased with `dn_out`), Pass 2 with separate `gu_pass2`!
            let pool_split = MtlBuffer::from_slice(&ctx.device, &vec![f32::NAN; 8 * 2048]).unwrap();
            let gu_pass2 = MtlBuffer::from_slice(&ctx.device, &vec![f32::NAN; 8 * 1024]).unwrap();
            let mid_split = MtlBuffer::alloc(&ctx.device, 8 * 512 * 2).unwrap();

            let cb1 = ctx.new_command_buffer();
            let enc1 = MetalContext::new_concurrent_encoder(&cb1);
            MetalContext::dispatch_2d(
                &enc1,
                pso_gu_t1,
                &[
                    (x_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_hit_buf.raw(), 0),
                    (pool_split.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc1, &[pool_split.raw()]);
            MetalContext::dispatch_1d(
                &enc1,
                pso_mid,
                &[
                    (pool_split.raw(), 0),
                    (signs_buf.raw(), 0),
                    (mid_split.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc1, &[mid_split.raw()]);
            MetalContext::dispatch_2d(
                &enc1,
                pso_dn_t1,
                &[
                    (mid_split.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_hit_buf.raw(), 0),
                    (pool_split.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (256, 1, 1),
            );
            enc1.endEncoding();
            cb1.commit();

            let cb2 = ctx.new_command_buffer();
            let enc2 = MetalContext::new_concurrent_encoder(&cb2);
            MetalContext::dispatch_2d(
                &enc2,
                pso_gu_t1,
                &[
                    (x_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_miss_buf.raw(), 0),
                    (gu_pass2.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc2, &[gu_pass2.raw()]);
            MetalContext::dispatch_1d(
                &enc2,
                pso_mid,
                &[
                    (gu_pass2.raw(), 0),
                    (signs_buf.raw(), 0),
                    (mid_split.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc2, &[mid_split.raw()]);
            MetalContext::dispatch_2d(
                &enc2,
                pso_dn_t1,
                &[
                    (mid_split.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_miss_buf.raw(), 0),
                    (pool_split.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (256, 1, 1),
            );
            enc2.endEncoding();
            cb2.commit();
            cb2.waitUntilCompleted();

            let ref_bits = pool_ref.as_slice::<u32>(8 * 2048);
            let split_bits = pool_split.as_slice::<u32>(8 * 2048);
            assert!(
                pool_split
                    .as_slice::<f32>(8 * 2048)
                    .iter()
                    .all(|v| v.is_finite()),
                "T=1 split-pass output contains NaN/Inf"
            );
            assert_eq!(
                ref_bits, split_bits,
                "T=1 split-pass MoE output must be 0.0 bit-identical to single-pass"
            );
        }

        // ---------------------------------------------------------------------
        // Part B: Small-B (T = 4; exercises cnt>=3, cnt==2, AND cnt==1 buckets!)
        // ---------------------------------------------------------------------
        {
            let t_len = 4usize;
            // 10 active buckets summing to 32 rows (T=4 * 8):
            //   cnt=4 (hit), cnt=3 (miss), cnt=3 (hit), cnt=2 (miss), cnt=2 (hit),
            //   cnt=2 (miss), cnt=1 (hit), cnt=1 (miss), cnt=1 (hit), cnt=1 (miss) -> wait sum=20;
            // Let's make 16 buckets covering all 32 rows:
            //   [4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1] -> sum = 32!
            let bucket_e: [u16; 16] = [
                5, 17, 29, 41, 53, 65, 77, 89, 101, 113, 125, 137, 149, 161, 173, 185,
            ];
            let bucket_cnt: [u16; 16] = [4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1];
            let mut bucket_off = [0u16; 16];
            let mut sorted_tok = [0u8; 32];
            let mut cur_off = 0u16;
            for i in 0..16 {
                bucket_off[i] = cur_off;
                for k in 0..(bucket_cnt[i] as usize) {
                    sorted_tok[(cur_off as usize) + k] = ((i + k) % t_len) as u8;
                }
                cur_off += bucket_cnt[i];
            }
            assert_eq!(cur_off, 32);

            let mut sm_full = [UNMAPPED_SLOT; 256];
            let mut sm_hit = [UNMAPPED_SLOT; 256];
            let mut sm_miss = [UNMAPPED_SLOT; 256];
            for (i, &e) in bucket_e.iter().enumerate() {
                let slot = i as u32;
                sm_full[e as usize] = slot;
                if i % 2 == 0 {
                    sm_hit[e as usize] = slot;
                } else {
                    sm_miss[e as usize] = slot;
                }
            }

            let mut x_rot_host = vec![0u16; t_len * 2048];
            for v in &mut x_rot_host {
                *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
            }

            let x_rot_buf = MtlBuffer::from_slice(&ctx.device, &x_rot_host).unwrap();
            let n_act_buf = MtlBuffer::from_slice(&ctx.device, &[16u32]).unwrap();
            let slot_e_buf = MtlBuffer::from_slice(&ctx.device, &bucket_e).unwrap();
            let slot_off_buf = MtlBuffer::from_slice(&ctx.device, &bucket_off).unwrap();
            let slot_cnt_buf = MtlBuffer::from_slice(&ctx.device, &bucket_cnt).unwrap();
            let sorted_tok_buf = MtlBuffer::from_slice(&ctx.device, &sorted_tok).unwrap();
            let sm_full_buf = MtlBuffer::from_slice(&ctx.device, &sm_full).unwrap();
            let sm_hit_buf = MtlBuffer::from_slice(&ctx.device, &sm_hit).unwrap();
            let sm_miss_buf = MtlBuffer::from_slice(&ctx.device, &sm_miss).unwrap();

            let exec_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: 1,
                do_inject: 0,
                t: t_len as u32,
                apply_sgate_sigmoid: 0,
            };
            let mid_p = PupWhtParams {
                rows: (t_len * 8) as u32,
                in_dim: 512,
            };

            // Reference single-pass.
            let pool_ref =
                MtlBuffer::from_slice(&ctx.device, &vec![f32::NAN; t_len * 8 * 2048]).unwrap();
            let mid_ref = MtlBuffer::alloc(&ctx.device, t_len * 8 * 512 * 2).unwrap();
            let cb_ref = ctx.new_command_buffer();
            let enc_ref = MetalContext::new_concurrent_encoder(&cb_ref);
            MetalContext::dispatch_2d(
                &enc_ref,
                pso_gu_sb,
                &[
                    (x_rot_buf.raw(), 0),
                    (n_act_buf.raw(), 0),
                    (slot_e_buf.raw(), 0),
                    (slot_off_buf.raw(), 0),
                    (slot_cnt_buf.raw(), 0),
                    (sorted_tok_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_full_buf.raw(), 0),
                    (pool_ref.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&exec_p))],
                (8, t_len * 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc_ref, &[pool_ref.raw()]);
            MetalContext::dispatch_1d(
                &enc_ref,
                pso_mid,
                &[(pool_ref.raw(), 0), (signs_buf.raw(), 0), (mid_ref.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (t_len * 8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc_ref, &[mid_ref.raw()]);
            MetalContext::dispatch_2d(
                &enc_ref,
                pso_dn_sb,
                &[
                    (mid_ref.raw(), 0),
                    (n_act_buf.raw(), 0),
                    (slot_e_buf.raw(), 0),
                    (slot_off_buf.raw(), 0),
                    (slot_cnt_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_full_buf.raw(), 0),
                    (pool_ref.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (16, t_len * 8, 1),
                (128, 1, 1),
            );
            enc_ref.endEncoding();
            cb_ref.commit();
            cb_ref.waitUntilCompleted();

            // Split-pass: Pass 1 on pool_split + Pass 2 using separate gu_pass2!
            let pool_split =
                MtlBuffer::from_slice(&ctx.device, &vec![f32::NAN; t_len * 8 * 2048]).unwrap();
            let gu_pass2 =
                MtlBuffer::from_slice(&ctx.device, &vec![f32::NAN; t_len * 8 * 1024]).unwrap();
            let mid_split = MtlBuffer::alloc(&ctx.device, t_len * 8 * 512 * 2).unwrap();

            let cb1 = ctx.new_command_buffer();
            let enc1 = MetalContext::new_concurrent_encoder(&cb1);
            MetalContext::dispatch_2d(
                &enc1,
                pso_gu_sb,
                &[
                    (x_rot_buf.raw(), 0),
                    (n_act_buf.raw(), 0),
                    (slot_e_buf.raw(), 0),
                    (slot_off_buf.raw(), 0),
                    (slot_cnt_buf.raw(), 0),
                    (sorted_tok_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_hit_buf.raw(), 0),
                    (pool_split.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&exec_p))],
                (8, t_len * 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc1, &[pool_split.raw()]);
            MetalContext::dispatch_1d(
                &enc1,
                pso_mid,
                &[
                    (pool_split.raw(), 0),
                    (signs_buf.raw(), 0),
                    (mid_split.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (t_len * 8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc1, &[mid_split.raw()]);
            MetalContext::dispatch_2d(
                &enc1,
                pso_dn_sb,
                &[
                    (mid_split.raw(), 0),
                    (n_act_buf.raw(), 0),
                    (slot_e_buf.raw(), 0),
                    (slot_off_buf.raw(), 0),
                    (slot_cnt_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_hit_buf.raw(), 0),
                    (pool_split.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (16, t_len * 8, 1),
                (128, 1, 1),
            );
            enc1.endEncoding();
            cb1.commit();

            let cb2 = ctx.new_command_buffer();
            let enc2 = MetalContext::new_concurrent_encoder(&cb2);
            MetalContext::dispatch_2d(
                &enc2,
                pso_gu_sb,
                &[
                    (x_rot_buf.raw(), 0),
                    (n_act_buf.raw(), 0),
                    (slot_e_buf.raw(), 0),
                    (slot_off_buf.raw(), 0),
                    (slot_cnt_buf.raw(), 0),
                    (sorted_tok_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_miss_buf.raw(), 0),
                    (gu_pass2.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&exec_p))],
                (8, t_len * 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_buffers(&enc2, &[gu_pass2.raw()]);
            MetalContext::dispatch_1d(
                &enc2,
                pso_mid,
                &[
                    (gu_pass2.raw(), 0),
                    (signs_buf.raw(), 0),
                    (mid_split.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (t_len * 8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc2, &[mid_split.raw()]);
            MetalContext::dispatch_2d(
                &enc2,
                pso_dn_sb,
                &[
                    (mid_split.raw(), 0),
                    (n_act_buf.raw(), 0),
                    (slot_e_buf.raw(), 0),
                    (slot_off_buf.raw(), 0),
                    (slot_cnt_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_miss_buf.raw(), 0),
                    (pool_split.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (16, t_len * 8, 1),
                (128, 1, 1),
            );
            enc2.endEncoding();
            cb2.commit();
            cb2.waitUntilCompleted();

            let ref_bits = pool_ref.as_slice::<u32>(t_len * 8 * 2048);
            let split_bits = pool_split.as_slice::<u32>(t_len * 8 * 2048);
            assert!(
                pool_split
                    .as_slice::<f32>(t_len * 8 * 2048)
                    .iter()
                    .all(|v| v.is_finite()),
                "Small-B split-pass output contains NaN/Inf"
            );
            assert_eq!(
                ref_bits, split_bits,
                "Small-B split-pass MoE output must be 0.0 bit-identical to single-pass"
            );
        }
    }

    #[test]
    fn final_layer_post_kv_skip_gating_rules() {
        // 40-layer Pack-of-Pups: layer 39 is untapped (DFLASH_TAP_LAYERS = [20, 24, 28, 32, 36]).
        // Non-final prefill chunk (LogitsMode::None) skips post-KV work on layer 39 regardless of tap_out.
        assert!(should_skip_final_layer_post_kv(
            39,
            40,
            LogitsMode::None,
            false,
            false
        ));
        assert!(should_skip_final_layer_post_kv(
            39,
            40,
            LogitsMode::None,
            true,
            false
        ));

        // Non-final layers (0..38) MUST NEVER skip post-KV work.
        for l in 0..39 {
            assert!(!should_skip_final_layer_post_kv(
                l,
                40,
                LogitsMode::None,
                false,
                false
            ));
        }

        // Final chunk (LastTokenOnly / AllTokens) MUST NOT skip.
        assert!(!should_skip_final_layer_post_kv(
            39,
            40,
            LogitsMode::LastTokenOnly,
            false,
            false
        ));
        assert!(!should_skip_final_layer_post_kv(
            39,
            40,
            LogitsMode::AllTokens,
            false,
            false
        ));

        // Speculative verify with snapshots MUST NOT skip.
        assert!(!should_skip_final_layer_post_kv(
            39,
            40,
            LogitsMode::None,
            false,
            true
        ));

        // If a hypothetical 37-layer model had layer 36 as its final layer AND DFlash tap_out
        // was active, layer 36 IS in DFLASH_TAP_LAYERS so it MUST NOT skip (when tap_out=true),
        // whereas when tap_out=false (e.g. DFlash prefill elision) it CAN skip.
        assert!(DFLASH_TAP_LAYERS.contains(&36));
        assert!(!should_skip_final_layer_post_kv(
            36,
            37,
            LogitsMode::None,
            true,
            false
        ));
        assert!(should_skip_final_layer_post_kv(
            36,
            37,
            LogitsMode::None,
            false,
            false
        ));

        // Empty model guard.
        assert!(!should_skip_final_layer_post_kv(
            0,
            0,
            LogitsMode::None,
            false,
            false
        ));
    }

    #[test]
    fn gpu_grammar_mask_argmax_f32_exact_parity() {
        let mut ctx = MetalContext::new().expect("MetalContext::new");
        ctx.compile_library(SHADER_SOURCES, None)
            .expect("compile shaders");
        let pso = ctx
            .pipeline("pups_grammar_mask_argmax_f32")
            .expect("pups_grammar_mask_argmax_f32 pipeline");

        fn cpu_grammar_argmax(logits: &[f32], mask: &[u32], valid_vocab: usize) -> u32 {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = u32::MAX;
            for i in 0..valid_vocab {
                let allowed = ((mask[i >> 5] >> (i & 31)) & 1) != 0;
                if !allowed {
                    continue;
                }
                let v = logits[i];
                let better = if best_i == u32::MAX {
                    true
                } else {
                    let cur_nan = v.is_nan();
                    let best_nan = best_v.is_nan();
                    if cur_nan != best_nan {
                        !cur_nan
                    } else if cur_nan {
                        (i as u32) < best_i
                    } else {
                        v > best_v || (v == best_v && (i as u32) < best_i)
                    }
                };
                if better {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            best_i
        }

        let valid_vocab = 248_077usize;
        let vocab_stride = 248_320usize;
        let mask_words = valid_vocab.div_ceil(32);

        // Build 6 tricky batch rows:
        // Row 0: Dense random-ish logits with exact ties at indices 17 and 99_001 -> must pick 17.
        // Row 1: Disallowed +1e9 vs allowed -INFINITY at 123_456 and 200_000 -> must pick 123_456.
        // Row 2: Allowed NaN at 5, allowed -INFINITY at 42, disallowed +50.0 at 0 -> must pick 42.
        // Row 3: All allowed tokens are NaN (at 1000 and 500) -> must pick lowest index 500.
        // Row 4: Sparse single-bit mask at last valid token (valid_vocab - 1) + stale high bits >= valid_vocab set!
        // Row 5: All-zero bitmask -> must return 0xFFFFFFFF.
        let batch = 6usize;
        let mut logits = vec![-10.0f32; batch * vocab_stride];
        let mut masks = vec![0u32; batch * mask_words];

        // Row 0: all bits enabled + deterministic pseudo-random values + exact tie
        let mut st = 0x1234_5678_9abc_def0u64;
        for w in 0..mask_words {
            masks[w] = u32::MAX;
        }
        for i in 0..valid_vocab {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
            logits[i] = u * 10.0 - 5.0;
        }
        logits[17] = 12.25;
        logits[99_001] = 12.25;
        logits[248_076] = 12.25;
        // Out-of-range padding slot has huge value; must be ignored!
        logits[valid_vocab] = 9999.0;

        // Row 1: disallowed huge logit, only 123_456 and 200_000 allowed with -INFINITY
        let r1 = vocab_stride;
        let m1 = mask_words;
        for i in 0..valid_vocab {
            logits[r1 + i] = 1e9;
        }
        logits[r1 + 123_456] = f32::NEG_INFINITY;
        logits[r1 + 200_000] = f32::NEG_INFINITY;
        masks[m1 + (123_456 >> 5)] |= 1u32 << (123_456 & 31);
        masks[m1 + (200_000 >> 5)] |= 1u32 << (200_000 & 31);

        // Row 2: allowed NaN at 5, allowed -INFINITY at 42, disallowed +50.0 at 0
        let r2 = 2 * vocab_stride;
        let m2 = 2 * mask_words;
        logits[r2] = 50.0;
        logits[r2 + 5] = f32::NAN;
        logits[r2 + 42] = f32::NEG_INFINITY;
        masks[m2 + (5 >> 5)] |= 1u32 << (5 & 31);
        masks[m2 + (42 >> 5)] |= 1u32 << (42 & 31);

        // Row 3: all allowed tokens are NaN (500 and 1000) -> lowest index 500
        let r3 = 3 * vocab_stride;
        let m3 = 3 * mask_words;
        logits[r3 + 500] = f32::NAN;
        logits[r3 + 1000] = f32::NAN;
        logits[r3 + 10] = 100.0; // disallowed
        masks[m3 + (500 >> 5)] |= 1u32 << (500 & 31);
        masks[m3 + (1000 >> 5)] |= 1u32 << (1000 & 31);

        // Row 4: sparse single-bit at valid_vocab - 1, plus illegal bits >= valid_vocab set in last word
        let r4 = 4 * vocab_stride;
        let m4 = 4 * mask_words;
        let last_tok = valid_vocab - 1;
        logits[r4 + last_tok] = -123.5;
        logits[r4 + valid_vocab] = 999.0; // out of range!
        logits[r4 + valid_vocab + 1] = 999.0; // out of range!
        masks[m4 + (last_tok >> 5)] = 0xFFFF_FFFFu32 << (last_tok & 31);

        // Row 5: all-zero mask -> sentinel 0xFFFFFFFF

        let logits_buf = MtlBuffer::alloc(&ctx.device, logits.len() * 4).unwrap();
        let mask_buf = MtlBuffer::alloc(&ctx.device, masks.len() * 4).unwrap();
        let out_buf = MtlBuffer::alloc(&ctx.device, batch * 4).unwrap();
        logits_buf.as_mut_slice::<f32>(logits.len()).copy_from_slice(&logits);
        mask_buf.as_mut_slice::<u32>(masks.len()).copy_from_slice(&masks);

        let params = GrammarMaskArgmaxParams {
            b: batch as u32,
            vocab_stride: vocab_stride as u32,
            valid_vocab: valid_vocab as u32,
            mask_words: mask_words as u32,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        MetalContext::dispatch_1d(
            &enc,
            pso,
            &[
                (logits_buf.raw(), 0),
                (mask_buf.raw(), 0),
                (out_buf.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&params))],
            (batch, 1, 1),
            (256, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let gpu_ids = out_buf.as_slice::<u32>(batch);
        let expected_explicit = [17u32, 123_456u32, 42u32, 500u32, last_tok as u32, u32::MAX];
        for row in 0..batch {
            let cpu_id = cpu_grammar_argmax(
                &logits[row * vocab_stride..(row + 1) * vocab_stride],
                &masks[row * mask_words..(row + 1) * mask_words],
                valid_vocab,
            );
            assert_eq!(cpu_id, expected_explicit[row], "CPU reference mismatch on row {row}");
            assert_eq!(
                gpu_ids[row], cpu_id,
                "GPU pups_grammar_mask_argmax_f32 mismatch on row {row}: gpu={} cpu={}",
                gpu_ids[row], cpu_id
            );
        }
    }

    #[test]
    fn qsa_tq4_attn_decode_dense_sparse_tail_hkv_parity() {
        const TQ4_CENTROIDS: [f32; 16] = [
            -2.7325896, -2.0690172, -1.6180464, -1.2562312,
            -0.9423405, -0.6567591, -0.3880483, -0.1283950,
             0.1283950,  0.3880483,  0.6567591,  0.9423405,
             1.2562312,  1.6180464,  2.0690172,  2.7325896,
        ];
        fn tq4_sign(g: u32) -> f32 {
            let mut h = g.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
            h ^= h >> 16;
            h = h.wrapping_mul(0x85EB_CA6B);
            h ^= h >> 13;
            if (h & 1) != 0 { 1.0 } else { -1.0 }
        }
        fn fwht_64_scaled_cpu(v: &mut [f32; 64]) {
            let mut step = 1usize;
            while step < 64 {
                for base in (0..64).step_by(step * 2) {
                    for i in 0..step {
                        let a = v[base + i];
                        let b = v[base + i + step];
                        v[base + i] = a + b;
                        v[base + i + step] = a - b;
                    }
                }
                step <<= 1;
            }
            for x in v.iter_mut() {
                *x *= 0.125;
            }
        }
        fn sigmoid_f32(x: f32) -> f32 {
            let y = 1.0 / (1.0 + x.abs().exp());
            if x < 0.0 { y } else { 1.0 - y }
        }

        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_dec = ctx.pipeline("qsa_tq4_attn_decode").unwrap();
        let pso_p2 = ctx.pipeline("qsa_tq4_attn_decode_p2").unwrap();
        let pso_p2_hkv = ctx.pipeline("qsa_tq4_attn_decode_p2_hkv").unwrap();

        // Bounded GPU KV capacity > active past_len (verifies HorizonKV k_cap striding)
        let k_cap = 512usize;
        let max_t = 4usize;
        let max_splits = 8usize;
        let k_sel = 24usize;

        let mut seed = 0xD3C0_DE44_7A11_5EEDu64;
        let mut q_host = vec![0u16; 16 * max_t * 256];
        for v in &mut q_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }
        let mut gate_host = vec![0u16; max_t * 4096];
        for v in &mut gate_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.2);
        }
        let mut kc_host = vec![0u8; 2 * k_cap * 128];
        let mut vc_host = vec![0u8; 2 * k_cap * 128];
        for b in &mut kc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        for b in &mut vc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        let mut ks_host = vec![0u16; 2 * k_cap * 4];
        let mut vs_host = vec![0u16; 2 * k_cap * 4];
        for s in &mut ks_host {
            *s = f16::from_f32(0.05 + 0.20 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        for s in &mut vs_host {
            *s = f16::from_f32(0.05 + 0.20 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let gate_buf = MtlBuffer::from_slice(&ctx.device, &gate_host).unwrap();
        let kc_buf = MtlBuffer::from_slice(&ctx.device, &kc_host).unwrap();
        let ks_buf = MtlBuffer::from_slice(&ctx.device, &ks_host).unwrap();
        let vc_buf = MtlBuffer::from_slice(&ctx.device, &vc_host).unwrap();
        let vs_buf = MtlBuffer::from_slice(&ctx.device, &vs_host).unwrap();
        let sel_buf = MtlBuffer::alloc(&ctx.device, max_t * k_sel * 4).unwrap();
        let out_buf = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let out_hkv = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let part_o = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 256 * 4).unwrap();
        let part_m = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 4).unwrap();
        let part_l = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 4).unwrap();
        let res_v = MtlBuffer::alloc(&ctx.device, 16 * max_t * 256 * 4).unwrap();
        let res_log2z = MtlBuffer::from_slice(&ctx.device, &vec![f32::NEG_INFINITY; 16 * max_t]).unwrap();

        // Cover tails 0/1/2/3, splits=1/4/8 (including splits > complete_blks empty splits),
        // dense + sparse with -1 & out-of-range sentinels, and has_gate=0/1.
        let cases: [(usize, usize, u32, u32, u32); 7] = [
            (1, 0,   1, 0, 1), // q_end=1  (tail=1, 0 complete blks, splits=1)
            (1, 14,  1, 0, 1), // q_end=15 (tail=3, dense, splits=1)
            (1, 3,   8, 0, 1), // q_end=4  (splits=8 > complete_blks=1 -> empty splits!)
            (1, 130, 8, 0, 1), // q_end=131 (tail=3, dense, splits=8)
            (4, 96,  4, 0, 0), // q_end=97..100 (tails 1,2,3,0, dense, no gate)
            (1, 258, 8, 1, 1), // q_end=259 (tail=3, sparse + sentinels, splits=8)
            (4, 254, 4, 1, 1), // q_end=255..258 (sparse + sentinels, splits=4)
        ];

        for &(t_len, past_len, splits, has_sparse, has_gate) in &cases {
            let mut sel_host = vec![-1i32; t_len * k_sel];
            if has_sparse != 0 {
                for qi in 0..t_len {
                    let complete = (past_len + qi + 1) / 4;
                    for j in 0..k_sel {
                        sel_host[qi * k_sel + j] = if j % 7 == 2 {
                            -1
                        } else if j % 11 == 5 {
                            (complete + 3) as i32
                        } else if complete > 0 {
                            ((j * 13 + qi * 5 + 1) % complete) as i32
                        } else {
                            -1
                        };
                    }
                }
                sel_buf.as_mut_slice::<i32>(t_len * k_sel).copy_from_slice(&sel_host);
            }

            let p = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: k_cap as u32,
                k_sel: k_sel as i32,
                past_len: past_len as i32,
                splits,
                has_sparse,
                has_gate,
                scale: QSA_ATTN_SCALE,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_dec,
                &[
                    (q_buf.raw(), 0),
                    (kc_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vc_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (sel_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_buf.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&p))],
                (1, 2, t_len * (splits as usize)),
                (32, 8, 1),
            );
            if splits > 1 {
                MetalContext::barrier_buffers(&enc, &[part_o.raw(), part_m.raw(), part_l.raw()]);
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (gate_buf.raw(), 0),
                        (out_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&p))],
                    (1, 16, t_len),
                    (32, 4, 1),
                );
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2_hkv,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (res_v.raw(), 0),
                        (res_log2z.raw(), 0),
                        (gate_buf.raw(), 0),
                        (out_hkv.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&p))],
                    (1, 16, t_len),
                    (32, 4, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let gpu_out = out_buf.as_slice::<u16>(t_len * 4096);
            if splits > 1 {
                let gpu_hkv = out_hkv.as_slice::<u16>(t_len * 4096);
                assert_eq!(
                    gpu_out, gpu_hkv,
                    "p2_hkv (res_log2z=-inf) must be bit-exact with p2 (T={t_len}, past={past_len}, sp={splits})"
                );
            }

            // Exact CPU FP32 reference in Hadamard domain
            let mut max_err = 0.0f32;
            for q_h in 0..16usize {
                let kv_h = q_h / 8;
                for qi in 0..t_len {
                    let q_end = past_len + qi + 1;
                    let complete_blks = q_end / 4;
                    let mut toks = Vec::new();
                    if has_sparse == 0 {
                        for t in 0..q_end {
                            toks.push(t);
                        }
                    } else {
                        for j in 0..k_sel {
                            let blk = sel_host[qi * k_sel + j];
                            if blk >= 0 && (blk as usize) < complete_blks {
                                let b0 = (blk as usize) * 4;
                                toks.extend_from_slice(&[b0, b0 + 1, b0 + 2, b0 + 3]);
                            }
                        }
                        for t in (complete_blks * 4)..q_end {
                            toks.push(t);
                        }
                    }

                    // Transform Q into Hadamard domain
                    let q_off = (q_h * t_len + qi) * 256;
                    let mut qh = [0.0f32; 256];
                    for b in 0..4usize {
                        let mut blk = [0.0f32; 64];
                        for i in 0..64 {
                            let g = b * 64 + i;
                            blk[i] = bf16_to_f32(q_host[q_off + g]) * tq4_sign(g as u32);
                        }
                        fwht_64_scaled_cpu(&mut blk);
                        qh[b * 64..(b + 1) * 64].copy_from_slice(&blk);
                    }

                    // Scores
                    let mut scores = Vec::with_capacity(toks.len());
                    let mut m_max = f32::NEG_INFINITY;
                    for &tok in &toks {
                        let kc_base = (kv_h * k_cap + tok) * 128;
                        let ks_base = (kv_h * k_cap + tok) * 4;
                        let mut dot = 0.0f32;
                        for b in 0..4usize {
                            let sk = f16::from_bits(ks_host[ks_base + b]).to_f32();
                            let mut bd = 0.0f32;
                            for lane in 0..32usize {
                                let byte = kc_host[kc_base + b * 32 + lane];
                                bd += qh[b * 64 + lane * 2] * TQ4_CENTROIDS[(byte & 0x0F) as usize]
                                    + qh[b * 64 + lane * 2 + 1] * TQ4_CENTROIDS[(byte >> 4) as usize];
                            }
                            dot += bd * sk;
                        }
                        let sc = dot * QSA_ATTN_SCALE;
                        if sc > m_max {
                            m_max = sc;
                        }
                        scores.push(sc);
                    }

                    let mut acc = [0.0f32; 256];
                    let mut l_sum = 0.0f32;
                    for (&tok, &sc) in toks.iter().zip(scores.iter()) {
                        let w = (sc - m_max).exp();
                        l_sum += w;
                        let vc_base = (kv_h * k_cap + tok) * 128;
                        let vs_base = (kv_h * k_cap + tok) * 4;
                        for b in 0..4usize {
                            let sv = w * f16::from_bits(vs_host[vs_base + b]).to_f32();
                            for lane in 0..32usize {
                                let byte = vc_host[vc_base + b * 32 + lane];
                                acc[b * 64 + lane * 2] += sv * TQ4_CENTROIDS[(byte & 0x0F) as usize];
                                acc[b * 64 + lane * 2 + 1] += sv * TQ4_CENTROIDS[(byte >> 4) as usize];
                            }
                        }
                    }

                    let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                    let gate_base = (qi * 16 + q_h) * 256;
                    let out_base = if has_gate != 0 {
                        gate_base
                    } else {
                        (q_h * t_len + qi) * 256
                    };
                    for b in 0..4usize {
                        let mut blk = [0.0f32; 64];
                        for i in 0..64 {
                            blk[i] = acc[b * 64 + i] * inv_l;
                        }
                        fwht_64_scaled_cpu(&mut blk);
                        for i in 0..64 {
                            let g = b * 64 + i;
                            let mut val = blk[i] * tq4_sign(g as u32);
                            if has_gate != 0 {
                                val *= sigmoid_f32(bf16_to_f32(gate_host[gate_base + g]));
                            }
                            let got = bf16_to_f32(gpu_out[out_base + g]);
                            max_err = max_err.max((val - got).abs());
                        }
                    }
                }
            }
            assert!(
                max_err < 5e-3,
                "QSA decode parity failed (T={t_len}, past={past_len}, splits={splits}, sparse={has_sparse}, gate={has_gate}): max_err={max_err:.3e}"
            );
        }
    }

    #[test]
    fn qsa_tq4_attn_decode_gqa8_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_base = ctx.pipeline("qsa_tq4_attn_decode").unwrap();
        let pso_gqa8 = ctx.pipeline("qsa_tq4_attn_decode_gqa8").unwrap();
        let pso_p2 = ctx.pipeline("qsa_tq4_attn_decode_p2").unwrap();
        let pso_p2_hkv = ctx.pipeline("qsa_tq4_attn_decode_p2_hkv").unwrap();

        let k_cap = 1024usize;
        let max_t = 4usize;
        let max_splits = 16usize;
        let k_sel = 64usize;

        let mut seed = 0x6A08_D3C0_DE55_1234u64;
        let mut q_host = vec![0u16; 16 * max_t * 256];
        for v in &mut q_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }
        let mut gate_host = vec![0u16; max_t * 4096];
        for v in &mut gate_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.2);
        }
        let mut kc_host = vec![0u8; 2 * k_cap * 128];
        let mut vc_host = vec![0u8; 2 * k_cap * 128];
        for b in &mut kc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        for b in &mut vc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        let mut ks_host = vec![0u16; 2 * k_cap * 4];
        let mut vs_host = vec![0u16; 2 * k_cap * 4];
        for s in &mut ks_host {
            *s = f16::from_f32(0.05 + 0.20 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        for s in &mut vs_host {
            *s = f16::from_f32(0.05 + 0.20 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let gate_buf = MtlBuffer::from_slice(&ctx.device, &gate_host).unwrap();
        let kc_buf = MtlBuffer::from_slice(&ctx.device, &kc_host).unwrap();
        let ks_buf = MtlBuffer::from_slice(&ctx.device, &ks_host).unwrap();
        let vc_buf = MtlBuffer::from_slice(&ctx.device, &vc_host).unwrap();
        let vs_buf = MtlBuffer::from_slice(&ctx.device, &vs_host).unwrap();
        let sel_buf = MtlBuffer::alloc(&ctx.device, max_t * k_sel * 4).unwrap();
        let out_base = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let out_gqa8 = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let out_hkv = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let part_o = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 256 * 4).unwrap();
        let part_m = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 4).unwrap();
        let part_l = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 4).unwrap();
        let res_v = MtlBuffer::alloc(&ctx.device, 16 * max_t * 256 * 4).unwrap();
        let res_log2z =
            MtlBuffer::from_slice(&ctx.device, &vec![f32::NEG_INFINITY; 16 * max_t]).unwrap();

        let cases: [(usize, usize, u32, u32, u32, f32); 9] = [
            // Single-token edge case (past=0) allows 1 BF16 ULP (~2e-3) from half V rounding.
            (1, 0,   1,  0, 1, 2.5e-3),
            (1, 14,  1,  0, 1, 1e-3),
            (1, 3,   8,  0, 1, 1e-3),
            (1, 257, 4,  0, 1, 1e-3),
            (1, 513, 8,  0, 1, 1e-3),
            (1, 513, 16, 0, 1, 1e-3),
            (4, 512, 4,  0, 1, 1e-3),
            (4, 256, 4,  0, 0, 1e-3),
            (4, 766, 4,  1, 1, 1e-3),
        ];

        for &(t_len, past_len, splits, has_sparse, has_gate, tol) in &cases {
            if has_sparse != 0 {
                let mut sel_host = vec![-1i32; t_len * k_sel];
                for qi in 0..t_len {
                    let complete = (past_len + qi + 1) / 4;
                    for j in 0..k_sel {
                        sel_host[qi * k_sel + j] = if j % 9 == 2 || (16..20).contains(&j) {
                            // Include a full 4-block all-sentinel tile [16..20)!
                            -1
                        } else if j % 13 == 5 {
                            (complete + 7) as i32
                        } else if complete > 0 {
                            ((j * 17 + qi * 5 + 1) % complete) as i32
                        } else {
                            -1
                        };
                    }
                }
                sel_buf.as_mut_slice::<i32>(t_len * k_sel).copy_from_slice(&sel_host);
            }
            let p = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: k_cap as u32,
                k_sel: k_sel as i32,
                past_len: past_len as i32,
                splits,
                has_sparse,
                has_gate,
                scale: QSA_ATTN_SCALE,
            };

            let run_one = |pso: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
                           tg: (usize, usize, usize),
                           out_b: &MtlBuffer,
                           also_hkv: bool| {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                MetalContext::dispatch_3d(
                    &enc,
                    pso,
                    &[
                        (q_buf.raw(), 0),
                        (kc_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vc_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (sel_buf.raw(), 0),
                        (gate_buf.raw(), 0),
                        (out_b.raw(), 0),
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                    ],
                    &[(11, bytemuck::bytes_of(&p))],
                    (1, 2, t_len * (splits as usize)),
                    tg,
                );
                if splits > 1 {
                    MetalContext::barrier_buffers(&enc, &[part_o.raw(), part_m.raw(), part_l.raw()]);
                    MetalContext::dispatch_3d(
                        &enc,
                        pso_p2,
                        &[
                            (part_o.raw(), 0),
                            (part_m.raw(), 0),
                            (part_l.raw(), 0),
                            (gate_buf.raw(), 0),
                            (out_b.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&p))],
                        (1, 16, t_len),
                        (32, 4, 1),
                    );
                    if also_hkv {
                        MetalContext::dispatch_3d(
                            &enc,
                            pso_p2_hkv,
                            &[
                                (part_o.raw(), 0),
                                (part_m.raw(), 0),
                                (part_l.raw(), 0),
                                (res_v.raw(), 0),
                                (res_log2z.raw(), 0),
                                (gate_buf.raw(), 0),
                                (out_hkv.raw(), 0),
                            ],
                            &[(7, bytemuck::bytes_of(&p))],
                            (1, 16, t_len),
                            (32, 4, 1),
                        );
                    }
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
            };

            run_one(pso_base, (32, 8, 1), &out_base, false);
            run_one(pso_gqa8, (32, 4, 1), &out_gqa8, true);

            let ref_s = out_base.as_slice::<u16>(t_len * 4096);
            let mma_s = out_gqa8.as_slice::<u16>(t_len * 4096);
            if splits > 1 {
                assert_eq!(
                    mma_s,
                    out_hkv.as_slice::<u16>(t_len * 4096),
                    "gqa8 + p2_hkv (res_log2z=-inf) must be bit-exact with gqa8 + p2"
                );
            }
            let mut max_diff_mma = 0.0f32;
            for i in 0..(t_len * 4096) {
                let r = bf16_to_f32(ref_s[i]);
                max_diff_mma = max_diff_mma.max((r - bf16_to_f32(mma_s[i])).abs());
            }
            assert!(
                max_diff_mma < tol,
                "gqa8 MMA parity failed (T={t_len}, past={past_len}, sp={splits}, sparse={has_sparse}, gate={has_gate}): max_abs_diff={max_diff_mma:.3e} >= {tol:.3e}"
            );
        }
    }

    #[test]
    fn qsa_indexer_score_t4_exact_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("qsa_indexer_score").unwrap();
        let pso_t4 = ctx.pipeline("qsa_indexer_score_t4").unwrap();

        let max_t = 9usize;
        let max_blks = 2051usize;
        let mut seed = 0x1D3A_5C07_4444_9999u64;
        let mut q_host = vec![0u16; max_t * 4 * 128];
        for v in &mut q_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.5);
        }
        let mut k_host = vec![0u16; max_blks * 128];
        for v in &mut k_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.5);
        }
        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let k_buf = MtlBuffer::from_slice(&ctx.device, &k_host).unwrap();
        let out_ref = MtlBuffer::alloc(&ctx.device, max_t * max_blks * 4).unwrap();
        let out_t4 = MtlBuffer::alloc(&ctx.device, max_t * max_blks * 4).unwrap();

        for &(t_len, n_blks, pos0) in &[
            (1usize, 513usize, 2050i32),
            (2, 515, 2052),
            (3, 520, 2070),
            (4, 1024, 4092),
            (5, 1029, 4108),
            (7, 2051, 8196),
            (8, 2048, 8184),
            (9, 600, 2380),
        ] {
            let p = QsaIdxScoreTopkParams {
                t: t_len as u32,
                n_blks: n_blks as u32,
                k_sel: 512,
                pos0,
                q_raw_stride: 640,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                pad: 0,
            };
            out_ref.as_mut_slice::<u32>(t_len * n_blks).fill(0xDEAD_BEEF);
            out_t4.as_mut_slice::<u32>(t_len * n_blks).fill(0xCAFE_BABE);

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_ref,
                &[(q_buf.raw(), 0), (k_buf.raw(), 0), (out_ref.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (n_blks.div_ceil(16), t_len, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_t4,
                &[(q_buf.raw(), 0), (k_buf.raw(), 0), (out_t4.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (n_blks.div_ceil(16), t_len.div_ceil(4), 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let r = out_ref.as_slice::<f32>(t_len * n_blks);
            let g = out_t4.as_slice::<f32>(t_len * n_blks);
            let mut max_diff = 0.0f32;
            for i in 0..(t_len * n_blks) {
                if r[i].to_bits() == 0xFF7F_FFFF {
                    assert_eq!(
                        g[i].to_bits(),
                        0xFF7F_FFFF,
                        "causal sentinel mismatch at idx={i} (T={t_len}, n_blks={n_blks})"
                    );
                } else {
                    max_diff = max_diff.max((r[i] - g[i]).abs());
                }
            }
            assert!(
                max_diff < 1e-4,
                "qsa_indexer_score_t4 parity failed (T={t_len}, n_blks={n_blks}, pos0={pos0}): max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn qsa_dispatch_regime_thresholds_respect_crossover_and_capacity() {
        // Short T=1 stays on Direct-L1; kv >= 128 (active_blks >= 32) and all T>=2 use gqa8.
        assert!(!qsa_decode_use_gqa8(1, 0));
        assert!(!qsa_decode_use_gqa8(1, 16));
        assert!(!qsa_decode_use_gqa8(1, 31));
        assert!(qsa_decode_use_gqa8(1, 32));
        assert!(qsa_decode_use_gqa8(1, 512));
        assert!(qsa_decode_use_gqa8(2, 1));
        assert!(qsa_decode_use_gqa8(4, 16));

        // Split-KV respects scratch buffer capacity (DFlash off -> cap=8; DFlash on -> cap=32).
        assert_eq!(qsa_decode_splits(1, 16, 32, false), 1);
        assert_eq!(qsa_decode_splits(1, 64, 32, true), 4);
        assert_eq!(qsa_decode_splits(1, 256, 32, true), 16);
        assert_eq!(qsa_decode_splits(1, 256, 8, true), 8);
        assert_eq!(qsa_decode_splits(4, 64, 8, true), 1);
        assert_eq!(qsa_decode_splits(4, 128, 8, true), 4);
        assert_eq!(qsa_decode_splits(4, 128, 2, true), 2);
        assert_eq!(qsa_decode_splits(4, 256, 8, false), 4);

        // Indexer T4 enabled only for T >= 2 (T == 1 stays on single-query scorer).
        assert!(!qsa_indexer_use_t4(1));
        assert!(qsa_indexer_use_t4(2));
        assert!(qsa_indexer_use_t4(4));
        assert!(qsa_indexer_use_t4(8));
    }

    #[test]
    #[ignore]
    fn bench_qsa_gqa8_and_indexer_t4_m1pro_ab() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_base = ctx.pipeline("qsa_tq4_attn_decode").unwrap();
        let pso_gqa8 = ctx.pipeline("qsa_tq4_attn_decode_gqa8").unwrap();
        let pso_p2 = ctx.pipeline("qsa_tq4_attn_decode_p2").unwrap();
        let pso_idx_ref = ctx.pipeline("qsa_indexer_score").unwrap();
        let pso_idx_t4 = ctx.pipeline("qsa_indexer_score_t4").unwrap();

        let k_cap = 8192usize;
        let max_t = 64usize;
        let max_splits = 16usize;
        let k_sel = 512usize;

        let mut seed = 0xABAB_1234_5678_9ABCu64;
        let mut q_host = vec![0u16; 16 * 8 * 256];
        for v in &mut q_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }
        let mut gate_host = vec![0u16; 8 * 4096];
        for v in &mut gate_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.2);
        }
        let mut kc_host = vec![0u8; 2 * k_cap * 128];
        let mut vc_host = vec![0u8; 2 * k_cap * 128];
        for b in &mut kc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        for b in &mut vc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        let mut ks_host = vec![0u16; 2 * k_cap * 4];
        let mut vs_host = vec![0u16; 2 * k_cap * 4];
        for s in &mut ks_host {
            *s = f16::from_f32(0.05 + 0.20 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        for s in &mut vs_host {
            *s = f16::from_f32(0.05 + 0.20 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let gate_buf = MtlBuffer::from_slice(&ctx.device, &gate_host).unwrap();
        let kc_buf = MtlBuffer::from_slice(&ctx.device, &kc_host).unwrap();
        let ks_buf = MtlBuffer::from_slice(&ctx.device, &ks_host).unwrap();
        let vc_buf = MtlBuffer::from_slice(&ctx.device, &vc_host).unwrap();
        let vs_buf = MtlBuffer::from_slice(&ctx.device, &vs_host).unwrap();
        let sel_buf = MtlBuffer::alloc(&ctx.device, 8 * k_sel * 4).unwrap();
        let out_a = MtlBuffer::alloc(&ctx.device, 8 * 4096 * 2).unwrap();
        let out_b = MtlBuffer::alloc(&ctx.device, 8 * 4096 * 2).unwrap();
        let part_o = MtlBuffer::alloc(&ctx.device, 16 * 8 * max_splits * 256 * 4).unwrap();
        let part_m = MtlBuffer::alloc(&ctx.device, 16 * 8 * max_splits * 4).unwrap();
        let part_l = MtlBuffer::alloc(&ctx.device, 16 * 8 * max_splits * 4).unwrap();

        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };

        let measure_attn = |pso: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
                            tg: (usize, usize, usize),
                            p: &QsaTq4AttnParams,
                            out_buf: &MtlBuffer,
                            reps: usize| -> f64 {
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            for _ in 0..reps {
                MetalContext::dispatch_3d(
                    &enc,
                    pso,
                    &[
                        (q_buf.raw(), 0),
                        (kc_buf.raw(), 0),
                        (ks_buf.raw(), 0),
                        (vc_buf.raw(), 0),
                        (vs_buf.raw(), 0),
                        (sel_buf.raw(), 0),
                        (gate_buf.raw(), 0),
                        (out_buf.raw(), 0),
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                    ],
                    &[(11, bytemuck::bytes_of(p))],
                    (1, 2, (p.l_q as usize) * (p.splits as usize)),
                    tg,
                );
                if p.splits > 1 {
                    MetalContext::barrier_buffers(&enc, &[part_o.raw(), part_m.raw(), part_l.raw()]);
                    MetalContext::dispatch_3d(
                        &enc,
                        pso_p2,
                        &[
                            (part_o.raw(), 0),
                            (part_m.raw(), 0),
                            (part_l.raw(), 0),
                            (gate_buf.raw(), 0),
                            (out_buf.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(p))],
                        (1, 16, p.l_q as usize),
                        (32, 4, 1),
                    );
                }
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            (cb.GPUEndTime() - cb.GPUStartTime()) * 1e6 / (reps as f64)
        };

        eprintln!("\n=== TASK 1: Short-KV Crossover & Full A/B (M1 Pro GPU, us/dispatch) ===");
        eprintln!(
            "{:<5} {:<6} {:<6} {:<6} | {:>9} {:>9} {:>8} | {:>8}",
            "T", "kv", "mode", "splits", "DirectL1", "GQA8_MMA", "Speedup", "max_diff"
        );
        for &(t_len, kv, has_sparse, splits) in &[
            (1usize, 64usize, 0u32, 1u32),
            (1, 128, 0, 1),
            (1, 256, 0, 4),
            (1, 512, 0, 4),
            (1, 1024, 0, 8),
            (1, 1024, 0, 16),
            (1, 2048, 0, 8),
            (1, 2048, 0, 16),
            (1, 4096, 0, 16),
            (1, 8192, 0, 16),
            (1, 4096, 1, 16),
            (1, 8192, 1, 16),
            (4, 64, 0, 1),
            (4, 128, 0, 1),
            (4, 256, 0, 1),
            (4, 512, 0, 1),
            (4, 512, 0, 4),
            (4, 1024, 0, 4),
            (4, 1024, 0, 8),
            (4, 2048, 0, 4),
            (4, 2048, 0, 8),
            (4, 4096, 0, 4),
            (4, 8192, 0, 4),
            (4, 4096, 1, 4),
            (4, 8192, 1, 4),
        ] {
            let past_len = kv - t_len;
            if has_sparse != 0 {
                let mut sel_host = vec![-1i32; t_len * k_sel];
                let complete = (past_len + 1) / 4;
                let stride = (complete / k_sel).max(1);
                for qi in 0..t_len {
                    for j in 0..k_sel {
                        sel_host[qi * k_sel + j] = ((j * stride) % complete) as i32;
                    }
                }
                sel_buf.as_mut_slice::<i32>(t_len * k_sel).copy_from_slice(&sel_host);
            }
            let p = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: k_cap as u32,
                k_sel: k_sel as i32,
                past_len: past_len as i32,
                splits,
                has_sparse,
                has_gate: 1,
                scale: QSA_ATTN_SCALE,
            };
            let _ = measure_attn(pso_base, (32, 8, 1), &p, &out_a, 4);
            let _ = measure_attn(pso_gqa8, (32, 4, 1), &p, &out_b, 4);
            let mut max_d = 0.0f32;
            let sa = out_a.as_slice::<u16>(t_len * 4096);
            let sb = out_b.as_slice::<u16>(t_len * 4096);
            for i in 0..(t_len * 4096) {
                max_d = max_d.max((bf16_to_f32(sa[i]) - bf16_to_f32(sb[i])).abs());
            }
            let mut tb = Vec::with_capacity(21);
            let mut tm = Vec::with_capacity(21);
            for _ in 0..21 {
                tb.push(measure_attn(pso_base, (32, 8, 1), &p, &out_a, 8));
                tm.push(measure_attn(pso_gqa8, (32, 4, 1), &p, &out_b, 8));
            }
            let mb = median(&mut tb);
            let mm = median(&mut tm);
            eprintln!(
                "{:<5} {:<6} {:<6} {:<6} | {:>7.1}us {:>7.1}us {:>7.2}x | {:.2e}",
                t_len,
                kv,
                if has_sparse != 0 { "sparse" } else { "dense" },
                splits,
                mb,
                mm,
                mb / mm,
                max_d
            );
        }

        // Task 2: Indexer Score MMA T4 A/B
        let max_blks = 4096usize;
        let idx_q = MtlBuffer::from_slice(&ctx.device, &vec![0x3C00u16; max_t * 4 * 128]).unwrap();
        let idx_k = MtlBuffer::from_slice(&ctx.device, &vec![0x3C00u16; max_blks * 128]).unwrap();
        let sc_a = MtlBuffer::alloc(&ctx.device, max_t * max_blks * 4).unwrap();
        let sc_b = MtlBuffer::alloc(&ctx.device, max_t * max_blks * 4).unwrap();

        eprintln!("\n=== TASK 2: QSA Indexer Score MMA T4 A/B (M1 Pro GPU, us/dispatch) ===");
        eprintln!(
            "{:<5} {:<6} {:<6} | {:>9} {:>9} {:>8}",
            "T", "kv", "n_blks", "Score_1Q", "Score_T4", "Speedup"
        );
        for &t_len in &[1usize, 2usize, 4usize, 8usize, 64usize] {
            for &kv in &[2048usize, 4096usize, 8192usize, 16384usize] {
                let n_blks = kv / 4;
                let p = QsaIdxScoreTopkParams {
                    t: t_len as u32,
                    n_blks: n_blks as u32,
                    k_sel: 512,
                    pos0: (kv - t_len) as i32,
                    q_raw_stride: 640,
                    eps: NORM_EPS,
                    neg_log2_step: QSA_NEG_LOG2_STEP,
                    pad: 0,
                };
                let run_idx = |pso: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
                               gy: usize,
                               out_b: &MtlBuffer,
                               reps: usize| -> f64 {
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_serial_encoder(&cb);
                    for _ in 0..reps {
                        MetalContext::dispatch_2d(
                            &enc,
                            pso,
                            &[(idx_q.raw(), 0), (idx_k.raw(), 0), (out_b.raw(), 0)],
                            &[(3, bytemuck::bytes_of(&p))],
                            (n_blks.div_ceil(16), gy, 1),
                            (128, 1, 1),
                        );
                    }
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    (cb.GPUEndTime() - cb.GPUStartTime()) * 1e6 / (reps as f64)
                };
                let _ = run_idx(pso_idx_ref, t_len, &sc_a, 8);
                let _ = run_idx(pso_idx_t4, t_len.div_ceil(4), &sc_b, 8);

                let mut ta = Vec::with_capacity(21);
                let mut tb = Vec::with_capacity(21);
                for _ in 0..21 {
                    ta.push(run_idx(pso_idx_ref, t_len, &sc_a, 16));
                    tb.push(run_idx(pso_idx_t4, t_len.div_ceil(4), &sc_b, 16));
                }
                let ma = median(&mut ta);
                let mb = median(&mut tb);
                eprintln!(
                    "{:<5} {:<6} {:<6} | {:>7.1}us {:>7.1}us {:>7.2}x",
                    t_len, kv, n_blks, ma, mb, ma / mb
                );
            }
        }
    }

    #[test]
    fn test_cauchy_lm_head_t1_synthetic_0ulp() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };

        let valid_vocab = 8192usize;
        let hidden = 2048usize;
        let n_groups = hidden / 128; // 16
        let mut seed = 0xCAFE_BABE_1234_5678u64;

        let mut q_host = vec![127u8; valid_vocab * hidden];
        let mut s_host = vec![0u16; valid_vocab * n_groups];
        for r in 0..valid_vocab {
            for g in 0..n_groups {
                let sc = (lcg_next(&mut seed).abs() * 0.02 + 0.002).min(0.05);
                s_host[r * n_groups + g] = f16::from_f32(sc).to_bits();
                for c in 0..128 {
                    let qv = ((lcg_next(&mut seed) * 120.0).round() as i32 + 127).clamp(0, 255) as u8;
                    q_host[r * hidden + g * 128 + c] = qv;
                }
            }
        }
        // Plant an exact duplicate row tie (rows 2048 and 5000 identical) so lowest-index-wins is tested
        let src_q = q_host[2048 * hidden..2049 * hidden].to_vec();
        let src_s = s_host[2048 * n_groups..2049 * n_groups].to_vec();
        q_host[5000 * hidden..5001 * hidden].copy_from_slice(&src_q);
        s_host[5000 * n_groups..5001 * n_groups].copy_from_slice(&src_s);

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
        let norms_buf = MtlBuffer::alloc(&ctx.device, valid_vocab * 16 * 2).unwrap();
        let x_buf = MtlBuffer::alloc(&ctx.device, hidden * 2).unwrap();
        let logits_buf = MtlBuffer::alloc(&ctx.device, valid_vocab * 4).unwrap();
        let x_sorted_buf = MtlBuffer::alloc(&ctx.device, hidden * 4).unwrap();
        let h_norms_buf = MtlBuffer::alloc(&ctx.device, 16 * 4).unwrap();
        let seg_order_buf = MtlBuffer::alloc(&ctx.device, 16 * 4).unwrap();
        let meta_buf = MtlBuffer::alloc(&ctx.device, 4 * 4).unwrap();
        let surv_id_buf = MtlBuffer::alloc(&ctx.device, CAUCHY_MAX_SURV * 4).unwrap();
        let out_id_buf = MtlBuffer::alloc(&ctx.device, 4).unwrap();

        let pso_build = ctx.pipeline("q8_lm_head_build_norms_s16").unwrap();
        let pso_ref = ctx.pipeline("q8_lm_head_t1_shortk").unwrap();
        let pso_prep = ctx.pipeline("q8_lm_head_cauchy_prep_s16").unwrap();
        let pso_seed = ctx.pipeline("q8_lm_head_cauchy_seed_s16").unwrap();
        let pso_sweep = ctx.pipeline("q8_lm_head_cauchy_t1_s16").unwrap();
        let pso_fin = ctx.pipeline("q8_lm_head_cauchy_finalize_s16").unwrap();

        let cp = Q8CauchyParams {
            valid_vocab: valid_vocab as u32,
            n: hidden as u32,
            seed_rows: 1024,
            prev_top1: u32::MAX,
            max_surv: CAUCHY_MAX_SURV as u32,
            count_segs: 0,
            pad0: 0,
            pad1: 0,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_1d(
            &enc,
            pso_build,
            &[(q_buf.raw(), 0), (s_buf.raw(), 0), (norms_buf.raw(), 0)],
            &[(3, bytemuck::bytes_of(&cp))],
            (valid_vocab.div_ceil(4), 1, 1),
            (32, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let run_case = |x_f32: &[f32], prev_top1: u32| -> (u32, u32, u32) {
            let x_dst = x_buf.as_mut_slice::<u16>(hidden);
            for (i, &v) in x_f32.iter().enumerate() {
                x_dst[i] = f32_to_bf16_rne(v);
            }
            // Reference full q8_lm_head_t1_shortk
            let gp = Q8GemvParams {
                m: valid_vocab as u32,
                n: hidden as u32,
                b: 1,
                out_f32: 1,
            };
            let cb_r = ctx.new_command_buffer();
            let enc_r = MetalContext::new_serial_encoder(&cb_r);
            MetalContext::dispatch_1d(
                &enc_r,
                pso_ref,
                &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (logits_buf.raw(), 0)],
                &[(4, bytemuck::bytes_of(&gp))],
                (valid_vocab.div_ceil(8), 1, 1),
                (32, 1, 1),
            );
            enc_r.endEncoding();
            cb_r.commit();
            cb_r.waitUntilCompleted();
            let logits = logits_buf.as_slice::<f32>(valid_vocab);
            let mut ref_id = 0u32;
            let mut ref_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_nan() && (v > ref_val || (v == ref_val && (i as u32) < ref_id)) {
                    ref_val = v;
                    ref_id = i as u32;
                }
            }

            // Cauchy-Schwarz pipeline
            let p = Q8CauchyParams { prev_top1, ..cp };
            let cb_c = ctx.new_command_buffer();
            let enc_c = MetalContext::new_serial_encoder(&cb_c);
            MetalContext::dispatch_1d(
                &enc_c,
                pso_prep,
                &[
                    (x_buf.raw(), 0),
                    (x_sorted_buf.raw(), 0),
                    (h_norms_buf.raw(), 0),
                    (seg_order_buf.raw(), 0),
                    (meta_buf.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&p))],
                (1, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(
                &enc_c,
                &[x_sorted_buf.raw(), h_norms_buf.raw(), seg_order_buf.raw(), meta_buf.raw()],
            );
            let seed_total = 1024usize + usize::from((prev_top1 as usize) >= 1024 && (prev_top1 as usize) < valid_vocab);
            MetalContext::dispatch_1d(
                &enc_c,
                pso_seed,
                &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (meta_buf.raw(), 0), (surv_id_buf.raw(), 0)],
                &[(5, bytemuck::bytes_of(&p))],
                (seed_total.div_ceil(4), 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc_c, &[meta_buf.raw(), surv_id_buf.raw()]);
            MetalContext::dispatch_1d(
                &enc_c,
                pso_sweep,
                &[
                    (x_sorted_buf.raw(), 0),
                    (q_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (norms_buf.raw(), 0),
                    (h_norms_buf.raw(), 0),
                    (seg_order_buf.raw(), 0),
                    (meta_buf.raw(), 0),
                    (surv_id_buf.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&p))],
                ((valid_vocab - 1024).div_ceil(8), 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_buffers(&enc_c, &[meta_buf.raw(), surv_id_buf.raw()]);
            MetalContext::dispatch_1d(
                &enc_c,
                pso_fin,
                &[
                    (x_buf.raw(), 0),
                    (q_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (meta_buf.raw(), 0),
                    (surv_id_buf.raw(), 0),
                    (out_id_buf.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&p))],
                (1, 1, 1),
                (256, 1, 1),
            );
            enc_c.endEncoding();
            cb_c.commit();
            cb_c.waitUntilCompleted();
            (ref_id, out_id_buf.as_slice::<u32>(1)[0], meta_buf.as_slice::<u32>(4)[1])
        };

        // 1. 12 random hidden states (including high-magnitude outliers and negative-heavy vectors)
        let mut prev = u32::MAX;
        for tc in 0..12 {
            let mut x = vec![0.0f32; hidden];
            for (c, v) in x.iter_mut().enumerate() {
                *v = lcg_next(&mut seed) * if tc % 3 == 0 { 0.05 } else { 3.0 };
                if c == (tc * 131) % hidden {
                    *v *= 25.0; // outlier channel
                }
            }
            let (ref_id, got_id, n_surv) = run_case(&x, prev);
            assert!(n_surv <= CAUCHY_MAX_SURV as u32);
            assert_eq!(got_id, ref_id, "0-ULP mismatch on random case {tc}");
            prev = got_id;
        }

        // 2. Exact tie test: align x with row 2048 (which is bit-identical to row 5000) -> must pick 2048!
        let mut x_tie = vec![0.0f32; hidden];
        for c in 0..hidden {
            let sc = f16::from_bits(s_host[2048 * n_groups + (c >> 7)]).to_f32();
            x_tie[c] = (q_host[2048 * hidden + c] as f32 - 127.0) * sc * 5.0;
        }
        let (ref_id, got_id, _) = run_case(&x_tie, 5000);
        assert_eq!(ref_id, 2048);
        assert_eq!(got_id, 2048, "Exact tie must choose lowest index 2048 even when seeded with 5000");

        // 3. Non-finite x guard: NaN in x must set meta[1] > CAUCHY_MAX_SURV to trigger full fallback
        let mut x_nan = vec![1.0f32; hidden];
        x_nan[777] = f32::NAN;
        let (_, _, n_surv_nan) = run_case(&x_nan, u32::MAX);
        assert!(
            n_surv_nan > CAUCHY_MAX_SURV as u32,
            "NaN input must trigger fallback sentinel (got n_surv={n_surv_nan})"
        );
    }

    #[test]
    #[ignore = "real Pack-of-Pups Cauchy-Schwarz T=1 GPU A/B + 0-ULP parity across 64 real tokens"]
    fn bench_cauchy_lm_head_pups_ab() {
        let home = std::env::var("HOME").unwrap();
        let pupbin = std::path::PathBuf::from(&home)
            .join(".cache/pewter/pack-of-pups-q8-df4.pupbin");
        assert!(pupbin.exists(), "Missing {}", pupbin.display());

        let mut engine = PupEngine::new_full(
            &pupbin,
            EngramMode::SsdStream,
            EmbedMode::SsdStream,
            None,
            512,
            false,
        )
        .expect("load pupbin");
        let mut state = engine.new_state(512).expect("new_state");
        engine.ensure_cauchy_norms_s16().expect("build norms");
        assert!(engine.lm_head_norms_s16.is_some());

        let tok_dir = std::path::PathBuf::from(&engine.manifest.engram_dir);
        let tokenizer = crate::tokenizer::PupTokenizer::from_dir(&tok_dir).expect("tokenizer");
        let prompts = [
            "Write a Rust function to compute the shortest path in a weighted graph using Dijkstra's algorithm:\n```rust\n",
            "In a quiet coastal town where the fog lingered until noon, the old lighthouse keeper noticed that",
            "Solve step by step: If a train leaves station A at 60 mph and another leaves station B 300 miles away at 90 mph, when do they meet? Let t be",
            "{\"service\":\"inventory\",\"items\":[{\"sku\":\"A104\",\"qty\":",
        ];

        let hidden = engine.manifest.hidden_size;
        let valid_vocab = engine.manifest.valid_vocab;
        let mut hidden_states: Vec<(Vec<u16>, u32)> = Vec::new();
        for prompt in &prompts {
            state.reset();
            let toks = tokenizer.encode(prompt, false).expect("encode");
            let out = engine
                .forward_step(&mut state, &toks, LogitsMode::LastTokenOnly, None, false)
                .expect("prefill");
            let mut cur = out.argmax_ids[0];
            for _ in 0..16 {
                let out = engine
                    .forward_step(&mut state, &[cur], LogitsMode::LastTokenOnly, None, false)
                    .expect("decode");
                let x_bf16 = state.scratch.x_mixed.as_slice::<u16>(hidden).to_vec();
                let next_tok = out.argmax_ids[0];
                hidden_states.push((x_bf16, next_tok));
                cur = next_tok;
            }
        }

        // Verify lazy logits_slice materialization matches eager full logits bit-for-bit!
        {
            state.reset();
            let toks = tokenizer.encode(prompts[0], false).expect("encode");
            let first = engine
                .forward_step(&mut state, &toks, LogitsMode::LastTokenOnly, None, false)
                .expect("prefill");
            let step_cauchy = engine
                .forward_step(&mut state, &[first.argmax_ids[0]], LogitsMode::LastTokenOnly, None, false)
                .expect("decode cauchy");
            assert!(step_cauchy.lazy_logits.is_some());
            let lazy_logits = step_cauchy.logits_slice(&state, engine.manifest.vocab_size);
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in lazy_logits[..valid_vocab].iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            assert_eq!(best_i, step_cauchy.argmax_ids[0]);
            assert!(state.scratch.prefer_full_logits.load(Ordering::Relaxed));
        }

        let x_buf = MtlBuffer::alloc(&engine.ctx.device, hidden * 2).unwrap();
        let mut t_base = Vec::new();
        let mut t_cauchy = Vec::new();
        let mut mismatches = 0usize;
        let mut sum_segs_pct = 0.0f64;
        let mut prev_top1 = u32::MAX;

        for (x_bf16, _) in &hidden_states {
            x_buf.as_mut_slice::<u16>(hidden).copy_from_slice(x_bf16);

            let cb_b = engine.ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb_b);
            engine
                .encode_lm_head_full(&enc, &x_buf, 0, &state.scratch.logits_f32, 0, 1)
                .unwrap();
            MetalContext::barrier_buffers(&enc, &[state.scratch.logits_f32.raw()]);
            engine.encode_argmax_2stage(&enc, &state, 1).unwrap();
            enc.endEncoding();
            cb_b.commit();
            cb_b.waitUntilCompleted();
            let base_us = (cb_b.GPUEndTime() - cb_b.GPUStartTime()) * 1e6;
            let base_id = state.scratch.out_ids_u32.as_slice::<u32>(1)[0];

            let cb_c = engine.ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb_c);
            engine
                .encode_lm_head_cauchy_t1(&enc, &state, &x_buf, 0, prev_top1, false)
                .unwrap();
            enc.endEncoding();
            cb_c.commit();
            cb_c.waitUntilCompleted();
            let c_us = (cb_c.GPUEndTime() - cb_c.GPUStartTime()) * 1e6;
            let c_id = state.scratch.out_ids_u32.as_slice::<u32>(1)[0];
            if c_id != base_id {
                mismatches += 1;
            }

            let cb_cnt = engine.ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb_cnt);
            engine
                .encode_lm_head_cauchy_t1(&enc, &state, &x_buf, 0, prev_top1, true)
                .unwrap();
            enc.endEncoding();
            cb_cnt.commit();
            cb_cnt.waitUntilCompleted();
            let segs = state.scratch.cauchy_meta_u32.as_slice::<u32>(4)[2];
            sum_segs_pct += (segs as f64 + 1024.0 * 16.0) * 100.0 / (valid_vocab as f64 * 16.0);

            t_base.push(base_us);
            t_cauchy.push(c_us);
            prev_top1 = base_id;
        }
        assert_eq!(mismatches, 0, "Expected 0/64 argmax mismatches");
        t_base.sort_by(|a, b| a.partial_cmp(b).unwrap());
        t_cauchy.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mb = t_base[t_base.len() / 2];
        let mc = t_cauchy[t_cauchy.len() / 2];
        let mean_b: f64 = t_base.iter().sum::<f64>() / t_base.len() as f64;
        let mean_c: f64 = t_cauchy.iter().sum::<f64>() / t_cauchy.len() as f64;
        eprintln!(
            "\n=== Pack-of-Pups T=1 Q8 LM Head A/B (64 Real Tokens, M1 Pro) ===\n  base   (q8_lm_head_t1_shortk+argmax): median={mb:7.1}us | mean={mean_b:7.1}us\n  cauchy (Two-Phase S=16 Progressive) : median={mc:7.1}us | mean={mean_c:7.1}us\n  speedup={:.3}x (-{:.1}us/tok) | Q8 segs read={:.1}% (pruned={:.1}%) | mismatches={mismatches}/64",
            mb / mc,
            mb - mc,
            sum_segs_pct / hidden_states.len() as f64,
            100.0 - sum_segs_pct / hidden_states.len() as f64,
        );
    }

    #[test]
    fn q8_oxil_kernels_parity_m1_to_m16() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_t1 = ctx.pipeline("q8_gemv_t1").unwrap();
        let pso_t1_32l1r = ctx.pipeline("q8_gemv_t1_32l1r").unwrap();
        let pso_m4_32l1r = ctx.pipeline("q8_gemv_m4_32l1r").unwrap();
        let pso_m2_1rq = ctx.pipeline("q8_gemv_m2_1rq").unwrap();
        let pso_sk4_r1 = ctx.pipeline("q8_gemv_skinny_m4_r1").unwrap();
        let pso_yt8_wk4 = ctx.pipeline("q8_gemm_yt_m8_n8_wk4").unwrap();
        let pso_yt16_n64 = ctx.pipeline("q8_gemm_yt_m16_n64").unwrap();
        let pso_lm_ref = ctx.pipeline("q8_lm_head_t1_shortk").unwrap();
        let pso_lm_sk4 = ctx.pipeline("q8_lm_head_skinny_m4_r1").unwrap();

        let mut seed = 0xD00D_F00D_9876_5432u64;
        for &(m, n) in &[(73usize, 256usize), (135, 512), (256, 2048)] {
            let max_b = 16usize;
            let n_groups = n / 128;
            let mut x_host = vec![0u16; max_b * n];
            for x in &mut x_host {
                *x = f32_to_bf16_rne(lcg_next(&mut seed) * 0.25);
            }
            let mut s_host = vec![0u16; m * n_groups];
            for sc in &mut s_host {
                *sc = f16::from_f32(0.002 + 0.008 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
            }
            let mut q_host = vec![0u8; m * n];
            for q in &mut q_host {
                *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
            }

            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
            let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
            let y_ref = MtlBuffer::alloc(&ctx.device, max_b * m * 2).unwrap();
            let y_out = MtlBuffer::alloc(&ctx.device, max_b * m * 2).unwrap();
            let l_ref = MtlBuffer::alloc(&ctx.device, 4 * m * 4).unwrap();
            let l_out = MtlBuffer::alloc(&ctx.device, 4 * m * 4).unwrap();

            // Reference: run q8_gemv_t1 per token for all 16 tokens (and q8_lm_head_t1_shortk for 4 tokens)
            {
                let p1 = Q8GemvParams { m: m as u32, n: n as u32, b: 1, out_f32: 0 };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                for bi in 0..max_b {
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_t1,
                        &[(x_buf.raw(), bi * n * 2), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_ref.raw(), bi * m * 2)],
                        &[(4, bytemuck::bytes_of(&p1))],
                        (m.div_ceil(8), 1, 1),
                        (128, 1, 1),
                    );
                }
                for bi in 0..4 {
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_lm_ref,
                        &[(x_buf.raw(), bi * n * 2), (q_buf.raw(), 0), (s_buf.raw(), 0), (l_ref.raw(), bi * m * 4)],
                        &[(4, bytemuck::bytes_of(&p1))],
                        (m.div_ceil(8), 1, 1),
                        (32, 1, 1),
                    );
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
            }

            let check_bf16 = |label: &str,
                              pso: &ProtocolObject<dyn MTLComputePipelineState>,
                              b_cnt: usize,
                              grid: (usize, usize, usize),
                              tol_rel: f32| {
                let pm = Q8GemvParams { m: m as u32, n: n as u32, b: b_cnt as u32, out_f32: 0 };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_out.raw(), 0)],
                    &[(4, bytemuck::bytes_of(&pm))],
                    grid,
                    (128, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();

                let ref_s = y_ref.as_slice::<u16>(b_cnt * m);
                let out_s = y_out.as_slice::<u16>(b_cnt * m);
                let mut max_abs = 0.0f32;
                let mut max_rel = 0.0f32;
                let mut sum_diff_sq = 0.0f64;
                let mut sum_ref_sq = 0.0f64;
                for (&a, &b) in ref_s.iter().zip(out_s.iter()) {
                    let fa = bf16_to_f32(a);
                    let fb = bf16_to_f32(b);
                    let d = (fa - fb).abs();
                    max_abs = max_abs.max(d);
                    max_rel = max_rel.max(d / fa.abs().max(1.0));
                    sum_diff_sq += (d as f64) * (d as f64);
                    sum_ref_sq += (fa as f64) * (fa as f64);
                }
                let rms_rel = (sum_diff_sq.sqrt() / (sum_ref_sq.sqrt() + 1e-12)) as f32;
                assert!(
                    max_rel < tol_rel && rms_rel < 2e-3,
                    "{label} (M={m}, N={n}, B={b_cnt}) max_rel={max_rel:.3e} rms_rel={rms_rel:.3e} max_abs={max_abs:.3e} (tol_rel={tol_rel:.3e})"
                );
            };

            check_bf16("q8_gemv_t1_32l1r", pso_t1_32l1r, 1, (m.div_ceil(4), 1, 1), 1e-3);
            check_bf16("q8_gemv_m2_1rq", pso_m2_1rq, 2, (m.div_ceil(16), 1, 1), 1e-3);
            for b_cnt in [2usize, 3, 4] {
                check_bf16("q8_gemv_m4_32l1r", pso_m4_32l1r, b_cnt, (m.div_ceil(4), 1, 1), 1e-3);
                check_bf16("q8_gemv_skinny_m4_r1", pso_sk4_r1, b_cnt, (m.div_ceil(16), 1, 1), 1e-2);
            }
            for b_cnt in [5usize, 6, 8] {
                check_bf16("q8_gemm_yt_m8_n8_wk4", pso_yt8_wk4, b_cnt, (m.div_ceil(8), b_cnt.div_ceil(8), 1), 1e-2);
            }
            for b_cnt in [9usize, 12, 16] {
                check_bf16("q8_gemm_yt_m16_n64", pso_yt16_n64, b_cnt, (m.div_ceil(64), b_cnt.div_ceil(16), 1), 1e-2);
            }

            // FP32 LM head skinny_m4_r1 parity for B=2..4
            for b_cnt in [2usize, 3, 4] {
                let pm = Q8GemvParams { m: m as u32, n: n as u32, b: b_cnt as u32, out_f32: 1 };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                MetalContext::dispatch_1d(
                    &enc,
                    pso_lm_sk4,
                    &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (l_out.raw(), 0)],
                    &[(4, bytemuck::bytes_of(&pm))],
                    (m.div_ceil(16), 1, 1),
                    (128, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                let r = l_ref.as_slice::<f32>(b_cnt * m);
                let o = l_out.as_slice::<f32>(b_cnt * m);
                let mut max_rel = 0.0f32;
                for (&a, &c) in r.iter().zip(o.iter()) {
                    max_rel = max_rel.max((a - c).abs() / a.abs().max(1.0));
                }
                assert!(
                    max_rel < 5e-3,
                    "q8_lm_head_skinny_m4_r1 (M={m}, N={n}, B={b_cnt}) max_rel={max_rel:.3e}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_q8_oxil_m1_to_m16_ab() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_t1 = ctx.pipeline("q8_gemv_t1").unwrap();
        let pso_t1_sk = ctx.pipeline("q8_gemv_t1_shortk").unwrap();
        let pso_t1_32l1r = ctx.pipeline("q8_gemv_t1_32l1r").unwrap();
        let pso_m4_32l1r = ctx.pipeline("q8_gemv_m4_32l1r").unwrap();
        let pso_m2_1rq = ctx.pipeline("q8_gemv_m2_1rq").unwrap();
        let pso_sk4_r1 = ctx.pipeline("q8_gemv_skinny_m4_r1").unwrap();
        let pso_sb16 = ctx.pipeline("q8_gemv_smallb_16").unwrap();
        let pso_yt8_wk4 = ctx.pipeline("q8_gemm_yt_m8_n8_wk4").unwrap();
        let pso_yt16_n64 = ctx.pipeline("q8_gemm_yt_m16_n64").unwrap();
        let pso_prefill = ctx.pipeline("q8_gemm_prefill").unwrap();
        let pso_lm_batch = ctx.pipeline("q8_lm_head_batch").unwrap();
        let pso_lm_sk4 = ctx.pipeline("q8_lm_head_skinny_m4_r1").unwrap();

        let max_m = 12288usize;
        let max_n = 8192usize;
        let max_b = 16usize;
        let x_buf = MtlBuffer::from_slice(&ctx.device, &vec![0x3C00u16; max_b * max_n]).unwrap();
        let q_buf = MtlBuffer::from_slice(&ctx.device, &vec![130u8; max_m * max_n]).unwrap();
        let s_buf = MtlBuffer::from_slice(&ctx.device, &vec![0x2E66u16; max_m * (max_n / 128)]).unwrap();
        let y_buf = MtlBuffer::alloc(&ctx.device, max_b * max_m * 2).unwrap();

        let measure = |pso: &ProtocolObject<dyn MTLComputePipelineState>,
                       m: usize,
                       n: usize,
                       b: usize,
                       grid: (usize, usize, usize),
                       tg: (usize, usize, usize),
                       reps: usize| -> f64 {
            let p = Q8GemvParams { m: m as u32, n: n as u32, b: b as u32, out_f32: 0 };
            let mut samples = Vec::with_capacity(11);
            {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                for _ in 0..4 {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso,
                        &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_buf.raw(), 0)],
                        &[(4, bytemuck::bytes_of(&p))],
                        grid,
                        tg,
                    );
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
            }
            for _ in 0..11 {
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                for _ in 0..reps {
                    MetalContext::dispatch_2d(
                        &enc,
                        pso,
                        &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_buf.raw(), 0)],
                        &[(4, bytemuck::bytes_of(&p))],
                        grid,
                        tg,
                    );
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                samples.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e6 / (reps as f64));
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            samples[samples.len() / 2]
        };

        let shapes: &[(usize, usize, &str)] = &[
            (256, 8192, "hc.down"),
            (8192, 256, "hc.up"),
            (1024, 2048, "sh_gu"),
            (2048, 512, "sh_dn"),
            (2048, 2048, "2048x2048"),
            (4096, 2048, "4096x2048"),
            (6144, 2048, "6144x2048"),
            (8192, 2048, "8192x2048"),
            (9216, 2048, "qsa.qkv"),
            (12288, 2048, "gdn.qkvz"),
            (2048, 4096, "attn.o"),
            (2048, 6144, "2048x6144"),
        ];

        for &b in &[1usize, 2, 3, 4, 6, 8, 12, 16] {
            eprintln!("\n=== SHIPPED Q8 A/B T={b} (M1 Pro GPU timestamps, us/dispatch) ===");
            eprintln!("{:<11} {:>10} | {:>9} {:>9} | {:>12} {:>7}", "Shape", "Name", "Old_us", "New_us", "New_Kernel", "Speedup");
            for &(m, n, name) in shapes {
                let reps = if m * n <= 4_194_304 { 24 } else { 10 };
                let old_us = if b == 1 {
                    if n <= 2048 {
                        measure(pso_t1_sk, m, n, 1, (m.div_ceil(8), 1, 1), (32, 1, 1), reps)
                    } else {
                        measure(pso_t1, m, n, 1, (m.div_ceil(8), 1, 1), (128, 1, 1), reps)
                    }
                } else if b <= MAX_VERIFY_LEN {
                    measure(pso_sb16, m, n, b, (m.div_ceil(16), 1, 1), (64, 1, 1), reps)
                } else {
                    measure(pso_prefill, m, n, b, (m.div_ceil(64), b.div_ceil(32), 1), (128, 1, 1), reps)
                };
                let (new_name, new_us) = if b == 1 {
                    if m <= 512 && n >= 2048 {
                        ("t1_32l1r", measure(pso_t1_32l1r, m, n, 1, (m.div_ceil(4), 1, 1), (128, 1, 1), reps))
                    } else {
                        ("unchanged", old_us)
                    }
                } else if (2..=4).contains(&b) && m <= 512 && n >= 2048 {
                    ("m4_32l1r", measure(pso_m4_32l1r, m, n, b, (m.div_ceil(4), 1, 1), (128, 1, 1), reps))
                } else if b == 2 && (n & 255) == 0 {
                    ("m2_1rq", measure(pso_m2_1rq, m, n, b, (m.div_ceil(16), 1, 1), (128, 1, 1), reps))
                } else if (3..=4).contains(&b) && (n & 255) == 0 {
                    ("sk4_r1", measure(pso_sk4_r1, m, n, b, (m.div_ceil(16), 1, 1), (128, 1, 1), reps))
                } else if b <= MAX_VERIFY_LEN && m <= 512 && n >= 2048 {
                    ("yt8_wk4", measure(pso_yt8_wk4, m, n, b, (m.div_ceil(8), b.div_ceil(8), 1), (128, 1, 1), reps))
                } else if b <= MAX_VERIFY_LEN {
                    ("unchanged", old_us)
                } else {
                    ("yt16_n64", measure(pso_yt16_n64, m, n, b, (m.div_ceil(64), b.div_ceil(16), 1), (128, 1, 1), reps))
                };
                eprintln!(
                    "{:>5}x{:<5} {:>10} | {:>8.1}u {:>8.1}u | {:>12} {:>6.2}x",
                    m, n, name, old_us, new_us, new_name, old_us / new_us
                );
            }
        }

        // LM Head [248320, 2048] B=2,3,4
        let lm_m = 248320usize;
        let lm_n = 2048usize;
        let lm_x = MtlBuffer::from_slice(&ctx.device, &vec![0x3C00u16; 4 * lm_n]).unwrap();
        let lm_q = MtlBuffer::alloc(&ctx.device, lm_m * lm_n).unwrap();
        let lm_s = MtlBuffer::alloc(&ctx.device, lm_m * (lm_n / 128) * 2).unwrap();
        let lm_y = MtlBuffer::alloc(&ctx.device, 4 * lm_m * 4).unwrap();
        eprintln!("\n=== SHIPPED LM Head [248320, 2048] Q8 B=2..4 A/B ===");
        for &b in &[2usize, 3, 4] {
            let p = Q8GemvParams { m: lm_m as u32, n: lm_n as u32, b: b as u32, out_f32: 1 };
            let run_lm = |pso: &ProtocolObject<dyn MTLComputePipelineState>, gx: usize| -> f64 {
                let mut ts = Vec::with_capacity(9);
                for it in 0..11 {
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_serial_encoder(&cb);
                    MetalContext::dispatch_1d(
                        &enc,
                        pso,
                        &[(lm_x.raw(), 0), (lm_q.raw(), 0), (lm_s.raw(), 0), (lm_y.raw(), 0)],
                        &[(4, bytemuck::bytes_of(&p))],
                        (gx, 1, 1),
                        (128, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    if it >= 2 {
                        ts.push((cb.GPUEndTime() - cb.GPUStartTime()) * 1e6);
                    }
                }
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                ts[ts.len() / 2]
            };
            let t_old = run_lm(pso_lm_batch, lm_m.div_ceil(32));
            let t_new = run_lm(pso_lm_sk4, lm_m.div_ceil(16));
            eprintln!("B={b} | old={t_old:7.1}u  new(lm_sk4_r1)={t_new:7.1}u  speedup={:.2}x", t_old / t_new);
        }
    }

    #[test]
    fn q8_hybrid_gpu_ane_prefill_parity() {
        // 1. Verify fixed compile-limit-safe bucket gating and 64-row split alignment.
        assert!(PupAnePrefill::is_bucket(256));
        assert!(PupAnePrefill::is_bucket(512));
        assert!(PupAnePrefill::is_bucket(1024));
        assert!(!PupAnePrefill::is_bucket(1));
        assert!(!PupAnePrefill::is_bucket(8));
        assert!(!PupAnePrefill::is_bucket(128));
        assert!(!PupAnePrefill::is_bucket(513));

        let Some(mut ctx) = test_metal_ctx() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");
        let pso_prefill = ctx.pipeline("q8_gemm_prefill").unwrap();

        let b = 64usize;
        let k = 256usize;
        let m_full = 384usize;
        let gpu_rows = 256usize;
        let ane_rows = m_full - gpu_rows; // 128
        let n_groups = k / 128;

        let mut seed = 0xA11E_BEEF_1234_5678u64;
        let mut x_host = vec![0u16; b * k];
        for v in &mut x_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.3);
        }
        let mut s_host = vec![0u16; m_full * n_groups];
        for sc in &mut s_host {
            *sc = f16::from_f32(0.002 + 0.006 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        let mut q_host = vec![0u8; m_full * k];
        for q in &mut q_host {
            *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
        }

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
        let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let y_gpu_full = MtlBuffer::alloc(&ctx.device, b * m_full * 2).unwrap();
        let y_hybrid = MtlBuffer::alloc(&ctx.device, b * m_full * 2).unwrap();
        // Sentinel fill to verify both GPU strided slice and ANE slice write every element.
        y_hybrid.as_mut_slice::<u16>(b * m_full).fill(0x7FC0);

        // Reference: 100% Metal `q8_gemm_prefill` (out_f32 = 0 -> contiguous stride M).
        {
            let p_full = Q8GemvParams {
                m: m_full as u32,
                n: k as u32,
                b: b as u32,
                out_f32: 0,
            };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_prefill,
                &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_gpu_full.raw(), 0)],
                &[(4, bytemuck::bytes_of(&p_full))],
                (m_full.div_ceil(64), b.div_ceil(32), 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }

        // Hybrid GPU (0..gpu_rows, strided y_stride=m_full) || ANE (gpu_rows..m_full).
        let mut pool = AneTilePool::new(rt);
        pool.prepare(&ctx.device, b, k, ane_rows, 1, 1).unwrap();
        assert!(pool.scratch_bytes() > 0);

        // Step 1: Prep X -> FP16 and dequant Q8 weight rows gpu_rows..m_full into IOSurfaces.
        {
            let cb_prep = ctx.new_command_buffer();
            let enc_prep = MetalContext::new_concurrent_encoder(&cb_prep);
            bridge.encode_bf16_to_fp16_tile(
                &enc_prep,
                &x_buf,
                0,
                pool.x_surfs()[0].mtl_buf(),
                b,
                k,
                0,
                k,
            );
            bridge
                .encode_dequant_q8_tile(
                    &enc_prep,
                    &q_buf,
                    0,
                    &s_buf,
                    0,
                    pool.w_surfs()[0].mtl_buf(),
                    m_full,
                    k,
                    gpu_rows,
                    0,
                    ane_rows,
                    k,
                )
                .unwrap();
            enc_prep.endEncoding();
            cb_prep.commit();
            cb_prep.waitUntilCompleted();
        }

        // Step 2: Commit strided GPU half asynchronously, run ANE half concurrently, then FIFO accum!
        let p_strided = Q8GemvParams {
            m: gpu_rows as u32,
            n: k as u32,
            b: b as u32,
            out_f32: m_full as u32,
        };
        let cb_gpu = ctx.new_command_buffer();
        let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
        MetalContext::dispatch_2d(
            &enc_gpu,
            pso_prefill,
            &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_hybrid.raw(), 0)],
            &[(4, bytemuck::bytes_of(&p_strided))],
            (gpu_rows.div_ceil(64), b.div_ceil(32), 1),
            (128, 1, 1),
        );
        enc_gpu.endEncoding();
        cb_gpu.commit();

        pool.eval_tiles(1).unwrap();

        let cb_post = ctx.new_command_buffer();
        let enc_post = MetalContext::new_serial_encoder(&cb_post);
        bridge.encode_accum_fp16_to_bf16(
            &enc_post,
            pool.y_surfs()[0].mtl_buf(),
            &y_hybrid,
            0,
            b,
            m_full,
            gpu_rows,
            ane_rows,
            ane_rows,
            false,
        );
        enc_post.endEncoding();
        cb_post.commit();
        cb_post.waitUntilCompleted();

        let ref_slice = y_gpu_full.as_slice::<u16>(b * m_full);
        let got_slice = y_hybrid.as_slice::<u16>(b * m_full);
        let mut gpu_exact_mismatches = 0usize;
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        let mut max_abs_ane = 0.0f32;
        for row in 0..b {
            for col in 0..m_full {
                let idx = row * m_full + col;
                if col < gpu_rows {
                    // Strided GPU half must be 0-ULP bit-identical to full GPU!
                    if got_slice[idx] != ref_slice[idx] {
                        gpu_exact_mismatches += 1;
                    }
                } else {
                    let r = bf16_to_f32(ref_slice[idx]);
                    let g = bf16_to_f32(got_slice[idx]);
                    let d = (g - r).abs();
                    max_abs_ane = max_abs_ane.max(d);
                    sum_sq_err += (d as f64) * (d as f64);
                    sum_sq_ref += (r as f64) * (r as f64);
                }
            }
        }
        assert_eq!(
            gpu_exact_mismatches, 0,
            "Strided GPU half must be 0-ULP bit-identical to full q8_gemm_prefill"
        );
        let rel_rmse = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
        assert!(
            rel_rmse < 2e-3 && max_abs_ane < 2e-2,
            "ANE half parity failed: rel_rmse={rel_rmse}, max_abs_ane={max_abs_ane}"
        );

        pool.release_scratch();
        assert_eq!(pool.scratch_bytes(), 0);

        // 3. Verify `AneDoubleBufPool` (`PEWTER_ANE_SEQLOCK=1`) ping-pong slots 0 & 1 match
        //    the standard `AneTilePool` hybrid path with exact 0-ULP bit identity!
        let mut db_pool = AneDoubleBufPool::new(rt);
        let y_seqlock = MtlBuffer::alloc(&ctx.device, b * m_full * 2).unwrap();
        for iter in 0..2usize {
            y_seqlock.as_mut_slice::<u16>(b * m_full).fill(0x7FC0);
            let (slot, pref) = db_pool
                .prepare_next_slot(&ctx.device, b, k, ane_rows, 1, 1)
                .unwrap();
            assert_eq!(slot, iter & 1);
            {
                let cb_prep = ctx.new_command_buffer();
                let enc_prep = MetalContext::new_concurrent_encoder(&cb_prep);
                bridge.encode_bf16_to_fp16_tile(
                    &enc_prep,
                    &x_buf,
                    0,
                    pref.x_surfs()[0].mtl_buf(),
                    b,
                    k,
                    0,
                    k,
                );
                bridge
                    .encode_dequant_q8_tile(
                        &enc_prep,
                        &q_buf,
                        0,
                        &s_buf,
                        0,
                        pref.w_surfs()[0].mtl_buf(),
                        m_full,
                        k,
                        gpu_rows,
                        0,
                        ane_rows,
                        k,
                    )
                    .unwrap();
                enc_prep.endEncoding();
                cb_prep.commit();
                cb_prep.waitUntilCompleted();
            }

            let target_frame = db_pool.submit_eval_async(slot, 1);
            let cb_gpu = ctx.new_command_buffer();
            let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
            MetalContext::dispatch_2d(
                &enc_gpu,
                pso_prefill,
                &[
                    (x_buf.raw(), 0),
                    (q_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (y_seqlock.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p_strided))],
                (gpu_rows.div_ceil(64), b.div_ceil(32), 1),
                (128, 1, 1),
            );
            enc_gpu.endEncoding();
            cb_gpu.commit();

            let snap = db_pool.wait_eval(target_frame).unwrap();
            assert_eq!(snap.error_code, 0);
            assert_eq!(snap.active_surface_slot, slot as u32);
            assert!(snap.eval_us > 0);

            let cb_post = ctx.new_command_buffer();
            let enc_post = MetalContext::new_serial_encoder(&cb_post);
            bridge.encode_accum_fp16_to_bf16(
                &enc_post,
                db_pool.slot(slot).y_surfs()[0].mtl_buf(),
                &y_seqlock,
                0,
                b,
                m_full,
                gpu_rows,
                ane_rows,
                ane_rows,
                false,
            );
            enc_post.endEncoding();
            cb_post.commit();
            cb_post.waitUntilCompleted();

            let seq_slice = y_seqlock.as_slice::<u16>(b * m_full);
            assert_eq!(
                seq_slice, got_slice,
                "AneDoubleBufPool seqlock slot {slot} must be 0-ULP bit-identical to standard PupAnePrefill!"
            );
        }
        db_pool.reclaim();
        assert_eq!(db_pool.scratch_bytes(), 0);
    }

    #[test]
    fn qsa_short_followup_prefill_vs_decode_gqa8_parity() {
        // 1. Verify routing policy (`jundot/omlx` PR #7133) + HorizonKV cold-spill guard.
        assert!(qsa_use_split_kv_decode(false, 1, 0, 4096, 4096));
        assert!(qsa_use_split_kv_decode(false, 8, 128, 4096, 131072));
        assert!(!qsa_use_split_kv_decode(true, 1, 512, 4096, 4096));
        assert!(!qsa_use_split_kv_decode(true, 4, 255, 4096, 4096));
        assert!(qsa_use_split_kv_decode(true, 2, 256, 4096, 4096));
        assert!(qsa_use_split_kv_decode(true, 4, 512, 4096, 4096));
        assert!(qsa_use_split_kv_decode(true, 9, 256, 4096, 4096));
        assert!(qsa_use_split_kv_decode(true, 16, 512, 4096, 4096));
        assert!(!qsa_use_split_kv_decode(true, 17, 512, 4096, 4096));
        // Bounded-GPU HorizonKV cold-spill (`gpu_cap < max_seq`) must NOT take the short-prefill split path.
        assert!(!qsa_use_split_kv_decode(true, 4, 512, 4096, 131072));
        assert!(!qsa_use_split_kv_decode(true, 12, 512, 4096, 131072));

        // 2. GPU parity comparing `qsa_tq4_attn_prefill` vs Split-KV `qsa_tq4_attn_decode_gqa8` (+ `p2`).
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_pre = ctx.pipeline("qsa_tq4_attn_prefill").unwrap();
        let pso_gqa8 = ctx.pipeline("qsa_tq4_attn_decode_gqa8").unwrap();
        let pso_p2 = ctx.pipeline("qsa_tq4_attn_decode_p2").unwrap();

        let k_cap = 3072usize;
        let max_t = 12usize;
        let max_splits = 4usize;
        let k_sel = QSA_K_SEL;

        let mut seed = 0x7133_CAFE_BABE_1234u64;
        let mut q_host = vec![0u16; 16 * max_t * 256];
        for v in &mut q_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }
        let mut gate_host = vec![0u16; max_t * 4096];
        for v in &mut gate_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.1);
        }
        let mut kc_host = vec![0u8; 2 * k_cap * 128];
        let mut vc_host = vec![0u8; 2 * k_cap * 128];
        for b in &mut kc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        for b in &mut vc_host {
            *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        let mut ks_host = vec![0u16; 2 * k_cap * 4];
        let mut vs_host = vec![0u16; 2 * k_cap * 4];
        for s in &mut ks_host {
            *s = f16::from_f32(0.05 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        for s in &mut vs_host {
            *s = f16::from_f32(0.05 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let gate_buf = MtlBuffer::from_slice(&ctx.device, &gate_host).unwrap();
        let kc_buf = MtlBuffer::from_slice(&ctx.device, &kc_host).unwrap();
        let ks_buf = MtlBuffer::from_slice(&ctx.device, &ks_host).unwrap();
        let vc_buf = MtlBuffer::from_slice(&ctx.device, &vc_host).unwrap();
        let vs_buf = MtlBuffer::from_slice(&ctx.device, &vs_host).unwrap();
        let sel_buf = MtlBuffer::alloc(&ctx.device, max_t * k_sel * 4).unwrap();
        let out_pre = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let out_dec = MtlBuffer::alloc(&ctx.device, max_t * 4096 * 2).unwrap();
        let part_o = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 256 * 4).unwrap();
        let part_m = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 4).unwrap();
        let part_l = MtlBuffer::alloc(&ctx.device, 16 * max_t * max_splits * 4).unwrap();

        // Cover T=4, pos0=512 (dense, splits=4 & splits=1), T=12, pos0=512 (dense, splits=2),
        // plus sparse causal cases at pos0=2401 (non-4-aligned tail + sparse block list).
        let cases: &[(usize, usize, u32, u32)] = &[
            (4, 512, 4, 0),
            (4, 512, 1, 0),
            (4, 513, 4, 0),
            (12, 512, 2, 0),
            (4, 2401, 4, 1),
            (12, 2401, 2, 1),
        ];

        for &(t_len, pos0, splits, has_sparse) in cases {
            if has_sparse != 0 {
                let sel = sel_buf.as_mut_slice::<i32>(t_len * k_sel);
                for qi in 0..t_len {
                    let complete_blks = (pos0 + qi + 1) / 4;
                    for bi in 0..k_sel {
                        // Mix valid causal blocks and one out-of-range block to verify causal mask parity.
                        let blk = if bi + 1 == k_sel {
                            (complete_blks + 3) as i32
                        } else {
                            ((bi * 17 + qi * 3) % complete_blks) as i32
                        };
                        sel[qi * k_sel + bi] = blk;
                    }
                }
            }

            let p_pre = QsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: k_cap as u32,
                k_sel: k_sel as i32,
                past_len: pos0 as i32,
                splits: 1,
                has_sparse,
                has_gate: 1,
                scale: QSA_ATTN_SCALE,
            };
            let p_dec = QsaTq4AttnParams {
                splits,
                ..p_pre
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_pre,
                &[
                    (q_buf.raw(), 0),
                    (kc_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vc_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (sel_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_pre.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&p_pre))],
                (1, 2, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_gqa8,
                &[
                    (q_buf.raw(), 0),
                    (kc_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vc_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (sel_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_dec.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&p_dec))],
                (1, 2, t_len * (splits as usize)),
                (32, 4, 1),
            );
            if splits > 1 {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_p2,
                    &[
                        (part_o.raw(), 0),
                        (part_m.raw(), 0),
                        (part_l.raw(), 0),
                        (gate_buf.raw(), 0),
                        (out_dec.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&p_dec))],
                    (1, 16, t_len),
                    (32, 4, 1),
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let r = out_pre.as_slice::<u16>(t_len * 4096);
            let o = out_dec.as_slice::<u16>(t_len * 4096);
            let mut max_diff = 0.0f32;
            for (&a, &b) in r.iter().zip(o.iter()) {
                max_diff = max_diff.max((bf16_to_f32(a) - bf16_to_f32(b)).abs());
            }
            assert!(
                max_diff < 2e-3,
                "QSA prefill vs decode_gqa8 mismatch (T={t_len}, pos0={pos0}, splits={splits}, sparse={has_sparse}): max_diff={max_diff:.3e}"
            );
        }
    }

    #[test]
    fn bf16_gemv_smalln_1sg_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref_bf16 = ctx.pipeline("bf16_gemv_small").unwrap();
        let pso_ref_f32 = ctx.pipeline("bf16_gemv_small_f32").unwrap();
        let pso_new_bf16 = ctx.pipeline("bf16_gemv_smalln_1sg").unwrap();
        let pso_new_f32 = ctx.pipeline("bf16_gemv_smalln_1sg_f32").unwrap();

        let max_m = 640usize;
        let max_n = 2048usize;
        let max_b = 16usize;
        let mut seed = 0x0286_BF16_1234_5678u64;
        let mut x_host = vec![0u16; max_b * max_n];
        for v in &mut x_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.6);
        }
        let mut w_host = vec![0u16; max_m * max_n];
        for v in &mut w_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
        let w_buf = MtlBuffer::from_slice(&ctx.device, &w_host).unwrap();
        let y_ref_bf16 = MtlBuffer::alloc(&ctx.device, max_b * max_m * 2).unwrap();
        let y_new_bf16 = MtlBuffer::alloc(&ctx.device, max_b * max_m * 2).unwrap();
        let y_ref_f32 = MtlBuffer::alloc(&ctx.device, max_b * max_m * 4).unwrap();
        let y_new_f32 = MtlBuffer::alloc(&ctx.device, max_b * max_m * 4).unwrap();

        let cases: &[(usize, usize, usize, usize)] = &[
            (64, 2048, 2, 1),   // GDN ab
            (64, 2048, 8, 1),
            (64, 2048, 16, 1),
            (256, 2048, 2, 4),  // MoE router
            (256, 2048, 3, 4),
            (256, 2048, 5, 4),
            (256, 2048, 8, 4),
            (256, 2048, 13, 4),
            (256, 2048, 16, 4),
            (1, 2048, 7, 1),    // MoE shared_gate
            (640, 2048, 10, 4), // QSA idx_qk
            (13, 300, 3, 4),    // unaligned N tail
            (13, 300, 3, 1),
        ];

        for &(m, n, b, tile_b) in cases {
            let p_ref = Bf16MatmulParams { m: m as u32, n: n as u32, b: b as u32, pad: 0 };
            let p_new = Bf16MatmulParams { m: m as u32, n: n as u32, b: b as u32, pad: tile_b as u32 };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_ref_bf16,
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_ref_bf16.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_ref))],
                (m.div_ceil(4), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_new_bf16,
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_new_bf16.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_new))],
                (m, b.div_ceil(tile_b), 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_ref_f32,
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_ref_f32.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_ref))],
                (m.div_ceil(4), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_new_f32,
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_new_f32.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p_new))],
                (m, b.div_ceil(tile_b), 1),
                (32, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let r_bf = y_ref_bf16.as_slice::<u16>(b * m);
            let o_bf = y_new_bf16.as_slice::<u16>(b * m);
            let mut max_bf = 0.0f32;
            for (&a, &c) in r_bf.iter().zip(o_bf.iter()) {
                max_bf = max_bf.max((bf16_to_f32(a) - bf16_to_f32(c)).abs());
            }
            assert!(
                max_bf <= 1e-2,
                "bf16_gemv_smalln_1sg (M={m}, N={n}, B={b}, tile_b={tile_b}) max_bf={max_bf:.3e}"
            );

            let r_f = y_ref_f32.as_slice::<f32>(b * m);
            let o_f = y_new_f32.as_slice::<f32>(b * m);
            let mut max_f = 0.0f32;
            for (&a, &c) in r_f.iter().zip(o_f.iter()) {
                max_f = max_f.max((a - c).abs());
            }
            assert!(
                max_f < 1e-4,
                "bf16_gemv_smalln_1sg_f32 (M={m}, N={n}, B={b}, tile_b={tile_b}) max_f={max_f:.3e}"
            );
        }
    }

    #[test]
    fn q8_gemv_1sg_smallb_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("q8_gemv_smallb_16").unwrap();
        let pso_new = ctx.pipeline("q8_gemv_1sg_smallb").unwrap();

        let max_m = 2048usize;
        let max_n = 2048usize;
        let max_b = 10usize;
        let mut seed = 0x0286_9801_5678_9ABCu64;
        let mut x_host = vec![0u16; max_b * max_n];
        for v in &mut x_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.25);
        }
        let mut q_host = vec![0u8; max_m * max_n];
        for q in &mut q_host {
            *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
        }
        let mut s_host = vec![0u16; max_m * (max_n / 128)];
        for sc in &mut s_host {
            *sc = f16::from_f32(0.001 + 0.004 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
        let y_ref = MtlBuffer::alloc(&ctx.device, max_b * max_m * 2).unwrap();
        let y_new = MtlBuffer::alloc(&ctx.device, max_b * max_m * 2).unwrap();

        let shapes: &[(usize, usize)] = &[
            (256, 2048),
            (1024, 2048),
            (2048, 512),
            (259, 128), // non-multiple-of-8 M + single 128-group N
        ];
        for &(m, n) in shapes {
            for &b in &[2usize, 3, 4, 5, 6, 7, 8, 10] {
                let p = Q8GemvParams { m: m as u32, n: n as u32, b: b as u32, out_f32: 0 };
                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                MetalContext::dispatch_1d(
                    &enc,
                    pso_ref,
                    &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_ref.raw(), 0)],
                    &[(4, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_new,
                    &[(x_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y_new.raw(), 0)],
                    &[(4, bytemuck::bytes_of(&p))],
                    (m.div_ceil(8), 1, 1),
                    (32, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();

                let r = y_ref.as_slice::<u16>(b * m);
                let o = y_new.as_slice::<u16>(b * m);
                let mut max_diff = 0.0f32;
                for (&a, &c) in r.iter().zip(o.iter()) {
                    max_diff = max_diff.max((bf16_to_f32(a) - bf16_to_f32(c)).abs());
                }
                assert!(
                    max_diff < 1e-3,
                    "q8_gemv_1sg_smallb vs smallb_16 (M={m}, N={n}, B={b}) max_diff={max_diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn rmsnorm_h2048_single_pass_parity() {
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct RmsNormParams {
            t: u32,
            group_dim: u32,
            num_groups: u32,
            share_w: u32,
            eps: f32,
        }

        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_f32 = ctx.pipeline("rmsnorm_f32w").unwrap();
        let pso_bf16 = ctx.pipeline("rmsnorm_bf16w").unwrap();

        let cases: &[(usize, usize, usize, u32)] = &[
            (4, 2048, 1, 0), // H == 2048 single-pass fast path (single group)
            (3, 2048, 4, 0), // H == 2048 single-pass fast path (4-stream HC, distinct weights)
            (3, 2048, 4, 1), // H == 2048 single-pass fast path (4-stream HC, shared weights)
            (2, 1024, 1, 0), // generic path regression check
        ];

        let mut seed = 0x0664_2048_ABCD_EF01u64;
        for &(t, dim, ng, share_w) in cases {
            let total_rows = t * ng;
            let n_elems = total_rows * dim;
            let w_elems = if share_w != 0 { dim } else { ng * dim };

            let mut x_host = vec![0u16; n_elems];
            for v in &mut x_host {
                *v = f32_to_bf16_rne(lcg_next(&mut seed) * 2.5);
            }
            let mut wf_host = vec![0.0f32; w_elems];
            let mut wb_host = vec![0u16; w_elems];
            for i in 0..w_elems {
                let v = 0.5 + lcg_next(&mut seed) * 1.5;
                wf_host[i] = v;
                wb_host[i] = f32_to_bf16_rne(v);
            }

            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
            let x_inplace = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
            let wf_buf = MtlBuffer::from_slice(&ctx.device, &wf_host).unwrap();
            let wb_buf = MtlBuffer::from_slice(&ctx.device, &wb_host).unwrap();
            let out_f32 = MtlBuffer::alloc(&ctx.device, n_elems * 2).unwrap();
            let out_bf16 = MtlBuffer::alloc(&ctx.device, n_elems * 2).unwrap();

            let p = RmsNormParams {
                t: t as u32,
                group_dim: dim as u32,
                num_groups: ng as u32,
                share_w,
                eps: NORM_EPS,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_f32,
                &[(x_buf.raw(), 0), (wf_buf.raw(), 0), (out_f32.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (total_rows, 1, 1),
                (256, 1, 1),
            );
            // Also verify in-place (`out == x`) safety on the single-pass register-resident path.
            MetalContext::dispatch_1d(
                &enc,
                pso_f32,
                &[(x_inplace.raw(), 0), (wf_buf.raw(), 0), (x_inplace.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (total_rows, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_bf16,
                &[(x_buf.raw(), 0), (wb_buf.raw(), 0), (out_bf16.raw(), 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (total_rows, 1, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let got_f32 = out_f32.as_slice::<u16>(n_elems);
            let got_inplace = x_inplace.as_slice::<u16>(n_elems);
            let got_bf16 = out_bf16.as_slice::<u16>(n_elems);
            assert_eq!(
                got_f32, got_inplace,
                "rmsnorm_f32w in-place must be 0-ULP bit-identical (dim={dim}, ng={ng}, share_w={share_w})"
            );

            // Exact CPU reference matching the 256-lane FMA + 8-SG reduction order.
            let mut max_ulp_f32 = 0u32;
            let mut max_ulp_bf16 = 0u32;
            for row in 0..total_rows {
                let g = row % ng;
                let x_base = row * dim;
                let w_base = if share_w != 0 { 0 } else { g * dim };
                let mut sg_ss = [0.0f32; 8];
                for sg in 0..8usize {
                    let mut s = 0.0f32;
                    for lane in 0..32usize {
                        let tid = sg * 32 + lane;
                        let mut acc = 0.0f32;
                        let mut c = tid;
                        while c < dim {
                            let v = bf16_to_f32(x_host[x_base + c]);
                            acc = v.mul_add(v, acc);
                            c += 256;
                        }
                        s += acc;
                    }
                    sg_ss[sg] = s;
                }
                let tot_ss: f32 = sg_ss.iter().copied().sum();
                let inv_rms = 1.0f32 / (tot_ss / (dim as f32) + NORM_EPS).sqrt();
                for c in 0..dim {
                    let v = bf16_to_f32(x_host[x_base + c]);
                    let ref_f = f32_to_bf16_rne((v * inv_rms) * wf_host[w_base + c]);
                    let ref_b = f32_to_bf16_rne((v * inv_rms) * bf16_to_f32(wb_host[w_base + c]));
                    max_ulp_f32 = max_ulp_f32.max((got_f32[x_base + c] as i32 - ref_f as i32).unsigned_abs());
                    max_ulp_bf16 = max_ulp_bf16.max((got_bf16[x_base + c] as i32 - ref_b as i32).unsigned_abs());
                }
            }
            assert!(
                max_ulp_f32 <= 1 && max_ulp_bf16 <= 1,
                "rmsnorm parity failed (dim={dim}, ng={ng}, share_w={share_w}): max_ulp_f32={max_ulp_f32}, max_ulp_bf16={max_ulp_bf16}"
            );
        }
    }

    #[test]
    fn qsa_indexer_topk_sampled_floor_exact_parity() {
        use std::collections::BTreeSet;

        // Verify default >= 64K (`n_blks >= 16384`) gating helper.
        assert!(!qsa_indexer_use_sampled_floor(8192, 512));
        assert!(!qsa_indexer_use_sampled_floor(16383, 512));
        assert!(qsa_indexer_use_sampled_floor(16384, 512));
        assert!(qsa_indexer_use_sampled_floor(32768, 512));
        assert!(!qsa_indexer_use_sampled_floor(16384, 0));
        assert!(!qsa_indexer_use_sampled_floor(16384, 4096));

        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("qsa_indexer_score_topk").unwrap();
        let pso_sf = ctx.pipeline("qsa_indexer_score_topk_sampled_floor").unwrap();

        let k_sel = QSA_K_SEL; // 512
        let mut seed = 0x7134_6400_ABCD_EF01u64;

        // Test both 64K exact multiple-of-4 (`16384`) and unaligned tail (`20003`) across 6
        // distributions: normal, threshold-tied, massive-tied (fallback), masked, heavily-masked,
        // and tightly clustered spikes.
        for &(n_blks, pos0_override) in &[(16384usize, None), (20003usize, None), (16384usize, Some(1199i32))] {
            let t = 6usize;
            let mut scores = vec![0.0f32; t * n_blks];
            let sentinel = f32::from_bits(0xFF7F_FFFF);

            // Row 0: Normal / smooth random non-negative scores (fast SRAM path).
            for j in 0..n_blks {
                let r0 = lcg_next(&mut seed);
                let r1 = lcg_next(&mut seed);
                let r2 = lcg_next(&mut seed);
                scores[j] = ((r0 + r1 + r2) * 1.5 + 5.0).max(0.0);
            }

            // Row 1: Heavy ties right across the 512th threshold (exercises SRAM tie-break radix!).
            let r1_off = n_blks;
            for j in 0..n_blks {
                scores[r1_off + j] = 1.0 + (j % 17) as f32 * 0.01;
            }
            for j in (100..n_blks).step_by(79).take(200) {
                scores[r1_off + j] = 10.0;
            }
            for j in (50..n_blks).step_by(17).take(900) {
                if scores[r1_off + j] < 9.0 {
                    scores[r1_off + j] = 5.0;
                }
            }

            // Row 2: Massive ties (> 3,072 equal values -> exercises clean full-scan fallback!).
            let r2_off = 2 * n_blks;
            for j in 0..n_blks {
                scores[r2_off + j] = 2.5;
            }
            for j in (0..n_blks).step_by(120).take(100) {
                scores[r2_off + j] = 7.5;
            }

            // Row 3: Masked + NaN / +Inf / -Inf / -FLT_MAX / negative / +0.0f poison.
            let r3_off = 3 * n_blks;
            for j in 0..n_blks {
                scores[r3_off + j] = sentinel;
            }
            for j in 0..900usize {
                scores[r3_off + j] = if j % 9 == 0 {
                    0.0 // +0.0f valid score must outrank sentinels/NaNs/negatives
                } else {
                    (lcg_next(&mut seed) * 0.5 + 0.5) * 4.0 + 0.01
                };
            }
            scores[r3_off + 901] = f32::NAN;
            scores[r3_off + 902] = f32::INFINITY;
            scores[r3_off + 903] = f32::NEG_INFINITY;
            scores[r3_off + 904] = -0.001;
            scores[r3_off + 905] = -100.0;

            // Row 4: Clustered high-scoring blocks tightly packed in [10000..10600).
            let r4_off = 4 * n_blks;
            for j in 0..n_blks {
                scores[r4_off + j] = (lcg_next(&mut seed) * 0.5 + 0.5) * 0.25;
            }
            for j in 10000..10600usize {
                scores[r4_off + j] = 4.0 + (lcg_next(&mut seed) * 0.5 + 0.5) * 2.0;
            }

            // Row 5: Narrow clustered spike [100..612) of exact size 512 (adversarial sampling!).
            let r5_off = 5 * n_blks;
            for j in 0..n_blks {
                scores[r5_off + j] = 0.05 + (j as f32) * 1e-6;
            }
            for j in 100..612usize {
                scores[r5_off + j] = 20.0 + (lcg_next(&mut seed) * 0.5 + 0.5);
            }

            let sc_buf = MtlBuffer::from_slice(&ctx.device, &scores).unwrap();
            let sel_ref = MtlBuffer::alloc(&ctx.device, t * k_sel * 4).unwrap();
            let sel_sf = MtlBuffer::alloc(&ctx.device, t * k_sel * 4).unwrap();

            let p = QsaIdxScoreTopkParams {
                t: t as u32,
                n_blks: n_blks as u32,
                k_sel: k_sel as u32,
                pos0: pos0_override.unwrap_or((n_blks * 4) as i32),
                q_raw_stride: 640,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                pad: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_ref,
                &[(sc_buf.raw(), 0), (sel_ref.raw(), 0)],
                &[(2, bytemuck::bytes_of(&p))],
                (1, t, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_sf,
                &[(sc_buf.raw(), 0), (sel_sf.raw(), 0)],
                &[(2, bytemuck::bytes_of(&p))],
                (1, t, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let ref_all = sel_ref.as_slice::<i32>(t * k_sel);
            let sf_all = sel_sf.as_slice::<i32>(t * k_sel);
            for qi in 0..t {
                let r_row = &ref_all[qi * k_sel..(qi + 1) * k_sel];
                let s_row = &sf_all[qi * k_sel..(qi + 1) * k_sel];
                let r_set: BTreeSet<i32> = r_row.iter().copied().collect();
                let s_set: BTreeSet<i32> = s_row.iter().copied().collect();
                assert_eq!(
                    s_set, r_set,
                    "Top-512 index-set mismatch for n_blks={n_blks}, pos0={:?}, row={qi}",
                    pos0_override
                );
                assert_eq!(
                    s_row, r_row,
                    "Top-512 sorted array mismatch for n_blks={n_blks}, pos0={:?}, row={qi}",
                    pos0_override
                );
            }
        }
    }

    #[test]
    fn pup_moe_t1_32row_gpu_parity() {
        use crate::expert_cache::UNMAPPED_SLOT;
        use crate::format::EXPERT_STRIDE_BYTES;

        let Some(ctx) = test_metal_ctx() else {
            return;
        };

        let mut seed = 0x1221_7320_F00D_CAFEu64;
        let n_slots = 12usize;
        let mut experts_host = vec![0u8; n_slots * EXPERT_STRIDE_BYTES];
        for s in 0..n_slots {
            let base = s * EXPERT_STRIDE_BYTES;
            for b in &mut experts_host[base..base + 524_288] {
                *b = (((lcg_next(&mut seed) * 0.5 + 0.5) * 71.0) as u8).min(71);
            }
            for b in &mut experts_host[base + 524_288..base + 589_824] {
                *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            for chunk in experts_host[base + 589_824..base + 606_208].chunks_exact_mut(2) {
                let bits = f16::from_f32(0.02 + 0.08 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
            for b in &mut experts_host[base + 606_208..base + 868_352] {
                *b = (((lcg_next(&mut seed) * 0.5 + 0.5) * 71.0) as u8).min(71);
            }
            for b in &mut experts_host[base + 868_352..base + 901_120] {
                *b = ((lcg_next(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            for chunk in experts_host[base + 901_120..base + EXPERT_STRIDE_BYTES].chunks_exact_mut(2) {
                let bits = f16::from_f32(0.02 + 0.08 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
        }

        let mut lut_host = vec![0u16; 328 * 4];
        for v in &mut lut_host {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
        }
        let mut x_rot_host = vec![0u16; 2048];
        for v in &mut x_rot_host {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
        }
        let mut mid_rot_host = vec![0u16; 8 * 512];
        for v in &mut mid_rot_host {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
        }

        let experts_buf = MtlBuffer::from_slice(&ctx.device, &experts_host).unwrap();
        let lut_buf = MtlBuffer::from_slice(&ctx.device, &lut_host).unwrap();
        let x_rot_buf = MtlBuffer::from_slice(&ctx.device, &x_rot_host).unwrap();
        let mid_rot_buf = MtlBuffer::from_slice(&ctx.device, &mid_rot_host).unwrap();

        let pso_gu_ref = ctx.pipeline("pup_moe_gu_t1").unwrap();
        let pso_gu_32 = ctx.pipeline("pup_moe_gu_t1_32row").unwrap();
        let pso_dn_ref = ctx.pipeline("pup_moe_dn2d_t1").unwrap();
        let pso_dn_32 = ctx.pipeline("pup_moe_dn2d_t1_32row").unwrap();

        for &use_slot_map in &[0u32, 1u32] {
            let exp_ids_host: [u32; 8] = if use_slot_map == 0 {
                [0, 1, 2, 3, 4, 5, 6, 7]
            } else {
                [5, 29, 64, 91, 128, 177, 210, 251]
            };
            let mut sm_host = [UNMAPPED_SLOT; 256];
            if use_slot_map != 0 {
                // Leave k=3 (`91`) UNMAPPED to verify exact early-return parity on split passes!
                for (i, &e) in exp_ids_host.iter().enumerate() {
                    if i != 3 {
                        sm_host[e as usize] = (11 - i) as u32;
                    }
                }
            }
            let exp_ids_buf = MtlBuffer::from_slice(&ctx.device, &exp_ids_host).unwrap();
            let sm_buf = MtlBuffer::from_slice(&ctx.device, &sm_host).unwrap();

            let gu_ref_buf = MtlBuffer::from_slice(&ctx.device, &vec![0.0f32; 8 * 1024]).unwrap();
            let gu_32_buf = MtlBuffer::from_slice(&ctx.device, &vec![0.0f32; 8 * 1024]).unwrap();
            let dn_ref_buf = MtlBuffer::from_slice(&ctx.device, &vec![0.0f32; 8 * 2048]).unwrap();
            let dn_32_buf = MtlBuffer::from_slice(&ctx.device, &vec![0.0f32; 8 * 2048]).unwrap();

            let exec_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map,
                do_inject: 0,
                t: 1,
                apply_sgate_sigmoid: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_gu_ref,
                &[
                    (x_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (gu_ref_buf.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_gu_32,
                &[
                    (x_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (gu_32_buf.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (64, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_dn_ref,
                &[
                    (mid_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (dn_ref_buf.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_dn_32,
                &[
                    (mid_rot_buf.raw(), 0),
                    (exp_ids_buf.raw(), 0),
                    (experts_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (dn_32_buf.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let gu_max_diff = gu_ref_buf
                .as_slice::<f32>(8 * 1024)
                .iter()
                .zip(gu_32_buf.as_slice::<f32>(8 * 1024).iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dn_max_diff = dn_ref_buf
                .as_slice::<f32>(8 * 2048)
                .iter()
                .zip(dn_32_buf.as_slice::<f32>(8 * 2048).iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                gu_max_diff < 1e-4,
                "pup_moe_gu_t1_32row parity failed (use_slot_map={use_slot_map}): max_diff={gu_max_diff:.3e}"
            );
            assert!(
                dn_max_diff < 1e-4,
                "pup_moe_dn2d_t1_32row parity failed (use_slot_map={use_slot_map}): max_diff={dn_max_diff:.3e}"
            );
        }
    }

    #[test]
    fn bulk_copy_batched_8row_verification_early_stop_and_full_accept() {
        // 1. Default PupDecodeConfig is opt-in (false unless PEWTER_BULK_COPY=1).
        if std::env::var_os("PEWTER_BULK_COPY").is_none() {
            assert!(!PupDecodeConfig::default().bulk_copy);
        }

        // 2. Immediate mismatch at draft index 0 of 64 -> stops after ONE 8-row batch (8 rows, not 65!).
        let drafts64: Vec<u32> = (100..164).collect();
        let mut batches_called = 0usize;
        let (n_acc, next_tok, rows) = verify_bulk_batches_greedy(&drafts64, 8, |start, batch| {
            batches_called += 1;
            let mut out = vec![0u32; batch];
            for i in 0..batch {
                let r = start + i;
                out[i] = if r == 0 { 9999 } else { drafts64.get(r).copied().unwrap_or(777) };
            }
            Ok(out)
        })
        .unwrap();
        assert_eq!(batches_called, 1);
        assert_eq!(rows, 8);
        assert_eq!(n_acc, 0);
        assert_eq!(next_tok, 9999);

        // 3. Mid-chunk mismatch at draft index 12 of 128 -> stops after TWO 8-row batches (16 rows, not 129!).
        let drafts128: Vec<u32> = (1_000..1_128).collect();
        batches_called = 0;
        let (n_acc, next_tok, rows) = verify_bulk_batches_greedy(&drafts128, 8, |start, batch| {
            batches_called += 1;
            let mut out = vec![0u32; batch];
            for i in 0..batch {
                let r = start + i;
                out[i] = if r == 12 {
                    8888
                } else if r < drafts128.len() {
                    drafts128[r]
                } else {
                    7777
                };
            }
            Ok(out)
        })
        .unwrap();
        assert_eq!(batches_called, 2);
        assert_eq!(rows, 16);
        assert_eq!(n_acc, 12);
        assert_eq!(next_tok, 8888);

        // 4. Mismatch at final draft index 63 of 64 -> stops after 8th 8-row batch (64 rows, skips row 64!).
        batches_called = 0;
        let (n_acc, next_tok, rows) = verify_bulk_batches_greedy(&drafts64, 8, |start, batch| {
            batches_called += 1;
            let mut out = vec![0u32; batch];
            for i in 0..batch {
                let r = start + i;
                out[i] = if r == 63 { 5555 } else { drafts64.get(r).copied().unwrap_or(777) };
            }
            Ok(out)
        })
        .unwrap();
        assert_eq!(batches_called, 8);
        assert_eq!(rows, 64);
        assert_eq!(n_acc, 63);
        assert_eq!(next_tok, 5555);

        // 5. Full 64-draft accept -> evaluates 65 rows (8x8 + 1) and returns bonus token from row 64.
        batches_called = 0;
        let (n_acc, next_tok, rows) = verify_bulk_batches_greedy(&drafts64, 8, |start, batch| {
            batches_called += 1;
            let mut out = vec![0u32; batch];
            for i in 0..batch {
                let r = start + i;
                out[i] = drafts64.get(r).copied().unwrap_or(42_424);
            }
            Ok(out)
        })
        .unwrap();
        assert_eq!(batches_called, 9);
        assert_eq!(rows, 65);
        assert_eq!(n_acc, 64);
        assert_eq!(next_tok, 42_424);

        // 6. Full 128-draft accept -> evaluates 129 rows (16x8 + 1) and returns bonus token from row 128.
        batches_called = 0;
        let (n_acc, next_tok, rows) = verify_bulk_batches_greedy(&drafts128, 8, |start, batch| {
            batches_called += 1;
            let mut out = vec![0u32; batch];
            for i in 0..batch {
                let r = start + i;
                out[i] = drafts128.get(r).copied().unwrap_or(99_999);
            }
            Ok(out)
        })
        .unwrap();
        assert_eq!(batches_called, 17);
        assert_eq!(rows, 129);
        assert_eq!(n_acc, 128);
        assert_eq!(next_tok, 99_999);

        // 7. Stop-token early exit inside batch 2 (index 10 == EOS) stops without evaluating remaining batches.
        let eos_tok = drafts64[10];
        batches_called = 0;
        let (n_acc, next_tok, rows, stopped) = verify_bulk_batches_greedy_with_stop(
            &drafts64,
            8,
            64,
            |t| t == eos_tok,
            |start, batch| {
                batches_called += 1;
                Ok((start..start + batch)
                    .map(|r| drafts64.get(r).copied().unwrap_or(777))
                    .collect())
            },
        )
        .unwrap();
        assert!(stopped);
        assert_eq!(batches_called, 2);
        assert_eq!(rows, 16);
        assert_eq!(n_acc, 11);
        assert_eq!(next_tok, eos_tok);
    }

    #[test]
    fn bulk_copy_propose_continuation_and_state_snapshot_roundtrip() {
        // 1. Continuation extraction from both in-context history and GlobalSamCache.
        let copy_fp = crate::dflash::CopyOnlyFastPath::new();
        let mut fed: Vec<u32> = (50_000..50_040).collect();
        let pat: Vec<u32> = vec![10, 11, 12, 13, 14, 15];
        let span: Vec<u32> = (2_000..2_140).collect(); // 140 tokens
        fed.extend_from_slice(&pat);
        fed.extend_from_slice(&span);
        fed.extend(60_000..60_020);
        fed.extend_from_slice(&pat[..5]);

        let cand = propose_bulk_copy_continuation(&fed, pat[5], &copy_fp, None, 128)
            .expect("expected 128-token in-context bulk continuation");
        assert_eq!(cand.len(), 128);
        assert_eq!(cand, span[..128]);

        // Cross-request GlobalSamCache fallback when current context has no match.
        let gsam = GlobalSamCache::with_capacity(4096);
        let mut prior_req = pat.clone();
        prior_req.extend(3_000..3_080); // 80 tokens
        gsam.ingest_request(&prior_req);
        let cand_gsam = propose_bulk_copy_continuation(
            &pat[..5],
            pat[5],
            &copy_fp,
            Some(&gsam),
            128,
        )
        .expect("expected 80-token GlobalSam bulk continuation");
        assert_eq!(cand_gsam.len(), 80);
        assert_eq!(cand_gsam, (3_000..3_080).collect::<Vec<u32>>());

        // 2. Exact bit-for-bit BulkCopyStateSnapshot capture/restore roundtrip on Metal ModelState.
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 8, 256, 1024, true)
            .expect("small ModelState");
        assert_eq!(state.gdn.len(), 6);
        assert_eq!(state.qsa.len(), 2);

        state.seq_pos = 19;
        state.ple.ngram_ctx = [111, 222];
        state.ple.conv_state.as_mut_slice::<u16>(9 * 8192)[123] = 0x3C00;
        for (i, g) in state.gdn.iter_mut().enumerate() {
            g.conv_state.as_mut_slice::<u16>(3 * 8192)[i * 17 + 3] = (0x3800 + i) as u16;
            g.ssm_state.as_mut_slice::<f32>(32 * 128 * 128)[i * 97 + 5] = (i as f32 + 1.0) * 0.25;
        }
        for (i, q) in state.qsa.iter_mut().enumerate() {
            q.offset = 19;
            q.n_pooled = 4;
            q.tail_len = 3;
            q.idx_raw_tail.as_mut_slice::<u16>(3 * 128)[i * 7 + 11] = (0x4100 + i) as u16;
        }

        let snap = BulkCopyStateSnapshot::capture(&state);

        // Mutate every state component as a mid-chunk bulk forward pass would.
        state.seq_pos = 84;
        state.pending_gdn_accept = Some((0, 4));
        state.ple.ngram_ctx = [999, 888];
        state.ple.conv_state.as_mut_slice::<u16>(9 * 8192)[123] = 0xDEAD;
        for (i, g) in state.gdn.iter_mut().enumerate() {
            g.conv_state.as_mut_slice::<u16>(3 * 8192)[i * 17 + 3] = 0xBEEF;
            g.ssm_state.as_mut_slice::<f32>(32 * 128 * 128)[i * 97 + 5] = -999.5;
        }
        for (i, q) in state.qsa.iter_mut().enumerate() {
            q.offset = 84;
            q.n_pooled = 21;
            q.tail_len = 0;
            q.idx_raw_tail.as_mut_slice::<u16>(3 * 128)[i * 7 + 11] = 0xCAFE;
        }

        // Restore must recover every single bit identically!
        snap.restore(&mut state);
        assert_eq!(state.seq_pos, 19);
        assert_eq!(state.pending_gdn_accept, None);
        assert_eq!(state.ple.ngram_ctx, [111, 222]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(9 * 8192)[123], 0x3C00);
        for (i, g) in state.gdn.iter().enumerate() {
            assert_eq!(
                g.conv_state.as_slice::<u16>(3 * 8192)[i * 17 + 3],
                (0x3800 + i) as u16
            );
            assert_eq!(
                g.ssm_state.as_slice::<f32>(32 * 128 * 128)[i * 97 + 5],
                (i as f32 + 1.0) * 0.25
            );
        }
        for (i, q) in state.qsa.iter().enumerate() {
            assert_eq!(q.offset, 19);
            assert_eq!(q.n_pooled, 4);
            assert_eq!(q.tail_len, 3);
            assert_eq!(
                q.idx_raw_tail.as_slice::<u16>(3 * 128)[i * 7 + 11],
                (0x4100 + i) as u16
            );
        }
    }

    #[test]
    fn adaptive_moe_tiles_zero_ulp_gpu_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_cs_adapt = ctx
            .pipeline("pup_moe_prefill_counting_sort_tiles_adaptive")
            .unwrap();
        let pso_gu_ref = ctx.pipeline("pup_moe_prefill_mma_gu").unwrap();
        let pso_gu_adapt = ctx.pipeline("pup_moe_prefill_mma_gu_adaptive").unwrap();
        let pso_dn_ref = ctx.pipeline("pup_moe_prefill_mma_dn").unwrap();
        let pso_dn_adapt = ctx.pipeline("pup_moe_prefill_mma_dn_adaptive").unwrap();

        // 1. Validate `pup_moe_prefill_counting_sort_tiles_adaptive` tile packing, contiguous
        //    expert-span ordering, and permutation roundtrip across all 4 BM tiers {8, 16, 32, 64}.
        //    Each token row has 8 strictly distinct experts (matching top-8 router output).
        let cs_counts: &[(u16, usize)] = &[
            (2, 1),    // BM=8
            (7, 3),    // BM=8
            (19, 8),   // BM=8
            (42, 16),  // BM=16
            (91, 24),  // BM=32
            (120, 40), // BM=64
            (200, 72), // BM=64 (64) + BM=8 (8) contiguous!
        ];
        let cs_t = 72usize;
        let mut exp_ids = vec![0u32; cs_t * 8];
        for t in 0..cs_t {
            exp_ids[t * 8 + 0] = 200; // cnt = 72
            exp_ids[t * 8 + 1] = if t < 40 { 120 } else { 241 };
            exp_ids[t * 8 + 2] = if t < 24 { 91 } else { 242 };
            exp_ids[t * 8 + 3] = if t < 16 { 42 } else { 243 };
            exp_ids[t * 8 + 4] = if t < 8 { 19 } else { 244 };
            exp_ids[t * 8 + 5] = if t < 3 { 7 } else { 245 };
            exp_ids[t * 8 + 6] = if t < 1 { 2 } else { 246 };
            exp_ids[t * 8 + 7] = 247;
        }
        let exp_ids_buf = MtlBuffer::from_slice(&ctx.device, &exp_ids).unwrap();
        let sorted_tok_buf = MtlBuffer::alloc(&ctx.device, cs_t * 8 * 4).unwrap();
        let inv_perm_buf = MtlBuffer::alloc(&ctx.device, cs_t * 8 * 4).unwrap();
        let n_tiles_buf = MtlBuffer::alloc(&ctx.device, 3 * 4).unwrap();
        let tile_e_buf = MtlBuffer::alloc(&ctx.device, 512 * 2).unwrap();
        let tile_off_buf = MtlBuffer::alloc(&ctx.device, 512 * 4).unwrap();
        let tile_cnt_buf = MtlBuffer::alloc(&ctx.device, 512 * 2).unwrap();
        let route_p = PupRouteParams {
            t: cs_t as u32,
            norm_topk: 1,
            pad0: 0,
            pad1: 0,
        };
        {
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_cs_adapt,
                &[
                    (exp_ids_buf.raw(), 0),
                    (sorted_tok_buf.raw(), 0),
                    (inv_perm_buf.raw(), 0),
                    (n_tiles_buf.raw(), 0),
                    (tile_e_buf.raw(), 0),
                    (tile_off_buf.raw(), 0),
                    (tile_cnt_buf.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&route_p))],
                (1, 1, 1),
                (512, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }
        let nt = n_tiles_buf.as_slice::<u32>(3);
        let tot_tiles = nt[2] as usize;
        assert_eq!(nt[0] + nt[1], nt[2]);
        let te = tile_e_buf.as_slice::<u16>(tot_tiles);
        let to = tile_off_buf.as_slice::<u32>(tot_tiles);
        let tc = tile_cnt_buf.as_slice::<u16>(tot_tiles);
        // Contiguous expert-span invariant: experts in `tile_e` are non-decreasing.
        for i in 1..tot_tiles {
            assert!(
                te[i] >= te[i - 1],
                "adaptive tile ordering broke contiguous expert spans at {i}: {} < {}",
                te[i],
                te[i - 1]
            );
        }
        let mut rebuilt = [0usize; 256];
        for i in 0..tot_tiles {
            assert!(tc[i] >= 1 && tc[i] <= 64, "invalid tile_cnt {}", tc[i]);
            rebuilt[te[i] as usize] += tc[i] as usize;
            if i > 0 {
                assert_eq!(to[i], to[i - 1] + tc[i - 1] as u32);
            }
        }
        for &(e, cnt) in cs_counts {
            assert_eq!(rebuilt[e as usize], cnt, "count mismatch for expert {e}");
        }
        let inv_perm = inv_perm_buf.as_slice::<u32>(cs_t * 8);
        let sorted_tok = sorted_tok_buf.as_slice::<u32>(cs_t * 8);
        for (slot, &pos) in inv_perm.iter().enumerate() {
            assert_eq!(sorted_tok[pos as usize], (slot / 8) as u32);
        }

        // 2. 0-ULP GPU parity on BOTH `gu` and `dn` across mixed counts [1, 3, 8, 16, 24, 40]
        //    vs fixed BM=32 (`pup_moe_prefill_mma_gu` / `pup_moe_prefill_mma_dn` with tok_cnt=32).
        const EXPERT_STRIDE: usize = 909_312;
        let expert_counts: [usize; 6] = [1, 3, 8, 16, 24, 40];
        let n_experts = expert_counts.len();
        let total_live_rows: usize = expert_counts.iter().sum();

        let mut seed = 0xA1B2_C3D4_E5F6_0718u64;
        // 512 half4 entries = 2048 halfs so every random 9-bit LUT index [0..512) is in-bounds.
        let mut lut_f16 = vec![0u16; 512 * 4];
        for v in &mut lut_f16 {
            *v = f16::from_f32(lcg_next(&mut seed) * 1.5).to_bits();
        }
        let mut experts_bytes = vec![0u8; n_experts * EXPERT_STRIDE];
        for e in 0..n_experts {
            let base = e * EXPERT_STRIDE;
            // Fill lo/hi bitstreams pseudo-randomly.
            for b in &mut experts_bytes[base..base + 589_824] {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 56) as u8;
            }
            for b in &mut experts_bytes[base + 606_208..base + 901_120] {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 56) as u8;
            }
            // Write finite small FP16 scales for gu_sc [589824..606208) and dn_sc [901120..909312).
            for sc_range in [(589_824usize, 606_208usize), (901_120usize, 909_312usize)] {
                let mut pos = base + sc_range.0;
                while pos < base + sc_range.1 {
                    let s = f16::from_f32(0.05 + 0.15 * (lcg_next(&mut seed).abs())).to_bits();
                    experts_bytes[pos..pos + 2].copy_from_slice(&s.to_le_bytes());
                    pos += 2;
                }
            }
        }

        // Token activations `x_f16[48, 2048]` (last row 47 is zero sentinel for fixed-BM=32 pad).
        let max_tok_rows = 48usize;
        let mut x_f16 = vec![0u16; max_tok_rows * 2048];
        for v in &mut x_f16[..40 * 2048] {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
        }
        // Mid activations for `dn`: `total_live_rows` live rows + padded copy for fixed BM=32.
        let mut mid_adapt = vec![0u16; total_live_rows * 512];
        for v in &mut mid_adapt {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.5).to_bits();
        }

        // Build adaptive tile descriptors (1 tile per expert: counts 1, 3, 8, 16, 24, 40)
        // AND fixed BM=32 reference tile descriptors (every tile has tok_cnt == 32!).
        let mut ad_tile_e = Vec::new();
        let mut ad_tile_off = Vec::new();
        let mut ad_tile_cnt = Vec::new();
        let mut ad_sorted_tok = Vec::new();

        let mut ref_tile_e = Vec::new();
        let mut ref_tile_off = Vec::new();
        let mut ref_tile_cnt = Vec::new();
        let mut ref_sorted_tok = Vec::new();
        let mut mid_ref = Vec::new();
        let mut ref_row_for_live: Vec<usize> = Vec::with_capacity(total_live_rows);

        let mut live_off = 0usize;
        let mut ref_off = 0usize;
        for (e, &cnt) in expert_counts.iter().enumerate() {
            ad_tile_e.push(e as u16);
            ad_tile_off.push(live_off as u32);
            ad_tile_cnt.push(cnt as u16);
            for r in 0..cnt {
                ad_sorted_tok.push(((r * 7 + e * 3) % 40) as u32);
            }

            let mut rem = cnt;
            let mut local_r = 0usize;
            while rem > 0 {
                let take = rem.min(32);
                ref_tile_e.push(e as u16);
                ref_tile_off.push(ref_off as u32);
                ref_tile_cnt.push(32u16); // force fixed BM=32 (tok_cnt > 16) path!
                for j in 0..32 {
                    if j < take {
                        let live_idx = live_off + local_r + j;
                        ref_sorted_tok.push(ad_sorted_tok[live_idx]);
                        ref_row_for_live.push(ref_off + j);
                        mid_ref.extend_from_slice(&mid_adapt[live_idx * 512..(live_idx + 1) * 512]);
                    } else {
                        ref_sorted_tok.push(47u32); // zero token row
                        mid_ref.extend(std::iter::repeat_n(0u16, 512));
                    }
                }
                ref_off += 32;
                local_r += take;
                rem -= take;
            }
            live_off += cnt;
        }
        assert_eq!(ref_row_for_live.len(), total_live_rows);

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_f16).unwrap();
        let lut_buf = MtlBuffer::from_slice(&ctx.device, &lut_f16).unwrap();
        let exp_buf = MtlBuffer::from_slice(&ctx.device, &experts_bytes).unwrap();
        let slot_map_buf = MtlBuffer::alloc(&ctx.device, 256 * 4).unwrap();

        let ad_nt_buf =
            MtlBuffer::from_slice(&ctx.device, &[1u32, 5u32, ad_tile_e.len() as u32]).unwrap();
        let ad_te_buf = MtlBuffer::from_slice(&ctx.device, &ad_tile_e).unwrap();
        let ad_to_buf = MtlBuffer::from_slice(&ctx.device, &ad_tile_off).unwrap();
        let ad_tc_buf = MtlBuffer::from_slice(&ctx.device, &ad_tile_cnt).unwrap();
        let ad_st_buf = MtlBuffer::from_slice(&ctx.device, &ad_sorted_tok).unwrap();
        let ad_mid_buf = MtlBuffer::from_slice(&ctx.device, &mid_adapt).unwrap();
        let ad_gu_out = MtlBuffer::alloc(&ctx.device, total_live_rows * 1024 * 4).unwrap();
        let ad_dn_out = MtlBuffer::alloc(&ctx.device, total_live_rows * 2048 * 4).unwrap();

        let ref_nt_buf = MtlBuffer::from_slice(
            &ctx.device,
            &[ref_tile_e.len() as u32, 0u32, ref_tile_e.len() as u32],
        )
        .unwrap();
        let ref_te_buf = MtlBuffer::from_slice(&ctx.device, &ref_tile_e).unwrap();
        let ref_to_buf = MtlBuffer::from_slice(&ctx.device, &ref_tile_off).unwrap();
        let ref_tc_buf = MtlBuffer::from_slice(&ctx.device, &ref_tile_cnt).unwrap();
        let ref_st_buf = MtlBuffer::from_slice(&ctx.device, &ref_sorted_tok).unwrap();
        let ref_mid_buf = MtlBuffer::from_slice(&ctx.device, &mid_ref).unwrap();
        let ref_gu_out = MtlBuffer::alloc(&ctx.device, ref_off * 1024 * 4).unwrap();
        let ref_dn_out = MtlBuffer::alloc(&ctx.device, ref_off * 2048 * 4).unwrap();

        let exec_p = PupMoeExecParams {
            top_k: 8,
            use_slot_map: 0,
            do_inject: 0,
            t: 40,
            apply_sgate_sigmoid: 0,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso_gu_adapt,
            &[
                (x_buf.raw(), 0),
                (ad_nt_buf.raw(), 0),
                (ad_te_buf.raw(), 0),
                (ad_to_buf.raw(), 0),
                (ad_tc_buf.raw(), 0),
                (ad_st_buf.raw(), 0),
                (exp_buf.raw(), 0),
                (lut_buf.raw(), 0),
                (slot_map_buf.raw(), 0),
                (ad_gu_out.raw(), 0),
            ],
            &[(10, bytemuck::bytes_of(&exec_p))],
            (16, ad_tile_e.len(), 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_gu_ref,
            &[
                (x_buf.raw(), 0),
                (ref_nt_buf.raw(), 0),
                (ref_te_buf.raw(), 0),
                (ref_to_buf.raw(), 0),
                (ref_tc_buf.raw(), 0),
                (ref_st_buf.raw(), 0),
                (exp_buf.raw(), 0),
                (lut_buf.raw(), 0),
                (slot_map_buf.raw(), 0),
                (ref_gu_out.raw(), 0),
            ],
            &[(10, bytemuck::bytes_of(&exec_p))],
            (16, ref_tile_e.len(), 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_dn_adapt,
            &[
                (ad_mid_buf.raw(), 0),
                (ad_nt_buf.raw(), 0),
                (ad_te_buf.raw(), 0),
                (ad_to_buf.raw(), 0),
                (ad_tc_buf.raw(), 0),
                (exp_buf.raw(), 0),
                (lut_buf.raw(), 0),
                (slot_map_buf.raw(), 0),
                (ad_dn_out.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&exec_p))],
            (32, ad_tile_e.len(), 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_dn_ref,
            &[
                (ref_mid_buf.raw(), 0),
                (ref_nt_buf.raw(), 0),
                (ref_te_buf.raw(), 0),
                (ref_to_buf.raw(), 0),
                (ref_tc_buf.raw(), 0),
                (exp_buf.raw(), 0),
                (lut_buf.raw(), 0),
                (slot_map_buf.raw(), 0),
                (ref_dn_out.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&exec_p))],
            (32, ref_tile_e.len(), 1),
            (128, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let gu_ad = ad_gu_out.as_slice::<f32>(total_live_rows * 1024);
        let gu_rf = ref_gu_out.as_slice::<f32>(ref_off * 1024);
        let dn_ad = ad_dn_out.as_slice::<f32>(total_live_rows * 2048);
        let dn_rf = ref_dn_out.as_slice::<f32>(ref_off * 2048);
        for (live_r, &ref_r) in ref_row_for_live.iter().enumerate() {
            for c in 0..1024 {
                let a = gu_ad[live_r * 1024 + c];
                let b = gu_rf[ref_r * 1024 + c];
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "adaptive_moe_gu 0-ULP mismatch at live_r={live_r} (ref_r={ref_r}) c={c}: {a} vs {b}"
                );
            }
            for c in 0..2048 {
                let a = dn_ad[live_r * 2048 + c];
                let b = dn_rf[ref_r * 2048 + c];
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "adaptive_moe_dn 0-ULP mismatch at live_r={live_r} (ref_r={ref_r}) c={c}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn simd_ballot_dedup_exact_parity_and_gate() {
        // 1. Collision-density gate checks (Qwen4 / Pack-of-Pups: top_k=8, n_experts=256).
        assert!(!moe_should_use_simd_ballot_dedup(1, 8, 256, true));
        assert!(!moe_should_use_simd_ballot_dedup(2, 8, 256, true));
        assert!(!moe_should_use_simd_ballot_dedup(3, 8, 256, true));
        assert!(moe_should_use_simd_ballot_dedup(4, 8, 256, true));
        assert!(moe_should_use_simd_ballot_dedup(8, 8, 256, true));
        assert!(moe_should_use_simd_ballot_dedup(16, 8, 256, true));
        assert!(!moe_should_use_simd_ballot_dedup(17, 8, 256, true));
        assert!(!moe_should_use_simd_ballot_dedup(8, 8, 256, false));

        // 2. GPU bit-exact parity of `pup_moe_smallb_route_bucket_ballot` vs legacy
        //    `pup_moe_smallb_route_bucket` across T in {2, 4, 8, 16} and 3 collision regimes.
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("pup_moe_smallb_route_bucket").unwrap();
        let pso_bal = ctx.pipeline("pup_moe_smallb_route_bucket_ballot").unwrap();

        let mut seed = 0x51BD_BA11_07DE_D001u64;
        for &t_len in &[2usize, 4, 8, 16] {
            for regime in 0..3 {
                let mut logits = vec![-10.0f32; t_len * 256];
                match regime {
                    0 => {
                        // Zero collisions: every token gets disjoint top-8 experts.
                        for t in 0..t_len {
                            for k in 0..8 {
                                let e = (t * 8 + k) % 256;
                                logits[t * 256 + e] = 5.0 - 0.1 * (k as f32);
                            }
                        }
                    }
                    1 => {
                        // Moderate random collisions with deterministic noise.
                        for t in 0..t_len {
                            for e in 0..256 {
                                let base = if e < 24 { 2.0 } else { 0.0 };
                                logits[t * 256 + e] = base + lcg_next(&mut seed);
                            }
                        }
                    }
                    _ => {
                        // Heavy collisions: all tokens share the exact same top-8 experts.
                        for t in 0..t_len {
                            for e in 0..256 {
                                logits[t * 256 + e] = -2.0 + 0.01 * lcg_next(&mut seed);
                            }
                            for (k, &e) in [3usize, 17, 45, 99, 128, 190, 211, 254]
                                .iter()
                                .enumerate()
                            {
                                logits[t * 256 + e] = 8.0 - 0.25 * (k as f32) + 0.01 * (t as f32);
                            }
                        }
                    }
                }

                let logits_buf = MtlBuffer::from_slice(&ctx.device, &logits).unwrap();
                let mk_out = || {
                    (
                        MtlBuffer::alloc(&ctx.device, t_len * 8 * 4).unwrap(), // top_val f32
                        MtlBuffer::alloc(&ctx.device, 4).unwrap(),             // n_active u32
                        MtlBuffer::alloc(&ctx.device, 128 * 2).unwrap(),       // slot_e u16
                        MtlBuffer::alloc(&ctx.device, 128 * 2).unwrap(),       // slot_off u16
                        MtlBuffer::alloc(&ctx.device, 128 * 2).unwrap(),       // slot_cnt u16
                        MtlBuffer::alloc(&ctx.device, 128).unwrap(),           // sorted_tok u8
                        MtlBuffer::alloc(&ctx.device, 128).unwrap(),           // tok_row_map u8
                    )
                };
                let (rw, rna, rse, rso, rsc, rst, rtm) = mk_out();
                let (bw, bna, bse, bso, bsc, bst, btm) = mk_out();
                let route_p = PupRouteParams {
                    t: t_len as u32,
                    norm_topk: 1,
                    pad0: 0,
                    pad1: 0,
                };

                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                MetalContext::dispatch_1d(
                    &enc,
                    pso_ref,
                    &[
                        (logits_buf.raw(), 0),
                        (rw.raw(), 0),
                        (rna.raw(), 0),
                        (rse.raw(), 0),
                        (rso.raw(), 0),
                        (rsc.raw(), 0),
                        (rst.raw(), 0),
                        (rtm.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&route_p))],
                    (1, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_bal,
                    &[
                        (logits_buf.raw(), 0),
                        (bw.raw(), 0),
                        (bna.raw(), 0),
                        (bse.raw(), 0),
                        (bso.raw(), 0),
                        (bsc.raw(), 0),
                        (bst.raw(), 0),
                        (btm.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&route_p))],
                    (1, 1, 1),
                    (256, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();

                let n_ref = rna.as_slice::<u32>(1)[0] as usize;
                let n_bal = bna.as_slice::<u32>(1)[0] as usize;
                assert_eq!(n_ref, n_bal, "T={t_len} regime={regime} n_active mismatch");
                assert_eq!(
                    rse.as_slice::<u16>(n_ref),
                    bse.as_slice::<u16>(n_bal),
                    "T={t_len} regime={regime} slot_e mismatch"
                );
                assert_eq!(
                    rso.as_slice::<u16>(n_ref),
                    bso.as_slice::<u16>(n_bal),
                    "T={t_len} regime={regime} slot_off mismatch"
                );
                assert_eq!(
                    rsc.as_slice::<u16>(n_ref),
                    bsc.as_slice::<u16>(n_bal),
                    "T={t_len} regime={regime} slot_cnt mismatch"
                );
                assert_eq!(
                    rst.as_slice::<u8>(t_len * 8),
                    bst.as_slice::<u8>(t_len * 8),
                    "T={t_len} regime={regime} sorted_tok mismatch"
                );
                assert_eq!(
                    rtm.as_slice::<u8>(t_len * 8),
                    btm.as_slice::<u8>(t_len * 8),
                    "T={t_len} regime={regime} tok_row_map mismatch"
                );
                let rw_s = rw.as_slice::<f32>(t_len * 8);
                let bw_s = bw.as_slice::<f32>(t_len * 8);
                for i in 0..(t_len * 8) {
                    assert_eq!(
                        rw_s[i].to_bits(),
                        bw_s[i].to_bits(),
                        "T={t_len} regime={regime} exp_w[{i}] mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn qsa_split_radix_exact_parity_with_ties() {
        // 1. Unit checks for split-radix gate & M1 Pro 14-core Wave-Fit Split-K planner.
        assert!(!qsa_indexer_use_split_radix(2047, 1, 512, true));
        assert!(qsa_indexer_use_split_radix(2048, 1, 512, true));
        assert!(qsa_indexer_use_split_radix(8192, 16, 512, true));
        assert!(!qsa_indexer_use_split_radix(8192, 17, 512, true));
        assert!(!qsa_indexer_use_split_radix(8192, 4, 512, false));
        // On 14-core M1 Pro at T=1 & active_blks=512 (kv=2048), Wave-Fit picks 14 splits
        // (28 TGs = 2 exact full waves) instead of legacy 16 splits (32 TGs with 4-TG tail).
        assert_eq!(qsa_decode_splits_wavefit(14, 1, 512, 16, true), 14);
        assert_eq!(qsa_decode_splits_wavefit(14, 8, 512, 4, true), 1);

        // 2. GPU exact index parity of 16-TG split radix vs 1-TG `qsa_indexer_score_topk`
        //    on n_blks >= 2048 with intentional boundary ties, massive ties (>3072), NaNs,
        //    causal cutoffs, and all-masked rows.
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("qsa_indexer_score_topk").unwrap();
        let pso_p1 = ctx.pipeline("qsa_indexer_score_topk_split_p1").unwrap();
        let pso_p2 = ctx.pipeline("qsa_indexer_score_topk_split_merge").unwrap();

        let t_len = 4usize;
        let k_sel = 512usize;
        let hist_buf = MtlBuffer::alloc(&ctx.device, t_len * 16 * 2048 * 4).unwrap();
        let mut seed = 0x95A5_1717_C0DE_4242u64;

        for &n_blks in &[2048usize, 4099, 8192] {
            let mut scores = vec![0.0f32; t_len * n_blks];
            // Row 0: random positive scores + 40 intentional exact ties at threshold 0.75.
            for j in 0..n_blks {
                let v = (lcg_next(&mut seed) * 0.5 + 0.5) * 0.7;
                scores[j] = if j % 97 == 3 {
                    0.95 + (j as f32) * 1e-6
                } else if j % 53 == 7 {
                    0.75 // intentional tie cluster
                } else {
                    v
                };
            }
            // Row 1: massive tie (> 3072 elements equal to 0.5, exercising Stage 3 fallback!).
            let r1 = n_blks;
            for j in 0..n_blks {
                scores[r1 + j] = if j % 29 == 0 && j < 4000 {
                    1.25
                } else {
                    0.5
                };
            }
            // Row 2: negative scores, -INF, NaN, +0.0, and positive winners with causal cutoff.
            let r2 = 2 * n_blks;
            for j in 0..n_blks {
                scores[r2 + j] = match j % 11 {
                    0 => f32::NEG_INFINITY,
                    1 => f32::NAN,
                    2 => -3.5,
                    3 => 0.0,
                    _ => (lcg_next(&mut seed) * 0.5 + 0.5) * 2.0,
                };
            }
            // Row 3: all masked (-INF).
            let r3 = 3 * n_blks;
            for j in 0..n_blks {
                scores[r3 + j] = f32::NEG_INFINITY;
            }

            let scores_buf = MtlBuffer::from_slice(&ctx.device, &scores).unwrap();
            let sel_ref = MtlBuffer::alloc(&ctx.device, t_len * k_sel * 4).unwrap();
            let sel_split = MtlBuffer::alloc(&ctx.device, t_len * k_sel * 4).unwrap();

            let idx_p = QsaIdxScoreTopkParams {
                t: t_len as u32,
                n_blks: n_blks as u32,
                k_sel: k_sel as u32,
                // Causal cutoff leaves last ~100 blocks incomplete to test `-1` masking too.
                pos0: ((n_blks - 100) * 4) as i32,
                q_raw_stride: 640,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
                pad: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_ref,
                &[(scores_buf.raw(), 0), (sel_ref.raw(), 0)],
                &[(2, bytemuck::bytes_of(&idx_p))],
                (1, t_len, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_p1,
                &[(scores_buf.raw(), 0), (hist_buf.raw(), 0)],
                &[(2, bytemuck::bytes_of(&idx_p))],
                (16, t_len, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_buffers(&enc, &[hist_buf.raw()]);
            MetalContext::dispatch_2d(
                &enc,
                pso_p2,
                &[
                    (scores_buf.raw(), 0),
                    (hist_buf.raw(), 0),
                    (sel_split.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&idx_p))],
                (1, t_len, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let a = sel_ref.as_slice::<i32>(t_len * k_sel);
            let b = sel_split.as_slice::<i32>(t_len * k_sel);
            for qi in 0..t_len {
                assert_eq!(
                    &a[qi * k_sel..(qi + 1) * k_sel],
                    &b[qi * k_sel..(qi + 1) * k_sel],
                    "qsa_split_radix mismatch at n_blks={n_blks} qi={qi}"
                );
            }
        }
    }

    #[test]
    fn q8_gemm_prefill_opt_hoisted_clamp_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("q8_gemm_prefill").unwrap();
        let pso_opt = ctx.pipeline("q8_gemm_prefill_opt").unwrap();

        let mut seed = 0x980F_7E11_D537_B0CCu64;
        let n = 2048usize;
        let n_groups = n / 128;

        for &m in &[256usize, 519] {
            let mut q_host = vec![0u8; m * n];
            for v in &mut q_host {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = (seed >> 56) as u8;
            }
            let mut s_host = vec![0u16; m * n_groups];
            for v in &mut s_host {
                *v = f16::from_f32(0.01 + 0.04 * lcg_next(&mut seed).abs()).to_bits();
            }
            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
            let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();

            for &t_len in &[19usize, 37, 64] {
                let mut x_host = vec![0u16; t_len * n];
                for v in &mut x_host {
                    *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
                }
                let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();

                for &y_stride_cfg in &[0usize, m + 64] {
                    let y_stride = if y_stride_cfg == 0 { m } else { y_stride_cfg };
                    let y_ref = MtlBuffer::from_slice(&ctx.device, &vec![0xBEEFu16; t_len * y_stride])
                        .unwrap();
                    let y_opt = MtlBuffer::from_slice(&ctx.device, &vec![0xBEEFu16; t_len * y_stride])
                        .unwrap();

                    let params = Q8GemvParams {
                        m: m as u32,
                        n: n as u32,
                        b: t_len as u32,
                        out_f32: y_stride_cfg as u32,
                    };
                    let cb = ctx.new_command_buffer();
                    let enc = MetalContext::new_serial_encoder(&cb);
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_ref,
                        &[
                            (x_buf.raw(), 0),
                            (q_buf.raw(), 0),
                            (s_buf.raw(), 0),
                            (y_ref.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(64), t_len.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_opt,
                        &[
                            (x_buf.raw(), 0),
                            (q_buf.raw(), 0),
                            (s_buf.raw(), 0),
                            (y_opt.raw(), 0),
                        ],
                        &[(4, bytemuck::bytes_of(&params))],
                        (m.div_ceil(64), t_len.div_ceil(32), 1),
                        (128, 1, 1),
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();

                    assert_eq!(
                        y_ref.as_slice::<u16>(t_len * y_stride),
                        y_opt.as_slice::<u16>(t_len * y_stride),
                        "q8_gemm_prefill_opt 0-ULP mismatch for M={m} T={t_len} y_stride_cfg={y_stride_cfg}"
                    );
                }
            }
        }
    }

    #[test]
    fn pup_write_sentinel_u32_live_uma_spin_wait() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_sent = ctx.pipeline("pup_write_sentinel_u32").unwrap();
        let pso_bias = ctx.pipeline("pup_apply_resident_logit_bias").unwrap();

        // 1. Live GPU->CPU UMA sentinel spin-wait coherence across multiple monotonic stamps.
        let sentinel = UmaSentinel::new(&ctx.device).expect("UmaSentinel::new");
        assert_eq!(sentinel.load(), 0);

        for &stamp in &[1u32, 2, 7, 42] {
            let p = PupSentinelParams {
                stamp,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_1d(
                &enc,
                pso_sent,
                &[(sentinel.raw_buffer(), 0)],
                &[(1, bytemuck::bytes_of(&p))],
                (1, 1, 1),
                (1, 1, 1),
            );
            enc.endEncoding();
            cb.commit();

            assert!(
                sentinel.spin_wait_at_least(stamp, 2_000),
                "UmaSentinel spin_wait_at_least({stamp}) timed out"
            );
            assert_eq!(sentinel.load(), stamp);
            cb.waitUntilCompleted();
        }

        // 2. Verify `pup_apply_resident_logit_bias` adds exact `+bias` only on resident bits.
        let t_len = 4usize;
        let bias = 0.375f32;
        let mask: [u64; 4] = [
            (1u64 << 0) | (1u64 << 63),
            1u64 << 5,
            1u64 << 42,
            (1u64 << 1) | (1u64 << 63),
        ];
        let mut logits = vec![0.0f32; t_len * 256];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = (i as f32) * 0.01 - 2.0;
        }
        let logits_buf = MtlBuffer::from_slice(&ctx.device, &logits).unwrap();
        let mask_buf = MtlBuffer::from_slice(&ctx.device, &mask).unwrap();
        let bias_p = PupResidentBiasParams {
            t: t_len as u32,
            bias,
            pad0: 0,
            pad1: 0,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso_bias,
            &[(logits_buf.raw(), 0), (mask_buf.raw(), 0)],
            &[(2, bytemuck::bytes_of(&bias_p))],
            (1, t_len, 1),
            (256, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let out = logits_buf.as_slice::<f32>(t_len * 256);
        for tok in 0..t_len {
            for e in 0..256 {
                let idx = tok * 256 + e;
                let is_res = (mask[e >> 6] & (1u64 << (e & 63))) != 0;
                let expected = if is_res { logits[idx] + bias } else { logits[idx] };
                assert_eq!(
                    out[idx].to_bits(),
                    expected.to_bits(),
                    "pup_apply_resident_logit_bias mismatch at tok={tok} e={e}"
                );
            }
        }
    }

    #[test]
    fn gdn_tree_verify_and_fold_matches_sequential_exact() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_cg_tree = ctx.pipeline("gdn_conv_and_gates_tree").unwrap();
        let pso_step_tree = ctx.pipeline("gdn_step_tree_verify").unwrap();
        let pso_fold = ctx.pipeline("gdn_tree_fold_accepted_path").unwrap();
        let pso_conv_commit = ctx.pipeline("gdn_conv_commit_path").unwrap();

        let pso_cg_seq = ctx.pipeline("gdn_conv_and_gates").unwrap();
        let pso_step_seq = ctx.pipeline("gdn_step_multi_fused").unwrap();

        // Build a non-trivial 10-node branching tree:
        //   Root 0 -> 6-node spine (1..=6) + 3 rescue branches at depths 1, 2, 4!
        //     0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6
        //     0 -> 7       (depth 1 rescue)
        //     1 -> 8       (depth 2 rescue)
        //     3 -> 9       (depth 4 rescue)
        let tokens = [10u32, 20, 30, 40, 50, 60, 70, 200, 300, 500];
        let parents = [-1i8, 0, 1, 2, 3, 4, 5, 0, 1, 3];
        let tree = crate::dflash::PupDraftTree::from_nodes(&tokens, &parents)
            .expect("valid 10-node branching tree");
        let t_len = tree.len;

        // Deterministic synthetic weights, initial states, and node inputs.
        let mut seed = 0x77EE_6D40_F01D_CAFEu64;
        let qkv_stride = 12288usize;
        let mut qkvz_host = vec![0u16; t_len * qkv_stride];
        for v in &mut qkvz_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.4);
        }
        let mut ab_host = vec![0u16; t_len * 64];
        for v in &mut ab_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.6);
        }
        let mut conv_w_host = vec![0u16; 8192 * 4];
        for v in &mut conv_w_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.3);
        }
        let mut a_log_host = vec![0.0f32; 32];
        let mut dt_bias_host = vec![0.0f32; 32];
        for hv in 0..32 {
            a_log_host[hv] = -1.5 + 0.5 * lcg_next(&mut seed);
            dt_bias_host[hv] = -0.5 + 0.5 * lcg_next(&mut seed);
        }
        let mut norm_w_host = vec![0u16; 128];
        for v in &mut norm_w_host {
            *v = f32_to_bf16_rne(0.8 + 0.4 * lcg_next(&mut seed));
        }
        let mut conv_state_init = vec![0u16; 3 * 8192];
        for v in &mut conv_state_init {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.35);
        }
        let mut ssm_state_init = vec![0.0f32; 32 * 128 * 128];
        for v in &mut ssm_state_init {
            *v = lcg_next(&mut seed) * 0.25;
        }

        let qkvz_buf = MtlBuffer::from_slice(&ctx.device, &qkvz_host).unwrap();
        let ab_buf = MtlBuffer::from_slice(&ctx.device, &ab_host).unwrap();
        let conv_w_buf = MtlBuffer::from_slice(&ctx.device, &conv_w_host).unwrap();
        let a_log_buf = MtlBuffer::from_slice(&ctx.device, &a_log_host).unwrap();
        let dt_bias_buf = MtlBuffer::from_slice(&ctx.device, &dt_bias_host).unwrap();
        let norm_w_buf = MtlBuffer::from_slice(&ctx.device, &norm_w_host).unwrap();

        let conv_state_tree = MtlBuffer::from_slice(&ctx.device, &conv_state_init).unwrap();
        let ssm_state_tree = MtlBuffer::from_slice(&ctx.device, &ssm_state_init).unwrap();

        let q_tree = MtlBuffer::alloc(&ctx.device, t_len * 16 * 128 * 2).unwrap();
        let k_tree = MtlBuffer::alloc(&ctx.device, t_len * 16 * 128 * 2).unwrap();
        let v_tree = MtlBuffer::alloc(&ctx.device, t_len * 32 * 128 * 2).unwrap();
        let g_tree = MtlBuffer::alloc(&ctx.device, t_len * 32 * 4).unwrap();
        let beta_tree = MtlBuffer::alloc(&ctx.device, t_len * 32 * 4).unwrap();
        let qkv_raw_saved = MtlBuffer::alloc(&ctx.device, t_len * 8192 * 2).unwrap();
        let y_norm_tree = MtlBuffer::alloc(&ctx.device, t_len * 4096 * 2).unwrap();
        let kh_out = MtlBuffer::alloc(&ctx.device, 16 * 12 * 128 * 4).unwrap();
        let vn_out = MtlBuffer::alloc(&ctx.device, 32 * 12 * 128 * 4).unwrap();
        let cum_out = MtlBuffer::alloc(&ctx.device, 32 * 12 * 4).unwrap();

        // 1. Run `gdn_conv_and_gates_tree` + `gdn_step_tree_verify` on GPU.
        let mut conv_sel_flat = [[0i32; 3]; 12];
        let mut parent_i32 = [-1i32; 12];
        let mut anc_u32 = [0u32; 12];
        for i in 0..t_len {
            conv_sel_flat[i] = [
                tree.conv_sel[i][0] as i32,
                tree.conv_sel[i][1] as i32,
                tree.conv_sel[i][2] as i32,
            ];
            parent_i32[i] = tree.parent[i] as i32;
            anc_u32[i] = tree.anc_mask[i] as u32;
        }
        let cg_p = GdnTreeConvParams {
            t: t_len as u32,
            qkv_stride: qkv_stride as u32,
            apply_l2norm: 1,
            pad: 0,
            conv_sel: conv_sel_flat,
        };
        let step_p = GdnTreeStepParams {
            t: t_len as u32,
            z_stride: qkv_stride as u32,
            z_offset: 8192,
            eps: NORM_EPS,
            parent: parent_i32,
            anc_mask: anc_u32,
        };

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_3d(
            &enc,
            pso_cg_tree,
            &[
                (qkvz_buf.raw(), 0),
                (conv_state_tree.raw(), 0),
                (conv_w_buf.raw(), 0),
                (ab_buf.raw(), 0),
                (a_log_buf.raw(), 0),
                (dt_bias_buf.raw(), 0),
                (q_tree.raw(), 0),
                (k_tree.raw(), 0),
                (v_tree.raw(), 0),
                (g_tree.raw(), 0),
                (beta_tree.raw(), 0),
                (qkv_raw_saved.raw(), 0),
            ],
            &[(12, bytemuck::bytes_of(&cg_p))],
            (1, t_len, 64),
            (32, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_step_tree,
            &[
                (q_tree.raw(), 0),
                (k_tree.raw(), 0),
                (v_tree.raw(), 0),
                (g_tree.raw(), 0),
                (beta_tree.raw(), 0),
                (qkvz_buf.raw(), 0),
                (norm_w_buf.raw(), 0),
                (ssm_state_tree.raw(), 0),
                (y_norm_tree.raw(), 0),
                (kh_out.raw(), 0),
                (vn_out.raw(), 0),
                (cum_out.raw(), 0),
            ],
            &[(12, bytemuck::bytes_of(&step_p))],
            (32, 1, 1),
            (128, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        // 2. Assert `ssm_state` and `conv_state` are 100% UNCHANGED (0 bits mutated) after verify!
        assert_eq!(
            conv_state_tree.as_slice::<u16>(3 * 8192),
            &conv_state_init[..],
            "gdn_conv_and_gates_tree must NOT mutate conv_state"
        );
        let ssm_after_verify = ssm_state_tree.as_slice::<f32>(32 * 128 * 128);
        for (i, (&got, &want)) in ssm_after_verify.iter().zip(ssm_state_init.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "gdn_step_tree_verify mutated ssm_state at idx {i}"
            );
        }

        let y_tree_all = y_norm_tree.as_slice::<u16>(t_len * 4096);
        let dummy_prev = MtlBuffer::alloc(&ctx.device, 16).unwrap();

        // Helper: run sequential `gdn_conv_and_gates` + `gdn_step_multi_fused` along `path`
        // and verify BOTH every node's `y_norm` AND folded `(ssm_state, conv_state)`!
        let check_path = |path: &[usize]| {
            let p_len = path.len();
            let mut p_qkvz = vec![0u16; p_len * qkv_stride];
            let mut p_ab = vec![0u16; p_len * 64];
            for (m, &node) in path.iter().enumerate() {
                p_qkvz[m * qkv_stride..(m + 1) * qkv_stride]
                    .copy_from_slice(&qkvz_host[node * qkv_stride..(node + 1) * qkv_stride]);
                p_ab[m * 64..(m + 1) * 64].copy_from_slice(&ab_host[node * 64..(node + 1) * 64]);
            }
            let p_qkvz_buf = MtlBuffer::from_slice(&ctx.device, &p_qkvz).unwrap();
            let p_ab_buf = MtlBuffer::from_slice(&ctx.device, &p_ab).unwrap();
            let seq_conv_in = MtlBuffer::from_slice(&ctx.device, &conv_state_init).unwrap();
            let seq_conv_out = MtlBuffer::alloc(&ctx.device, 3 * 8192 * 2).unwrap();
            let seq_conv_hist = MtlBuffer::alloc(&ctx.device, 16).unwrap();
            let seq_ssm = MtlBuffer::from_slice(&ctx.device, &ssm_state_init).unwrap();
            let seq_q = MtlBuffer::alloc(&ctx.device, p_len * 16 * 128 * 2).unwrap();
            let seq_k = MtlBuffer::alloc(&ctx.device, p_len * 16 * 128 * 2).unwrap();
            let seq_v = MtlBuffer::alloc(&ctx.device, p_len * 32 * 128 * 2).unwrap();
            let seq_g = MtlBuffer::alloc(&ctx.device, p_len * 32 * 4).unwrap();
            let seq_b = MtlBuffer::alloc(&ctx.device, p_len * 32 * 4).unwrap();
            let seq_y = MtlBuffer::alloc(&ctx.device, p_len * 4096 * 2).unwrap();

            let seq_cg_p = GdnConvGatesParams {
                t: p_len as u32,
                qkv_stride: qkv_stride as u32,
                apply_l2norm: 1,
                write_history: 0,
                keep: 0,
                pad: 0,
            };
            let seq_step_p = GdnStepMultiParams {
                t: p_len as u32,
                write_state: 1,
                prev_keep: 0,
                z_stride: qkv_stride as u32,
                z_offset: 8192,
                eps: NORM_EPS,
                pad0: 0,
                pad1: 0,
            };

            // Also run `gdn_tree_fold_accepted_path` + `gdn_conv_commit_path` on fresh copies!
            let folded_ssm = MtlBuffer::from_slice(&ctx.device, &ssm_state_init).unwrap();
            let folded_conv_out = MtlBuffer::alloc(&ctx.device, 3 * 8192 * 2).unwrap();
            let mut path_u32 = [0u32; 12];
            for (m, &node) in path.iter().enumerate() {
                path_u32[m] = node as u32;
            }
            let fold_p = GdnTreeFoldParams {
                n_acc: p_len as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                path: path_u32,
            };
            let cc_p = GdnConvCommitParams {
                src_sel: tree.gdn_conv_commit_sel(path),
                pad: 0,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_cg_seq,
                &[
                    (p_qkvz_buf.raw(), 0),
                    (seq_conv_in.raw(), 0),
                    (conv_w_buf.raw(), 0),
                    (p_ab_buf.raw(), 0),
                    (a_log_buf.raw(), 0),
                    (dt_bias_buf.raw(), 0),
                    (seq_q.raw(), 0),
                    (seq_k.raw(), 0),
                    (seq_v.raw(), 0),
                    (seq_g.raw(), 0),
                    (seq_b.raw(), 0),
                    (seq_conv_out.raw(), 0),
                    (seq_conv_hist.raw(), 0),
                ],
                &[(13, bytemuck::bytes_of(&seq_cg_p))],
                (1, p_len.div_ceil(4), 64),
                (32, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_step_seq,
                &[
                    (seq_q.raw(), 0),
                    (seq_k.raw(), 0),
                    (seq_v.raw(), 0),
                    (seq_g.raw(), 0),
                    (seq_b.raw(), 0),
                    (p_qkvz_buf.raw(), 0),
                    (norm_w_buf.raw(), 0),
                    (seq_ssm.raw(), 0),
                    (seq_y.raw(), 0),
                    (seq_ssm.raw(), 0),
                    (dummy_prev.raw(), 0),
                    (dummy_prev.raw(), 0),
                    (dummy_prev.raw(), 0),
                    (dummy_prev.raw(), 0),
                ],
                &[(14, bytemuck::bytes_of(&seq_step_p))],
                (32, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_fold,
                &[
                    (kh_out.raw(), 0),
                    (vn_out.raw(), 0),
                    (g_tree.raw(), 0),
                    (folded_ssm.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&fold_p))],
                (1, 8, 32),
                (32, 4, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_conv_commit,
                &[
                    (conv_state_tree.raw(), 0),
                    (qkv_raw_saved.raw(), 0),
                    (folded_conv_out.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&cc_p))],
                (32, 3, 1),
                (256, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            // Check 1: Every node's BF16 `y_norm` along `path` matches sequential!
            let seq_y_s = seq_y.as_slice::<u16>(p_len * 4096);
            for (m, &node) in path.iter().enumerate() {
                let mut max_abs = 0.0f32;
                let mut max_bf16_ulp = 0u16;
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for c in 0..4096 {
                    let au = y_tree_all[node * 4096 + c];
                    let bu = seq_y_s[m * 4096 + c];
                    let a = crate::pack::bf16_to_f32(au);
                    let b = crate::pack::bf16_to_f32(bu);
                    let d = (a - b).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    let ulp = if (au ^ bu) & 0x8000 == 0 {
                        au.abs_diff(bu)
                    } else {
                        (au & 0x7FFF).saturating_add(bu & 0x7FFF)
                    };
                    if ulp > max_bf16_ulp {
                        max_bf16_ulp = ulp;
                    }
                    err_sq += (d as f64) * (d as f64);
                    ref_sq += (b as f64) * (b as f64);
                }
                let rel_l2 = (err_sq.sqrt() / ref_sq.sqrt().max(1e-12)) as f32;
                assert!(
                    max_bf16_ulp <= 2 && rel_l2 < 5e-4,
                    "y_norm mismatch on path {path:?} node={node}: max_abs={max_abs} max_bf16_ulp={max_bf16_ulp} rel_l2={rel_l2}"
                );
            }

            // Check 2: Folded FP32 `ssm_state` matches sequential `ssm_state` (< 1e-4 max_abs, < 1e-5 rel_l2)!
            let s_got = folded_ssm.as_slice::<f32>(32 * 128 * 128);
            let s_ref = seq_ssm.as_slice::<f32>(32 * 128 * 128);
            let mut max_abs = 0.0f32;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&a, &b) in s_got.iter().zip(s_ref.iter()) {
                let d = (a - b).abs();
                if d > max_abs {
                    max_abs = d;
                }
                err_sq += (d as f64) * (d as f64);
                ref_sq += (b as f64) * (b as f64);
            }
            let rel_l2 = (err_sq.sqrt() / ref_sq.sqrt().max(1e-12)) as f32;
            assert!(
                max_abs < 1e-4 && rel_l2 < 1e-5,
                "folded ssm_state mismatch on path {path:?}: max_abs={max_abs} rel_l2={rel_l2}"
            );

            // Check 3: Committed `conv_state` is 0-ULP bit-identical to sequential `conv_state`!
            assert_eq!(
                folded_conv_out.as_slice::<u16>(3 * 8192),
                seq_conv_out.as_slice::<u16>(3 * 8192),
                "committed conv_state mismatch on path {path:?}"
            );
        };

        // 3. Test EVERY root-to-node path in the 10-node tree (full spine + every prefix + all 3 rescue branches!)
        for target_node in 0..t_len {
            let mut path = Vec::new();
            let mut cur = target_node as i8;
            while cur >= 0 {
                path.push(cur as usize);
                cur = tree.parent[cur as usize];
            }
            path.reverse();
            check_path(&path);
        }
    }

    #[test]
    fn gdn_tree_qsa_verify_and_compact_matches_sequential_exact() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_prep_seq = ctx.pipeline("qsa_qk_norm_rope_tq4_pack").unwrap();
        let pso_attn_seq = ctx.pipeline("qsa_tq4_attn_decode").unwrap();
        let pso_prep_tree = ctx.pipeline("qsa_qk_norm_rope_tq4_pack_tree").unwrap();
        let pso_attn_tree = ctx.pipeline("qsa_tq4_attn_decode_tree").unwrap();
        let pso_compact = ctx.pipeline("qsa_tree_kv_compact").unwrap();

        // 10-node branching tree with 3 rescue branches
        let tokens = [10u32, 20, 30, 40, 50, 60, 70, 200, 300, 500];
        let parents = [-1i8, 0, 1, 2, 3, 4, 5, 0, 1, 3];
        let tree = crate::dflash::PupDraftTree::from_nodes(&tokens, &parents).unwrap();
        let t_len = tree.len;
        let base_pos = 19usize; // non-multiple-of-4 history length to exercise both 4-tok & tail paths!
        let k_cap = 64usize;

        let mut seed = 0x95A7_73EE_C001_55AAu64;
        let mut hist_qkv = vec![0u16; base_pos * 9216];
        for v in &mut hist_qkv {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
        }
        let mut tree_qkv = vec![0u16; t_len * 9216];
        for v in &mut tree_qkv {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
        }
        let mut q_norm_p1 = vec![0.0f32; 256];
        let mut k_norm_p1 = vec![0.0f32; 256];
        for i in 0..256 {
            q_norm_p1[i] = 1.0 + 0.1 * lcg_next(&mut seed);
            k_norm_p1[i] = 1.0 + 0.1 * lcg_next(&mut seed);
        }

        let hist_qkv_buf = MtlBuffer::from_slice(&ctx.device, &hist_qkv).unwrap();
        let tree_qkv_buf = MtlBuffer::from_slice(&ctx.device, &tree_qkv).unwrap();
        let qn_buf = MtlBuffer::from_slice(&ctx.device, &q_norm_p1).unwrap();
        let kn_buf = MtlBuffer::from_slice(&ctx.device, &k_norm_p1).unwrap();
        let dummy = MtlBuffer::alloc(&ctx.device, 64).unwrap();

        // Populate history KV cache [0..base_pos)
        let kc_base = MtlBuffer::alloc(&ctx.device, 2 * k_cap * 128).unwrap();
        let ks_base = MtlBuffer::alloc(&ctx.device, 2 * k_cap * 4 * 2).unwrap();
        let vc_base = MtlBuffer::alloc(&ctx.device, 2 * k_cap * 128).unwrap();
        let vs_base = MtlBuffer::alloc(&ctx.device, 2 * k_cap * 4 * 2).unwrap();
        let q_tmp = MtlBuffer::alloc(&ctx.device, 16 * base_pos * 256 * 2).unwrap();
        let g_tmp = MtlBuffer::alloc(&ctx.device, base_pos * 4096 * 2).unwrap();
        {
            let prep_h = QsaPrepPackParams {
                t: base_pos as u32,
                pos0: 0,
                k_cap: k_cap as u32,
                q_row_stride: 9216,
                k_row_stride: 9216,
                v_row_stride: 9216,
                eps: NORM_EPS,
                neg_log2_step: QSA_NEG_LOG2_STEP,
            };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_prep_seq,
                &[
                    (hist_qkv_buf.raw(), 0),
                    (hist_qkv_buf.raw(), 8192 * 2),
                    (hist_qkv_buf.raw(), (8192 + 512) * 2),
                    (qn_buf.raw(), 0),
                    (kn_buf.raw(), 0),
                    (q_tmp.raw(), 0),
                    (g_tmp.raw(), 0),
                    (kc_base.raw(), 0),
                    (ks_base.raw(), 0),
                    (vc_base.raw(), 0),
                    (vs_base.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&prep_h))],
                (20, base_pos, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }
        let kc_hist_snap = kc_base.as_slice::<u8>(2 * k_cap * 128).to_vec();
        let ks_hist_snap = ks_base.as_slice::<u16>(2 * k_cap * 4).to_vec();
        let vc_hist_snap = vc_base.as_slice::<u8>(2 * k_cap * 128).to_vec();
        let vs_hist_snap = vs_base.as_slice::<u16>(2 * k_cap * 4).to_vec();

        // Run tree QSA verify
        let kc_tree = MtlBuffer::from_slice(&ctx.device, &kc_hist_snap).unwrap();
        let ks_tree = MtlBuffer::from_slice(&ctx.device, &ks_hist_snap).unwrap();
        let vc_tree = MtlBuffer::from_slice(&ctx.device, &vc_hist_snap).unwrap();
        let vs_tree = MtlBuffer::from_slice(&ctx.device, &vs_hist_snap).unwrap();
        let q_rot_tree = MtlBuffer::alloc(&ctx.device, 16 * t_len * 256 * 2).unwrap();
        let gate_tree = MtlBuffer::alloc(&ctx.device, t_len * 4096 * 2).unwrap();
        let out_tree = MtlBuffer::alloc(&ctx.device, t_len * 4096 * 2).unwrap();

        let mut depth_u32 = [0u32; 12];
        let mut anc_u32 = [0u32; 12];
        for i in 0..t_len {
            depth_u32[i] = tree.depth[i] as u32;
            anc_u32[i] = tree.anc_mask[i] as u32;
        }
        let prep_t = QsaTreePrepPackParams {
            t: t_len as u32,
            pos0: base_pos as u32,
            k_cap: k_cap as u32,
            q_row_stride: 9216,
            k_row_stride: 9216,
            v_row_stride: 9216,
            eps: NORM_EPS,
            neg_log2_step: QSA_NEG_LOG2_STEP,
            depth: depth_u32,
        };
        let attn_t = QsaTreeAttnParams {
            l_q: t_len as u32,
            k_cap: k_cap as u32,
            k_sel: QSA_K_SEL as i32,
            past_len: base_pos as i32,
            splits: 1,
            has_sparse: 0,
            has_gate: 1,
            scale: QSA_ATTN_SCALE,
            anc_mask: anc_u32,
        };
        {
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_prep_tree,
                &[
                    (tree_qkv_buf.raw(), 0),
                    (tree_qkv_buf.raw(), 8192 * 2),
                    (tree_qkv_buf.raw(), (8192 + 512) * 2),
                    (qn_buf.raw(), 0),
                    (kn_buf.raw(), 0),
                    (q_rot_tree.raw(), 0),
                    (gate_tree.raw(), 0),
                    (kc_tree.raw(), 0),
                    (ks_tree.raw(), 0),
                    (vc_tree.raw(), 0),
                    (vs_tree.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&prep_t))],
                (20, t_len, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_tree,
                &[
                    (q_rot_tree.raw(), 0),
                    (kc_tree.raw(), 0),
                    (ks_tree.raw(), 0),
                    (vc_tree.raw(), 0),
                    (vs_tree.raw(), 0),
                    (dummy.raw(), 0),
                    (gate_tree.raw(), 0),
                    (out_tree.raw(), 0),
                    (dummy.raw(), 0),
                    (dummy.raw(), 0),
                    (dummy.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&attn_t))],
                (1, 2, t_len),
                (32, 8, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }

        // Verify rescue branch path [0, 1, 2, 3, 9] matches sequential QSA output AND compacted KV 0-ULP!
        let rescue_path = [0usize, 1, 2, 3, 9];
        let p_len = rescue_path.len();
        let mut p_qkv = vec![0u16; p_len * 9216];
        for (m, &node) in rescue_path.iter().enumerate() {
            p_qkv[m * 9216..(m + 1) * 9216]
                .copy_from_slice(&tree_qkv[node * 9216..(node + 1) * 9216]);
        }
        let p_qkv_buf = MtlBuffer::from_slice(&ctx.device, &p_qkv).unwrap();
        let kc_seq = MtlBuffer::from_slice(&ctx.device, &kc_hist_snap).unwrap();
        let ks_seq = MtlBuffer::from_slice(&ctx.device, &ks_hist_snap).unwrap();
        let vc_seq = MtlBuffer::from_slice(&ctx.device, &vc_hist_snap).unwrap();
        let vs_seq = MtlBuffer::from_slice(&ctx.device, &vs_hist_snap).unwrap();
        let q_rot_seq = MtlBuffer::alloc(&ctx.device, 16 * p_len * 256 * 2).unwrap();
        let gate_seq = MtlBuffer::alloc(&ctx.device, p_len * 4096 * 2).unwrap();
        let out_seq = MtlBuffer::alloc(&ctx.device, p_len * 4096 * 2).unwrap();

        let prep_s = QsaPrepPackParams {
            t: p_len as u32,
            pos0: base_pos as u32,
            k_cap: k_cap as u32,
            q_row_stride: 9216,
            k_row_stride: 9216,
            v_row_stride: 9216,
            eps: NORM_EPS,
            neg_log2_step: QSA_NEG_LOG2_STEP,
        };
        let attn_s = QsaTq4AttnParams {
            l_q: p_len as u32,
            k_cap: k_cap as u32,
            k_sel: QSA_K_SEL as i32,
            past_len: base_pos as i32,
            splits: 1,
            has_sparse: 0,
            has_gate: 1,
            scale: QSA_ATTN_SCALE,
        };
        let mut path_u32 = [0u32; 12];
        for (m, &node) in rescue_path.iter().enumerate() {
            path_u32[m] = node as u32;
        }
        let comp_p = QsaTreeCompactParams {
            pos0: base_pos as u32,
            k_cap: k_cap as u32,
            n_acc: p_len as u32,
            pad: 0,
            path: path_u32,
        };
        {
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_2d(
                &enc,
                pso_prep_seq,
                &[
                    (p_qkv_buf.raw(), 0),
                    (p_qkv_buf.raw(), 8192 * 2),
                    (p_qkv_buf.raw(), (8192 + 512) * 2),
                    (qn_buf.raw(), 0),
                    (kn_buf.raw(), 0),
                    (q_rot_seq.raw(), 0),
                    (gate_seq.raw(), 0),
                    (kc_seq.raw(), 0),
                    (ks_seq.raw(), 0),
                    (vc_seq.raw(), 0),
                    (vs_seq.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&prep_s))],
                (20, p_len, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_seq,
                &[
                    (q_rot_seq.raw(), 0),
                    (kc_seq.raw(), 0),
                    (ks_seq.raw(), 0),
                    (vc_seq.raw(), 0),
                    (vs_seq.raw(), 0),
                    (dummy.raw(), 0),
                    (gate_seq.raw(), 0),
                    (out_seq.raw(), 0),
                    (dummy.raw(), 0),
                    (dummy.raw(), 0),
                    (dummy.raw(), 0),
                ],
                &[(11, bytemuck::bytes_of(&attn_s))],
                (1, 2, p_len),
                (32, 8, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_compact,
                &[
                    (kc_tree.raw(), 0),
                    (ks_tree.raw(), 0),
                    (vc_tree.raw(), 0),
                    (vs_tree.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&comp_p))],
                (2, 1, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }

        // 1. Attention outputs along rescue path match sequential within <= 1 BF16 ULP!
        let y_t = out_tree.as_slice::<u16>(t_len * 4096);
        let y_s = out_seq.as_slice::<u16>(p_len * 4096);
        for (m, &node) in rescue_path.iter().enumerate() {
            let mut max_ulp = 0u16;
            for c in 0..4096 {
                let au = y_t[node * 4096 + c];
                let bu = y_s[m * 4096 + c];
                let ulp = if (au ^ bu) & 0x8000 == 0 {
                    au.abs_diff(bu)
                } else {
                    (au & 0x7FFF).saturating_add(bu & 0x7FFF)
                };
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
            }
            assert!(
                max_ulp <= 1,
                "QSA tree attn mismatch at rescue node={node} (m={m}): max_bf16_ulp={max_ulp}"
            );
        }

        // 2. Compacted TQ4 KV slots [0..base_pos + p_len) are 0-ULP bit-identical to sequential!
        let end_tok = base_pos + p_len;
        for h in 0..2 {
            let c_base = h * k_cap * 128;
            let s_base = h * k_cap * 4;
            assert_eq!(
                &kc_tree.as_slice::<u8>(2 * k_cap * 128)[c_base..c_base + end_tok * 128],
                &kc_seq.as_slice::<u8>(2 * k_cap * 128)[c_base..c_base + end_tok * 128],
                "compacted k_codes mismatch for head {h}"
            );
            assert_eq!(
                &vc_tree.as_slice::<u8>(2 * k_cap * 128)[c_base..c_base + end_tok * 128],
                &vc_seq.as_slice::<u8>(2 * k_cap * 128)[c_base..c_base + end_tok * 128],
                "compacted v_codes mismatch for head {h}"
            );
            assert_eq!(
                &ks_tree.as_slice::<u16>(2 * k_cap * 4)[s_base..s_base + end_tok * 4],
                &ks_seq.as_slice::<u16>(2 * k_cap * 4)[s_base..s_base + end_tok * 4],
                "compacted k_scales mismatch for head {h}"
            );
            assert_eq!(
                &vs_tree.as_slice::<u16>(2 * k_cap * 4)[s_base..s_base + end_tok * 4],
                &vs_seq.as_slice::<u16>(2 * k_cap * 4)[s_base..s_base + end_tok * 4],
                "compacted v_scales mismatch for head {h}"
            );
        }
    }

    fn make_synthetic_lut_and_experts(
        seed: &mut u64,
        n_experts: usize,
    ) -> (Vec<u16>, Vec<u8>) {
        // 328 half4 entries (1,312 f16s) with modest bounded magnitudes.
        let mut lut_f16 = vec![0u16; 328 * 4];
        for v in &mut lut_f16 {
            *v = f16::from_f32(lcg_next(seed) * 0.5).to_bits();
        }
        let stride = crate::format::EXPERT_STRIDE_BYTES;
        let mut experts = vec![0u8; n_experts * stride];
        for e in 0..n_experts {
            let base = e * stride;
            // Populate gu_lo (524,288 B), gu_hi (65,536 B), gu_sc (16,384 B)
            // and dn_lo (262,144 B), dn_hi (32,768 B), dn_sc (8,192 B).
            // Keeping lo bytes in 0..71 ensures every 9-bit LUT index (lo | (hi<<8)) < 328!
            for b in &mut experts[base..base + 524_288] {
                *b = ((lcg_next(seed) * 0.5 + 0.5) * 70.0) as u8;
            }
            for b in &mut experts[base + 524_288..base + 589_824] {
                *b = ((lcg_next(seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            for sc_i in 0..(16_384 / 2) {
                let bits = f16::from_f32(0.01 + 0.04 * (lcg_next(seed) * 0.5 + 0.5)).to_bits();
                let off = base + 589_824 + sc_i * 2;
                experts[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
            for b in &mut experts[base + 606_208..base + 868_352] {
                *b = ((lcg_next(seed) * 0.5 + 0.5) * 70.0) as u8;
            }
            for b in &mut experts[base + 868_352..base + 901_120] {
                *b = ((lcg_next(seed) * 0.5 + 0.5) * 255.0) as u8;
            }
            for sc_i in 0..(8_192 / 2) {
                let bits = f16::from_f32(0.01 + 0.04 * (lcg_next(seed) * 0.5 + 0.5)).to_bits();
                let off = base + 901_120 + sc_i * 2;
                experts[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        (lut_f16, experts)
    }

    #[test]
    fn progressive_ssd_moe_prefix_resume_bit_exact_t1() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("pup_moe_t1_reduce_combine_inject").unwrap();
        let pso_pre = ctx.pipeline("pup_moe_t1_reduce_prefix").unwrap();
        let pso_res = ctx.pipeline("pup_moe_t1_reduce_resume_inject").unwrap();

        let mut seed = 0xA804_7900_A6DE_644Cu64;
        let mut dn_host = vec![0.0f32; 8 * 2048];
        for v in &mut dn_host {
            *v = lcg_next(&mut seed) * 2.5;
        }
        let mut w_host = [0.0f32; 8];
        let mut w_sum = 0.0f32;
        for w in &mut w_host {
            *w = 0.05 + 0.25 * (lcg_next(&mut seed) * 0.5 + 0.5);
            w_sum += *w;
        }
        for w in &mut w_host {
            *w /= w_sum;
        }
        let mut sh_host = vec![0u16; 2048];
        for v in &mut sh_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 1.5);
        }
        let sg_host = [0.63125f32];
        let inj_host = [
            f32_to_bf16_rne(0.25),
            f32_to_bf16_rne(-0.4),
            f32_to_bf16_rne(0.75),
            f32_to_bf16_rne(0.125),
        ];
        let mut h_init = vec![0u16; 8192];
        for v in &mut h_init {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 3.0);
        }

        let dn_buf = MtlBuffer::from_slice(&ctx.device, &dn_host).unwrap();
        let w_buf = MtlBuffer::from_slice(&ctx.device, &w_host).unwrap();
        let sh_buf = MtlBuffer::from_slice(&ctx.device, &sh_host).unwrap();
        let sg_buf = MtlBuffer::from_slice(&ctx.device, &sg_host).unwrap();
        let inj_buf = MtlBuffer::from_slice(&ctx.device, &inj_host).unwrap();
        let acc_buf = MtlBuffer::alloc(&ctx.device, 2048 * 4).unwrap();
        let h_ref = MtlBuffer::alloc(&ctx.device, 8192 * 2).unwrap();
        let h_prog = MtlBuffer::alloc(&ctx.device, 8192 * 2).unwrap();

        for do_inject in [0u32, 1u32] {
            let out_elems = if do_inject != 0 { 8192 } else { 2048 };
            for prefix_len in [0u32, 1, 3, 5, 7, 8] {
                h_ref.as_mut_slice::<u16>(8192).copy_from_slice(&h_init);
                h_prog.as_mut_slice::<u16>(8192).copy_from_slice(&h_init);

                let comb_p = PupMoeExecParams {
                    top_k: 8,
                    use_slot_map: 1,
                    do_inject,
                    t: 1,
                    apply_sgate_sigmoid: 0,
                };
                let pre_p = PupMoeProgReduceParams {
                    prefix_len,
                    do_inject: 0,
                    pad0: 0,
                    pad1: 0,
                };
                let res_p = PupMoeProgReduceParams {
                    prefix_len,
                    do_inject,
                    pad0: 0,
                    pad1: 0,
                };

                let cb = ctx.new_command_buffer();
                let enc = MetalContext::new_serial_encoder(&cb);
                MetalContext::dispatch_1d(
                    &enc,
                    pso_ref,
                    &[
                        (dn_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (sh_buf.raw(), 0),
                        (sg_buf.raw(), 0),
                        (inj_buf.raw(), 0),
                        (h_ref.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&comb_p))],
                    (8, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_pre,
                    &[
                        (dn_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (sh_buf.raw(), 0),
                        (sg_buf.raw(), 0),
                        (acc_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&pre_p))],
                    (8, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    pso_res,
                    &[
                        (dn_buf.raw(), 0),
                        (w_buf.raw(), 0),
                        (acc_buf.raw(), 0),
                        (inj_buf.raw(), 0),
                        (h_prog.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&res_p))],
                    (8, 1, 1),
                    (256, 1, 1),
                );
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();

                assert_eq!(
                    h_prog.as_slice::<u16>(out_elems),
                    h_ref.as_slice::<u16>(out_elems),
                    "progressive SSD MoE prefix+resume must be 0-ULP bit-exact (prefix_len={prefix_len}, do_inject={do_inject})"
                );
            }
        }
    }

    #[test]
    fn short_prefill_moe_parity_t12_t32_t64() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_cs = ctx.pipeline("pup_moe_prefill_counting_sort_tiles").unwrap();
        let pso_mma_gu = ctx.pipeline("pup_moe_prefill_mma_gu").unwrap();
        let pso_mma_dn = ctx.pipeline("pup_moe_prefill_mma_dn").unwrap();
        let pso_sp_gu = ctx.pipeline("pup_moe_short_prefill_gu").unwrap();
        let pso_sp_dn = ctx.pipeline("pup_moe_short_prefill_dn").unwrap();
        let pso_mid = ctx.pipeline("pup_swiglu_wht512_signs").unwrap();

        let mut seed = 0xEA6A_2584_C901_E30Fu64;
        // 16 distinct experts ensure tiles span cnt==1, cnt==2, and cnt>=3..32 across T=12,32,64!
        let n_experts = 16usize;
        let (lut_f16, experts) = make_synthetic_lut_and_experts(&mut seed, n_experts);
        let mut signs_512 = vec![0.0f32; 512];
        for s in &mut signs_512 {
            *s = if lcg_next(&mut seed) >= 0.0 { 1.0 } else { -1.0 };
        }
        let mut slot_map_host = [crate::expert_cache::UNMAPPED_SLOT; 256];
        for i in 0..n_experts {
            slot_map_host[i] = i as u32;
        }

        let lut_buf = MtlBuffer::from_slice(&ctx.device, &lut_f16).unwrap();
        let exp_buf = MtlBuffer::from_slice(&ctx.device, &experts).unwrap();
        let signs_buf = MtlBuffer::from_slice(&ctx.device, &signs_512).unwrap();
        let sm_buf = MtlBuffer::from_slice(&ctx.device, &slot_map_host).unwrap();

        for &t_len in &[12usize, 32, 64] {
            let mut x_host = vec![0u16; t_len * 2048];
            for v in &mut x_host {
                *v = f16::from_f32(lcg_next(&mut seed) * 0.25).to_bits();
            }
            // Generate valid unique-per-token top-8 expert IDs in 0..n_experts.
            let mut top_idx_host = vec![0u32; t_len * 8];
            for tok in 0..t_len {
                let mut picked = [false; 16];
                for k in 0..8 {
                    let mut e = (((lcg_next(&mut seed) * 0.5 + 0.5) * 16.0) as usize).min(15);
                    while picked[e] {
                        e = (e + 1) % n_experts;
                    }
                    picked[e] = true;
                    top_idx_host[tok * 8 + k] = e as u32;
                }
            }

            let max_tiles = 256 + (t_len * 8) / 32;
            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
            let top_idx_buf = MtlBuffer::from_slice(&ctx.device, &top_idx_host).unwrap();
            let sorted_tok = MtlBuffer::alloc(&ctx.device, t_len * 8 * 4).unwrap();
            let inv_perm = MtlBuffer::alloc(&ctx.device, t_len * 8 * 4).unwrap();
            let n_tiles_buf = MtlBuffer::alloc(&ctx.device, 3 * 4).unwrap();
            let tile_e = MtlBuffer::alloc(&ctx.device, max_tiles * 2).unwrap();
            let tile_off = MtlBuffer::alloc(&ctx.device, max_tiles * 4).unwrap();
            let tile_cnt = MtlBuffer::alloc(&ctx.device, max_tiles * 2).unwrap();

            let gu_mma = MtlBuffer::alloc(&ctx.device, t_len * 8 * 1024 * 4).unwrap();
            let gu_sp = MtlBuffer::alloc(&ctx.device, t_len * 8 * 1024 * 4).unwrap();
            let mid_mma = MtlBuffer::alloc(&ctx.device, t_len * 8 * 512 * 2).unwrap();
            let mid_sp = MtlBuffer::alloc(&ctx.device, t_len * 8 * 512 * 2).unwrap();
            let dn_mma = MtlBuffer::alloc(&ctx.device, t_len * 8 * 2048 * 4).unwrap();
            let dn_sp = MtlBuffer::alloc(&ctx.device, t_len * 8 * 2048 * 4).unwrap();

            let route_p = PupRouteParams {
                t: t_len as u32,
                norm_topk: 1,
                pad0: 0,
                pad1: 0,
            };
            let exec_p = PupMoeExecParams {
                top_k: 8,
                use_slot_map: 1,
                do_inject: 0,
                t: t_len as u32,
                apply_sgate_sigmoid: 0,
            };
            let mid_p = PupWhtParams {
                rows: (t_len * 8) as u32,
                in_dim: 512,
            };
            let dispatch_tiles = (t_len * 8).min(max_tiles);

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_cs,
                &[
                    (top_idx_buf.raw(), 0),
                    (sorted_tok.raw(), 0),
                    (inv_perm.raw(), 0),
                    (n_tiles_buf.raw(), 0),
                    (tile_e.raw(), 0),
                    (tile_off.raw(), 0),
                    (tile_cnt.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&route_p))],
                (1, 1, 1),
                (512, 1, 1),
            );
            // Reference MMA prefill path
            MetalContext::dispatch_2d(
                &enc,
                pso_mma_gu,
                &[
                    (x_buf.raw(), 0),
                    (n_tiles_buf.raw(), 0),
                    (tile_e.raw(), 0),
                    (tile_off.raw(), 0),
                    (tile_cnt.raw(), 0),
                    (sorted_tok.raw(), 0),
                    (exp_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (gu_mma.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&exec_p))],
                (16, dispatch_tiles, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_mid,
                &[
                    (gu_mma.raw(), 0),
                    (signs_buf.raw(), 0),
                    (mid_mma.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (t_len * 8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_mma_dn,
                &[
                    (mid_mma.raw(), 0),
                    (n_tiles_buf.raw(), 0),
                    (tile_e.raw(), 0),
                    (tile_off.raw(), 0),
                    (tile_cnt.raw(), 0),
                    (exp_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (dn_mma.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (32, dispatch_tiles, 1),
                (128, 1, 1),
            );
            // Grouped short-prefill MoE path
            MetalContext::dispatch_2d(
                &enc,
                pso_sp_gu,
                &[
                    (x_buf.raw(), 0),
                    (n_tiles_buf.raw(), 0),
                    (tile_e.raw(), 0),
                    (tile_off.raw(), 0),
                    (tile_cnt.raw(), 0),
                    (sorted_tok.raw(), 0),
                    (exp_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (gu_sp.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&exec_p))],
                (8, dispatch_tiles, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_mid,
                &[(gu_sp.raw(), 0), (signs_buf.raw(), 0), (mid_sp.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mid_p))],
                (t_len * 8, 1, 1),
                (32, 1, 1),
            );
            MetalContext::dispatch_2d(
                &enc,
                pso_sp_dn,
                &[
                    (mid_sp.raw(), 0),
                    (n_tiles_buf.raw(), 0),
                    (tile_e.raw(), 0),
                    (tile_off.raw(), 0),
                    (tile_cnt.raw(), 0),
                    (exp_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (dn_sp.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&exec_p))],
                (16, dispatch_tiles, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let check_f32 = |label: &str, a: &[f32], b: &[f32]| {
                let mut max_abs = 0.0f32;
                let mut sum_err_sq = 0.0f64;
                let mut sum_ref_sq = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    assert!(x.is_finite() && y.is_finite(), "{label} T={t_len} non-finite");
                    let d = (x - y).abs();
                    max_abs = max_abs.max(d);
                    sum_err_sq += (d as f64) * (d as f64);
                    sum_ref_sq += (x as f64) * (x as f64);
                }
                let rel_rmse = (sum_err_sq.sqrt() / (sum_ref_sq.sqrt() + 1e-12)) as f32;
                assert!(
                    rel_rmse < 5e-3 && max_abs < 5e-2,
                    "{label} T={t_len} parity mismatch: rel_rmse={rel_rmse:.3e} max_abs={max_abs:.3e}"
                );
            };
            check_f32(
                "pup_moe_short_prefill_gu",
                gu_mma.as_slice::<f32>(t_len * 8 * 1024),
                gu_sp.as_slice::<f32>(t_len * 8 * 1024),
            );
            check_f32(
                "pup_moe_short_prefill_dn",
                dn_mma.as_slice::<f32>(t_len * 8 * 2048),
                dn_sp.as_slice::<f32>(t_len * 8 * 2048),
            );
        }
    }

    #[test]
    fn nontemporal_loads_bit_exact_parity() {
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_gu_std = ctx.pipeline("pup_moe_gu_t1").unwrap();
        let pso_gu_nt = ctx.pipeline("pup_moe_gu_t1_nt").unwrap();
        let pso_dn_std = ctx.pipeline("pup_moe_dn2d_t1").unwrap();
        let pso_dn_nt = ctx.pipeline("pup_moe_dn2d_t1_nt").unwrap();
        let pso_q8_std = ctx.pipeline("q8_gemv_t1_shortk").unwrap();
        let pso_q8_nt = ctx.pipeline("q8_gemv_t1_shortk_nt").unwrap();

        let mut seed = 0x1513_CAFE_0000_0001u64;
        let (lut_f16, experts) = make_synthetic_lut_and_experts(&mut seed, 8);
        let mut x_rot = vec![0u16; 2048];
        for v in &mut x_rot {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.3).to_bits();
        }
        let mut mid_rot = vec![0u16; 8 * 512];
        for v in &mut mid_rot {
            *v = f16::from_f32(lcg_next(&mut seed) * 0.3).to_bits();
        }
        let exp_ids = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let mut sm_host = [0u32; 256];
        for i in 0..8 {
            sm_host[i] = i as u32;
        }

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_rot).unwrap();
        let mid_buf = MtlBuffer::from_slice(&ctx.device, &mid_rot).unwrap();
        let ids_buf = MtlBuffer::from_slice(&ctx.device, &exp_ids).unwrap();
        let exp_buf = MtlBuffer::from_slice(&ctx.device, &experts).unwrap();
        let lut_buf = MtlBuffer::from_slice(&ctx.device, &lut_f16).unwrap();
        let sm_buf = MtlBuffer::from_slice(&ctx.device, &sm_host).unwrap();
        let gu_std = MtlBuffer::alloc(&ctx.device, 8 * 1024 * 4).unwrap();
        let gu_nt = MtlBuffer::alloc(&ctx.device, 8 * 1024 * 4).unwrap();
        let dn_std = MtlBuffer::alloc(&ctx.device, 8 * 2048 * 4).unwrap();
        let dn_nt = MtlBuffer::alloc(&ctx.device, 8 * 2048 * 4).unwrap();

        let exec_p = PupMoeExecParams {
            top_k: 8,
            use_slot_map: 1,
            do_inject: 0,
            t: 1,
            apply_sgate_sigmoid: 0,
        };

        // Q8 GEMV T=1 shortk vs shortk_nt
        let (m, n) = (256usize, 2048usize);
        let mut q8_x = vec![0u16; n];
        for v in &mut q8_x {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.25);
        }
        let mut q8_q = vec![0u8; m * n];
        for q in &mut q8_q {
            *q = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
        }
        let mut q8_s = vec![0u16; m * (n / 128)];
        for s in &mut q8_s {
            *s = f16::from_f32(0.002 + 0.008 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        let q8_x_buf = MtlBuffer::from_slice(&ctx.device, &q8_x).unwrap();
        let q8_q_buf = MtlBuffer::from_slice(&ctx.device, &q8_q).unwrap();
        let q8_s_buf = MtlBuffer::from_slice(&ctx.device, &q8_s).unwrap();
        let q8_y_std = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();
        let q8_y_nt = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();
        let q8_p = Q8GemvParams {
            m: m as u32,
            n: n as u32,
            b: 1,
            out_f32: 0,
        };

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        for (pso, out_b) in [(pso_gu_std, &gu_std), (pso_gu_nt, &gu_nt)] {
            MetalContext::dispatch_2d(
                &enc,
                pso,
                &[
                    (x_buf.raw(), 0),
                    (ids_buf.raw(), 0),
                    (exp_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (out_b.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (128, 1, 1),
            );
        }
        for (pso, out_b) in [(pso_dn_std, &dn_std), (pso_dn_nt, &dn_nt)] {
            MetalContext::dispatch_2d(
                &enc,
                pso,
                &[
                    (mid_buf.raw(), 0),
                    (ids_buf.raw(), 0),
                    (exp_buf.raw(), 0),
                    (lut_buf.raw(), 0),
                    (sm_buf.raw(), 0),
                    (out_b.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&exec_p))],
                (8, 8, 1),
                (256, 1, 1),
            );
        }
        for (pso, out_b) in [(pso_q8_std, &q8_y_std), (pso_q8_nt, &q8_y_nt)] {
            MetalContext::dispatch_1d(
                &enc,
                pso,
                &[
                    (q8_x_buf.raw(), 0),
                    (q8_q_buf.raw(), 0),
                    (q8_s_buf.raw(), 0),
                    (out_b.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&q8_p))],
                (m.div_ceil(8), 1, 1),
                (32, 1, 1),
            );
        }
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        assert_eq!(
            gu_nt.as_slice::<u32>(8 * 1024),
            gu_std.as_slice::<u32>(8 * 1024),
            "pup_moe_gu_t1_nt must be 0-ULP bit-exact"
        );
        assert_eq!(
            dn_nt.as_slice::<u32>(8 * 2048),
            dn_std.as_slice::<u32>(8 * 2048),
            "pup_moe_dn2d_t1_nt must be 0-ULP bit-exact"
        );
        assert_eq!(
            q8_y_nt.as_slice::<u16>(m),
            q8_y_std.as_slice::<u16>(m),
            "q8_gemv_t1_shortk_nt must be 0-ULP bit-exact"
        );
    }

    #[test]
    fn qsa_topk_1024_env_and_gpu_indexer_parity() {
        assert_eq!(parse_pups_qsa_topk_env("512"), Some(512));
        assert_eq!(parse_pups_qsa_topk_env("1024"), Some(1024));
        assert_eq!(parse_pups_qsa_topk_env("2048"), Some(2048));
        assert_eq!(parse_pups_qsa_topk_env("9999"), Some(PUPS_QSA_TOPK_MAX));
        assert_eq!(parse_pups_qsa_topk_env("0"), None);
        assert_eq!(parse_pups_qsa_topk_env("abc"), None);

        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_std = ctx.pipeline("qsa_indexer_score_topk").unwrap();
        let pso_p1 = ctx.pipeline("qsa_indexer_score_topk_split_p1").unwrap();
        let pso_p2 = ctx.pipeline("qsa_indexer_score_topk_split_merge").unwrap();

        let n_blks = 4096usize;
        let k_sel = 1024usize;
        let mut seed = 0xE3B3_1024_5678_9ABCu64;
        let mut scores = vec![0.0f32; n_blks];
        for (i, s) in scores.iter_mut().enumerate() {
            // Unique scores so top-1024 set is uniquely determined.
            *s = lcg_next(&mut seed) * 10.0 + (i as f32) * 1e-6;
        }

        let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut expected: Vec<u32> = ranked[..k_sel].iter().map(|&(i, _)| i as u32).collect();
        expected.sort_unstable();

        let scores_buf = MtlBuffer::from_slice(&ctx.device, &scores).unwrap();
        let sel_std = MtlBuffer::alloc(&ctx.device, k_sel * 4).unwrap();
        let sel_split = MtlBuffer::alloc(&ctx.device, k_sel * 4).unwrap();
        let hist_buf = MtlBuffer::alloc(&ctx.device, 16 * 2048 * 4).unwrap();

        let idx_p = QsaIdxScoreTopkParams {
            t: 1,
            n_blks: n_blks as u32,
            k_sel: k_sel as u32,
            pos0: (n_blks * 4) as i32,
            q_raw_stride: 640,
            eps: NORM_EPS,
            neg_log2_step: QSA_NEG_LOG2_STEP,
            pad: 0,
        };

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso_std,
            &[(scores_buf.raw(), 0), (sel_std.raw(), 0)],
            &[(2, bytemuck::bytes_of(&idx_p))],
            (1, 1, 1),
            (256, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_p1,
            &[(scores_buf.raw(), 0), (hist_buf.raw(), 0)],
            &[(2, bytemuck::bytes_of(&idx_p))],
            (16, 1, 1),
            (256, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc,
            pso_p2,
            &[
                (scores_buf.raw(), 0),
                (hist_buf.raw(), 0),
                (sel_split.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&idx_p))],
            (1, 1, 1),
            (256, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let mut got_std = sel_std.as_slice::<u32>(k_sel).to_vec();
        got_std.sort_unstable();
        let mut got_split = sel_split.as_slice::<u32>(k_sel).to_vec();
        got_split.sort_unstable();
        assert_eq!(
            got_std, expected,
            "qsa_indexer_score_topk at k_sel=1024 must match exact CPU top-1024"
        );
        assert_eq!(
            got_split, expected,
            "qsa_indexer_score_topk_split_p1+merge at k_sel=1024 must match exact CPU top-1024"
        );
    }

    #[test]
    fn q8_gemv_2row_m3_apple9_gate_and_live_metal_0ulp_parity() {
        // 1. Verify Apple9+ (`arch_gen >= 15`) shape gate for `(>=8192, 2048)` and `(2048, 4096)`.
        assert!(!should_use_q8_gemv_2row_m3(13, 12288, 2048));
        assert!(!should_use_q8_gemv_2row_m3(14, 12288, 2048));
        assert!(should_use_q8_gemv_2row_m3(15, 8192, 2048));
        assert!(should_use_q8_gemv_2row_m3(15, 9216, 2048));
        assert!(should_use_q8_gemv_2row_m3(15, 12288, 2048));
        assert!(should_use_q8_gemv_2row_m3(15, 2048, 4096));
        assert!(should_use_q8_gemv_2row_m3(16, 12288, 2048));
        assert!(!should_use_q8_gemv_2row_m3(15, 4096, 2048));
        assert!(!should_use_q8_gemv_2row_m3(15, 512, 2048));
        assert!(!should_use_q8_gemv_2row_m3(15, 2048, 2048));

        // 2. Live Metal GPU 0-ULP bit-exact parity against `q8_gemv_t1` across all target + edge shapes!
        let Some(ctx) = test_metal_ctx() else {
            return;
        };
        let pso_ref = ctx.pipeline("q8_gemv_t1").unwrap();
        let pso_m3 = ctx.pipeline("q8_gemv_2row_m3").unwrap();

        let mut seed = 0xA991_E903_BEEF_CAFEu64;
        for &(m, n) in &[
            (135usize, 640usize),
            (2048, 4096),
            (8192, 2048),
            (9216, 2048),
            (12288, 2048),
        ] {
            let n_groups = n / 128;
            let mut x_host = vec![0u16; n];
            for v in &mut x_host {
                *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.5);
            }
            let mut q_host = vec![0u8; m * n];
            for v in &mut q_host {
                *v = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
            }
            let mut s_host = vec![0u16; m * n_groups];
            for v in &mut s_host {
                *v = f16::from_f32(0.002 + 0.01 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
            }

            let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host).unwrap();
            let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
            let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
            let y_ref = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();
            let y_m3 = MtlBuffer::alloc(&ctx.device, m * 2).unwrap();

            let p = Q8GemvParams {
                m: m as u32,
                n: n as u32,
                b: 1,
                out_f32: 0,
            };
            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_ref,
                &[
                    (x_buf.raw(), 0),
                    (q_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (y_ref.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_m3,
                &[
                    (x_buf.raw(), 0),
                    (q_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (y_m3.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(2), 1, 1),
                (128, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let ref_s = y_ref.as_slice::<u16>(m);
            let m3_s = y_m3.as_slice::<u16>(m);
            for i in 0..m {
                assert_eq!(
                    m3_s[i], ref_s[i],
                    "q8_gemv_2row_m3 must be 0-ULP bit-identical to q8_gemv_t1 at (M={m}, N={n}) row={i}"
                );
            }
        }
    }

    #[test]
    fn causal_chunk_pair_ane_pipeline_scheduling_and_parity() {
        use crate::ane::CausalChunkPair;
        // 1. Scheduling verification across pp512, pp1024, pp2048, and non-multiple prompts.
        let p1024 = plan_causal_chunk_pairs(1024, 512, true);
        assert!(p1024.has_pairs());
        assert_eq!(p1024.chunk_len, 512);
        assert!(PupAnePrefill::is_bucket(p1024.chunk_len));
        assert_eq!(
            p1024.pairs,
            vec![CausalChunkPair {
                chunk0_start: 0,
                chunk0_len: 512,
                chunk1_start: 512,
                chunk1_len: 512,
            }]
        );
        assert_eq!(p1024.tail_len, 0);

        let p2048 = plan_causal_chunk_pairs(2048, 512, true);
        assert_eq!(p2048.pairs.len(), 2);
        assert_eq!(p2048.tail_len, 0);

        // 2. Live ANE/GPU chunk-pair projection overlap parity (skips gracefully if ANE unavailable).
        let Some(mut ctx) = test_metal_ctx() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };
        let Ok(bridge) = AneBridgePipelines::compile(&mut ctx) else {
            return;
        };
        let mut db = AneDoubleBufPool::new(rt);
        let t_len = 256usize;
        let k_dim = 2048usize;
        let m_full = 1024usize;
        let ane_rows = 512usize;
        let gpu_rows = m_full - ane_rows;
        if db
            .prepare_next_slot(&ctx.device, t_len, k_dim, ane_rows, 1, 1)
            .is_err()
        {
            return;
        }

        let mut seed = 0x2B73_D25A_6808_1024u64;
        let mut x0_host = vec![0u16; t_len * k_dim];
        let mut x1_host = vec![0u16; t_len * k_dim];
        for v in &mut x0_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.2);
        }
        for v in &mut x1_host {
            *v = f32_to_bf16_rne(lcg_next(&mut seed) * 0.2);
        }
        let mut q_host = vec![0u8; m_full * k_dim];
        for v in &mut q_host {
            *v = ((lcg_next(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
        }
        let mut s_host = vec![0u16; m_full * (k_dim / 128)];
        for v in &mut s_host {
            *v = f16::from_f32(0.002 + 0.006 * (lcg_next(&mut seed) * 0.5 + 0.5)).to_bits();
        }

        let x0_buf = MtlBuffer::from_slice(&ctx.device, &x0_host).unwrap();
        let x1_buf = MtlBuffer::from_slice(&ctx.device, &x1_host).unwrap();
        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_host).unwrap();
        let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host).unwrap();
        let y0_gpu = MtlBuffer::alloc(&ctx.device, t_len * m_full * 2).unwrap();
        let y1_ref = MtlBuffer::alloc(&ctx.device, t_len * m_full * 2).unwrap();
        let y1_pipe = MtlBuffer::alloc(&ctx.device, t_len * m_full * 2).unwrap();

        // Prepare `chunk_1` ANE slice & launch asynchronously while GPU runs full `chunk_0`!
        let (slot, pref) = db
            .prepare_next_slot(&ctx.device, t_len, k_dim, ane_rows, 1, 1)
            .unwrap();
        let x_surf = pref.x_surfs()[0].mtl_buf().clone();
        let w_surf = pref.w_surfs()[0].mtl_buf().clone();
        let cb_prep = ctx.new_command_buffer();
        let enc_prep = MetalContext::new_serial_encoder(&cb_prep);
        bridge.encode_bf16_to_fp16_tile(&enc_prep, &x1_buf, 0, &x_surf, t_len, k_dim, 0, k_dim);
        bridge
            .encode_dequant_q8_tile(
                &enc_prep, &q_buf, 0, &s_buf, 0, &w_surf, m_full, k_dim, gpu_rows, 0, ane_rows,
                k_dim,
            )
            .unwrap();
        enc_prep.endEncoding();
        cb_prep.commit();
        cb_prep.waitUntilCompleted();

        let frame = db.submit_eval_async(slot, 1);

        // Concurrently run GPU `chunk_0` + reference `chunk_1`!
        let pso_gemm = ctx.pipeline("q8_gemm_prefill").unwrap();
        let p_full = Q8GemvParams {
            m: m_full as u32,
            n: k_dim as u32,
            b: t_len as u32,
            out_f32: 0,
        };
        let cb_gpu = ctx.new_command_buffer();
        let enc_gpu = MetalContext::new_serial_encoder(&cb_gpu);
        MetalContext::dispatch_2d(
            &enc_gpu,
            pso_gemm,
            &[(x0_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y0_gpu.raw(), 0)],
            &[(4, bytemuck::bytes_of(&p_full))],
            (m_full.div_ceil(64), t_len.div_ceil(32), 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_2d(
            &enc_gpu,
            pso_gemm,
            &[(x1_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y1_ref.raw(), 0)],
            &[(4, bytemuck::bytes_of(&p_full))],
            (m_full.div_ceil(64), t_len.div_ceil(32), 1),
            (128, 1, 1),
        );
        enc_gpu.endEncoding();
        cb_gpu.commit();

        let _ = db.wait_eval(frame).unwrap();
        let y_ane = db.slot(slot).y_surfs()[0].mtl_buf().clone();

        // Combine `chunk_1`'s GPU `[0..gpu_rows)` + overlapped ANE `[gpu_rows..m_full)`.
        let p_top = Q8GemvParams {
            m: gpu_rows as u32,
            n: k_dim as u32,
            b: t_len as u32,
            out_f32: m_full as u32,
        };
        let cb_c1 = ctx.new_command_buffer();
        let enc_c1 = MetalContext::new_serial_encoder(&cb_c1);
        MetalContext::dispatch_2d(
            &enc_c1,
            pso_gemm,
            &[(x1_buf.raw(), 0), (q_buf.raw(), 0), (s_buf.raw(), 0), (y1_pipe.raw(), 0)],
            &[(4, bytemuck::bytes_of(&p_top))],
            (gpu_rows.div_ceil(64), t_len.div_ceil(32), 1),
            (128, 1, 1),
        );
        bridge.encode_accum_fp16_to_bf16(
            &enc_c1, &y_ane, &y1_pipe, 0, t_len, m_full, gpu_rows, ane_rows, ane_rows, false,
        );
        enc_c1.endEncoding();
        cb_c1.commit();
        cb_c1.waitUntilCompleted();

        let r = y1_ref.as_slice::<u16>(t_len * m_full);
        let o = y1_pipe.as_slice::<u16>(t_len * m_full);
        let mut max_rel = 0.0f32;
        for (&a, &b) in r.iter().zip(o.iter()) {
            let fa = bf16_to_f32(a);
            let fb = bf16_to_f32(b);
            max_rel = max_rel.max((fa - fb).abs() / fa.abs().max(1.0));
        }
        assert!(
            max_rel < 2e-2,
            "causal chunk-pair overlapped ANE/GPU projection parity max_rel={max_rel:.4}"
        );
        db.reclaim();
    }

    #[test]
    fn dspine2_lazy_gdn_eager_flush_prevents_double_apply() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("gdn_qsa", include_str!("../shaders/gdn_qsa.metal"))], None)
            .expect("compile gdn_qsa.metal");

        let mut state = ModelState::new_with_options(&ctx.device, 40, 256, 2048, true)
            .expect("ModelState::new_with_options");
        // Before enabling DSpine2: hooks are None -> 0 extra RAM.
        let bytes_without = state.resident_bytes();
        state.enable_dspine2(&ctx.device).expect("enable_dspine2");
        let bytes_with = state.resident_bytes();
        assert!(bytes_with > bytes_without);
        assert!(
            bytes_with - bytes_without < 512 * 1024,
            "DSpine2 target hooks should stay compact (< 512 KiB), got {} B",
            bytes_with - bytes_without
        );

        // Verify gdn_eager_flushed tracking for layers 26 & 29 vs all other 28 GDN layers!
        let ds2 = state.dspine2.as_mut().unwrap();
        assert_eq!(DSpine2TargetHooks::GDN_INDICES, [26, 29]);
        assert!(!ds2.is_gdn_eager_flushed(26));
        assert!(!ds2.is_gdn_eager_flushed(29));
        assert!(!ds2.is_gdn_eager_flushed(0));

        // Simulate rollback_async under use_lazy_gdn with keep = 2:
        // gdn[26] and gdn[29] get eagerly replayed on GPU and marked flushed, while the
        // other 28 GDN layers defer replay via pending_gdn_accept = Some((bank=0, keep=2)).
        let keep = 2usize;
        let k_vals = vec![half::bf16::from_f32(0.25).to_bits(); keep * 16 * 128];
        let v_vals = vec![half::bf16::from_f32(0.50).to_bits(); keep * 32 * 128];
        let g_vals = vec![0.9f32; keep * 32];
        let b_vals = vec![0.5f32; keep * 32];

        for &gidx in &[0usize, 26, 29] {
            let g = &mut state.gdn[gidx];
            g.replay_k.as_mut_slice::<u16>(k_vals.len()).copy_from_slice(&k_vals);
            g.replay_v.as_mut_slice::<u16>(v_vals.len()).copy_from_slice(&v_vals);
            g.replay_g.as_mut_slice::<f32>(g_vals.len()).copy_from_slice(&g_vals);
            g.replay_beta.as_mut_slice::<f32>(b_vals.len()).copy_from_slice(&b_vals);
        }

        // Eagerly replay ONLY gdn[26] and gdn[29] (exact same dispatch as rollback_async!)
        let pso_replay = ctx.pipeline("gdn_replay_ssm").unwrap();
        let rp = GdnRecurrenceParams {
            t: keep as u32,
            write_state: 1,
            prev_keep: 0,
            pad1: 0,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        for &gidx in &DSpine2TargetHooks::GDN_INDICES {
            let g = &state.gdn[gidx];
            MetalContext::dispatch_3d(
                &enc,
                pso_replay,
                &[
                    (g.replay_k.raw(), 0),
                    (g.replay_v.raw(), 0),
                    (g.replay_g.raw(), 0),
                    (g.replay_beta.raw(), 0),
                    (g.ssm_state.raw(), 0),
                    (g.ssm_state.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&rp))],
                (1, 8, 32),
                (32, 4, 1),
            );
        }
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        state.pending_gdn_accept = Some((0, keep));
        state.dspine2.as_mut().unwrap().gdn_eager_flushed = [true, true];

        let s26_after_eager = state.gdn[26].ssm_state.as_slice::<f32>(32 * 128 * 128).to_vec();
        let s29_after_eager = state.gdn[29].ssm_state.as_slice::<f32>(32 * 128 * 128).to_vec();
        assert!(
            s26_after_eager.iter().any(|&v| v.abs() > 1e-4),
            "gdn[26] ssm_state must be populated after eager replay"
        );
        assert_eq!(s26_after_eager, s29_after_eager);
        assert!(
            state.gdn[0].ssm_state.as_slice::<f32>(32 * 128 * 128).iter().all(|&v| v == 0.0),
            "gdn[0] ssm_state must still be deferred (0)"
        );

        // Now simulate the selective flush / next encode_gdn_layer check:
        // gdn[0] gets replayed (not flushed), while gdn[26] and gdn[29] are skipped!
        let cb2 = ctx.new_command_buffer();
        let enc2 = MetalContext::new_serial_encoder(&cb2);
        for &gidx in &[0usize, 26, 29] {
            if state.dspine2.as_ref().unwrap().is_gdn_eager_flushed(gidx) {
                continue;
            }
            let g = &state.gdn[gidx];
            MetalContext::dispatch_3d(
                &enc2,
                pso_replay,
                &[
                    (g.replay_k.raw(), 0),
                    (g.replay_v.raw(), 0),
                    (g.replay_g.raw(), 0),
                    (g.replay_beta.raw(), 0),
                    (g.ssm_state.raw(), 0),
                    (g.ssm_state.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&rp))],
                (1, 8, 32),
                (32, 4, 1),
            );
        }
        enc2.endEncoding();
        cb2.commit();
        cb2.waitUntilCompleted();
        state.pending_gdn_accept = None;
        state.dspine2.as_mut().unwrap().gdn_eager_flushed = [false, false];

        // All 3 layers must now have IDENTICAL bit-exact ssm_state (no double-apply on 26 or 29!).
        let s0_final = state.gdn[0].ssm_state.as_slice::<f32>(32 * 128 * 128);
        let s26_final = state.gdn[26].ssm_state.as_slice::<f32>(32 * 128 * 128);
        let s29_final = state.gdn[29].ssm_state.as_slice::<f32>(32 * 128 * 128);
        assert_eq!(s26_final, s26_after_eager.as_slice(), "gdn[26] must not be double-applied!");
        assert_eq!(s29_final, s29_after_eager.as_slice(), "gdn[29] must not be double-applied!");
        assert_eq!(s0_final, s26_final, "deferred gdn[0] must match eagerly-flushed gdn[26] bit-for-bit!");
    }
}
