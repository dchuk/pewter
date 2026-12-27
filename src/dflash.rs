//! DFlash2 Block-Diffusion Speculative Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)
//!
//! Pure Rust + Metal implementation targeting Apple Silicon unified memory:
//! - 5-layer causal sliding-window block-diffusion transformer (`H=2048`, `I=6144`, `Hq=16`, `Hkv=2`, `D=128`)
//! - K=2 wrapped grouped causal dynamic convolutions (`G=128`, `GS=16`)
//! - Constant-size circular context KV ring (`cap = 2040` tokens)
//! - Zero-copy Q8 group-128 shortlist LM head + exact top-16 + Q8 low-rank bilinear lattice walk
//! - Entire `append_context_hidden` or `propose_block` pass executes in ONE `MTLCommandBuffer`

use anyhow::{Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice};

use crate::embed_stream::EmbedTable;
use crate::format::PupBinManifest;
use crate::metal::{MetalContext, MtlBuffer};

/// Number of DFlash2 decoder layers.
pub const DFLASH_LAYERS: usize = 5;
/// Draft block size (`1` anchor + `7` mask proposal slots).
pub const DFLASH_BLOCK_SIZE: usize = 8;
/// Number of speculative proposal tokens per block (`DFLASH_BLOCK_SIZE - 1`).
pub const DFLASH_NUM_PROPOSALS: usize = 7;
/// Constant circular context KV ring capacity (`sliding_window - block_size = 2048 - 8`).
pub const DFLASH_RING_CAP: usize = 2040;
/// Qwen4 mask token ID placed in proposal slots `1..8`.
pub const DFLASH_MASK_TOKEN_ID: u32 = 248_077;
/// Target transformer layers tapped at `post_next_hc_mix` (entering layers 20, 24, 28, 32, 36).
pub const DFLASH_TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

/// Default base shortlist coverage: first `49,152` vocab rows (`3,072` 16-row tiles).
///
/// Empirical A/B testing on Pack-of-Pups showed `3,072` preserves high-frequency code/math tokens
/// (`20,480..49,152`) needed for high DFlash2 acceptance (`97+ tok/s` math), while still allowing
/// runtime tuning via `PUPS_DFLASH_SHORTLIST_TILES` (e.g. `1280` or `2048`).
pub const SHORTLIST_BASE_TILES: usize = 3072;
/// Minimum allowed base shortlist tile count when overriding via env or API (`1,024` vocab rows).
pub const SHORTLIST_MIN_BASE_TILES: usize = 64;
/// Maximum shortlist tiles supported by pre-allocated `[7, 65536]` f32 scratch (`4096 * 16 = 65536`).
pub const SHORTLIST_MAX_TILES: usize = 4096;

/// Mandatory high-vocab special tile indices always included in the shortlist.
pub const MANDATORY_SPECIAL_TILES: [u32; 3] = [15_502, 15_503, 15_504];
/// Mandatory Qwen4 special / control / fence token IDs whose `tid / 16` tiles are always included.
pub const MANDATORY_SPECIAL_TOKENS: [u32; 8] = [
    248_044, 248_046, 248_058, 248_059, 248_068, 248_069, 71_093, 52_451,
];

const DFLASH_HIDDEN: usize = 2048;
const DFLASH_INTER: usize = 6144;
const DFLASH_NUM_Q_HEADS: usize = 16;
const DFLASH_NUM_KV_HEADS: usize = 2;
const DFLASH_HEAD_DIM: usize = 128;
const DFLASH_Q_DIM: usize = DFLASH_NUM_Q_HEADS * DFLASH_HEAD_DIM; // 2048
const DFLASH_KV_DIM: usize = 2 * DFLASH_NUM_KV_HEADS * DFLASH_HEAD_DIM; // 512
const DFLASH_QKV_DIM: usize = DFLASH_Q_DIM + DFLASH_KV_DIM; // 2560
const DFLASH_CONV_TAPS: usize = 2;
const DFLASH_CONV_GROUPS: usize = 128;
const DFLASH_CONV_GROUP_SIZE: usize = 16;
const DFLASH_CONV_PROJ_DIM: usize = 2 * DFLASH_CONV_TAPS * DFLASH_CONV_GROUPS; // 512
const DFLASH_SELECTOR_TOPK: usize = 16;
const DFLASH_MAX_SPLITS: usize = 4;
const DFLASH_DEFAULT_MAX_CHUNK: usize = 256;
const DFLASH_RMS_EPS: f32 = 1e-6;
const DFLASH_ROPE_THETA: f64 = 10_000_000.0;
const DFLASH_ATTN_SCALE: f32 = 0.088_388_35; // 1.0 / sqrt(128.0)

// =============================================================================
// Metal Parameter Structs (exact layout match to common.metal, q8_gemv.metal,
// pup_moe.metal, and dflash.metal)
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
struct Q8GemvParams {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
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
struct PupSwigluParams {
    rows: u32,
    inter: u32,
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
struct DFlashRopeParams {
    offset: i32,
    l: u32,
    capacity: u32,
    write_head: u32,
    neg_log2_step: f32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DFlashRingAttnParams {
    ctx_len: i32,
    cap: i32,
    blk_len: i32,
    is_causal: i32,
    splits: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DFlashTopk16Params {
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
struct DFlashLatticeParams {
    s: u32,
    k: u32,
    r: u32,
    anchor_id: u32,
}

// =============================================================================
// Dynamic 16-Row Tile Vocabulary Shortlist
// =============================================================================

/// Resolve effective base shortlist tile count, applying an optional override (e.g. from
/// `PUPS_DFLASH_SHORTLIST_TILES`) clamped safely to `[SHORTLIST_MIN_BASE_TILES, SHORTLIST_MAX_TILES]`
/// and `max_tile_id`.
#[inline]
pub fn resolve_shortlist_base_tiles(override_tiles: Option<usize>, max_tile_id: usize) -> usize {
    let requested = override_tiles.unwrap_or(SHORTLIST_BASE_TILES);
    let upper = SHORTLIST_MAX_TILES.min(max_tile_id).max(1);
    let lower = SHORTLIST_MIN_BASE_TILES.min(upper);
    requested.clamp(lower, upper)
}

/// Maintains a sorted list of active 16-row LM-head tiles (`0..base_tiles`, mandatory special tiles,
/// and any tail tiles observed in the prompt or generated output), lazily synced to a GPU buffer.
pub struct DFlashShortlist {
    pub tile_ids: Vec<u32>,
    tile_ids_buf: MtlBuffer,
    seen_bits: Vec<u64>,
    base_tiles: usize,
    max_tile_id: u32,
    valid_vocab: usize,
    dirty: bool,
}

impl DFlashShortlist {
    /// Construct a shortlist pre-populated with base tiles `0..base_tiles` plus mandatory special
    /// tiles. Defaults to [`SHORTLIST_BASE_TILES`] (`1,280` = `20,480` tokens) unless overridden
    /// via the `PUPS_DFLASH_SHORTLIST_TILES` environment variable.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, valid_vocab: usize) -> Result<Self> {
        let env_tiles = std::env::var("PUPS_DFLASH_SHORTLIST_TILES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let max_tile_id = valid_vocab.div_ceil(16);
        let base_tiles = resolve_shortlist_base_tiles(env_tiles, max_tile_id);
        Self::with_base_tiles(device, valid_vocab, base_tiles)
    }

    /// Construct a shortlist with an explicit base tile count (clamped to `64..=SHORTLIST_MAX_TILES`).
    pub fn with_base_tiles(
        device: &ProtocolObject<dyn MTLDevice>,
        valid_vocab: usize,
        base_tiles: usize,
    ) -> Result<Self> {
        let max_tile_id = valid_vocab.div_ceil(16) as u32;
        let base_tiles = resolve_shortlist_base_tiles(Some(base_tiles), max_tile_id as usize);
        let bit_words = (max_tile_id as usize).div_ceil(64).max(1);
        let tile_ids_buf = MtlBuffer::alloc(device, SHORTLIST_MAX_TILES * std::mem::size_of::<u32>())?;
        let mut sl = Self {
            tile_ids: Vec::with_capacity(SHORTLIST_MAX_TILES),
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

    /// Configured base tile count (`base_tiles * 16` base vocab rows).
    #[inline]
    pub fn base_tiles(&self) -> usize {
        self.base_tiles
    }

    fn populate_defaults(&mut self) {
        self.tile_ids.clear();
        self.seen_bits.fill(0);

        let base_end = (self.base_tiles as u32).min(self.max_tile_id);
        for t in 0..base_end {
            self.mark_bit(t);
            self.tile_ids.push(t);
        }

        let mut specials: Vec<u32> = Vec::with_capacity(
            MANDATORY_SPECIAL_TILES.len() + MANDATORY_SPECIAL_TOKENS.len(),
        );
        specials.extend_from_slice(&MANDATORY_SPECIAL_TILES);
        for &tok in &MANDATORY_SPECIAL_TOKENS {
            specials.push(tok / 16);
        }
        specials.sort_unstable();
        specials.dedup();

        for tile in specials {
            if tile < self.max_tile_id
                && !self.is_seen(tile)
                && self.tile_ids.len() < SHORTLIST_MAX_TILES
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

    /// Reset shortlist back to the base `0..base_tiles` + mandatory special tiles for a new sequence.
    pub fn reset(&mut self) {
        self.populate_defaults();
    }

    /// Observe prompt or generated token IDs; any unseen tile is added lazily.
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
            if !self.is_seen(tile) && self.tile_ids.len() < SHORTLIST_MAX_TILES {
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

    /// Lazily copy updated `tile_ids` into the shared-memory Metal buffer if modified.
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
    pub fn num_cols(&self) -> usize {
        self.tile_ids.len() * 16
    }

    #[inline]
    pub fn buffer(&self) -> &MtlBuffer {
        &self.tile_ids_buf
    }

    /// Snapshot shortlist tile state for bit-exact prefix checkpointing.
    pub fn snapshot(&self) -> (Vec<u32>, Vec<u64>) {
        (self.tile_ids.clone(), self.seen_bits.clone())
    }

    /// Restore shortlist tile state from a prefix checkpoint.
    pub fn restore(&mut self, tile_ids: &[u32], seen_bits: &[u64]) {
        self.tile_ids.clear();
        self.tile_ids.extend_from_slice(tile_ids);
        self.seen_bits.clear();
        self.seen_bits.extend_from_slice(seen_bits);
        self.dirty = true;
        self.sync();
    }
}

// =============================================================================
// Circular Context KV Ring & Pre-Allocated Drafting Scratch State
// =============================================================================

/// Per-session DFlash2 circular context KV cache (`[2, 2040, 128]` bf16 per layer)
/// plus all pre-allocated GPU scratch buffers so drafting allocates zero memory per step.
pub struct DFlashRingState {
    pub ring_k: [MtlBuffer; DFLASH_LAYERS],
    pub ring_v: [MtlBuffer; DFLASH_LAYERS],
    pub ctx_len: usize,
    pub write_head: usize,
    pub seq_pos: usize,
    pub max_chunk: usize,

    // Drafting scratch buffers (all StorageModeShared)
    block_tokens: MtlBuffer,
    hidden: MtlBuffer,
    x_norm: MtlBuffer,
    conv_proj: MtlBuffer,
    conv_out: MtlBuffer,
    qkv: MtlBuffer,
    q: MtlBuffer,
    blk_k: MtlBuffer,
    blk_v: MtlBuffer,
    attn_out: MtlBuffer,
    part_o: MtlBuffer,
    part_m: MtlBuffer,
    part_l: MtlBuffer,
    mlp_gu: MtlBuffer,
    mlp_mid: MtlBuffer,
    mlp_out: MtlBuffer,

    // Context append scratch buffers (`ctx_kv` holds all 5 layers so KV projections run concurrently)
    ctx_h: MtlBuffer,
    ctx_h_norm: MtlBuffer,
    ctx_kv: MtlBuffer,

    // Cached decoded BF16 embedding row for constant `DFLASH_MASK_TOKEN_ID` in SSD embed mode
    mask_embed_bf16: Option<Vec<u16>>,

    // LM head shortlist + CandidateSelector scratch buffers
    shortlist_logits: MtlBuffer,
    cand_ids: MtlBuffer,
    cand_logits: MtlBuffer,
    h_proj: MtlBuffer,
    draft_out: MtlBuffer,
}

impl DFlashRingState {
    /// Allocate a new DFlash2 ring + scratch state with default `max_chunk = 256`.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        Self::with_max_chunk(device, DFLASH_DEFAULT_MAX_CHUNK)
    }

    /// Allocate a new DFlash2 ring + scratch state with a custom context-append chunk size.
    pub fn with_max_chunk(device: &ProtocolObject<dyn MTLDevice>, max_chunk: usize) -> Result<Self> {
        let max_chunk = max_chunk.max(1);
        let ring_bytes = DFLASH_NUM_KV_HEADS * DFLASH_RING_CAP * DFLASH_HEAD_DIM * 2;
        let mut rk_vec = Vec::with_capacity(DFLASH_LAYERS);
        let mut rv_vec = Vec::with_capacity(DFLASH_LAYERS);
        for _ in 0..DFLASH_LAYERS {
            rk_vec.push(MtlBuffer::alloc(device, ring_bytes)?);
            rv_vec.push(MtlBuffer::alloc(device, ring_bytes)?);
        }
        let ring_k: [MtlBuffer; DFLASH_LAYERS] = rk_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to initialize ring_k array"))?;
        let ring_v: [MtlBuffer; DFLASH_LAYERS] = rv_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to initialize ring_v array"))?;

        Ok(Self {
            ring_k,
            ring_v,
            ctx_len: 0,
            write_head: 0,
            seq_pos: 0,
            max_chunk,

            block_tokens: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * 4)?,
            hidden: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_HIDDEN * 2)?,
            x_norm: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_HIDDEN * 2)?,
            conv_proj: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_CONV_PROJ_DIM * 2)?,
            conv_out: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_HIDDEN * 2)?,
            qkv: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_QKV_DIM * 2)?,
            q: MtlBuffer::alloc(
                device,
                DFLASH_NUM_Q_HEADS * DFLASH_BLOCK_SIZE * DFLASH_HEAD_DIM * 2,
            )?,
            blk_k: MtlBuffer::alloc(
                device,
                DFLASH_NUM_KV_HEADS * DFLASH_BLOCK_SIZE * DFLASH_HEAD_DIM * 2,
            )?,
            blk_v: MtlBuffer::alloc(
                device,
                DFLASH_NUM_KV_HEADS * DFLASH_BLOCK_SIZE * DFLASH_HEAD_DIM * 2,
            )?,
            attn_out: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_HIDDEN * 2)?,
            part_o: MtlBuffer::alloc(
                device,
                DFLASH_NUM_Q_HEADS * DFLASH_BLOCK_SIZE * DFLASH_MAX_SPLITS * DFLASH_HEAD_DIM * 4,
            )?,
            part_m: MtlBuffer::alloc(
                device,
                DFLASH_NUM_Q_HEADS * DFLASH_BLOCK_SIZE * DFLASH_MAX_SPLITS * 4,
            )?,
            part_l: MtlBuffer::alloc(
                device,
                DFLASH_NUM_Q_HEADS * DFLASH_BLOCK_SIZE * DFLASH_MAX_SPLITS * 4,
            )?,
            mlp_gu: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * (2 * DFLASH_INTER) * 2)?,
            mlp_mid: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_INTER * 2)?,
            mlp_out: MtlBuffer::alloc(device, DFLASH_BLOCK_SIZE * DFLASH_HIDDEN * 2)?,

            ctx_h: MtlBuffer::alloc(device, max_chunk * DFLASH_HIDDEN * 2)?,
            ctx_h_norm: MtlBuffer::alloc(device, max_chunk * DFLASH_HIDDEN * 2)?,
            ctx_kv: MtlBuffer::alloc(device, DFLASH_LAYERS * max_chunk * DFLASH_KV_DIM * 2)?,
            mask_embed_bf16: None,

            shortlist_logits: MtlBuffer::alloc(
                device,
                DFLASH_NUM_PROPOSALS * (SHORTLIST_MAX_TILES * 16) * 4,
            )?,
            cand_ids: MtlBuffer::alloc(device, DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK * 4)?,
            cand_logits: MtlBuffer::alloc(device, DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK * 4)?,
            h_proj: MtlBuffer::alloc(device, DFLASH_NUM_PROPOSALS * 256 * 2)?,
            draft_out: MtlBuffer::alloc(device, DFLASH_NUM_PROPOSALS * 4)?,
        })
    }

    /// Reset ring cursors for a new conversation/sequence (O(1), no GPU memset needed).
    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.write_head = 0;
        self.seq_pos = 0;
    }

    /// Advance `seq_pos` across skipped prefix tokens without bridging a RoPE gap.
    pub fn advance_skipped_prefix(&mut self, skipped_tokens: usize) {
        if skipped_tokens == 0 {
            return;
        }
        self.ctx_len = 0;
        self.write_head = 0;
        self.seq_pos += skipped_tokens;
    }
}

// =============================================================================
// DFlash2 Weight Offsets & Drafter Engine
// =============================================================================

#[derive(Clone, Copy)]
struct DFlashConvOffsets {
    base_side0_off: usize,
    base_side1_off: usize,
    kernel_proj_off: usize,
}

#[derive(Clone, Copy)]
struct DFlashLayerOffsets {
    input_norm_off: usize,
    post_attn_norm_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    attn_conv: Option<DFlashConvOffsets>,
    mlp_conv: Option<DFlashConvOffsets>,
    qkv_q_off: usize,
    qkv_s_off: usize,
    kv_q_off: usize, // rows 2048..2560 inside qkv.q
    kv_s_off: usize, // rows 2048..2560 inside qkv.s
    o_q_off: usize,
    o_s_off: usize,
    gate_up_q_off: usize,
    gate_up_s_off: usize,
    down_q_off: usize,
    down_s_off: usize,
}

/// Pure Rust + Metal `RadixArk/Qwen4-35B-A3B-Dflash2` drafter referencing zero-copy `.pupbin` weights.
/// Supports both Q8 (`dflash_bits == 8`) and lossless-target Q4_0 (`dflash_bits == 4`) drafter weights,
/// plus both Q8 and Q6_0 target shortlist LM heads and on-demand SSD/Metal embeddings.
pub struct DFlashDrafter {
    dflash_buf: MtlBuffer,
    dflash_bits: u8,
    vocab_size: usize,
    valid_vocab: usize,
    fc_in_dim: usize,
    inter_dim: usize,
    selector_rank: usize,
    neg_log2_step: f32,

    fc_q_off: usize,
    fc_s_off: usize,
    hidden_norm_off: usize,
    norm_off: usize,

    selector_hidden_proj_off: usize,
    selector_pred_q_off: usize,
    selector_pred_s_off: usize,
    selector_succ_q_off: usize,
    selector_succ_s_off: usize,

    layers: [DFlashLayerOffsets; DFLASH_LAYERS],
}

impl DFlashDrafter {
    /// Load all `dflash.*` tensor offsets from `PupBinManifest` referencing `dflash_buf`.
    pub fn from_manifest(manifest: &PupBinManifest, dflash_buf: MtlBuffer) -> Result<Self> {
        let dflash_bits = manifest.dflash_bits;
        if dflash_bits != 4 && dflash_bits != 8 {
            bail!("Unsupported dflash_bits={dflash_bits} (expected 4 or 8)");
        }
        let col_div = if dflash_bits == 4 { 2usize } else { 1usize };

        let req = |name: &str| -> Result<(usize, Vec<usize>)> {
            let loc = manifest
                .tensors
                .get(name)
                .ok_or_else(|| anyhow!("DFlash2 tensor '{name}' missing from .pupbin manifest"))?;
            Ok((loc.offset as usize, loc.shape.clone()))
        };

        let (fc_q_off, fc_shape) = req("dflash.fc.q")?;
        if fc_shape.len() != 2 || fc_shape[0] != DFLASH_HIDDEN {
            bail!("Unexpected dflash.fc.q shape {fc_shape:?}, expected [{DFLASH_HIDDEN}, 10240/5120]");
        }
        let fc_in_dim = fc_shape[1] * col_div;
        let (fc_s_off, _) = req("dflash.fc.s")?;
        let (hidden_norm_off, _) = req("dflash.hidden_norm")?;
        let (norm_off, _) = req("dflash.norm")?;

        let (selector_hidden_proj_off, hp_shape) = req("dflash.selector.hidden_proj")?;
        if hp_shape.len() != 2 || hp_shape[1] != DFLASH_HIDDEN {
            bail!(
                "Unexpected dflash.selector.hidden_proj shape {hp_shape:?}, expected [R, {DFLASH_HIDDEN}]"
            );
        }
        let selector_rank = hp_shape[0];
        if !selector_rank.is_multiple_of(128) || selector_rank == 0 || selector_rank > 256 {
            bail!("Unsupported DFlash2 selector rank {selector_rank} (expected 128 or 256)");
        }
        let (selector_pred_q_off, _) = req("dflash.selector.pred.q")?;
        let (selector_pred_s_off, _) = req("dflash.selector.pred.s")?;
        let (selector_succ_q_off, _) = req("dflash.selector.succ.q")?;
        let (selector_succ_s_off, _) = req("dflash.selector.succ.s")?;

        let mut layer_vec = Vec::with_capacity(DFLASH_LAYERS);
        let mut inter_dim = DFLASH_INTER;

        let load_conv = |prefix: &str| -> Result<Option<DFlashConvOffsets>> {
            let bk_key = format!("{prefix}.base_kernel");
            let kp_key = format!("{prefix}.kernel_proj");
            match (manifest.tensors.get(&bk_key), manifest.tensors.get(&kp_key)) {
                (Some(bk), Some(kp)) => {
                    let base_side0_off = bk.offset as usize;
                    let side_stride = DFLASH_CONV_TAPS * DFLASH_HIDDEN * std::mem::size_of::<f32>();
                    Ok(Some(DFlashConvOffsets {
                        base_side0_off,
                        base_side1_off: base_side0_off + side_stride,
                        kernel_proj_off: kp.offset as usize,
                    }))
                }
                (None, None) => Ok(None),
                _ => bail!("Incomplete DFlash2 conv tensors for '{prefix}'"),
            }
        };

        let expected_qkv_cols = DFLASH_HIDDEN / col_div;
        for i in 0..DFLASH_LAYERS {
            let p = format!("dflash.l{i}");
            let (input_norm_off, _) = req(&format!("{p}.input_norm"))?;
            let (post_attn_norm_off, _) = req(&format!("{p}.post_attn_norm"))?;
            let (q_norm_off, _) = req(&format!("{p}.q_norm"))?;
            let (k_norm_off, _) = req(&format!("{p}.k_norm"))?;
            let attn_conv = load_conv(&format!("{p}.attn_conv"))?;
            let mlp_conv = load_conv(&format!("{p}.mlp_conv"))?;

            let (qkv_q_off, qkv_shape) = req(&format!("{p}.qkv.q"))?;
            if qkv_shape != [DFLASH_QKV_DIM, expected_qkv_cols] {
                bail!("Unexpected {p}.qkv.q shape {qkv_shape:?}, expected [{DFLASH_QKV_DIM}, {expected_qkv_cols}]");
            }
            let (qkv_s_off, _) = req(&format!("{p}.qkv.s"))?;
            // KV projection occupies rows 2048..2560 of fused QKV.
            let kv_q_off = qkv_q_off + DFLASH_Q_DIM * expected_qkv_cols;
            let kv_s_off = qkv_s_off + DFLASH_Q_DIM * (DFLASH_HIDDEN / 128) * 2;

            let (o_q_off, _) = req(&format!("{p}.o.q"))?;
            let (o_s_off, _) = req(&format!("{p}.o.s"))?;
            let (gate_up_q_off, _) = req(&format!("{p}.gate_up.q"))?;
            let (gate_up_s_off, _) = req(&format!("{p}.gate_up.s"))?;
            let (down_q_off, dn_shape) = req(&format!("{p}.down.q"))?;
            let (down_s_off, _) = req(&format!("{p}.down.s"))?;
            if i == 0 && dn_shape.len() == 2 {
                inter_dim = dn_shape[1] * col_div;
            }

            layer_vec.push(DFlashLayerOffsets {
                input_norm_off,
                post_attn_norm_off,
                q_norm_off,
                k_norm_off,
                attn_conv,
                mlp_conv,
                qkv_q_off,
                qkv_s_off,
                kv_q_off,
                kv_s_off,
                o_q_off,
                o_s_off,
                gate_up_q_off,
                gate_up_s_off,
                down_q_off,
                down_s_off,
            });
        }

        let layers: [DFlashLayerOffsets; DFLASH_LAYERS] = layer_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to initialize DFlash2 layer table"))?;

        let neg_log2_step = -(DFLASH_ROPE_THETA.log2() / (DFLASH_HEAD_DIM as f64 / 2.0)) as f32;

        Ok(Self {
            dflash_buf,
            dflash_bits,
            vocab_size: manifest.vocab_size,
            valid_vocab: manifest.valid_vocab,
            fc_in_dim,
            inter_dim,
            selector_rank,
            neg_log2_step,
            fc_q_off,
            fc_s_off,
            hidden_norm_off,
            norm_off,
            selector_hidden_proj_off,
            selector_pred_q_off,
            selector_pred_s_off,
            selector_succ_q_off,
            selector_succ_s_off,
            layers,
        })
    }

    /// Encode a Q8 or Q4_0 drafter matrix-vector / small-batch / prefill projection.
    #[allow(clippy::too_many_arguments)]
    fn encode_dflash_proj(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        w_buf: &MtlBuffer,
        q_off: usize,
        s_off: usize,
        y_buf: &MtlBuffer,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        let params = Q8GemvParams {
            m: m as u32,
            n: n as u32,
            b: b as u32,
            out_f32: 0,
        };
        let bufs = [
            (x_buf.raw(), x_off),
            (w_buf.raw(), q_off),
            (w_buf.raw(), s_off),
            (y_buf.raw(), y_off),
        ];
        let is_q4 = self.dflash_bits == 4;
        if b == 1 {
            let pso = ctx.pipeline(if is_q4 { "q4_gemv_t1" } else { "q8_gemv_t1" })?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&params))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
        } else if b <= 8 {
            let pso = ctx.pipeline(if is_q4 { "q4_gemv_smallb" } else { "q8_gemv_smallb" })?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&params))],
                (m.div_ceil(32), 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso = ctx.pipeline(if is_q4 { "q4_gemm_prefill" } else { "q8_gemm_prefill" })?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&params))],
                (m.div_ceil(64), b.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    /// Encode projecting target hidden taps `[n_tokens, 10240]` bf16 into all 5 DFlash2 layers'
    /// circular context KV ring onto an active **concurrent** compute encoder, updating `ring` cursors.
    /// Dispatches all 5 layers' KV projections in parallel and all 5 RoPE+ring writes in parallel
    /// (4 GPU waves per chunk instead of 12 serial waves).
    #[allow(clippy::too_many_arguments)]
    fn encode_append_context_hidden_enc(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ring: &mut DFlashRingState,
        taps_buf: &MtlBuffer,
        taps_byte_offset: usize,
        n_tokens: usize,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }

        // If more tokens arrive than the ring holds, only the trailing `DFLASH_RING_CAP`
        // tokens survive in the ring; skip the eclipsed prefix while keeping exact RoPE positions.
        let mut cur_seq_pos = ring.seq_pos;
        let mut cur_write_head = ring.write_head;
        let mut cur_ctx_len = ring.ctx_len;
        let (start_tok, total_to_write) = if n_tokens >= DFLASH_RING_CAP {
            let skip = n_tokens - DFLASH_RING_CAP;
            cur_seq_pos += skip;
            cur_write_head = 0;
            cur_ctx_len = 0;
            (skip, DFLASH_RING_CAP)
        } else {
            (0, n_tokens)
        };

        let pso_norm = ctx.pipeline("rmsnorm_f32w")?;
        let pso_ctx_kv = ctx.pipeline("dflash_ctx_kv_prep")?;

        let tap_row_bytes = self.fc_in_dim * 2; // bf16
        let ctx_kv_layer_stride = ring.max_chunk * DFLASH_KV_DIM * 2;
        let mut offset_tok = 0usize;
        while offset_tok < total_to_write {
            if offset_tok > 0 {
                MetalContext::barrier_all(enc);
            }
            let chunk = (total_to_write - offset_tok).min(ring.max_chunk);
            let tap_off = taps_byte_offset + (start_tok + offset_tok) * tap_row_bytes;

            // 1. fc: [chunk, 10240] -> ctx_h [chunk, 2048]
            self.encode_dflash_proj(
                ctx,
                enc,
                taps_buf,
                tap_off,
                &self.dflash_buf,
                self.fc_q_off,
                self.fc_s_off,
                &ring.ctx_h,
                0,
                DFLASH_HIDDEN,
                self.fc_in_dim,
                chunk,
            )?;
            MetalContext::barrier_all(enc);

            // 2. hidden_norm (standard FP32 RMSNorm): ctx_h -> ctx_h_norm
            let norm_p = RmsNormParams {
                t: chunk as u32,
                group_dim: DFLASH_HIDDEN as u32,
                num_groups: 1,
                share_w: 1,
                eps: DFLASH_RMS_EPS,
            };
            MetalContext::dispatch_1d(
                enc,
                pso_norm,
                &[
                    (ring.ctx_h.raw(), 0),
                    (self.dflash_buf.raw(), self.hidden_norm_off),
                    (ring.ctx_h_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_p))],
                (chunk, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            // 3a. Concurrent KV projections across all 5 layers into disjoint `ctx_kv` slices
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                self.encode_dflash_proj(
                    ctx,
                    enc,
                    &ring.ctx_h_norm,
                    0,
                    &self.dflash_buf,
                    layer.kv_q_off,
                    layer.kv_s_off,
                    &ring.ctx_kv,
                    layer_idx * ctx_kv_layer_stride,
                    DFLASH_KV_DIM,
                    DFLASH_HIDDEN,
                    chunk,
                )?;
            }
            MetalContext::barrier_all(enc);

            // 3b. Concurrent QK-norm/RoPE + circular ring writes across all 5 layers
            let rope_p = DFlashRopeParams {
                offset: cur_seq_pos as i32,
                l: chunk as u32,
                capacity: DFLASH_RING_CAP as u32,
                write_head: cur_write_head as u32,
                neg_log2_step: self.neg_log2_step,
                eps: DFLASH_RMS_EPS,
                pad0: 0,
                pad1: 0,
            };
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                MetalContext::dispatch_3d(
                    enc,
                    pso_ctx_kv,
                    &[
                        (ring.ctx_kv.raw(), layer_idx * ctx_kv_layer_stride),
                        (self.dflash_buf.raw(), layer.k_norm_off),
                        (ring.ring_k[layer_idx].raw(), 0),
                        (ring.ring_v[layer_idx].raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&rope_p))],
                    (1, 2 * DFLASH_NUM_KV_HEADS, chunk),
                    (32, 1, 1),
                );
            }

            cur_seq_pos += chunk;
            cur_write_head = (cur_write_head + chunk) % DFLASH_RING_CAP;
            cur_ctx_len = (cur_ctx_len + chunk).min(DFLASH_RING_CAP);
            offset_tok += chunk;
        }

        ring.seq_pos = cur_seq_pos;
        ring.write_head = cur_write_head;
        ring.ctx_len = cur_ctx_len;
        Ok(())
    }

    /// Encode projecting target hidden taps `[n_tokens, 10240]` bf16 into all 5 DFlash2 layers'
    /// circular context KV ring onto an existing `MTLCommandBuffer` (without committing).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_append_context_hidden_into(
        &self,
        ctx: &MetalContext,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        ring: &mut DFlashRingState,
        taps_buf: &MtlBuffer,
        taps_byte_offset: usize,
        n_tokens: usize,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let enc = MetalContext::new_concurrent_encoder(cb);
        let res = self.encode_append_context_hidden_enc(
            ctx,
            &enc,
            ring,
            taps_buf,
            taps_byte_offset,
            n_tokens,
        );
        enc.endEncoding();
        res
    }

    /// Project target hidden taps `[n_tokens, 10240]` bf16 into all 5 DFlash2 layers'
    /// circular context KV ring in ONE single `MTLCommandBuffer`.
    pub fn append_context_hidden(
        &self,
        ctx: &MetalContext,
        ring: &mut DFlashRingState,
        taps_buf: &MtlBuffer,
        n_tokens: usize,
    ) -> Result<()> {
        self.append_context_hidden_at(ctx, ring, taps_buf, 0, n_tokens)
    }

    /// Same as [`Self::append_context_hidden`], starting at byte offset `taps_byte_offset` in `taps_buf`.
    /// Runs on `ctx.aux_queue` so prompt-lookup hits can overlap `append_context_hidden` concurrently
    /// with target `rollback_async` on `ctx.queue`.
    pub fn append_context_hidden_at(
        &self,
        ctx: &MetalContext,
        ring: &mut DFlashRingState,
        taps_buf: &MtlBuffer,
        taps_byte_offset: usize,
        n_tokens: usize,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let cb = ctx.new_aux_command_buffer();
        self.encode_append_context_hidden_into(
            ctx,
            &cb,
            ring,
            taps_buf,
            taps_byte_offset,
            n_tokens,
        )?;
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in DFlashDrafter::append_context_hidden: {}",
                err.localizedDescription()
            );
        }
        Ok(())
    }

    /// Encode one complete 5-layer DFlash2 block pass + shortlist LM head + concurrent
    /// (top-16 || selector hidden_proj) + Q8 bilinear lattice walk onto an active **concurrent**
    /// compute encoder.
    #[allow(clippy::too_many_arguments)]
    fn encode_propose_block_enc(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shared_buf: &MtlBuffer,
        embed: &EmbedTable,
        lm_head_bits: u8,
        lm_q_or_ql_off: usize,
        lm_qh_off: usize,
        lm_s_off: usize,
        ring: &mut DFlashRingState,
        shortlist: &mut DFlashShortlist,
        anchor_tok: u32,
    ) -> Result<()> {
        shortlist.sync();
        let m_active = shortlist.num_tiles();
        if m_active == 0 {
            bail!("DFlashShortlist has 0 active tiles");
        }

        let safe_anchor = if (anchor_tok as usize) < self.vocab_size {
            anchor_tok
        } else {
            0
        };
        let blk_toks = [
            safe_anchor,
            DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID,
            DFLASH_MASK_TOKEN_ID,
        ];

        let pso_norm = ctx.pipeline("rmsnorm_f32w")?;
        let pso_add = ctx.pipeline("vec_add_bf16")?;
        let pso_bf16 = ctx.pipeline("bf16_gemv_small")?;
        let pso_conv = ctx.pipeline("dflash_grouped_conv")?;
        let pso_qk_rope = ctx.pipeline("dflash_qk_norm_rope")?;
        let pso_attn = ctx.pipeline("dflash_ring_gqa_attn")?;
        let pso_attn_p2 = ctx.pipeline("dflash_ring_gqa_attn_p2")?;
        let pso_swiglu = ctx.pipeline("pup_swiglu_split")?;
        let pso_topk16 = ctx.pipeline("dflash_topk16_shortlist")?;
        let pso_lattice = ctx.pipeline("dflash_bilinear_lattice")?;

        // 1. Embed [anchor, MASK x 7] -> ring.hidden [8, 2048] bf16 (tile4 = 0)
        if let Some(emb_buf) = embed.metal_buf() {
            ring.block_tokens
                .as_mut_slice::<u32>(DFLASH_BLOCK_SIZE)
                .copy_from_slice(&blk_toks);
            let emb_p = EmbedQ8Params {
                t: DFLASH_BLOCK_SIZE as u32,
                d: DFLASH_HIDDEN as u32,
                tile4: 0,
                vocab_size: self.vocab_size as u32,
            };
            if embed.embed_bits == 6 {
                let pso_embed = ctx.pipeline("embed_q6_tile4")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_embed,
                    &[
                        (ring.block_tokens.raw(), 0),
                        (emb_buf.raw(), embed.q_or_ql_offset()),
                        (emb_buf.raw(), embed.qh_offset()),
                        (emb_buf.raw(), embed.s_offset()),
                        (ring.hidden.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&emb_p))],
                    (DFLASH_HIDDEN.div_ceil(256), DFLASH_BLOCK_SIZE, 1),
                    (256, 1, 1),
                );
            } else {
                let pso_embed = ctx.pipeline("embed_q8_tile4")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_embed,
                    &[
                        (ring.block_tokens.raw(), 0),
                        (emb_buf.raw(), embed.q_or_ql_offset()),
                        (emb_buf.raw(), embed.s_offset()),
                        (ring.hidden.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&emb_p))],
                    (DFLASH_HIDDEN.div_ceil(256), DFLASH_BLOCK_SIZE, 1),
                    (256, 1, 1),
                );
            }
            MetalContext::barrier_all(enc);
        } else {
            // On-demand SSD stream: cache constant `DFLASH_MASK_TOKEN_ID` row once so each
            // proposal only issues 1 uncached `pread` (anchor_tok) instead of 2!
            if ring.mask_embed_bf16.is_none() {
                let mut mask_row = vec![0u16; DFLASH_HIDDEN];
                embed.gather_1stream_bf16(&[DFLASH_MASK_TOKEN_ID], &mut mask_row)?;
                ring.mask_embed_bf16 = Some(mask_row);
            }
            let dst = ring
                .hidden
                .as_mut_slice::<u16>(DFLASH_BLOCK_SIZE * DFLASH_HIDDEN);
            embed.gather_1stream_bf16(&[safe_anchor], &mut dst[..DFLASH_HIDDEN])?;
            let mask_row = ring.mask_embed_bf16.as_ref().unwrap();
            for slot in dst[DFLASH_HIDDEN..].chunks_exact_mut(DFLASH_HIDDEN) {
                slot.copy_from_slice(mask_row);
            }
        }

        let norm_blk_p = RmsNormParams {
            t: DFLASH_BLOCK_SIZE as u32,
            group_dim: DFLASH_HIDDEN as u32,
            num_groups: 1,
            share_w: 1,
            eps: DFLASH_RMS_EPS,
        };
        let conv_proj_p = Bf16MatmulParams {
            m: DFLASH_CONV_PROJ_DIM as u32,
            n: DFLASH_HIDDEN as u32,
            b: DFLASH_BLOCK_SIZE as u32,
            pad: 0,
        };
        let conv_s0_p = DFlashConvParams {
            l: DFLASH_BLOCK_SIZE as u32,
            h: DFLASH_HIDDEN as u32,
            g: DFLASH_CONV_GROUPS as u32,
            gs: DFLASH_CONV_GROUP_SIZE as u32,
            taps: DFLASH_CONV_TAPS as u32,
            side: 0,
            has_residual: 0,
            pad: 0,
        };
        let conv_s1_p = DFlashConvParams {
            side: 1,
            has_residual: 1,
            ..conv_s0_p
        };
        let rope_p = DFlashRopeParams {
            offset: ring.seq_pos as i32,
            l: DFLASH_BLOCK_SIZE as u32,
            capacity: DFLASH_RING_CAP as u32,
            write_head: 0,
            neg_log2_step: self.neg_log2_step,
            eps: DFLASH_RMS_EPS,
            pad0: 0,
            pad1: 0,
        };
        let splits: u32 = if ring.ctx_len >= 512 { 4 } else { 1 };
        let attn_p = DFlashRingAttnParams {
            ctx_len: ring.ctx_len as i32,
            cap: DFLASH_RING_CAP as i32,
            blk_len: DFLASH_BLOCK_SIZE as i32,
            is_causal: 1,
            splits,
            scale: DFLASH_ATTN_SCALE,
            pad0: 0,
            pad1: 0,
        };
        let swiglu_p = PupSwigluParams {
            rows: DFLASH_BLOCK_SIZE as u32,
            inter: self.inter_dim as u32,
        };
        let add_p = VecAddParams {
            count: (DFLASH_BLOCK_SIZE * DFLASH_HIDDEN) as u32,
        };

        // 2. 5 DFlash2 decoder layers
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 2a. input_norm: hidden -> x_norm
            MetalContext::dispatch_1d(
                enc,
                pso_norm,
                &[
                    (ring.hidden.raw(), 0),
                    (self.dflash_buf.raw(), layer.input_norm_off),
                    (ring.x_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_blk_p))],
                (DFLASH_BLOCK_SIZE, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            // 2b. Optional attention_conv (side=0)
            let qkv_in = if let Some(conv) = layer.attn_conv {
                MetalContext::dispatch_1d(
                    enc,
                    pso_bf16,
                    &[
                        (ring.x_norm.raw(), 0),
                        (self.dflash_buf.raw(), conv.kernel_proj_off),
                        (ring.conv_proj.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&conv_proj_p))],
                    (DFLASH_CONV_PROJ_DIM.div_ceil(4), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
                    pso_conv,
                    &[
                        (ring.x_norm.raw(), 0),
                        (ring.conv_proj.raw(), 0),
                        (self.dflash_buf.raw(), conv.base_side0_off),
                        (ring.hidden.raw(), 0),
                        (ring.conv_out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&conv_s0_p))],
                    (1, DFLASH_BLOCK_SIZE, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(enc);
                &ring.conv_out
            } else {
                &ring.x_norm
            };

            // 2c. Fused QKV projection: [8, 2048] -> [8, 2560]
            self.encode_dflash_proj(
                ctx,
                enc,
                qkv_in,
                0,
                &self.dflash_buf,
                layer.qkv_q_off,
                layer.qkv_s_off,
                &ring.qkv,
                0,
                DFLASH_QKV_DIM,
                DFLASH_HIDDEN,
                DFLASH_BLOCK_SIZE,
            )?;
            MetalContext::barrier_all(enc);

            // 2d. QK-norm (f32) + NeoX RoPE + transpose -> q [16,8,128], blk_k/v [2,8,128]
            MetalContext::dispatch_3d(
                enc,
                pso_qk_rope,
                &[
                    (ring.qkv.raw(), 0),
                    (self.dflash_buf.raw(), layer.q_norm_off),
                    (self.dflash_buf.raw(), layer.k_norm_off),
                    (ring.q.raw(), 0),
                    (ring.blk_k.raw(), 0),
                    (ring.blk_v.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&rope_p))],
                (1, DFLASH_NUM_Q_HEADS + 2 * DFLASH_NUM_KV_HEADS, DFLASH_BLOCK_SIZE),
                (32, 1, 1),
            );
            MetalContext::barrier_all(enc);

            // 2e. Circular-ring + block causal GQA-8 attention
            MetalContext::dispatch_3d(
                enc,
                pso_attn,
                &[
                    (ring.q.raw(), 0),
                    (ring.ring_k[layer_idx].raw(), 0),
                    (ring.ring_v[layer_idx].raw(), 0),
                    (ring.blk_k.raw(), 0),
                    (ring.blk_v.raw(), 0),
                    (ring.attn_out.raw(), 0),
                    (ring.part_o.raw(), 0),
                    (ring.part_m.raw(), 0),
                    (ring.part_l.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&attn_p))],
                (1, DFLASH_NUM_KV_HEADS, DFLASH_BLOCK_SIZE * splits as usize),
                (32, 2, 1),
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
                    (1, DFLASH_NUM_Q_HEADS, DFLASH_BLOCK_SIZE),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(enc);
            }

            // 2f. o_proj: attn_out -> conv_out
            self.encode_dflash_proj(
                ctx,
                enc,
                &ring.attn_out,
                0,
                &self.dflash_buf,
                layer.o_q_off,
                layer.o_s_off,
                &ring.conv_out,
                0,
                DFLASH_HIDDEN,
                DFLASH_HIDDEN,
                DFLASH_BLOCK_SIZE,
            )?;
            MetalContext::barrier_all(enc);

            // 2g. attention_conv (side=1, fused residual into ring.hidden) or plain residual add
            if let Some(conv) = layer.attn_conv {
                MetalContext::dispatch_2d(
                    enc,
                    pso_conv,
                    &[
                        (ring.conv_out.raw(), 0),
                        (ring.conv_proj.raw(), 0),
                        (self.dflash_buf.raw(), conv.base_side1_off),
                        (ring.hidden.raw(), 0),
                        (ring.hidden.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&conv_s1_p))],
                    (1, DFLASH_BLOCK_SIZE, 1),
                    (256, 1, 1),
                );
            } else {
                MetalContext::dispatch_1d(
                    enc,
                    pso_add,
                    &[
                        (ring.hidden.raw(), 0),
                        (ring.conv_out.raw(), 0),
                        (ring.hidden.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&add_p))],
                    ((DFLASH_BLOCK_SIZE * DFLASH_HIDDEN).div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
            }
            MetalContext::barrier_all(enc);

            // 2h. post_attn_norm: hidden -> x_norm
            MetalContext::dispatch_1d(
                enc,
                pso_norm,
                &[
                    (ring.hidden.raw(), 0),
                    (self.dflash_buf.raw(), layer.post_attn_norm_off),
                    (ring.x_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_blk_p))],
                (DFLASH_BLOCK_SIZE, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            // 2i. Optional mlp_conv (side=0)
            let mlp_in = if let Some(conv) = layer.mlp_conv {
                MetalContext::dispatch_1d(
                    enc,
                    pso_bf16,
                    &[
                        (ring.x_norm.raw(), 0),
                        (self.dflash_buf.raw(), conv.kernel_proj_off),
                        (ring.conv_proj.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&conv_proj_p))],
                    (DFLASH_CONV_PROJ_DIM.div_ceil(4), 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
                    pso_conv,
                    &[
                        (ring.x_norm.raw(), 0),
                        (ring.conv_proj.raw(), 0),
                        (self.dflash_buf.raw(), conv.base_side0_off),
                        (ring.hidden.raw(), 0),
                        (ring.conv_out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&conv_s0_p))],
                    (1, DFLASH_BLOCK_SIZE, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(enc);
                &ring.conv_out
            } else {
                &ring.x_norm
            };

            // 2j. gate_up -> SwiGLU -> down
            self.encode_dflash_proj(
                ctx,
                enc,
                mlp_in,
                0,
                &self.dflash_buf,
                layer.gate_up_q_off,
                layer.gate_up_s_off,
                &ring.mlp_gu,
                0,
                2 * self.inter_dim,
                DFLASH_HIDDEN,
                DFLASH_BLOCK_SIZE,
            )?;
            MetalContext::barrier_all(enc);

            MetalContext::dispatch_2d(
                enc,
                pso_swiglu,
                &[(ring.mlp_gu.raw(), 0), (ring.mlp_mid.raw(), 0)],
                &[(2, bytemuck::bytes_of(&swiglu_p))],
                (self.inter_dim.div_ceil(256), DFLASH_BLOCK_SIZE, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);

            self.encode_dflash_proj(
                ctx,
                enc,
                &ring.mlp_mid,
                0,
                &self.dflash_buf,
                layer.down_q_off,
                layer.down_s_off,
                &ring.mlp_out,
                0,
                DFLASH_HIDDEN,
                self.inter_dim,
                DFLASH_BLOCK_SIZE,
            )?;
            MetalContext::barrier_all(enc);

            // 2k. mlp_conv (side=1, fused residual into ring.hidden) or plain residual add
            if let Some(conv) = layer.mlp_conv {
                MetalContext::dispatch_2d(
                    enc,
                    pso_conv,
                    &[
                        (ring.mlp_out.raw(), 0),
                        (ring.conv_proj.raw(), 0),
                        (self.dflash_buf.raw(), conv.base_side1_off),
                        (ring.hidden.raw(), 0),
                        (ring.hidden.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&conv_s1_p))],
                    (1, DFLASH_BLOCK_SIZE, 1),
                    (256, 1, 1),
                );
            } else {
                MetalContext::dispatch_1d(
                    enc,
                    pso_add,
                    &[
                        (ring.hidden.raw(), 0),
                        (ring.mlp_out.raw(), 0),
                        (ring.hidden.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&add_p))],
                    ((DFLASH_BLOCK_SIZE * DFLASH_HIDDEN).div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
            }
            MetalContext::barrier_all(enc);
        }

        // 3. Final RMSNorm: ring.hidden -> ring.x_norm [8, 2048]
        MetalContext::dispatch_1d(
            enc,
            pso_norm,
            &[
                (ring.hidden.raw(), 0),
                (self.dflash_buf.raw(), self.norm_off),
                (ring.x_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&norm_blk_p))],
            (DFLASH_BLOCK_SIZE, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Proposal hidden states = normed[1..8] (byte offset = 1 * 2048 * 2 = 4096)
        let proposal_hs_off = DFLASH_HIDDEN * 2;

        // 4. Shortlist Q8/Q6 LM head: proposal_hs [7, 2048] -> shortlist_logits [7, m_active * 16] f32
        let sl_p = Q8ShortlistParams {
            b: DFLASH_NUM_PROPOSALS as u32,
            n: DFLASH_HIDDEN as u32,
            m_active: m_active as u32,
            valid_vocab: self.valid_vocab as u32,
        };
        if lm_head_bits == 6 {
            let pso_lm_short = ctx.pipeline("q6_lm_head_shortlist")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lm_short,
                &[
                    (ring.x_norm.raw(), proposal_hs_off),
                    (shared_buf.raw(), lm_q_or_ql_off),
                    (shared_buf.raw(), lm_qh_off),
                    (shared_buf.raw(), lm_s_off),
                    (shortlist.buffer().raw(), 0),
                    (ring.shortlist_logits.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&sl_p))],
                ((m_active * 16).div_ceil(32), 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso_lm_short = ctx.pipeline("q8_lm_head_shortlist")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lm_short,
                &[
                    (ring.x_norm.raw(), proposal_hs_off),
                    (shared_buf.raw(), lm_q_or_ql_off),
                    (shared_buf.raw(), lm_s_off),
                    (shortlist.buffer().raw(), 0),
                    (ring.shortlist_logits.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&sl_p))],
                ((m_active * 16).div_ceil(32), 1, 1),
                (128, 1, 1),
            );
        }
        MetalContext::barrier_all(enc);

        // 5 & 6 CONCURRENTLY:
        // - Top-16 shortlist reduction uses only 7 TGs -> writes cand_ids/cand_logits
        // - Selector hidden_proj (64 TGs) reads immutable x_norm -> writes disjoint h_proj
        // Running both together hides selector_hidden_proj latency on idle GPU cores!
        let topk_p = DFlashTopk16Params {
            s: DFLASH_NUM_PROPOSALS as u32,
            v_short: (m_active * 16) as u32,
            map_tiles: 1,
            output_multiplier: 1.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_topk16,
            &[
                (ring.shortlist_logits.raw(), 0),
                (shortlist.buffer().raw(), 0),
                (ring.cand_ids.raw(), 0),
                (ring.cand_logits.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&topk_p))],
            (DFLASH_NUM_PROPOSALS, 1, 1),
            (128, 1, 1),
        );

        let hp_p = Bf16MatmulParams {
            m: self.selector_rank as u32,
            n: DFLASH_HIDDEN as u32,
            b: DFLASH_NUM_PROPOSALS as u32,
            pad: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_bf16,
            &[
                (ring.x_norm.raw(), proposal_hs_off),
                (self.dflash_buf.raw(), self.selector_hidden_proj_off),
                (ring.h_proj.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&hp_p))],
            (self.selector_rank.div_ceil(4), 1, 1),
            (128, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // 7. Single-TG Q8 bilinear lattice greedy walk -> draft_out [7] u32
        let lat_p = DFlashLatticeParams {
            s: DFLASH_NUM_PROPOSALS as u32,
            k: DFLASH_SELECTOR_TOPK as u32,
            r: self.selector_rank as u32,
            anchor_id: safe_anchor,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_lattice,
            &[
                (ring.cand_ids.raw(), 0),
                (ring.cand_logits.raw(), 0),
                (ring.h_proj.raw(), 0),
                (self.dflash_buf.raw(), self.selector_pred_q_off),
                (self.dflash_buf.raw(), self.selector_pred_s_off),
                (self.dflash_buf.raw(), self.selector_succ_q_off),
                (self.dflash_buf.raw(), self.selector_succ_s_off),
                (ring.draft_out.raw(), 0),
            ],
            &[(8, bytemuck::bytes_of(&lat_p))],
            (1, 1, 1),
            (512, 1, 1),
        );

        Ok(())
    }

    /// Encode one complete 5-layer DFlash2 block pass + shortlist LM head + top-16 + Q8 bilinear
    /// lattice walk onto an existing `MTLCommandBuffer` (without committing).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_propose_block_into(
        &self,
        ctx: &MetalContext,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        shared_buf: &MtlBuffer,
        embed: &EmbedTable,
        lm_head_bits: u8,
        lm_q_or_ql_off: usize,
        lm_qh_off: usize,
        lm_s_off: usize,
        ring: &mut DFlashRingState,
        shortlist: &mut DFlashShortlist,
        anchor_tok: u32,
    ) -> Result<()> {
        let enc = MetalContext::new_concurrent_encoder(cb);
        let res = self.encode_propose_block_enc(
            ctx,
            &enc,
            shared_buf,
            embed,
            lm_head_bits,
            lm_q_or_ql_off,
            lm_qh_off,
            lm_s_off,
            ring,
            shortlist,
            anchor_tok,
        );
        enc.endEncoding();
        res
    }

    /// Run one complete 5-layer DFlash2 block pass + shortlist LM head + top-16 + Q8 bilinear
    /// lattice walk in ONE SINGLE `MTLCommandBuffer`, returning `[u32; 7]` draft tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block(
        &self,
        ctx: &MetalContext,
        shared_buf: &MtlBuffer,
        embed: &EmbedTable,
        lm_head_bits: u8,
        lm_q_or_ql_off: usize,
        lm_qh_off: usize,
        lm_s_off: usize,
        ring: &mut DFlashRingState,
        shortlist: &mut DFlashShortlist,
        anchor_tok: u32,
    ) -> Result<[u32; DFLASH_NUM_PROPOSALS]> {
        let cb = ctx.new_aux_command_buffer();
        self.encode_propose_block_into(
            ctx,
            &cb,
            shared_buf,
            embed,
            lm_head_bits,
            lm_q_or_ql_off,
            lm_qh_off,
            lm_s_off,
            ring,
            shortlist,
            anchor_tok,
        )?;
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in DFlashDrafter::propose_block: {}",
                err.localizedDescription()
            );
        }

        let mut drafts = [0u32; DFLASH_NUM_PROPOSALS];
        drafts.copy_from_slice(ring.draft_out.as_slice::<u32>(DFLASH_NUM_PROPOSALS));
        Ok(drafts)
    }

    /// Chain BOTH `append_context_hidden(keep)` AND the next cycle's `propose_block(anchor_tok)`
    /// inside ONE SINGLE `MTLCommandBuffer` on `ctx.aux_queue` (overlapping concurrently with
    /// target `rollback_async` on `ctx.queue`!).
    #[allow(clippy::too_many_arguments)]
    pub fn append_and_propose(
        &self,
        ctx: &MetalContext,
        shared_buf: &MtlBuffer,
        embed: &EmbedTable,
        lm_head_bits: u8,
        lm_q_or_ql_off: usize,
        lm_qh_off: usize,
        lm_s_off: usize,
        ring: &mut DFlashRingState,
        shortlist: &mut DFlashShortlist,
        taps_buf: &MtlBuffer,
        keep: usize,
        anchor_tok: u32,
    ) -> Result<[u32; DFLASH_NUM_PROPOSALS]> {
        let cb = ctx.new_aux_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        let res = (|| -> Result<()> {
            self.encode_append_context_hidden_enc(ctx, &enc, ring, taps_buf, 0, keep)?;
            if keep > 0 {
                MetalContext::barrier_all(&enc);
            }
            self.encode_propose_block_enc(
                ctx,
                &enc,
                shared_buf,
                embed,
                lm_head_bits,
                lm_q_or_ql_off,
                lm_qh_off,
                lm_s_off,
                ring,
                shortlist,
                anchor_tok,
            )
        })();
        enc.endEncoding();
        res?;

        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in DFlashDrafter::append_and_propose: {}",
                err.localizedDescription()
            );
        }

        let mut drafts = [0u32; DFLASH_NUM_PROPOSALS];
        drafts.copy_from_slice(ring.draft_out.as_slice::<u32>(DFLASH_NUM_PROPOSALS));
        Ok(drafts)
    }
}

impl DFlashRingState {
    /// Read the `[7, 16]` top-16 candidate token IDs and FP32 logits produced by the latest
    /// `propose_block` / `append_and_propose` pass (used for lossless temperature rejection sampling).
    pub fn read_top16_candidates(
        &self,
    ) -> ([[u32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS], [[f32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS]) {
        let flat_ids = self
            .cand_ids
            .as_slice::<u32>(DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK);
        let flat_logits = self
            .cand_logits
            .as_slice::<f32>(DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK);
        let mut ids = [[0u32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut logits = [[0.0f32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..DFLASH_NUM_PROPOSALS {
            let off = s * DFLASH_SELECTOR_TOPK;
            ids[s].copy_from_slice(&flat_ids[off..off + DFLASH_SELECTOR_TOPK]);
            logits[s].copy_from_slice(&flat_logits[off..off + DFLASH_SELECTOR_TOPK]);
        }
        (ids, logits)
    }
}

/// Lossless greedy verification of `k` (`<= 7`) DFlash2 proposals against target argmax predictions
/// `target_preds` (length `>= k + 1`, where `target_preds[i]` is the target's greedy next token
/// after block position `i`).
///
/// Returns `(n_accepted, next_token)` where `keep = n_accepted + 1` tokens are committed
/// (`drafts[0..n_accepted]` followed by bonus/correction `next_token`).
pub fn verify_greedy_k(drafts: &[u32], target_preds: &[u32]) -> (usize, u32) {
    assert!(
        !target_preds.is_empty(),
        "verify_greedy_k requires at least 1 target prediction"
    );
    let max_check = drafts.len().min(target_preds.len().saturating_sub(1));
    let mut n_accepted = 0usize;
    while n_accepted < max_check && target_preds[n_accepted] == drafts[n_accepted] {
        n_accepted += 1;
    }
    let next_token = target_preds[n_accepted];
    (n_accepted, next_token)
}

/// Lossless greedy verification of 7 DFlash2 proposals against target argmax predictions
/// `target_preds` (length `>= 8`, where `target_preds[i]` is the target's greedy next token
/// after block position `i`).
///
/// Returns `(n_accepted, next_token)` where `keep = n_accepted + 1` tokens are committed
/// (`drafts[0..n_accepted]` followed by bonus/correction `next_token`).
pub fn verify_greedy(drafts: &[u32; DFLASH_NUM_PROPOSALS], target_preds: &[u32]) -> (usize, u32) {
    verify_greedy_k(drafts, target_preds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_greedy_k_handles_adaptive_lengths() {
        let drafts = [10, 20, 30, 40, 50, 60, 70];

        // k = 3: 0 accepted -> correction token at index 0
        assert_eq!(verify_greedy_k(&drafts[..3], &[99, 20, 30, 40]), (0, 99));
        // k = 3: 2 accepted -> correction token at index 2
        assert_eq!(verify_greedy_k(&drafts[..3], &[10, 20, 88, 40]), (2, 88));
        // k = 3: all 3 accepted -> bonus token at index 3
        assert_eq!(verify_greedy_k(&drafts[..3], &[10, 20, 30, 77]), (3, 77));

        // k = 5: all 5 accepted -> bonus token at index 5
        assert_eq!(
            verify_greedy_k(&drafts[..5], &[10, 20, 30, 40, 50, 55]),
            (5, 55)
        );

        // k = 7: matches verify_greedy identically
        let preds = [10, 20, 30, 40, 99, 60, 70, 80];
        assert_eq!(verify_greedy(&drafts, &preds), (4, 99));
        assert_eq!(verify_greedy_k(&drafts, &preds), (4, 99));
    }

    #[test]
    fn resolve_shortlist_base_tiles_clamps_safely() {
        assert_eq!(resolve_shortlist_base_tiles(None, 15_505), SHORTLIST_BASE_TILES);
        assert_eq!(resolve_shortlist_base_tiles(Some(1024), 15_505), 1024);
        assert_eq!(resolve_shortlist_base_tiles(Some(1536), 15_505), 1536);
        assert_eq!(resolve_shortlist_base_tiles(Some(0), 15_505), SHORTLIST_MIN_BASE_TILES);
        assert_eq!(resolve_shortlist_base_tiles(Some(99_999), 15_505), SHORTLIST_MAX_TILES);
        assert_eq!(resolve_shortlist_base_tiles(Some(1024), 32), 32);
    }
}
