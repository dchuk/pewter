//! DFlash2 Block-Diffusion Speculative Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)
//!
//! Pure Rust + Metal implementation targeting Apple Silicon unified memory:
//! - 5-layer causal sliding-window block-diffusion transformer (`H=2048`, `I=6144`, `Hq=16`, `Hkv=2`, `D=128`)
//! - K=2 wrapped grouped causal dynamic convolutions (`G=128`, `GS=16`)
//! - Constant-size circular context KV ring (`cap = 2040` tokens)
//! - Zero-copy Q8 group-128 shortlist LM head + exact top-16 + Q8 low-rank bilinear lattice walk
//! - Entire `append_context_hidden` or `propose_block` pass executes in ONE `MTLCommandBuffer`

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice,
};
use rayon::prelude::*;

use crate::embed_stream::EmbedTable;
use crate::format::{DFlashSplitBufs, PupBinManifest};
use crate::metal::{MetalContext, MtlBuffer};
use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
#[allow(unused_imports)]
pub use crate::prompt_lookup::{
    BULK_COPY_DEFAULT_MIN_POS, BULK_COPY_ESCALATION_THRESHOLD, BULK_COPY_LARGE_LEN,
    BULK_COPY_MIN_FULL_BLOCK, BULK_COPY_MIN_REMAINING, BULK_COPY_SMALL_LEN, BulkCopyTracker,
    CONTEXT_COPY_BASE_WINDOW, CONTEXT_COPY_SUPER_WINDOW, CONTEXT_COPY_ULTRA_WINDOW,
    CONTEXT_COPY_WIDE_WINDOW, ContextCopyWindow, PROMPT_INDEX_MAX_PROBES, PromptIndex,
    bulk_copy_env_enabled, copy_line_norm_enabled, parse_bulk_copy_env_str,
    parse_copy_line_norm_env_str, parse_prompt_index_env_str, parse_wide_context_copy_env_str,
    prompt_index_enabled, strip_tool_line_numbers, strip_tool_line_numbers_always,
    wide_context_copy_enabled,
};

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
/// Qwen4 `<think>` reasoning-open token ID.
pub const QWEN4_THINK_OPEN_ID: u32 = 248_068;
/// Qwen4 `</think>` reasoning-close token ID.
pub const QWEN4_THINK_CLOSE_ID: u32 = 248_069;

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
const DFLASH_DEFAULT_MAX_CHUNK: usize = 128;
const DFLASH_MAX_UBATCH_CHUNK: usize = 128;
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

// =============================================================================
// 98K Contiguous Vocab Prefix Guard (`PUPS_DRAFT_PREFIX_ROWS`, `antirez/ds4`)
// =============================================================================

/// Default contiguous draft LM-head vocabulary prefix rows (`98,304` = `6,144` 16-row tiles,
/// ~60.4% less draft `lm_head` bandwidth vs full `248,320` vocab; per `antirez/ds4` `QWEN4_35B.md`).
pub const DEFAULT_DRAFT_PREFIX_ROWS: usize = 98_304;
/// Rolling window length of committed non-delimiter target tokens tracked by [`VocabPrefixGuard`].
pub const VOCAB_PREFIX_WINDOW: usize = 32;
/// OOV threshold inside the 32-token rolling window: `>= 2` OOV tokens trigger automatic revert
/// to full vocabulary; `< 2` OOV tokens keep the contiguous prefix active.
pub const VOCAB_PREFIX_OOV_LIMIT: usize = 2;
/// First Qwen4 special / chat / thinking control delimiter token ID (`248,044..`).
pub const QWEN4_SPECIAL_DELIMITER_MIN: u32 = 248_044;

/// Parse `PUPS_DRAFT_PREFIX_ROWS` (`"0"|"false"|"off"|"no"` -> `Some(0)` disabled; `"true"|"on"|"yes"` -> `Some(DEFAULT_DRAFT_PREFIX_ROWS)`; positive integer -> `Some(n)`).
pub fn parse_draft_prefix_rows_env(raw: &str) -> Option<usize> {
    let t = raw.trim().to_ascii_lowercase();
    if matches!(t.as_str(), "0" | "false" | "off" | "no") {
        return Some(0);
    }
    if matches!(t.as_str(), "true" | "on" | "yes") {
        return Some(DEFAULT_DRAFT_PREFIX_ROWS);
    }
    t.parse::<usize>().ok()
}

/// Configured contiguous draft prefix row budget (`PUPS_DRAFT_PREFIX_ROWS`, default `98,304` ON
/// after `5/5` consecutive M1 Pro paired wins stacked with `PEWTER_NONTEMPORAL_LOADS=1` and exact
/// SHA-256 parity; set `=0` to disable).
pub fn draft_prefix_rows_from_env() -> usize {
    std::env::var("PUPS_DRAFT_PREFIX_ROWS")
        .ok()
        .and_then(|v| parse_draft_prefix_rows_env(&v))
        .unwrap_or(DEFAULT_DRAFT_PREFIX_ROWS)
}

/// 32-token rolling-window guard (`antirez/ds4` `QWEN4_35B.md`) enabling lossless contiguous
/// `[0..prefix_rows)` draft `lm_head` scoring (`98,304` default, `PUPS_DRAFT_PREFIX_ROWS=0` disables).
///
/// Tracks the last `32` committed non-delimiter target tokens:
/// - Whenever `< 2` of the last 32 tokens fall outside `[0..prefix_rows)`, [`Self::is_prefix_active`]
///   is `true` and [`Self::effective_rows`] returns `prefix_rows` (~60% less dense draft `lm_head` BW,
///   zero indirection, 100% lossless because the target model ALWAYS verifies full 248,320 vocab).
/// - Whenever `>= 2` of the last 32 tokens are OOV (`tok >= prefix_rows`), automatically reverts to
///   `full_vocab`, and automatically recovers once the rolling window slides back to `< 2` OOV!
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabPrefixGuard {
    full_vocab: usize,
    prefix_rows: usize,
    window: [bool; VOCAB_PREFIX_WINDOW],
    cursor: usize,
    filled: usize,
    oov_count: usize,
}

impl VocabPrefixGuard {
    /// Construct a guard with explicit `full_vocab` and `prefix_rows` (`0` disables prefix mode).
    pub fn new(full_vocab: usize, prefix_rows: usize) -> Self {
        let clamped_prefix = if prefix_rows == 0 || prefix_rows >= full_vocab {
            0
        } else {
            prefix_rows
        };
        Self {
            full_vocab,
            prefix_rows: clamped_prefix,
            window: [false; VOCAB_PREFIX_WINDOW],
            cursor: 0,
            filled: 0,
            oov_count: 0,
        }
    }

    /// Construct a guard configured by `PUPS_DRAFT_PREFIX_ROWS` (default `98,304`, `=0` disables).
    pub fn from_env(full_vocab: usize) -> Self {
        Self::new(full_vocab, draft_prefix_rows_from_env())
    }

    /// Reset rolling window state for a new sequence.
    pub fn reset(&mut self) {
        self.window = [false; VOCAB_PREFIX_WINDOW];
        self.cursor = 0;
        self.filled = 0;
        self.oov_count = 0;
    }

    /// Returns `true` for Qwen4 special/control/chat/think delimiter token IDs that should be
    /// skipped by the OOV window so chat turns or `<think>`/`</think>` fences never falsely
    /// trigger full-vocab fallback.
    #[inline]
    pub fn is_special_delimiter(tok: u32) -> bool {
        tok >= QWEN4_SPECIAL_DELIMITER_MIN || tok == DFLASH_MASK_TOKEN_ID
    }

    /// Observe one committed target token ID, skipping built-in special/control delimiters.
    #[inline]
    pub fn observe_token(&mut self, tok: u32) {
        self.observe_token_checked(tok, false);
    }

    /// Observe one committed target token ID with an explicit caller-supplied delimiter flag
    /// (e.g. whitespace/punctuation delimiters from a tokenizer) in addition to special delimiters.
    #[inline]
    pub fn observe_token_checked(&mut self, tok: u32, is_delimiter: bool) {
        if self.prefix_rows == 0 || is_delimiter || Self::is_special_delimiter(tok) {
            return;
        }
        let is_oov = (tok as usize) >= self.prefix_rows;
        if self.filled == VOCAB_PREFIX_WINDOW {
            if self.window[self.cursor] {
                self.oov_count = self.oov_count.saturating_sub(1);
            }
        } else {
            self.filled += 1;
        }
        self.window[self.cursor] = is_oov;
        if is_oov {
            self.oov_count += 1;
        }
        self.cursor = (self.cursor + 1) % VOCAB_PREFIX_WINDOW;
    }

    /// Observe a slice of committed target token IDs (skipping built-in special delimiters).
    pub fn observe_tokens(&mut self, ids: &[u32]) {
        for &tok in ids {
            self.observe_token(tok);
        }
    }

    /// Returns `true` when contiguous `[0..prefix_rows)` draft scoring is active (`< 2` OOV in
    /// the last 32 non-delimiter tokens and `0 < prefix_rows < full_vocab`).
    #[inline]
    pub fn is_prefix_active(&self) -> bool {
        self.prefix_rows > 0
            && self.prefix_rows < self.full_vocab
            && self.oov_count < VOCAB_PREFIX_OOV_LIMIT
    }

    /// Effective number of contiguous vocabulary rows to score on the draft `lm_head`:
    /// `prefix_rows` when [`Self::is_prefix_active`], otherwise `full_vocab`.
    #[inline]
    pub fn effective_rows(&self) -> usize {
        if self.is_prefix_active() {
            self.prefix_rows
        } else {
            self.full_vocab
        }
    }

    #[inline]
    pub fn oov_count(&self) -> usize {
        self.oov_count
    }

    #[inline]
    pub fn window_len(&self) -> usize {
        self.filled
    }

    #[inline]
    pub fn prefix_rows(&self) -> usize {
        self.prefix_rows
    }

    #[inline]
    pub fn full_vocab(&self) -> usize {
        self.full_vocab
    }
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
    prefix_guard: VocabPrefixGuard,
}

impl DFlashShortlist {
    /// Construct a shortlist pre-populated with base tiles `0..base_tiles` plus mandatory special
    /// tiles. Defaults to [`SHORTLIST_BASE_TILES`] (`3,072` = `49,152` tokens) unless overridden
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
            prefix_guard: VocabPrefixGuard::from_env(valid_vocab),
        };
        sl.populate_defaults();
        sl.sync();
        Ok(sl)
    }

    /// Inspect the embedded 32-token [`VocabPrefixGuard`] (`PUPS_DRAFT_PREFIX_ROWS`).
    #[inline]
    pub fn prefix_guard(&self) -> &VocabPrefixGuard {
        &self.prefix_guard
    }

    /// Mutably access the embedded [`VocabPrefixGuard`].
    #[inline]
    pub fn prefix_guard_mut(&mut self) -> &mut VocabPrefixGuard {
        &mut self.prefix_guard
    }

    /// Effective contiguous draft vocabulary row budget from [`VocabPrefixGuard`].
    #[inline]
    pub fn effective_prefix_rows(&self) -> usize {
        self.prefix_guard.effective_rows()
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
        self.prefix_guard.reset();
        self.populate_defaults();
    }

    /// Observe prompt or generated token IDs; updates [`VocabPrefixGuard`] and lazily adds unseen
    /// shortlist tiles (filtering sporadic 1-of-32 OOV non-delimiter tail tiles above `prefix_rows`
    /// while prefix guard is active, then admitting full-vocab tail tiles whenever `>= 2` of the
    /// last 32 tokens fall outside `[0..prefix_rows)`).
    pub fn observe_tokens(&mut self, ids: &[u32]) {
        let mut added = false;
        for &tok in ids {
            self.prefix_guard.observe_token(tok);
            if (tok as usize) >= self.valid_vocab {
                continue;
            }
            if self.prefix_guard.is_prefix_active()
                && !VocabPrefixGuard::is_special_delimiter(tok)
                && (tok as usize) >= self.prefix_guard.prefix_rows()
            {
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
    /// Allocate a new DFlash2 ring + scratch state with default `max_chunk = 128`.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        Self::with_max_chunk(device, DFLASH_DEFAULT_MAX_CHUNK)
    }

    /// Allocate a new DFlash2 ring + scratch state with a custom context-append chunk size
    /// (capped at `128` tokens to bound draft scratch RAM; larger appends auto-chunk in 128-token slices).
    pub fn with_max_chunk(device: &ProtocolObject<dyn MTLDevice>, max_chunk: usize) -> Result<Self> {
        let max_chunk = max_chunk.clamp(1, DFLASH_MAX_UBATCH_CHUNK);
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
// SSD-Streamed Q8 Selector Table & CPU Bilinear Lattice Walk
// =============================================================================

#[cfg(target_os = "macos")]
const F_NOCACHE: libc::c_int = 48;
#[cfg(target_os = "macos")]
const F_RDAHEAD: libc::c_int = 45;

const SELECTOR_CACHE_SETS: usize = 2048; // 2-way set-associative -> 4,096 rows per table
const SELECTOR_CACHE_WAYS: usize = 2;
const SELECTOR_MAX_RANK: usize = 256;
const EMPTY_CACHE_TAG: u32 = u32::MAX;

struct SsdSelectorFd {
    fd: libc::c_int,
}

impl Drop for SsdSelectorFd {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

fn pread_exact(fd: libc::c_int, mut buf: &mut [u8], mut offset: libc::off_t) -> Result<()> {
    while !buf.is_empty() {
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len(),
                offset,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pread failed on selector fd {fd} at offset {offset}: {err}");
        }
        if n == 0 {
            bail!("Unexpected EOF on selector pread fd {fd} at offset {offset}");
        }
        let nu = n as usize;
        buf = &mut buf[nu..];
        offset += n as libc::off_t;
    }
    Ok(())
}

/// Bounded 2-way set-associative CPU cache for Q8 selector rows (`4,096` rows ≈ 1.05 MB at R=256).
///
/// Using `set = tok & 2047` with 2 ways means all high-frequency BPE token IDs `0..4096` map
/// with zero conflict misses.
struct SelectorRowCache {
    rank: usize,
    tags: Vec<u32>,
    victim: Vec<u8>,
    data: Vec<u8>,
    hits: u64,
    misses: u64,
}

impl SelectorRowCache {
    fn new(rank: usize) -> Self {
        let slots = SELECTOR_CACHE_SETS * SELECTOR_CACHE_WAYS;
        Self {
            rank,
            tags: vec![EMPTY_CACHE_TAG; slots],
            victim: vec![0u8; SELECTOR_CACHE_SETS],
            data: vec![0u8; slots * rank],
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
    fn get(&mut self, tok: u32) -> Option<&[u8]> {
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
    fn insert(&mut self, tok: u32, row: &[u8]) {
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

    fn clear(&mut self) {
        self.tags.fill(EMPTY_CACHE_TAG);
        self.victim.fill(0);
        self.hits = 0;
        self.misses = 0;
    }

    fn byte_size(&self) -> usize {
        self.tags.len() * std::mem::size_of::<u32>() + self.victim.len() + self.data.len()
    }
}

/// Uncached (`O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD=0`) SSD-streamed reader and CPU bilinear
/// lattice walker for DFlash2's Q8 group-128 `selector.pred` and `selector.succ` tables.
///
/// Replaces the `~129.13 MB` Metal-resident selector tables with a bounded CPU cache (`~4.1 MB`
/// total including preloaded FP16 scales so every cold token needs only 1 `pread`) while
/// matching the GPU `dflash_bilinear_lattice` kernel token-for-token.
pub struct SsdSelectorTable {
    fd: SsdSelectorFd,
    vocab_size: usize,
    selector_rank: usize,
    pred_q_file_off: u64,
    pred_s_file_off: u64,
    succ_q_file_off: u64,
    succ_s_file_off: u64,
    pred_s: Vec<u16>,
    succ_s: Vec<u16>,
    pred_cache: SelectorRowCache,
    succ_cache: SelectorRowCache,
}

impl SsdSelectorTable {
    /// Open `SsdSelectorTable` from a `.pupbin` file path and its deserialized manifest.
    pub fn open(path: &Path, manifest: &PupBinManifest) -> Result<Self> {
        let req = |name: &str| -> Result<(u64, Vec<usize>)> {
            let loc = manifest
                .tensors
                .get(name)
                .ok_or_else(|| anyhow!("DFlash2 tensor '{name}' missing from .pupbin manifest"))?;
            Ok((loc.offset, loc.shape.clone()))
        };
        let (pred_q_rel, pred_q_shape) = req("dflash.selector.pred.q")?;
        if pred_q_shape.len() != 2 {
            bail!("Unexpected dflash.selector.pred.q shape {pred_q_shape:?}");
        }
        let vocab_size = pred_q_shape[0];
        let selector_rank = pred_q_shape[1];
        let (pred_s_rel, _) = req("dflash.selector.pred.s")?;
        let (succ_q_rel, _) = req("dflash.selector.succ.q")?;
        let (succ_s_rel, _) = req("dflash.selector.succ.s")?;
        let base = manifest.dflash_section_offset;
        Self::open_from_parts(
            path,
            vocab_size,
            selector_rank,
            base + pred_q_rel,
            base + pred_s_rel,
            base + succ_q_rel,
            base + succ_s_rel,
        )
    }

    /// Low-level constructor opening `path` directly with `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD=0`.
    pub fn open_from_parts(
        path: &Path,
        vocab_size: usize,
        selector_rank: usize,
        pred_q_file_off: u64,
        pred_s_file_off: u64,
        succ_q_file_off: u64,
        succ_s_file_off: u64,
    ) -> Result<Self> {
        if selector_rank == 0
            || !selector_rank.is_multiple_of(128)
            || selector_rank > SELECTOR_MAX_RANK
        {
            bail!(
                "Unsupported DFlash2 selector_rank={selector_rank} (expected 128 or 256)"
            );
        }
        if vocab_size == 0 {
            bail!("SsdSelectorTable requires vocab_size > 0");
        }
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("Invalid selector path '{}'", path.display()))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            bail!(
                "Failed to open '{}' for F_NOCACHE selector streaming: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
        #[cfg(target_os = "macos")]
        unsafe {
            let _ = libc::fcntl(fd, F_NOCACHE, 1);
            let _ = libc::fcntl(fd, F_RDAHEAD, 0);
        }
        let ssd_fd = SsdSelectorFd { fd };

        let n_groups = selector_rank / 128;
        let s_elems = vocab_size * n_groups;
        let mut pred_s = vec![0u16; s_elems];
        let mut succ_s = vec![0u16; s_elems];
        pread_exact(
            ssd_fd.fd,
            bytemuck::cast_slice_mut(&mut pred_s),
            pred_s_file_off as libc::off_t,
        )?;
        pread_exact(
            ssd_fd.fd,
            bytemuck::cast_slice_mut(&mut succ_s),
            succ_s_file_off as libc::off_t,
        )?;
        #[cfg(target_endian = "big")]
        {
            for v in &mut pred_s {
                *v = u16::from_le(*v);
            }
            for v in &mut succ_s {
                *v = u16::from_le(*v);
            }
        }

        Ok(Self {
            fd: ssd_fd,
            vocab_size,
            selector_rank,
            pred_q_file_off,
            pred_s_file_off,
            succ_q_file_off,
            succ_s_file_off,
            pred_s,
            succ_s,
            pred_cache: SelectorRowCache::new(selector_rank),
            succ_cache: SelectorRowCache::new(selector_rank),
        })
    }

    /// Configured selector rank (`128` or `256`).
    #[inline]
    pub fn selector_rank(&self) -> usize {
        self.selector_rank
    }

    /// Configured vocabulary size.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Absolute file offsets `(pred_q, pred_s, succ_q, succ_s)` inside `.pupbin`.
    #[inline]
    pub fn file_offsets(&self) -> (u64, u64, u64, u64) {
        (
            self.pred_q_file_off,
            self.pred_s_file_off,
            self.succ_q_file_off,
            self.succ_s_file_off,
        )
    }

    /// Total CPU heap bytes held by the row caches and preloaded FP16 scale arrays.
    pub fn cache_bytes(&self) -> usize {
        self.pred_cache.byte_size()
            + self.succ_cache.byte_size()
            + (self.pred_s.len() + self.succ_s.len()) * std::mem::size_of::<u16>()
    }

    /// Cache statistics `(pred_hits, pred_misses, succ_hits, succ_misses)`.
    pub fn cache_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.pred_cache.hits,
            self.pred_cache.misses,
            self.succ_cache.hits,
            self.succ_cache.misses,
        )
    }

    /// Clear both row caches (useful for cold-vs-warm benchmarking).
    pub fn clear_cache(&mut self) {
        self.pred_cache.clear();
        self.succ_cache.clear();
    }

    #[inline]
    fn clamp_tok(&self, tok: u32) -> u32 {
        if (tok as usize) < self.vocab_size {
            tok
        } else {
            0
        }
    }

    /// Prefetch any cache-missed `succ` rows from `cand_ids` upfront (deduplicated, sorted by
    /// token ID for NVMe locality, and parallelized via `rayon` when `>= 4` cold misses occur).
    fn prefetch_succ_misses(&mut self, cand_ids: &[u32]) -> Result<()> {
        let rank = self.selector_rank;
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

        let raw_fd = self.fd.fd;
        let base_off = self.succ_q_file_off;
        if missing.len() >= 4 {
            let mut fetched = vec![0u8; missing.len() * rank];
            fetched
                .par_chunks_exact_mut(rank)
                .zip(missing.par_iter())
                .try_for_each(|(dst, &sid)| {
                    pread_exact(
                        raw_fd,
                        dst,
                        (base_off + (sid as u64) * (rank as u64)) as libc::off_t,
                    )
                })?;
            for (i, &sid) in missing.iter().enumerate() {
                self.succ_cache.insert(sid, &fetched[i * rank..(i + 1) * rank]);
            }
        } else {
            let mut row = [0u8; SELECTOR_MAX_RANK];
            for &sid in &missing {
                pread_exact(
                    raw_fd,
                    &mut row[..rank],
                    (base_off + (sid as u64) * (rank as u64)) as libc::off_t,
                )?;
                self.succ_cache.insert(sid, &row[..rank]);
            }
        }
        Ok(())
    }

    /// Exact CPU equivalent of `shaders/dflash.metal::dflash_bilinear_lattice`.
    ///
    /// Matches Q8 offset-127 dequantization, BF16 RNE rounding of `pv * h_proj`, 32-lane strided
    /// FMA accumulation + pairwise reduction, unary + bilinear score addition, and strict-`>`
    /// tie-breaking (lowest candidate index wins ties).
    pub fn lattice_walk_cpu(
        &mut self,
        cand_ids: &[u32],
        cand_logits: &[f32],
        h_proj_bf16: &[u16],
        anchor_id: u32,
    ) -> Result<[u32; DFLASH_NUM_PROPOSALS]> {
        let total_cands = DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK;
        let rank = self.selector_rank;
        let n_groups = rank / 128;
        if cand_ids.len() < total_cands {
            bail!(
                "lattice_walk_cpu cand_ids too short: {} < {total_cands}",
                cand_ids.len()
            );
        }
        if cand_logits.len() < total_cands {
            bail!(
                "lattice_walk_cpu cand_logits too short: {} < {total_cands}",
                cand_logits.len()
            );
        }
        if h_proj_bf16.len() < DFLASH_NUM_PROPOSALS * rank {
            bail!(
                "lattice_walk_cpu h_proj_bf16 too short: {} < {}",
                h_proj_bf16.len(),
                DFLASH_NUM_PROPOSALS * rank
            );
        }

        self.prefetch_succ_misses(&cand_ids[..total_cands])?;

        let raw_fd = self.fd.fd;
        let pred_q_base = self.pred_q_file_off;
        let succ_q_base = self.succ_q_file_off;

        let mut draft_out = [0u32; DFLASH_NUM_PROPOSALS];
        let mut pred_id = self.clamp_tok(anchor_id);
        let mut pred_row_buf = [0u8; SELECTOR_MAX_RANK];
        let mut succ_row_fallback = [0u8; SELECTOR_MAX_RANK];
        let mut scaled = [0.0f32; SELECTOR_MAX_RANK];

        for s in 0..DFLASH_NUM_PROPOSALS {
            // 1. Load predecessor Q8 row (cache hit or single F_NOCACHE pread)
            if let Some(hit) = self.pred_cache.get(pred_id) {
                pred_row_buf[..rank].copy_from_slice(hit);
            } else {
                pread_exact(
                    raw_fd,
                    &mut pred_row_buf[..rank],
                    (pred_q_base + (pred_id as u64) * (rank as u64)) as libc::off_t,
                )?;
                self.pred_cache.insert(pred_id, &pred_row_buf[..rank]);
            }

            // 2. Precompute `scaled[r] = float(bfloat(pv[r] * float(hp[r])))` ONCE per slot
            let hp = &h_proj_bf16[s * rank..(s + 1) * rank];
            let ps_off = (pred_id as usize) * n_groups;
            for g in 0..n_groups {
                let p_sc = f16::from_bits(self.pred_s[ps_off + g]).to_f32();
                let g_base = g * 128;
                for i in 0..128 {
                    let r = g_base + i;
                    let pv = ((pred_row_buf[r] as i32 - 127) as f32) * p_sc;
                    let prod = pv * bf16_to_f32(hp[r]);
                    scaled[r] = bf16_to_f32(f32_to_bf16_rne(prod));
                }
            }

            // 3. Score all 16 candidates and pick argmax (strict `>`, lowest index wins ties)
            let slot_off = s * DFLASH_SELECTOR_TOPK;
            let mut best_c = 0usize;
            let mut best_sc = f32::NEG_INFINITY;

            for c in 0..DFLASH_SELECTOR_TOPK {
                let raw_cid = cand_ids[slot_off + c];
                let sid = self.clamp_tok(raw_cid);
                let succ_q: &[u8] = if let Some(hit) = self.succ_cache.get(sid) {
                    hit
                } else {
                    // Rare fallback if >=3 cold misses in this block collided in the same 2-way set
                    pread_exact(
                        raw_fd,
                        &mut succ_row_fallback[..rank],
                        (succ_q_base + (sid as u64) * (rank as u64)) as libc::off_t,
                    )?;
                    self.succ_cache.insert(sid, &succ_row_fallback[..rank]);
                    &succ_row_fallback[..rank]
                };

                // Match GPU 32-lane strided FMA (`for (r = lane; r < R; r += 32)`) + simd_sum tree
                let ss_off = (sid as usize) * n_groups;
                let mut lane_acc = [0.0f32; 32];
                for g in 0..n_groups {
                    let s_sc = f16::from_bits(self.succ_s[ss_off + g]).to_f32();
                    let g_base = g * 128;
                    for sub in 0..4 {
                        let off = g_base + sub * 32;
                        let sq = &succ_q[off..off + 32];
                        let sc = &scaled[off..off + 32];
                        for lane in 0..32 {
                            let sv = ((sq[lane] as i32 - 127) as f32) * s_sc;
                            lane_acc[lane] = sc[lane].mul_add(sv, lane_acc[lane]);
                        }
                    }
                }
                let mut s16 = [0.0f32; 16];
                for i in 0..16 {
                    s16[i] = lane_acc[2 * i] + lane_acc[2 * i + 1];
                }
                let mut s8 = [0.0f32; 8];
                for i in 0..8 {
                    s8[i] = s16[2 * i] + s16[2 * i + 1];
                }
                let mut s4 = [0.0f32; 4];
                for i in 0..4 {
                    s4[i] = s8[2 * i] + s8[2 * i + 1];
                }
                let acc = (s4[0] + s4[1]) + (s4[2] + s4[3]);
                let total_score = cand_logits[slot_off + c] + acc;

                if total_score.is_finite() && (best_sc == f32::NEG_INFINITY || total_score > best_sc) {
                    best_sc = total_score;
                    best_c = c;
                }
            }

            let chosen_tok = cand_ids[slot_off + best_c];
            draft_out[s] = chosen_tok;
            pred_id = self.clamp_tok(chosen_tok);
        }

        Ok(draft_out)
    }
}

// =============================================================================
// DFlash2 Weight Offsets & Drafter Engine
// =============================================================================

struct DFlashWeightBufs {
    head_buf: MtlBuffer,
    head_len: usize,
    tail_buf: Option<MtlBuffer>,
    tail_base_off: usize,
}

impl DFlashWeightBufs {
    fn full(buf: MtlBuffer) -> Self {
        let len = buf.len();
        Self {
            head_buf: buf,
            head_len: len,
            tail_buf: None,
            tail_base_off: len,
        }
    }

    fn from_split(split: DFlashSplitBufs) -> Self {
        Self {
            head_buf: split.head_buf,
            head_len: split.head_len,
            tail_buf: split.tail_buf,
            tail_base_off: split.tail_base_off,
        }
    }

    #[inline]
    fn resolve(&self, section_off: usize) -> (&ProtocolObject<dyn MTLBuffer>, usize) {
        if section_off < self.head_len {
            (self.head_buf.raw(), section_off)
        } else if let Some(ref tail) = self.tail_buf {
            debug_assert!(
                section_off >= self.tail_base_off,
                "DFlash2 offset {section_off} falls inside unmapped selector gap [{}, {})",
                self.head_len,
                self.tail_base_off
            );
            (tail.raw(), section_off - self.tail_base_off)
        } else {
            (self.head_buf.raw(), section_off)
        }
    }

    fn validate_span(&self, name: &str, section_off: usize, byte_len: usize) -> Result<()> {
        let end = section_off
            .checked_add(byte_len)
            .ok_or_else(|| anyhow!("DFlash2 tensor '{name}' byte span overflow"))?;
        if end <= self.head_len {
            return Ok(());
        }
        if let Some(ref tail) = self.tail_buf {
            let tail_end = self.tail_base_off.saturating_add(tail.len());
            if section_off >= self.tail_base_off && end <= tail_end {
                return Ok(());
            }
        }
        bail!(
            "DFlash2 active tensor '{name}' [{section_off}..{end}) is not covered by mapped Metal buffers (head=[0..{}), tail=[{}..{}))",
            self.head_len,
            self.tail_base_off,
            self.tail_base_off + self.tail_buf.as_ref().map_or(0, |b| b.len())
        );
    }

    #[inline]
    fn resident_bytes(&self) -> usize {
        self.head_len + self.tail_buf.as_ref().map_or(0, |b| b.len())
    }
}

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

struct ParsedDFlashManifest {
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

fn parse_dflash_manifest(manifest: &PupBinManifest) -> Result<ParsedDFlashManifest> {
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
            bail!(
                "Unexpected {p}.qkv.q shape {qkv_shape:?}, expected [{DFLASH_QKV_DIM}, {expected_qkv_cols}]"
            );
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

    Ok(ParsedDFlashManifest {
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

/// Pure Rust + Metal `RadixArk/Qwen4-35B-A3B-Dflash2` drafter referencing zero-copy `.pupbin` weights.
/// Supports both Q8 (`dflash_bits == 8`) and lossless-target Q4_0 (`dflash_bits == 4`) drafter weights,
/// both Q8 and Q6_0 target shortlist LM heads, on-demand SSD/Metal embeddings, and either Metal-resident
/// GPU lattice walk (`from_manifest`) or SSD-streamed CPU lattice walk (`from_split_ssd`).
pub struct DFlashDrafter {
    weights: DFlashWeightBufs,
    ssd_selector: Option<Mutex<SsdSelectorTable>>,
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
    /// Load all `dflash.*` tensor offsets from `PupBinManifest` referencing a single full `dflash_buf`
    /// (Metal-resident GPU `dflash_bilinear_lattice`).
    pub fn from_manifest(manifest: &PupBinManifest, dflash_buf: MtlBuffer) -> Result<Self> {
        let p = parse_dflash_manifest(manifest)?;
        Ok(Self {
            weights: DFlashWeightBufs::full(dflash_buf),
            ssd_selector: None,
            dflash_bits: p.dflash_bits,
            vocab_size: p.vocab_size,
            valid_vocab: p.valid_vocab,
            fc_in_dim: p.fc_in_dim,
            inter_dim: p.inter_dim,
            selector_rank: p.selector_rank,
            neg_log2_step: p.neg_log2_step,
            fc_q_off: p.fc_q_off,
            fc_s_off: p.fc_s_off,
            hidden_norm_off: p.hidden_norm_off,
            norm_off: p.norm_off,
            selector_hidden_proj_off: p.selector_hidden_proj_off,
            selector_pred_q_off: p.selector_pred_q_off,
            selector_pred_s_off: p.selector_pred_s_off,
            selector_succ_q_off: p.selector_succ_q_off,
            selector_succ_s_off: p.selector_succ_s_off,
            layers: p.layers,
        })
    }

    /// Load `DFlashDrafter` using split zero-copy Metal buffers (`head_buf` + optional `tail_buf`)
    /// with `selector.pred` / `selector.succ` streamed on-demand from SSD via `F_NOCACHE` `pread`
    /// and walked on CPU, saving `~129.13 MB` of Metal & physical RAM without repacking `.pupbin`.
    pub fn from_split_ssd(manifest: &PupBinManifest, split_bufs: DFlashSplitBufs) -> Result<Self> {
        let p = parse_dflash_manifest(manifest)?;
        let ssd = SsdSelectorTable::open(&split_bufs.file_path, manifest)?;
        let weights = DFlashWeightBufs::from_split(split_bufs);

        // Fail fast if any active (non-selector) dflash.* tensor lies outside head_buf/tail_buf.
        for (name, loc) in &manifest.tensors {
            if !name.starts_with("dflash.")
                || matches!(
                    name.as_str(),
                    "dflash.selector.pred.q"
                        | "dflash.selector.pred.s"
                        | "dflash.selector.succ.q"
                        | "dflash.selector.succ.s"
                )
            {
                continue;
            }
            weights.validate_span(name, loc.offset as usize, loc.bytes as usize)?;
        }

        Ok(Self {
            weights,
            ssd_selector: Some(Mutex::new(ssd)),
            dflash_bits: p.dflash_bits,
            vocab_size: p.vocab_size,
            valid_vocab: p.valid_vocab,
            fc_in_dim: p.fc_in_dim,
            inter_dim: p.inter_dim,
            selector_rank: p.selector_rank,
            neg_log2_step: p.neg_log2_step,
            fc_q_off: p.fc_q_off,
            fc_s_off: p.fc_s_off,
            hidden_norm_off: p.hidden_norm_off,
            norm_off: p.norm_off,
            selector_hidden_proj_off: p.selector_hidden_proj_off,
            selector_pred_q_off: p.selector_pred_q_off,
            selector_pred_s_off: p.selector_pred_s_off,
            selector_succ_q_off: p.selector_succ_q_off,
            selector_succ_s_off: p.selector_succ_s_off,
            layers: p.layers,
        })
    }

    /// True if `selector.pred`/`selector.succ` are SSD-streamed and walked on CPU.
    #[inline]
    pub fn is_ssd_selector(&self) -> bool {
        self.ssd_selector.is_some()
    }

    /// Metal-mapped weight bytes resident for this drafter (`~154.9 MB` in split SSD mode vs
    /// `~284.0 MB` in full Metal mode on Q4 DFlash2).
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.weights.resident_bytes()
    }

    /// CPU heap bytes held by the SSD selector cache (`0` in GPU-resident mode).
    pub fn ssd_selector_cache_bytes(&self) -> usize {
        self.ssd_selector
            .as_ref()
            .and_then(|m| m.lock().ok())
            .map_or(0, |ssd| ssd.cache_bytes())
    }

    /// Cache statistics `(pred_hits, pred_misses, succ_hits, succ_misses)` when SSD selector is active.
    pub fn ssd_selector_cache_stats(&self) -> Option<(u64, u64, u64, u64)> {
        self.ssd_selector
            .as_ref()
            .and_then(|m| m.lock().ok())
            .map(|ssd| ssd.cache_stats())
    }

    /// Finalize `[u32; 7]` draft tokens after a `propose_block` / `append_and_propose` GPU command
    /// buffer has completed: runs CPU bilinear lattice walk when `ssd_selector` is active, or reads
    /// GPU-produced `ring.draft_out` when running in full Metal mode.
    pub fn finish_draft_tokens(
        &self,
        ring: &DFlashRingState,
        anchor_tok: u32,
    ) -> Result<[u32; DFLASH_NUM_PROPOSALS]> {
        if let Some(ref ssd_lock) = self.ssd_selector {
            let safe_anchor = if (anchor_tok as usize) < self.vocab_size {
                anchor_tok
            } else {
                0
            };
            let cand_ids = ring
                .cand_ids
                .as_slice::<u32>(DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK);
            let cand_logits = ring
                .cand_logits
                .as_slice::<f32>(DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK);
            let h_proj = ring
                .h_proj
                .as_slice::<u16>(DFLASH_NUM_PROPOSALS * self.selector_rank);
            let mut ssd = ssd_lock
                .lock()
                .map_err(|_| anyhow!("SsdSelectorTable mutex poisoned"))?;
            ssd.lattice_walk_cpu(cand_ids, cand_logits, h_proj, safe_anchor)
        } else {
            let mut drafts = [0u32; DFLASH_NUM_PROPOSALS];
            drafts.copy_from_slice(ring.draft_out.as_slice::<u32>(DFLASH_NUM_PROPOSALS));
            Ok(drafts)
        }
    }

    /// Encode a Q8 or Q4_0 drafter matrix-vector / small-batch / prefill projection, resolving
    /// `q_off` and `s_off` across `head_buf` / `tail_buf`.
    #[allow(clippy::too_many_arguments)]
    fn encode_dflash_proj(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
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
        let (q_raw, q_rel) = self.weights.resolve(q_off);
        let (s_raw, s_rel) = self.weights.resolve(s_off);
        let bufs = [
            (x_buf.raw(), x_off),
            (q_raw, q_rel),
            (s_raw, s_rel),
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
                    self.weights.resolve(self.hidden_norm_off),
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
                        self.weights.resolve(layer.k_norm_off),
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
        let pso_lattice = if self.ssd_selector.is_none() {
            Some(ctx.pipeline("dflash_bilinear_lattice")?)
        } else {
            None
        };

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
                    self.weights.resolve(layer.input_norm_off),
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
                        self.weights.resolve(conv.kernel_proj_off),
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
                        self.weights.resolve(conv.base_side0_off),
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
                    self.weights.resolve(layer.q_norm_off),
                    self.weights.resolve(layer.k_norm_off),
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
                        self.weights.resolve(conv.base_side1_off),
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
                    self.weights.resolve(layer.post_attn_norm_off),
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
                        self.weights.resolve(conv.kernel_proj_off),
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
                        self.weights.resolve(conv.base_side0_off),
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
                        self.weights.resolve(conv.base_side1_off),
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
                self.weights.resolve(self.norm_off),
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
                self.weights.resolve(self.selector_hidden_proj_off),
                (ring.h_proj.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&hp_p))],
            (self.selector_rank.div_ceil(4), 1, 1),
            (128, 1, 1),
        );

        // 7. Single-TG Q8 bilinear lattice greedy walk -> draft_out [7] u32
        //    Skipped when `ssd_selector` is active; `finish_draft_tokens` runs CPU walk instead!
        if let Some(pso_lattice) = pso_lattice {
            MetalContext::barrier_all(enc);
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
                    self.weights.resolve(self.selector_pred_q_off),
                    self.weights.resolve(self.selector_pred_s_off),
                    self.weights.resolve(self.selector_succ_q_off),
                    self.weights.resolve(self.selector_succ_s_off),
                    (ring.draft_out.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&lat_p))],
                (1, 1, 1),
                (512, 1, 1),
            );
        }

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

        self.finish_draft_tokens(ring, anchor_tok)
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

        self.finish_draft_tokens(ring, anchor_tok)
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

    /// Build a Spine-First branching speculative tree of size `<= max_nodes` from the latest
    /// DFlash-2 top-16 shortlist candidates with **ZERO extra DFlash draft passes**.
    pub fn build_draft_tree(
        &self,
        anchor_tok: u32,
        spine_drafts: &[u32; DFLASH_NUM_PROPOSALS],
        max_nodes: usize,
        valid_vocab: usize,
    ) -> PupDraftTree {
        let (cand_ids, cand_logits) = self.read_top16_candidates();
        PupDraftTree::build_spine_first(
            anchor_tok,
            spine_drafts,
            &cand_ids,
            &cand_logits,
            max_nodes,
            valid_vocab,
        )
    }
}

// =============================================================================
// Zero-Rollback Tree-GDN Speculative Branching Tree (`PUPS_TREE_GDN=1`)
// =============================================================================

/// Maximum number of nodes supported in a Pack-of-Pups branching speculative tree.
pub const PUPS_TREE_MAX_NODES: usize = 12;
/// Default branching tree node budget when `PUPS_TREE_GDN=1` (`1` root + `7` spine + `2` rescue branches).
pub const PUPS_TREE_DEFAULT_NODES: usize = 10;

/// Parse `PUPS_TREE_GDN` env value (default OFF `false`; `"1"|"true"|"yes"|"on"` enables).
#[inline]
pub fn parse_pups_tree_gdn_env(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Returns `true` when Zero-Rollback Tree-GDN branching verification is opted in via `PUPS_TREE_GDN=1`
/// (default `false` for zero RAM overhead and zero behavior change).
pub fn pups_tree_gdn_enabled() -> bool {
    std::env::var("PUPS_TREE_GDN")
        .ok()
        .is_some_and(|raw| parse_pups_tree_gdn_env(&raw))
}

/// Configured branching tree node count (`PUPS_TREE_GDN_NODES`, default `10`, clamped `2..=12`).
pub fn pups_tree_gdn_nodes() -> usize {
    std::env::var("PUPS_TREE_GDN_NODES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(PUPS_TREE_DEFAULT_NODES)
        .clamp(2, PUPS_TREE_MAX_NODES)
}

/// Topological branching draft tree (`len` in `2..=12`, root = `0`, `parent[0] = -1`, `parent[i] < i`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PupDraftTree {
    pub tokens: [u32; PUPS_TREE_MAX_NODES],
    pub len: usize,
    pub parent: [i8; PUPS_TREE_MAX_NODES],
    pub depth: [u8; PUPS_TREE_MAX_NODES],
    /// `anc_mask[i]`: bit `j` is set iff node `j` is an ancestor-or-self of node `i` (`anc_mask[0] = 1`).
    pub anc_mask: [u16; PUPS_TREE_MAX_NODES],
    /// `conv_sel[i] = [1-back, 2-back, 3-back]`:
    /// - `>= 0`: tree row index `0..len`
    /// - `-1`: `conv_state[2]` (1-back history)
    /// - `-2`: `conv_state[1]` (2-back history)
    /// - `-3`: `conv_state[0]` (3-back history)
    pub conv_sel: [[i8; 3]; PUPS_TREE_MAX_NODES],
    /// `ple_sel[i] = [9-back, 6-back, 3-back]` for Layer-1 PLE dilated conv1d (`k=4, d=3, state_len=9`):
    /// - `>= 0`: tree row index `0..len`
    /// - `-9..-1`: `ple.conv_state[9 + s]`
    pub ple_sel: [[i8; 3]; PUPS_TREE_MAX_NODES],
}

impl PupDraftTree {
    /// Construct and validate a [`PupDraftTree`] from parallel topological `tokens` and `parents`
    /// slices (`2 <= len <= 12`, `parents[0] == -1`, `0 <= parents[i] < i` for `i >= 1`).
    pub fn from_nodes(tokens_in: &[u32], parents_in: &[i8]) -> Result<Self> {
        let len = tokens_in.len();
        if len != parents_in.len() {
            bail!(
                "PupDraftTree tokens len ({len}) != parents len ({})",
                parents_in.len()
            );
        }
        if !(2..=PUPS_TREE_MAX_NODES).contains(&len) {
            bail!(
                "PupDraftTree len must be in 2..={PUPS_TREE_MAX_NODES}, got {len}"
            );
        }
        if parents_in[0] != -1 {
            bail!("PupDraftTree root parent[0] must be -1, got {}", parents_in[0]);
        }

        let mut tokens = [0u32; PUPS_TREE_MAX_NODES];
        let mut parent = [-1i8; PUPS_TREE_MAX_NODES];
        let mut depth = [0u8; PUPS_TREE_MAX_NODES];
        let mut anc_mask = [0u16; PUPS_TREE_MAX_NODES];
        let mut conv_sel = [[0i8; 3]; PUPS_TREE_MAX_NODES];
        let mut ple_sel = [[0i8; 3]; PUPS_TREE_MAX_NODES];

        tokens[0] = tokens_in[0];
        parent[0] = -1;
        depth[0] = 0;
        anc_mask[0] = 1u16;

        for i in 1..len {
            let p = parents_in[i];
            if p < 0 || (p as usize) >= i {
                bail!("PupDraftTree non-topological parent[{i}] = {p}");
            }
            let pu = p as usize;
            tokens[i] = tokens_in[i];
            parent[i] = p;
            depth[i] = depth[pu] + 1;
            anc_mask[i] = anc_mask[pu] | (1u16 << i);
        }

        #[inline]
        fn step_back(parent: &[i8; PUPS_TREE_MAX_NODES], cur: i8) -> i8 {
            if cur >= 0 {
                parent[cur as usize]
            } else {
                cur - 1
            }
        }

        for i in 0..len {
            let b1 = step_back(&parent, i as i8);
            let b2 = step_back(&parent, b1);
            let b3 = step_back(&parent, b2);
            conv_sel[i] = [b1, b2, b3];

            let mut cur = b3;
            for _ in 0..3 {
                cur = step_back(&parent, cur);
            }
            let b6 = cur;
            for _ in 0..3 {
                cur = step_back(&parent, cur);
            }
            let b9 = cur;
            ple_sel[i] = [b9, b6, b3];
        }

        Ok(Self {
            tokens,
            len,
            parent,
            depth,
            anc_mask,
            conv_sel,
            ple_sel,
        })
    }

    /// Build a pure linear chain tree `0 -> 1 -> ... -> drafts.len()` (`1 <= drafts.len() <= 11`).
    pub fn build_linear_chain(anchor_tok: u32, drafts: &[u32]) -> Self {
        let k = drafts.len().clamp(1, PUPS_TREE_MAX_NODES - 1);
        let mut toks = Vec::with_capacity(k + 1);
        let mut parents = Vec::with_capacity(k + 1);
        toks.push(anchor_tok);
        parents.push(-1i8);
        for (idx, &d) in drafts[..k].iter().enumerate() {
            toks.push(d);
            parents.push(idx as i8);
        }
        Self::from_nodes(&toks, &parents).expect("linear chain tree is always valid")
    }

    /// Build a **Spine-First branching tree** of size `T <= max_nodes` (`2..=12`) from DFlash-2's
    /// lattice-walked spine `spine_drafts` and `[7, 16]` shortlist top-16 `(cand_ids, cand_logits)`:
    ///
    /// - Root `0` = `anchor_tok`.
    /// - Spine nodes `1..=k_spine` = `spine_drafts[0..k_spine]` (`k_spine = 7` whenever `max_nodes >= 9`,
    ///   so the tree is a strict superset of the full 7-draft linear spine!).
    /// - Rescue branches `k_spine+1..max_nodes` = highest-value runner-up tokens (top-2 and high-prob
    ///   top-3 candidates distinct from the spine token) ranked by `p_runner_up * prod_anc_p`.
    pub fn build_spine_first(
        anchor_tok: u32,
        spine_drafts: &[u32],
        cand_ids: &[[u32; DFLASH_SELECTOR_TOPK]],
        cand_logits: &[[f32; DFLASH_SELECTOR_TOPK]],
        max_nodes: usize,
        valid_vocab: usize,
    ) -> Self {
        let max_nodes = max_nodes.clamp(2, PUPS_TREE_MAX_NODES);
        let max_spine_avail = spine_drafts.len().min(cand_ids.len()).min(cand_logits.len());
        let k_spine = if max_nodes >= 9 {
            max_spine_avail.min(7).min(max_nodes - 1)
        } else if max_nodes >= 5 {
            max_spine_avail.min(max_nodes - 2)
        } else {
            max_spine_avail.min(max_nodes - 1)
        }
        .max(1);

        let mut toks: Vec<u32> = Vec::with_capacity(max_nodes);
        let mut parents: Vec<i8> = Vec::with_capacity(max_nodes);
        toks.push(anchor_tok);
        parents.push(-1i8);
        for s in 0..k_spine {
            toks.push(spine_drafts[s]);
            parents.push(s as i8);
        }

        let rescue_budget = max_nodes.saturating_sub(toks.len());
        if rescue_budget > 0 {
            // Compute top-16 softmax probabilities per spine slot and cumulative spine survival prob.
            let mut cum_anc_p = 1.0f64;
            let mut rescue_cands: Vec<(usize, u32, f64)> = Vec::with_capacity(k_spine * 3);

            for s in 0..k_spine {
                let ids = &cand_ids[s];
                let logits = &cand_logits[s];

                let mut max_l = f32::NEG_INFINITY;
                for &v in logits {
                    if v.is_finite() && v > max_l {
                        max_l = v;
                    }
                }
                let mut probs = [0.0f64; DFLASH_SELECTOR_TOPK];
                if max_l.is_finite() {
                    let mut sum = 0.0f64;
                    for j in 0..DFLASH_SELECTOR_TOPK {
                        if logits[j].is_finite() {
                            let e = ((logits[j] - max_l) as f64).exp();
                            probs[j] = e;
                            sum += e;
                        }
                    }
                    if sum > 0.0 && sum.is_finite() {
                        for p in &mut probs {
                            *p /= sum;
                        }
                    }
                }

                // Rank distinct runner-up candidates at slot s (skipping spine_drafts[s]).
                let spine_tok = spine_drafts[s];
                let mut p_spine = 0.0f64;
                let mut runners: Vec<(u32, f64)> = Vec::with_capacity(DFLASH_SELECTOR_TOPK);
                for j in 0..DFLASH_SELECTOR_TOPK {
                    let tid = ids[j];
                    let pr = probs[j];
                    if tid == spine_tok {
                        if pr > p_spine {
                            p_spine = pr;
                        }
                        continue;
                    }
                    if (tid as usize) >= valid_vocab || pr <= 0.0 {
                        continue;
                    }
                    if !runners.iter().any(|&(t, _)| t == tid) {
                        runners.push((tid, pr));
                    }
                }
                if p_spine <= 0.0 {
                    // Fallback if lattice walk selected a token with tiny top-16 prob.
                    p_spine = probs[0].max(0.25);
                }
                runners.sort_by(|a, b| b.1.total_cmp(&a.1));

                // Top-2 runner-up always eligible; top-3 eligible if prob >= 0.12.
                if let Some(&(tok2, p2)) = runners.first() {
                    rescue_cands.push((s, tok2, cum_anc_p * p2));
                }
                if let Some(&(tok3, p3)) = runners.get(1)
                    && p3 >= 0.12
                {
                    rescue_cands.push((s, tok3, cum_anc_p * p3));
                }

                cum_anc_p *= p_spine.clamp(0.05, 1.0);
            }

            rescue_cands.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });

            for (parent_node, tok, _score) in rescue_cands {
                if toks.len() >= max_nodes {
                    break;
                }
                let p_i8 = parent_node as i8;
                // Avoid duplicate sibling under the same parent.
                let dup_sibling = (1..toks.len())
                    .any(|idx| parents[idx] == p_i8 && toks[idx] == tok);
                if dup_sibling {
                    continue;
                }
                toks.push(tok);
                parents.push(p_i8);
            }
        }

        Self::from_nodes(&toks, &parents).expect("spine-first tree is always valid")
    }

    /// Return the tokens along `path` (`[self.tokens[path[0]], ...]`).
    pub fn path_tokens(&self, path: &[usize]) -> Vec<u32> {
        path.iter().map(|&idx| self.tokens[idx]).collect()
    }

    /// Compute the 3 source row indices for `gdn_conv_commit_path` (`[old_conv_state; qkv_raw[path]]`):
    /// `< 0` indexes `conv_state_in[3 + sel]`, `>= 0` indexes `qkv_raw_saved[sel]`.
    pub fn gdn_conv_commit_sel(&self, path: &[usize]) -> [i32; 3] {
        let n_acc = path.len();
        let mut sel = [0i32; 3];
        for s in 0..3usize {
            let pos = n_acc + s;
            sel[s] = if pos < 3 {
                (pos as i32) - 3
            } else {
                path[pos - 3] as i32
            };
        }
        sel
    }

    /// Compute the 9 source row indices for `ple_conv_commit_path` (`[old_conv_state; gated_normed[path]]`):
    /// `< 0` indexes `ple.conv_state[9 + sel]`, `>= 0` indexes `gated_normed_saved[sel]`.
    pub fn ple_conv_commit_sel(&self, path: &[usize]) -> [i32; 9] {
        let n_acc = path.len();
        let mut sel = [0i32; 9];
        for s in 0..9usize {
            let pos = n_acc + s;
            sel[s] = if pos < 9 {
                (pos as i32) - 9
            } else {
                path[pos - 9] as i32
            };
        }
        sel
    }
}

/// Audited Gumbel noise term for speculative tree / draft candidate selection
/// (`trymirai/uzu` PR #1513):
/// - When `!temperature.is_finite() || temperature <= 0.0` (greedy mode), returns strictly `0.0`
///   without multiplying `0.0 * inf`, completely eliminating `0.0 * inf = NaN` hazards even for
///   boundary `u01 in {0.0, 1.0}` or non-finite RNG inputs.
/// - When `temperature > 0.0`, clamps `u01` strictly inside `[1e-12, 1.0 - 1e-12]` so the returned
///   `temperature * (-(-u.ln()).ln())` is always finite.
#[inline]
pub fn gumbel_noise_for_temperature(u01: f64, temperature: f32) -> f64 {
    if !temperature.is_finite() || temperature <= 0.0 {
        return 0.0;
    }
    if !u01.is_finite() {
        return 0.0;
    }
    let u = u01.clamp(1e-12, 1.0 - 1e-12);
    let g = -(-u.ln()).ln();
    (temperature as f64) * g
}

/// Apply audited temperature-scaled Gumbel noise to a candidate `logit`:
/// returns `logit` bit-identically when `temperature <= 0.0` (zero `0.0 * inf = NaN` risk).
#[inline]
pub fn apply_temperature_gumbel_score(logit: f32, u01: f64, temperature: f32) -> f32 {
    if !temperature.is_finite() || temperature <= 0.0 {
        return logit;
    }
    if !logit.is_finite() {
        return logit;
    }
    ((logit as f64) + gumbel_noise_for_temperature(u01, temperature)) as f32
}

/// Outcome of lossless greedy verification walking a [`PupDraftTree`] against target argmax IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Accepted root-to-leaf/interior node indices in `tree` (always starts with `0`, length `1..=tree.len`).
    pub accepted_path: Vec<usize>,
    /// Emitted output tokens (`n_accepted` accepted draft tokens followed by `bonus_token`).
    pub emitted_tokens: Vec<u32>,
    /// Bonus/correction token predicted at the final accepted node (`target_argmax[accepted_path.last()]`).
    pub bonus_token: u32,
    /// Number of accepted draft tokens (`accepted_path.len() - 1`).
    pub n_accepted: usize,
    /// `true` when the accepted path pivoted onto a non-spine rescue branch.
    pub took_rescue_branch: bool,
}

/// 100% lossless greedy tree verification: starting at root `cur = 0`, reads `pred = target_argmax[cur]`;
/// if `cur` has a child `c` in `tree` with `tree.tokens[c] == pred`, emits `pred`, pushes `c` onto
/// `accepted_path`, advances `cur = c`, and repeats; otherwise emits `pred` as `bonus_token` and stops.
pub fn verify_tree_greedy(tree: &PupDraftTree, target_argmax: &[u32]) -> TreeVerifyOutcome {
    assert!(
        tree.len >= 1 && target_argmax.len() >= tree.len,
        "verify_tree_greedy requires target_argmax.len() ({}) >= tree.len ({})",
        target_argmax.len(),
        tree.len
    );
    let mut accepted_path = Vec::with_capacity(tree.len);
    let mut emitted_tokens = Vec::with_capacity(tree.len);
    let mut cur = 0usize;
    accepted_path.push(0);
    let mut took_rescue_branch = false;

    loop {
        let pred = target_argmax[cur];
        let mut matched: Option<usize> = None;
        for c in (cur + 1)..tree.len {
            if tree.parent[c] as usize == cur && tree.tokens[c] == pred {
                matched = Some(c);
                break;
            }
        }
        emitted_tokens.push(pred);
        if let Some(c) = matched {
            if c != cur + 1 {
                took_rescue_branch = true;
            }
            accepted_path.push(c);
            cur = c;
        } else {
            let n_accepted = accepted_path.len() - 1;
            return TreeVerifyOutcome {
                accepted_path,
                emitted_tokens,
                bonus_token: pred,
                n_accepted,
                took_rescue_branch,
            };
        }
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

// =============================================================================
// Zero-Probe p_top1 Wakeup + MoE Unique-Expert Saturation Adaptive Controller
// (inspired by Neroued/ninfer)
// =============================================================================

/// Default target `p_top1` confidence threshold that immediately wakes up bypassed/cooled-down
/// speculative decoding without waiting for a forced probe step.
pub const DEFAULT_WAKEUP_P_TOP1_THRESHOLD: f32 = 0.72;

/// Default MoE layer count for the SLRU saturation cost model (`Pack-of-Pups` = 40 layers).
pub const DEFAULT_MOE_NUM_LAYERS: usize = 40;
/// Default total experts per MoE layer (`Pack-of-Pups` = 256 experts).
pub const DEFAULT_MOE_TOTAL_EXPERTS: usize = 256;
/// Default active top-K experts per token per layer (`Pack-of-Pups` = 8 experts).
pub const DEFAULT_MOE_TOP_K: usize = 8;

/// Default resident MoE bandwidth cost per expected unique expert across layers (ms).
pub const DEFAULT_ROOFLINE_EXPERT_MS: f64 = 0.08;
/// Default Metal GEMM / MoE SIMD tile row width (`4` rows; crossing `M > 4` incurs `tile_jump`).
pub const DEFAULT_ROOFLINE_TILE_WIDTH: usize = 4;
/// Default discrete step cost (ms) incurred when verify batch `M` crosses a `roofline_tile_width` boundary.
pub const DEFAULT_ROOFLINE_TILE_JUMP_MS: f64 = 0.35;

/// Parse a `PUPS_ROOFLINE_COST` env value (`"0"|"false"|"off"|"no"` disables; everything else enables).
#[inline]
pub fn parse_pups_roofline_cost_env(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Returns whether the MoE roofline verify cost model (`cost(M) = fixed + E*(1 - ((E - K)/E)^M) + tile_jump`)
/// is enabled via `PUPS_ROOFLINE_COST` (defaults to `true` ON; set `PUPS_ROOFLINE_COST=0` to revert
/// to legacy tiered / linear cost for clean paired A/B testing).
pub fn pups_roofline_cost_enabled() -> bool {
    std::env::var("PUPS_ROOFLINE_COST")
        .map(|raw| parse_pups_roofline_cost_env(&raw))
        .unwrap_or(true)
}

/// Sliding window size (`5` samples) for winsorized median latency estimation in [`PupsRoundCostTable`].
pub const PUPS_COST_WINDOW: usize = 5;
/// Maximum verify batch width tracked by [`PupsRoundCostTable`] (`1` serial + `7` draft slots = `8`).
pub const PUPS_COST_MAX_WIDTH: usize = DFLASH_BLOCK_SIZE;
/// Minimum KV context length at which the adaptive serial cutoff may disengage speculation (`32,768`).
pub const PUPS_SERIAL_CUTOFF_MIN_KV_LEN: usize = 32_768;
/// Relative throughput deficit (`5%`) below serial baseline that counts toward serial fallback.
pub const PUPS_SERIAL_CUTOFF_MARGIN: f64 = 0.05;
/// Consecutive rounds trailing serial by `>= 5%` before falling back to serial `T=1`.
pub const PUPS_SERIAL_CUTOFF_STREAK: usize = 3;
/// Bounded exponential re-probing schedule (`64 -> 128 -> 256 -> 512` serial rounds) so resident
/// models locked into serial `T=1` after cold compile or thermal spikes automatically recover
/// (`magnitude` `cb94646f`).
pub const PUPS_REPROBE_INTERVALS: [usize; 4] = [64, 128, 256, 512];
/// Minimum relative throughput win (`+5%`) over serial baseline to confirm a re-probe recovery immediately.
pub const PUPS_REPROBE_WIN_MARGIN: f64 = 0.05;

/// Parse `PEWTER_BLOCK_GAIN_PRUNE` env value (`"0"|"false"|"off"|"no"` disables; default `true` ON).
#[inline]
pub fn parse_block_gain_prune_env(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Returns `true` when deterministic per-round `block_gain` / `lone_chances` draft pruning
/// (`PEWTER_BLOCK_GAIN_PRUNE`, default `true` ON; `=0` disables for A/B) is enabled.
pub fn block_gain_prune_enabled() -> bool {
    let raw = std::env::var("PEWTER_BLOCK_GAIN_PRUNE").ok();
    parse_block_gain_prune_env(raw.as_deref())
}

/// Deterministic per-round `block_gain` / `lone_chances` draft-length pruning (`TensorFold` `0b6f343a`).
///
/// Computes the expected net time saved per verify round for each prefix length `k in 0..=draft_probs.len()`:
/// - Cumulative reach of slot `i` (`0..k`) is `reach[i] = prod_{j <= i} p[j]`.
/// - Expected accepted draft tokens is `E[acc(k)] = sum_{i < k} reach[i]`.
/// - `block_gain(k) = E[acc(k)] * plain_ms - verify_delta(k) - draft_head_ms` for `k >= 1`,
///   and `block_gain(0) = 0.0`.
///
/// Returns the optimal prefix length `k` maximizing `block_gain(k)` (returning `0` when no
/// `k >= 1` beats plain serial `T=1`).
pub fn prune_draft_len_by_block_gain(
    draft_probs: &[f32],
    plain_ms: f32,
    verify_deltas_ms: &[f32],
    draft_head_ms: f32,
) -> usize {
    if draft_probs.is_empty() || !plain_ms.is_finite() || plain_ms <= 0.0 {
        return 0;
    }
    let plain = plain_ms as f64;
    let head = if draft_head_ms.is_finite() && draft_head_ms > 0.0 {
        draft_head_ms as f64
    } else {
        0.0
    };

    let mut best_k = 0usize;
    let mut best_gain = 0.0f64;
    let mut reach = 1.0f64;
    let mut expected_acc = 0.0f64;

    for (idx, &raw_p) in draft_probs.iter().enumerate() {
        let p = if raw_p.is_finite() {
            (raw_p as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        reach *= p;
        expected_acc += reach;

        let verify_delta = if let Some(&d) = verify_deltas_ms.get(idx) {
            if d.is_finite() && d > 0.0 { d as f64 } else { 0.0 }
        } else if let Some(&last) = verify_deltas_ms.last() {
            if last.is_finite() && last > 0.0 {
                let per_step = last as f64 / (verify_deltas_ms.len() as f64);
                per_step * ((idx + 1) as f64)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let gain = expected_acc * plain - verify_delta - head;
        if gain > best_gain + 1e-9 {
            best_gain = gain;
            best_k = idx + 1;
        }
    }
    best_k
}

/// Extract per-slot softmax acceptance probabilities `p[s]` for `drafts[0..max_k]` from DFlash-2's
/// `[7, 16]` top-16 shortlist candidates `(cand_ids, cand_logits)`.
pub fn extract_draft_slot_probs(
    drafts: &[u32],
    cand_ids: &[[u32; DFLASH_SELECTOR_TOPK]],
    cand_logits: &[[f32; DFLASH_SELECTOR_TOPK]],
    max_k: usize,
) -> Vec<f32> {
    let cap = max_k.min(drafts.len()).min(cand_ids.len()).min(cand_logits.len());
    let mut probs = Vec::with_capacity(cap);
    for s in 0..cap {
        let ids = &cand_ids[s];
        let logits = &cand_logits[s];
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v.is_finite() && v > max_l {
                max_l = v;
            }
        }
        if !max_l.is_finite() {
            probs.push(0.0);
            continue;
        }
        let mut sum = 0.0f64;
        let mut target_exp = 0.0f64;
        let d_tok = drafts[s];
        for j in 0..DFLASH_SELECTOR_TOPK {
            if logits[j].is_finite() {
                let e = ((logits[j] - max_l) as f64).exp();
                sum += e;
                if ids[j] == d_tok && e > target_exp {
                    target_exp = e;
                }
            }
        }
        if sum > 0.0 && sum.is_finite() {
            probs.push(((target_exp / sum).clamp(0.0, 1.0)) as f32);
        } else {
            probs.push(0.0);
        }
    }
    probs
}

/// Map KV cache length `kv_len` to a coarse log2 bucket for adaptive serial-cutoff re-probing:
/// `0..4096 -> 0`, `4096..8192 -> 1`, `8192..16384 -> 2`, `16384..32768 -> 3`,
/// `32768..65536 -> 4`, `65536..131072 -> 5`, ...
#[inline]
pub fn pups_kv_bucket(kv_len: usize) -> usize {
    if kv_len < 4096 {
        0
    } else {
        ((usize::BITS - 1 - kv_len.leading_zeros()) as usize).saturating_sub(11)
    }
}

/// Fixed-capacity 5-sample ring buffer computing a winsorized median immune to single/dual spikes.
#[derive(Debug, Clone)]
struct WinsorizedWindow5 {
    samples: [f64; PUPS_COST_WINDOW],
    len: usize,
    cursor: usize,
}

impl Default for WinsorizedWindow5 {
    fn default() -> Self {
        Self::new()
    }
}

impl WinsorizedWindow5 {
    const fn new() -> Self {
        Self {
            samples: [0.0; PUPS_COST_WINDOW],
            len: 0,
            cursor: 0,
        }
    }

    fn clear(&mut self) {
        self.samples = [0.0; PUPS_COST_WINDOW];
        self.len = 0;
        self.cursor = 0;
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push(&mut self, value: f64) {
        if !value.is_finite() || value <= 0.0 {
            return;
        }
        self.samples[self.cursor] = value;
        self.cursor = (self.cursor + 1) % PUPS_COST_WINDOW;
        if self.len < PUPS_COST_WINDOW {
            self.len += 1;
        }
    }

    /// Compute the 5-sample winsorized median (clamping min->second-min and max->second-max when
    /// `len >= 3`, then returning the exact median of the winsorized sorted slice).
    fn winsorized_median(&self) -> Option<f64> {
        let n = self.len;
        if n == 0 {
            return None;
        }
        let mut buf = [0.0f64; PUPS_COST_WINDOW];
        buf[..n].copy_from_slice(&self.samples[..n]);
        buf[..n].sort_by(f64::total_cmp);
        if n >= 3 {
            buf[0] = buf[1];
            buf[n - 1] = buf[n - 2];
        }
        if (n & 1) == 1 {
            Some(buf[n / 2])
        } else {
            Some(0.5 * (buf[n / 2 - 1] + buf[n / 2]))
        }
    }
}

/// Live per-verify-width round latency table (`M = 1..=8`) with:
/// - **5-sample winsorized median** per verify width so one-off GC/thermal/NVMe spikes cannot
///   distort speculation gates (`beamivalice/sushi` `cost_model.zig`).
/// - **`epoch_moved` isolation**: calling [`Self::mark_epoch_moved`] after prefill or KV eviction
///   drops the very next timing observation so async prefill tails never poison cost estimates.
/// - **Adaptive serial cutoff at `kv_len >= 32768`**: if speculative throughput trails serial by
///   `>= 5%` for 3 consecutive rounds, falls back to serial `T=1` and automatically re-probes on
///   KV-bucket transitions (or when `kv_len` shrinks below `32768`).
#[derive(Debug, Clone)]
pub struct PupsRoundCostTable {
    windows: [WinsorizedWindow5; PUPS_COST_MAX_WIDTH],
    epoch_moved: bool,
    dropped_epoch_samples: u64,
    last_kv_bucket: usize,
    serial_cutoff_active: bool,
    serial_cutoff_bucket: Option<usize>,
    trailing_serial_streak: usize,
    reprobe_count: u64,
    serial_cutoff_min_kv_len: usize,
    serial_cutoff_margin: f64,
    serial_cutoff_streak_limit: usize,
    /// Serial `T=1` rounds elapsed while `serial_cutoff_active` is true (drives bounded `64->128->256->512` re-probe).
    serial_rounds_since_cutoff: usize,
    /// Current exponential backoff index into [`PUPS_REPROBE_INTERVALS`] (`0..=3`).
    reprobe_backoff_step: usize,
    /// Explicit narrower verify width (`V(2)` or `V(4)`) pending for the next bounded re-probe round.
    reprobe_pending_width: Option<usize>,
    /// Last verify width that triggered serial cutoff (prevents wide `V(8)` slowdown from suppressing `V(2)`/`V(4)`).
    last_cutoff_verify_width: usize,
    /// Cumulative bounded re-probe recoveries confirmed via `>5%` speedup over serial.
    bounded_reprobe_recoveries: u64,
}

impl Default for PupsRoundCostTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PupsRoundCostTable {
    /// Construct an empty round cost table with default Pack-of-Pups serial-cutoff thresholds.
    pub fn new() -> Self {
        Self {
            windows: std::array::from_fn(|_| WinsorizedWindow5::new()),
            epoch_moved: false,
            dropped_epoch_samples: 0,
            last_kv_bucket: 0,
            serial_cutoff_active: false,
            serial_cutoff_bucket: None,
            trailing_serial_streak: 0,
            reprobe_count: 0,
            serial_cutoff_min_kv_len: PUPS_SERIAL_CUTOFF_MIN_KV_LEN,
            serial_cutoff_margin: PUPS_SERIAL_CUTOFF_MARGIN,
            serial_cutoff_streak_limit: PUPS_SERIAL_CUTOFF_STREAK,
            serial_rounds_since_cutoff: 0,
            reprobe_backoff_step: 0,
            reprobe_pending_width: None,
            last_cutoff_verify_width: 0,
            bounded_reprobe_recoveries: 0,
        }
    }

    /// Reset per-sequence serial-cutoff and epoch state while preserving hardware timing windows.
    pub fn reset_sequence(&mut self) {
        self.epoch_moved = false;
        self.last_kv_bucket = 0;
        self.serial_cutoff_active = false;
        self.serial_cutoff_bucket = None;
        self.trailing_serial_streak = 0;
        self.serial_rounds_since_cutoff = 0;
        self.reprobe_backoff_step = 0;
        self.reprobe_pending_width = None;
        self.last_cutoff_verify_width = 0;
    }

    /// Clear all timing windows, counters, and cutoff state.
    pub fn reset_all(&mut self) {
        for w in &mut self.windows {
            w.clear();
        }
        self.reset_sequence();
        self.dropped_epoch_samples = 0;
        self.reprobe_count = 0;
        self.bounded_reprobe_recoveries = 0;
    }

    /// Configure the minimum KV length at which serial cutoff may engage (`0` enables resident-mode
    /// cutoff + bounded `64->128->256->512` re-probing at any KV length).
    #[inline]
    pub fn set_serial_cutoff_min_kv_len(&mut self, min_kv_len: usize) {
        self.serial_cutoff_min_kv_len = min_kv_len;
    }

    /// Current bounded exponential re-probe interval (`64`, `128`, `256`, or `512` serial rounds).
    #[inline]
    pub fn next_reprobe_interval(&self) -> usize {
        PUPS_REPROBE_INTERVALS[self.reprobe_backoff_step.min(PUPS_REPROBE_INTERVALS.len() - 1)]
    }

    /// Current exponential re-probe backoff step (`0..=3`).
    #[inline]
    pub fn reprobe_backoff_step(&self) -> usize {
        self.reprobe_backoff_step
    }

    /// Pending narrower verify width (`Some(2)` or `Some(4)`) scheduled by a bounded re-probe.
    #[inline]
    pub fn reprobe_pending_width(&self) -> Option<usize> {
        self.reprobe_pending_width
    }

    /// Number of serial rounds elapsed since the current serial cutoff engaged.
    #[inline]
    pub fn serial_rounds_since_cutoff(&self) -> usize {
        self.serial_rounds_since_cutoff
    }

    /// Number of bounded re-probe recoveries immediately confirmed via `>5%` speedup over serial.
    #[inline]
    pub fn bounded_reprobe_recoveries(&self) -> u64 {
        self.bounded_reprobe_recoveries
    }

    /// Select the next narrower probe verify width (`V(4)` / `V(2)`) so a wide-verify (`V(8)`)
    /// slowdown never suppresses narrower `V(2)` / `V(4)` re-probes (`magnitude` `cb94646f`).
    fn choose_reprobe_width(&self) -> usize {
        if self.last_cutoff_verify_width > 4 {
            if (self.reprobe_backoff_step & 1) == 0 {
                4
            } else {
                2
            }
        } else {
            2
        }
    }

    /// Mark that a prefill, KV cache eviction, or rollback epoch boundary just occurred.
    ///
    /// The very next [`Self::record_round`] observation will be discarded so async prefill tails
    /// never poison speculation gates or serial-cutoff streaks.
    #[inline]
    pub fn mark_epoch_moved(&mut self) {
        self.epoch_moved = true;
    }

    /// Returns `true` if the next timing observation will be dropped due to an epoch boundary.
    #[inline]
    pub fn is_epoch_moved(&self) -> bool {
        self.epoch_moved
    }

    /// Total number of post-prefill/eviction timing observations dropped via `epoch_moved`.
    #[inline]
    pub fn dropped_epoch_samples(&self) -> u64 {
        self.dropped_epoch_samples
    }

    /// Returns `true` when adaptive long-context serial cutoff (`kv_len >= 32768`) is active.
    #[inline]
    pub fn is_serial_cutoff_active(&self) -> bool {
        self.serial_cutoff_active
    }

    /// Current consecutive rounds where speculative throughput trailed serial by `>= 5%`.
    #[inline]
    pub fn trailing_serial_streak(&self) -> usize {
        self.trailing_serial_streak
    }

    /// Number of KV-bucket transition re-probes triggered after a serial cutoff.
    #[inline]
    pub fn reprobe_count(&self) -> u64 {
        self.reprobe_count
    }

    /// Most recently observed KV length bucket.
    #[inline]
    pub fn last_kv_bucket(&self) -> usize {
        self.last_kv_bucket
    }

    /// Number of retained samples (`0..=5`) for verify batch width `verify_width` (`1..=8`).
    #[inline]
    pub fn sample_count(&self, verify_width: usize) -> usize {
        if verify_width == 0 || verify_width > PUPS_COST_MAX_WIDTH {
            return 0;
        }
        self.windows[verify_width - 1].len()
    }

    /// 5-sample winsorized median round latency (ms) for verify batch width `verify_width` (`1..=8`).
    #[inline]
    pub fn median_ms(&self, verify_width: usize) -> Option<f64> {
        if verify_width == 0 || verify_width > PUPS_COST_MAX_WIDTH {
            return None;
        }
        self.windows[verify_width - 1].winsorized_median()
    }

    /// Winsorized median serial (`T=1`, `verify_width == 1`) throughput in tokens/sec, if measured.
    #[inline]
    pub fn serial_tps(&self) -> Option<f64> {
        let serial_ms = self.median_ms(1)?;
        if serial_ms > 0.0 && serial_ms.is_finite() {
            Some(1000.0 / serial_ms)
        } else {
            None
        }
    }

    /// Observe the current KV length `kv_len` and re-probe speculation if serial cutoff was active
    /// and `kv_len` transitioned into a new KV bucket (or dropped below `32,768`).
    ///
    /// Returns `true` when serial cutoff was cleared (re-probe triggered).
    pub fn observe_kv_len(&mut self, kv_len: usize) -> bool {
        let bucket = pups_kv_bucket(kv_len);
        self.last_kv_bucket = bucket;

        if kv_len < self.serial_cutoff_min_kv_len {
            self.trailing_serial_streak = 0;
            if self.serial_cutoff_active {
                self.serial_cutoff_active = false;
                self.serial_cutoff_bucket = None;
                return true;
            }
            return false;
        }

        if self.serial_cutoff_active && self.serial_cutoff_bucket != Some(bucket) {
            self.serial_cutoff_active = false;
            self.serial_cutoff_bucket = None;
            self.trailing_serial_streak = 0;
            self.serial_rounds_since_cutoff = 0;
            self.reprobe_pending_width = Some(self.choose_reprobe_width());
            self.reprobe_count = self.reprobe_count.saturating_add(1);
            return true;
        }
        false
    }

    /// Record one completed round (`verify_width = draft_k + 1`, `emitted_tokens >= 1`,
    /// `actual_ms`, `kv_len`).
    ///
    /// - Updates KV bucket tracking (re-probing if a KV-bucket boundary was crossed).
    /// - Drops the observation and returns `false` if [`Self::mark_epoch_moved`] was armed.
    /// - Updates the 5-sample winsorized median window for `verify_width`.
    /// - While locked in serial cutoff (`verify_width == 1`), tracks bounded exponential re-probe
    ///   intervals (`64 -> 128 -> 256 -> 512` rounds) and schedules narrower `V(4)` / `V(2)`
    ///   re-probes so wide-verify slowdowns cannot suppress narrower probes.
    /// - Confirms `>5%` re-probe wins immediately and resets exponential backoff to `64`.
    pub fn record_round(
        &mut self,
        verify_width: usize,
        emitted_tokens: usize,
        actual_ms: f64,
        kv_len: usize,
    ) -> bool {
        self.observe_kv_len(kv_len);

        if self.epoch_moved {
            self.epoch_moved = false;
            self.dropped_epoch_samples = self.dropped_epoch_samples.saturating_add(1);
            return false;
        }

        if verify_width == 0
            || verify_width > PUPS_COST_MAX_WIDTH
            || !actual_ms.is_finite()
            || actual_ms <= 0.0
        {
            return false;
        }

        self.windows[verify_width - 1].push(actual_ms);

        // Bounded exponential re-probing (`64 -> 128 -> 256 -> 512`) while in serial `T=1` cutoff.
        if verify_width == 1 && self.serial_cutoff_active {
            self.serial_rounds_since_cutoff = self.serial_rounds_since_cutoff.saturating_add(1);
            if self.serial_rounds_since_cutoff >= self.next_reprobe_interval() {
                self.serial_cutoff_active = false;
                self.serial_cutoff_bucket = None;
                self.trailing_serial_streak = 0;
                self.serial_rounds_since_cutoff = 0;
                self.reprobe_pending_width = Some(self.choose_reprobe_width());
                self.reprobe_count = self.reprobe_count.saturating_add(1);
            }
            return true;
        }

        if verify_width >= 2 {
            let was_reprobing = self.reprobe_pending_width.take().is_some();
            if kv_len >= self.serial_cutoff_min_kv_len {
                if let Some(serial_tps) = self.serial_tps() {
                    let emitted = emitted_tokens.max(1) as f64;
                    let spec_tps = emitted * 1000.0 / actual_ms;
                    let win_threshold = serial_tps * (1.0 + PUPS_REPROBE_WIN_MARGIN);
                    let cutoff_threshold = serial_tps * (1.0 - self.serial_cutoff_margin);

                    if spec_tps > win_threshold {
                        // Immediate confirmation on `>5%` speedup over serial: reset backoff!
                        self.trailing_serial_streak = 0;
                        self.serial_cutoff_active = false;
                        self.serial_cutoff_bucket = None;
                        self.serial_rounds_since_cutoff = 0;
                        self.reprobe_backoff_step = 0;
                        self.last_cutoff_verify_width = 0;
                        if was_reprobing {
                            self.bounded_reprobe_recoveries =
                                self.bounded_reprobe_recoveries.saturating_add(1);
                        }
                    } else if spec_tps <= cutoff_threshold {
                        if was_reprobing {
                            // Failed re-probe: advance exponential backoff `64 -> 128 -> 256 -> 512`.
                            self.reprobe_backoff_step = (self.reprobe_backoff_step + 1)
                                .min(PUPS_REPROBE_INTERVALS.len() - 1);
                            self.serial_cutoff_active = true;
                            self.serial_cutoff_bucket = Some(pups_kv_bucket(kv_len));
                            self.serial_rounds_since_cutoff = 0;
                            self.last_cutoff_verify_width = verify_width;
                        } else {
                            self.trailing_serial_streak =
                                self.trailing_serial_streak.saturating_add(1);
                            if self.trailing_serial_streak >= self.serial_cutoff_streak_limit {
                                self.serial_cutoff_active = true;
                                self.serial_cutoff_bucket = Some(pups_kv_bucket(kv_len));
                                self.serial_rounds_since_cutoff = 0;
                                self.last_cutoff_verify_width = verify_width;
                            }
                        }
                    } else {
                        self.trailing_serial_streak = 0;
                    }
                }
            } else {
                self.trailing_serial_streak = 0;
            }
        } else if kv_len < self.serial_cutoff_min_kv_len {
            self.trailing_serial_streak = 0;
        }

        true
    }
}

/// Compute the numerically stable top-1 softmax probability `exp(max - lse)` over a logits slice.
///
/// Accumulates `log-sum-exp` in `f64` so large vocabularies (e.g. `248,320` Qwen4 tokens)
/// never overflow, underflow, or lose precision. Non-finite elements (`NaN`, `±inf`) are ignored;
/// returns `0.0` when `logits` is empty or has no finite entries.
pub fn compute_top1_prob(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() && x > max_v {
            max_v = x;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let max_f64 = max_v as f64;
    let mut sum_exp = 0.0f64;
    for &x in logits {
        if x.is_finite() {
            sum_exp += ((x as f64) - max_f64).exp();
        }
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return 0.0;
    }
    let lse = max_f64 + sum_exp.ln();
    (max_f64 - lse).exp().clamp(0.0, 1.0) as f32
}

/// Configuration for [`DFlashAdaptiveController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlashAdaptiveConfig {
    /// Target `T=1` top-1 probability threshold that immediately clears bypass/cooldown (`0.72`).
    pub wakeup_p_top1_threshold: f32,
    /// Enable MoE/SLRU unique-expert saturation cost modeling (`--pups-low-ram` / `--pups-ultra-low`).
    pub moe_slru_cost_mode: bool,
    /// Number of MoE transformer layers (`40` for Pack-of-Pups).
    pub moe_num_layers: usize,
    /// Total experts per MoE layer (`E_total = 256`).
    pub moe_total_experts: usize,
    /// Top-K experts routed per token per layer (`K_top = 8`).
    pub moe_top_k: usize,
    /// Baseline fixed GPU forward latency for `T=1` verify step in milliseconds.
    pub base_gpu_ms: f64,
    /// Marginal GPU compute latency per extra verified draft token in milliseconds.
    pub per_token_gpu_ms: f64,
    /// Fixed DFlash-2 draft proposal + context-append overhead when `k > 0` in milliseconds.
    pub draft_overhead_ms: f64,
    /// Estimated NVMe miss latency per uncached expert read in milliseconds (`~0.16 ms` at QD=4).
    pub nvme_miss_cost_ms: f64,
    /// EWMA smoothing factor for online `actual_ms / predicted_ms` calibration (`0.20`).
    pub timing_ewma_alpha: f64,
    /// EWMA smoothing factor for observed SLRU hit rate (`0.25`).
    pub slru_ewma_alpha: f64,
    /// EWMA smoothing factor for per-token acceptance probability (`0.25`).
    pub acc_ewma_alpha: f64,
    /// Minimum bypass cooldown rounds after consecutive zero-accept rounds (`4`).
    pub min_cooldown_rounds: usize,
    /// Maximum bypass cooldown rounds (`16`).
    pub max_cooldown_rounds: usize,
    /// Initial per-token acceptance probability prior (`0.72`).
    pub initial_alpha: f64,
    /// Initial SLRU hit-rate prior (`0.55`).
    pub initial_slru_hit_rate: f64,
    /// Enable MoE roofline verify cost model (`PUPS_ROOFLINE_COST`, default `true` ON; `=0` reverts).
    pub roofline_cost_enabled: bool,
    /// Resident unified-memory bandwidth cost per expected unique MoE expert across layers (ms).
    pub roofline_expert_ms: f64,
    /// Metal GEMM / MoE SIMD tile row width for discrete `tile_jump` transitions (default `4`).
    pub roofline_tile_width: usize,
    /// Discrete step latency (ms) added for each extra `roofline_tile_width` tile boundary crossed.
    pub roofline_tile_jump_ms: f64,
}

impl Default for DFlashAdaptiveConfig {
    fn default() -> Self {
        Self {
            wakeup_p_top1_threshold: DEFAULT_WAKEUP_P_TOP1_THRESHOLD,
            moe_slru_cost_mode: false,
            moe_num_layers: DEFAULT_MOE_NUM_LAYERS,
            moe_total_experts: DEFAULT_MOE_TOTAL_EXPERTS,
            moe_top_k: DEFAULT_MOE_TOP_K,
            base_gpu_ms: 22.0,
            per_token_gpu_ms: 2.5,
            draft_overhead_ms: 3.0,
            nvme_miss_cost_ms: 0.16,
            timing_ewma_alpha: 0.20,
            slru_ewma_alpha: 0.25,
            acc_ewma_alpha: 0.25,
            min_cooldown_rounds: 4,
            max_cooldown_rounds: 16,
            initial_alpha: 0.72,
            initial_slru_hit_rate: 0.55,
            roofline_cost_enabled: pups_roofline_cost_enabled(),
            roofline_expert_ms: DEFAULT_ROOFLINE_EXPERT_MS,
            roofline_tile_width: DEFAULT_ROOFLINE_TILE_WIDTH,
            roofline_tile_jump_ms: DEFAULT_ROOFLINE_TILE_JUMP_MS,
        }
    }
}

// =============================================================================
// 4-Gear Adaptive Draft Block Sizing + `</think>` Burst (`annul` PR #285)
// =============================================================================

/// 4-gear total verify widths (`1 anchor + k proposals`) for Muse Glimmer (`5 -> 8 -> 12 -> 16`).
pub const THINK_GEAR_GLIMMER_WIDTHS: [usize; 4] = [5, 8, 12, 16];
/// 4-gear total verify widths (`1 anchor + k proposals`) for Pack-of-Pups (`4 -> 5 -> 6 -> 8`).
pub const THINK_GEAR_PUPS_WIDTHS: [usize; 4] = [4, 5, 6, 8];
/// Number of protected full-width burst rounds immediately after `</think>` / `to=user`.
const THINK_GEAR_BURST_ROUNDS: usize = 4;
/// Unconsumed rolling tail bytes retained to detect split multi-token markers (`</think>`, `to=user`).
const THINK_GEAR_TAIL_KEEP_BYTES: usize = 16;

/// Returns `true` when 4-gear reasoning-phase adaptive draft sizing is enabled
/// (opt-in via `PEWTER_THINK_GEAR=1`; default OFF because Pewter's FuseSpec DP &
/// DFlashAdaptiveController already adapt per-round without double-throttling `<think>` code).
pub fn think_gear_enabled() -> bool {
    std::env::var("PEWTER_THINK_GEAR")
        .ok()
        .map(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Active reasoning phase tracked by [`ThinkGearTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkPhase {
    /// Before any explicit reasoning or answer channel marker has been observed.
    Unknown,
    /// Inside `<think>...</think>` or Muse Glimmer `to=self` reasoning channel.
    Thinking,
    /// Post-`</think>` or Muse Glimmer `to=user` user-facing answer channel.
    Answer,
}

/// Hardware / drafter verify-width ladder preset for [`ThinkGearTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkGearProfile {
    /// Muse Glimmer 1.5-30B DFlash-2 (`5 -> 8 -> 12 -> 16` verify width, `k = 4 -> 7 -> 11 -> 15`).
    Glimmer,
    /// Pack-of-Pups DFlash-2 (`4 -> 5 -> 6 -> 8` verify width, `k = 3 -> 4 -> 5 -> 7`).
    Pups,
}

impl ThinkGearProfile {
    /// Total verify-width ladder (`1 anchor + k proposals`) for the 4 gears `0..=3`.
    #[inline]
    pub const fn widths(self) -> [usize; 4] {
        match self {
            Self::Glimmer => THINK_GEAR_GLIMMER_WIDTHS,
            Self::Pups => THINK_GEAR_PUPS_WIDTHS,
        }
    }
}

/// Reasoning-phase 4-gear adaptive draft block sizing tracker (`Kith-Precision-Services/annul` #285).
///
/// Tracks `<think>` / `to=self` vs `</think>` / `to=user` phase transitions (via both special token
/// IDs and incremental UTF-8 text chunks) alongside recent speculative acceptance:
/// - Inside `<think>` / `to=self` with low recent acceptance, downshifts across the 4-gear ladder
///   (`16 -> 12 -> 8 -> 5` on Glimmer, `8 -> 6 -> 5 -> 4` on Pups) to avoid wasted verify FLOPs.
/// - On `</think>` / `to=user`, immediately bursts to full draft width (`k = 15` / `L = 16` on
///   Glimmer, `k = 7` / `L = 8` on Pups) for the high-acceptance answer phase.
/// - 100% target-lossless (only adjusts speculative draft/verify width).
#[derive(Debug, Clone)]
pub struct ThinkGearTracker {
    profile: ThinkGearProfile,
    enabled: bool,
    phase: ThinkPhase,
    gear: usize,
    ema_acc_rate: f64,
    ema_accepted: f64,
    low_acc_streak: usize,
    high_acc_streak: usize,
    burst_rounds_remaining: usize,
    burst_count: u64,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    text_tail: String,
}

impl ThinkGearTracker {
    /// Construct a tracker for `profile`, honoring `PEWTER_THINK_GEAR` (default ON).
    pub fn new(profile: ThinkGearProfile) -> Self {
        Self::with_enabled(profile, think_gear_enabled())
    }

    /// Construct a tracker with explicit enablement (useful for deterministic unit tests).
    pub fn with_enabled(profile: ThinkGearProfile, enabled: bool) -> Self {
        let (think_open_id, think_close_id) = match profile {
            ThinkGearProfile::Pups => (Some(QWEN4_THINK_OPEN_ID), Some(QWEN4_THINK_CLOSE_ID)),
            ThinkGearProfile::Glimmer => (None, None),
        };
        Self {
            profile,
            enabled,
            phase: ThinkPhase::Unknown,
            gear: 3,
            ema_acc_rate: 0.65,
            ema_accepted: 4.0,
            low_acc_streak: 0,
            high_acc_streak: 0,
            burst_rounds_remaining: 0,
            burst_count: 0,
            think_open_id,
            think_close_id,
            text_tail: String::new(),
        }
    }

    /// Reset per-sequence reasoning phase, gear, and acceptance history.
    pub fn reset(&mut self) {
        self.phase = ThinkPhase::Unknown;
        self.gear = 3;
        self.ema_acc_rate = 0.65;
        self.ema_accepted = 4.0;
        self.low_acc_streak = 0;
        self.high_acc_streak = 0;
        self.burst_rounds_remaining = 0;
        self.text_tail.clear();
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[inline]
    pub fn profile(&self) -> ThinkGearProfile {
        self.profile
    }

    #[inline]
    pub fn phase(&self) -> ThinkPhase {
        self.phase
    }

    /// Current gear index in `0..=3` (`0` = tightest cap, `3` = full width).
    #[inline]
    pub fn gear_index(&self) -> usize {
        if self.enabled { self.gear } else { 3 }
    }

    /// Current total verify width cap (`1 anchor + k proposals`).
    /// Returns full width (`16` on Glimmer, `8` on Pups) when disabled.
    #[inline]
    pub fn max_verify_width(&self) -> usize {
        let widths = self.profile.widths();
        if self.enabled {
            widths[self.gear.min(3)]
        } else {
            widths[3]
        }
    }

    /// Current maximum speculative draft proposal count `k = max_verify_width - 1`.
    #[inline]
    pub fn max_draft_k(&self) -> usize {
        self.max_verify_width().saturating_sub(1)
    }

    /// Returns `true` during the protected post-`</think>` / `to=user` full-width burst window.
    #[inline]
    pub fn is_bursting(&self) -> bool {
        self.enabled && self.burst_rounds_remaining > 0
    }

    #[inline]
    pub fn burst_rounds_remaining(&self) -> usize {
        self.burst_rounds_remaining
    }

    /// Number of `</think>` / `to=user` full-width bursts triggered so far.
    #[inline]
    pub fn burst_count(&self) -> u64 {
        self.burst_count
    }

    #[inline]
    pub fn ema_acc_rate(&self) -> f64 {
        self.ema_acc_rate
    }

    fn on_enter_think(&mut self) {
        self.phase = ThinkPhase::Thinking;
        self.burst_rounds_remaining = 0;
        self.high_acc_streak = 0;
        if self.gear > 2 {
            self.gear = 2;
        }
    }

    fn on_exit_think(&mut self) {
        self.phase = ThinkPhase::Answer;
        self.gear = 3;
        self.burst_rounds_remaining = THINK_GEAR_BURST_ROUNDS;
        self.low_acc_streak = 0;
        self.high_acc_streak = 0;
        self.ema_acc_rate = self.ema_acc_rate.max(0.70);
        self.burst_count = self.burst_count.saturating_add(1);
    }

    /// Observe raw token IDs for special `<think>` / `</think>` markers (zero-allocation fast path).
    /// Returns `true` if a `</think>` burst transition occurred.
    pub fn observe_token_ids(&mut self, ids: &[u32]) -> bool {
        if self.think_open_id.is_none() && self.think_close_id.is_none() {
            return false;
        }
        let mut burst = false;
        for &id in ids {
            if Some(id) == self.think_open_id {
                self.on_enter_think();
            } else if Some(id) == self.think_close_id {
                self.on_exit_think();
                burst = true;
            }
        }
        burst
    }

    /// Observe incremental decoded text (prompt tail or newly emitted tokens), catching `<think>`,
    /// `to=self`, `</think>`, and `to=user` even when split across BPE token boundaries.
    /// Returns `true` if a `</think>` / `to=user` burst transition occurred.
    pub fn observe_text(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        self.text_tail.push_str(text);

        const MARKERS: [(&str, bool); 4] = [
            ("<think>", false),
            ("to=self", false),
            ("</think>", true),
            ("to=user", true),
        ];

        let mut pos = 0usize;
        let mut burst = false;
        while pos < self.text_tail.len() {
            let slice = &self.text_tail[pos..];
            let mut earliest: Option<(usize, usize, bool)> = None;
            for &(pat, is_close) in &MARKERS {
                if let Some(rel) = slice.find(pat) {
                    let cand = (rel, pat.len(), is_close);
                    if earliest.is_none_or(|cur| cand.0 < cur.0) {
                        earliest = Some(cand);
                    }
                }
            }
            let Some((rel, pat_len, is_close)) = earliest else {
                break;
            };
            if is_close {
                self.on_exit_think();
                burst = true;
            } else {
                self.on_enter_think();
            }
            pos += rel + pat_len;
        }

        let min_keep_start = self
            .text_tail
            .len()
            .saturating_sub(THINK_GEAR_TAIL_KEEP_BYTES);
        let mut keep_start = pos.max(min_keep_start);
        while keep_start < self.text_tail.len() && !self.text_tail.is_char_boundary(keep_start) {
            keep_start += 1;
        }
        if keep_start > 0 {
            self.text_tail.drain(..keep_start);
        }

        burst
    }

    /// Record a speculative verification outcome (`drafted` proposals, `accepted` matches) and
    /// shift the 4-gear verify width accordingly.
    pub fn observe_acceptance(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let acc = accepted.min(drafted);
        let rate = (acc as f64) / (drafted as f64);
        const ALPHA: f64 = 0.35;
        self.ema_acc_rate = ((1.0 - ALPHA) * self.ema_acc_rate + ALPHA * rate).clamp(0.0, 1.0);
        self.ema_accepted = (1.0 - ALPHA) * self.ema_accepted + ALPHA * (acc as f64);

        if !self.enabled {
            return;
        }

        if self.burst_rounds_remaining > 0 {
            self.gear = 3;
            self.burst_rounds_remaining -= 1;
            if rate >= 0.50 {
                self.high_acc_streak = self.high_acc_streak.saturating_add(1);
                self.low_acc_streak = 0;
            }
            return;
        }

        match self.phase {
            ThinkPhase::Thinking => {
                if acc == 0 || rate < 0.25 || self.ema_acc_rate < 0.30 {
                    self.low_acc_streak = self.low_acc_streak.saturating_add(1);
                    self.high_acc_streak = 0;
                    if acc == 0 && self.low_acc_streak >= 2 {
                        self.gear = 0;
                    } else {
                        self.gear = self.gear.saturating_sub(1);
                    }
                } else if rate >= 0.65 || (acc == drafted && drafted >= 3) {
                    self.high_acc_streak = self.high_acc_streak.saturating_add(1);
                    self.low_acc_streak = 0;
                    if self.high_acc_streak >= 2 || (acc == drafted && drafted >= 4) {
                        self.gear = (self.gear + 1).min(3);
                        self.high_acc_streak = 0;
                    }
                } else {
                    self.low_acc_streak = 0;
                    self.high_acc_streak = 0;
                }
            }
            ThinkPhase::Answer | ThinkPhase::Unknown => {
                if rate < 0.20 && self.ema_acc_rate < 0.25 {
                    self.low_acc_streak = self.low_acc_streak.saturating_add(1);
                    self.high_acc_streak = 0;
                    if self.low_acc_streak >= 2 {
                        self.gear = self.gear.saturating_sub(1).max(1);
                    }
                } else if rate >= 0.55 || (acc == drafted && drafted >= 3) {
                    self.high_acc_streak = self.high_acc_streak.saturating_add(1);
                    self.low_acc_streak = 0;
                    if rate >= 0.75 || (acc == drafted && drafted >= 4) {
                        self.gear = 3;
                        self.high_acc_streak = 0;
                    } else {
                        self.gear = (self.gear + 1).min(3);
                    }
                } else {
                    self.low_acc_streak = 0;
                    self.high_acc_streak = 0;
                }
            }
        }
    }
}

/// Adaptive DFlash-2 speculative draft-length controller combining:
/// 1. **Zero-Probe `p_top1` Wakeup** (`observe_t1_p_top1`): while speculation is bypassed or in
///    cooldown, monitors target `T=1` top-1 softmax probability and immediately wakes speculation
///    on the next round when `p_top1 >= threshold` without waiting for a forced probe step.
/// 2. **MoE Unique-Expert Saturation Cost Model + EWMA Calibration** (`set_moe_slru_cost_mode`,
///    `update_step_timing`): maximizes `expected_emitted_tokens(k) / predicted_step_ms(k)`, where
///    `predicted_step_ms(k)` accounts for non-linear MoE unique-expert saturation
///    `E_unique(k) = E_total * (1 - (1 - K_top / E_total)^(k + 1))` scaled by
///    `(1 - slru_hit_rate) * nvme_miss_cost_ms` and calibrated online via an EWMA of
///    `actual_ms / raw_predicted_ms`.
/// 3. **4-Gear Reasoning-Phase Adaptive Sizing (`ThinkGearTracker`)**: tightens draft width inside
///    low-acceptance `<think>` spans and bursts to full `L=8` (`k=7`) on `</think>` / `to=user`.
#[derive(Debug, Clone)]
pub struct DFlashAdaptiveController {
    cfg: DFlashAdaptiveConfig,
    ema_alpha: f64,
    ema_acc: f64,
    slru_hit_rate_ewma: f64,
    timing_correction_ewma: f64,
    timing_samples: u64,
    bypass_active: bool,
    cooldown_remaining: usize,
    low_acc_streak: usize,
    last_t1_p_top1: Option<f32>,
    wakeup_count: u64,
    think_gear: ThinkGearTracker,
    round_cost: PupsRoundCostTable,
}

impl Default for DFlashAdaptiveController {
    fn default() -> Self {
        Self::new()
    }
}

impl DFlashAdaptiveController {
    /// Create a controller with default Pack-of-Pups parameters.
    pub fn new() -> Self {
        Self::with_config(DFlashAdaptiveConfig::default())
    }

    /// Create a controller with explicit [`DFlashAdaptiveConfig`].
    pub fn with_config(cfg: DFlashAdaptiveConfig) -> Self {
        Self {
            ema_alpha: cfg.initial_alpha.clamp(0.05, 0.98),
            ema_acc: 4.5,
            slru_hit_rate_ewma: cfg.initial_slru_hit_rate.clamp(0.0, 1.0),
            timing_correction_ewma: 1.0,
            timing_samples: 0,
            bypass_active: false,
            cooldown_remaining: 0,
            low_acc_streak: 0,
            last_t1_p_top1: None,
            wakeup_count: 0,
            think_gear: ThinkGearTracker::new(ThinkGearProfile::Pups),
            round_cost: PupsRoundCostTable::new(),
            cfg,
        }
    }

    /// Reset per-sequence acceptance and bypass/cooldown state while preserving online hardware
    /// timing calibration (`timing_correction_ewma`) and `slru_hit_rate_ewma`.
    pub fn reset_sequence(&mut self) {
        self.ema_alpha = self.cfg.initial_alpha.clamp(0.05, 0.98);
        self.ema_acc = 4.5;
        self.bypass_active = false;
        self.cooldown_remaining = 0;
        self.low_acc_streak = 0;
        self.last_t1_p_top1 = None;
        self.think_gear.reset();
        self.round_cost.reset_sequence();
    }

    /// Inspect the embedded 5-sample winsorized [`PupsRoundCostTable`].
    #[inline]
    pub fn round_cost(&self) -> &PupsRoundCostTable {
        &self.round_cost
    }

    /// Mutably access the embedded [`PupsRoundCostTable`].
    #[inline]
    pub fn round_cost_mut(&mut self) -> &mut PupsRoundCostTable {
        &mut self.round_cost
    }

    /// Arm `epoch_moved` isolation right after prefill or KV eviction so the next timing sample
    /// is discarded and cannot poison speculation gates.
    #[inline]
    pub fn mark_epoch_moved(&mut self) {
        self.round_cost.mark_epoch_moved();
    }

    /// Observe `kv_len` for KV-bucket transition re-probing under long-context serial cutoff.
    #[inline]
    pub fn observe_kv_len(&mut self, kv_len: usize) -> bool {
        self.round_cost.observe_kv_len(kv_len)
    }

    /// Record a live round timing (`draft_k` proposed, `emitted_tokens` committed, `actual_ms`,
    /// `kv_len`) into the 5-sample winsorized [`PupsRoundCostTable`].
    #[inline]
    pub fn record_round_cost(
        &mut self,
        draft_k: usize,
        emitted_tokens: usize,
        actual_ms: f64,
        kv_len: usize,
    ) -> bool {
        self.round_cost
            .record_round(draft_k.saturating_add(1), emitted_tokens, actual_ms, kv_len)
    }

    /// Enable or disable the MoE roofline verify cost model (`PUPS_ROOFLINE_COST`).
    #[inline]
    pub fn set_roofline_cost_enabled(&mut self, enabled: bool) {
        self.cfg.roofline_cost_enabled = enabled;
    }

    /// Returns `true` when the MoE roofline verify cost model is enabled.
    #[inline]
    pub fn is_roofline_cost_enabled(&self) -> bool {
        self.cfg.roofline_cost_enabled
    }

    /// Inspect the embedded 4-gear reasoning-phase tracker.
    #[inline]
    pub fn think_gear(&self) -> &ThinkGearTracker {
        &self.think_gear
    }

    /// Mutably access the embedded 4-gear reasoning-phase tracker.
    #[inline]
    pub fn think_gear_mut(&mut self) -> &mut ThinkGearTracker {
        &mut self.think_gear
    }

    fn apply_think_burst_wakeup(&mut self) {
        if self.think_gear.is_enabled() {
            self.bypass_active = false;
            self.cooldown_remaining = 0;
            self.low_acc_streak = 0;
            self.ema_alpha = self.ema_alpha.max(0.72);
            self.ema_acc = self.ema_acc.max(4.5);
        }
    }

    /// Observe generated or prompt token IDs for `<think>` / `</think>` transitions.
    /// On `</think>` burst, immediately clears bypass/cooldown and lifts priors to burst at `L=8`.
    pub fn observe_token_ids(&mut self, ids: &[u32]) -> bool {
        let burst = self.think_gear.observe_token_ids(ids);
        if burst {
            self.apply_think_burst_wakeup();
        }
        burst
    }

    /// Observe incremental text for `<think>` / `to=self` vs `</think>` / `to=user` transitions.
    /// On `</think>` / `to=user` burst, immediately clears bypass/cooldown to burst at full width.
    pub fn observe_text(&mut self, text: &str) -> bool {
        let burst = self.think_gear.observe_text(text);
        if burst {
            self.apply_think_burst_wakeup();
        }
        burst
    }

    /// Enable or disable the MoE/SLRU unique-expert saturation cost model.
    #[inline]
    pub fn set_moe_slru_cost_mode(&mut self, enabled: bool) {
        self.cfg.moe_slru_cost_mode = enabled;
    }

    /// Returns `true` when the MoE/SLRU unique-expert saturation cost model is enabled.
    #[inline]
    pub fn is_moe_slru_cost_mode(&self) -> bool {
        self.cfg.moe_slru_cost_mode
    }

    /// Configure MoE geometry and per-expert NVMe miss cost for non-default models.
    pub fn set_moe_geometry(
        &mut self,
        num_layers: usize,
        total_experts: usize,
        top_k_experts: usize,
        nvme_miss_cost_ms: f64,
    ) {
        self.cfg.moe_num_layers = num_layers.max(1);
        self.cfg.moe_total_experts = total_experts.max(1);
        self.cfg.moe_top_k = top_k_experts.clamp(1, self.cfg.moe_total_experts);
        if nvme_miss_cost_ms.is_finite() && nvme_miss_cost_ms >= 0.0 {
            self.cfg.nvme_miss_cost_ms = nvme_miss_cost_ms;
        }
    }

    /// Configure the `p_top1` threshold required to wake up bypassed speculation.
    #[inline]
    pub fn set_wakeup_p_top1_threshold(&mut self, threshold: f32) {
        if threshold.is_finite() {
            self.cfg.wakeup_p_top1_threshold = threshold.clamp(0.0, 1.0);
        }
    }

    /// Configured `p_top1` wakeup threshold.
    #[inline]
    pub fn wakeup_p_top1_threshold(&self) -> f32 {
        self.cfg.wakeup_p_top1_threshold
    }

    /// Override the per-token acceptance probability estimate (`ema_alpha`).
    #[inline]
    pub fn set_acceptance_alpha(&mut self, alpha: f64) {
        if alpha.is_finite() {
            self.ema_alpha = alpha.clamp(0.05, 0.98);
        }
    }

    /// Current EWMA per-token acceptance probability estimate.
    #[inline]
    pub fn ema_alpha(&self) -> f64 {
        self.ema_alpha
    }

    /// Current EWMA accepted tokens per speculative round.
    #[inline]
    pub fn ema_acc(&self) -> f64 {
        self.ema_acc
    }

    /// Current EWMA SLRU expert cache hit rate in `[0.0, 1.0]`.
    #[inline]
    pub fn slru_hit_rate_ewma(&self) -> f64 {
        self.slru_hit_rate_ewma
    }

    /// Current online EWMA calibration multiplier (`actual_ms / raw_predicted_ms`).
    #[inline]
    pub fn timing_correction_ewma(&self) -> f64 {
        self.timing_correction_ewma
    }

    /// Most recent `T=1` target top-1 probability observed via [`Self::observe_t1_p_top1`].
    #[inline]
    pub fn last_t1_p_top1(&self) -> Option<f32> {
        self.last_t1_p_top1
    }

    /// Number of zero-probe high-`p_top1` wakeups triggered so far.
    #[inline]
    pub fn wakeup_count(&self) -> u64 {
        self.wakeup_count
    }

    /// Returns `true` if speculative drafting is currently bypassed or cooling down (`k = 0`).
    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.bypass_active || self.cooldown_remaining > 0
    }

    /// Remaining cooldown rounds before a normal probe would occur (`0` if not in finite cooldown).
    #[inline]
    pub fn cooldown_remaining(&self) -> usize {
        self.cooldown_remaining
    }

    /// Place speculative drafting into bypass/cooldown for `rounds` standalone `T=1` steps
    /// (or indefinite throttled bypass until high `p_top1` wakeup when `rounds == 0`).
    pub fn enter_bypass_cooldown(&mut self, rounds: usize) {
        self.bypass_active = true;
        self.cooldown_remaining = rounds;
    }

    /// Observe the target model's top-1 softmax probability `p_top1` on a standalone `T=1` step
    /// (computed via [`compute_top1_prob`]).
    ///
    /// When speculation is currently bypassed/throttled:
    /// - If `p_top1 >= wakeup_p_top1_threshold`, immediately clears bypass & cooldown so
    ///   speculation resumes on the very next round without waiting for a forced probe step,
    ///   and returns `true`.
    /// - Otherwise, decrements any finite cooldown counter by 1 round (clearing bypass when it
    ///   reaches `0`) and returns `false`.
    pub fn observe_t1_p_top1(&mut self, p_top1: f32) -> bool {
        self.last_t1_p_top1 = Some(p_top1);
        if !self.is_bypassed() {
            return false;
        }
        if p_top1.is_finite() && p_top1 >= self.cfg.wakeup_p_top1_threshold {
            self.bypass_active = false;
            self.cooldown_remaining = 0;
            self.low_acc_streak = 0;
            self.wakeup_count = self.wakeup_count.saturating_add(1);
            // Lift collapsed acceptance priors so the woken speculative round actually drafts.
            let wakeup_alpha = ((p_top1 as f64) * 0.80).clamp(0.45, 0.80);
            if self.ema_alpha < wakeup_alpha {
                self.ema_alpha = wakeup_alpha;
            }
            if self.ema_acc < 2.0 {
                self.ema_acc = 2.0;
            }
            return true;
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            if self.cooldown_remaining == 0 {
                self.bypass_active = false;
            }
        }
        false
    }

    /// Record the verification outcome of a speculative round (`draft_k` proposed, `accepted`
    /// matched), updating acceptance EWMAs and engaging bypass cooldown after sustained
    /// zero-accept rounds.
    pub fn observe_spec_outcome(&mut self, draft_k: usize, accepted: usize) {
        if draft_k == 0 {
            return;
        }
        self.think_gear.observe_acceptance(draft_k, accepted);
        let acc = accepted.min(draft_k);
        let trials = (acc + 1).min(draft_k).max(1);
        let alpha_cyc = (acc as f64) / (trials as f64);
        let a = self.cfg.acc_ewma_alpha.clamp(0.01, 1.0);
        self.ema_alpha = ((1.0 - a) * self.ema_alpha + a * alpha_cyc).clamp(0.05, 0.98);
        self.ema_acc = (1.0 - a) * self.ema_acc + a * (acc as f64);

        if acc == 0 {
            self.low_acc_streak = self.low_acc_streak.saturating_add(1);
            if self.low_acc_streak >= 2 {
                let mult = self.low_acc_streak - 1;
                let cd = self
                    .cfg
                    .min_cooldown_rounds
                    .saturating_mul(mult)
                    .min(self.cfg.max_cooldown_rounds);
                self.bypass_active = true;
                self.cooldown_remaining = cd;
            }
        } else {
            self.low_acc_streak = 0;
            self.bypass_active = false;
            self.cooldown_remaining = 0;
        }
    }

    /// Non-linear expected unique experts activated per MoE layer for a verify batch of `k + 1`
    /// tokens: `E_unique(k) = E_total * (1 - (1 - K_top / E_total)^(k + 1))`.
    #[inline]
    pub fn expected_unique_experts(&self, draft_k: usize) -> f64 {
        let e_total = self.cfg.moe_total_experts.max(1) as f64;
        let k_top = self.cfg.moe_top_k.min(self.cfg.moe_total_experts) as f64;
        let p_not_picked = (1.0 - k_top / e_total).clamp(0.0, 1.0);
        e_total * (1.0 - p_not_picked.powi((draft_k.saturating_add(1)) as i32))
    }

    /// Expected emitted tokens for draft length `draft_k` under truncated geometric acceptance:
    /// `E[emit(k)] = 1 + sum_{i=1..=k} ema_alpha^i`.
    #[inline]
    pub fn expected_emitted_tokens(&self, draft_k: usize) -> f64 {
        let mut emitted = 1.0f64;
        let mut pow_a = self.ema_alpha;
        for _ in 0..draft_k {
            emitted += pow_a;
            pow_a *= self.ema_alpha;
        }
        emitted
    }

    /// Expected emitted tokens for draft length `draft_k` using explicit per-slot acceptance
    /// probabilities: `E[emit(k)] = 1 + sum_{j=0..k} prod_{i=0..=j} slot_probs[i]`.
    #[inline]
    pub fn expected_emitted_tokens_from_probs(slot_probs: &[f32], draft_k: usize) -> f64 {
        let cap = draft_k.min(slot_probs.len());
        let mut emitted = 1.0f64;
        let mut prod = 1.0f64;
        for &p in &slot_probs[..cap] {
            let pf = if p.is_finite() {
                (p as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            prod *= pf;
            emitted += prod;
        }
        emitted
    }

    /// Discrete Metal GEMM / MoE SIMD tile-boundary jump cost (ms) for verify batch size `M`.
    #[inline]
    pub fn roofline_tile_jump_ms(&self, verify_batch_m: usize) -> f64 {
        let m = verify_batch_m.max(1);
        let tw = self.cfg.roofline_tile_width.max(1);
        let extra_tiles = (m - 1) / tw;
        (extra_tiles as f64) * self.cfg.roofline_tile_jump_ms.max(0.0)
    }

    /// MoE roofline verify cost model for verify batch size `M = draft_k + 1` tokens:
    ///
    /// `cost(M) = fixed + expert_coeff * E * (1 - ((E - K) / E)^M) + tile_jump(M)`
    ///
    /// where `fixed` is `base_gpu_ms` (+ `draft_overhead_ms` for `M > 1`),
    /// `E * (1 - ((E - K) / E)^M)` is the expected unique experts activated per MoE layer,
    /// `expert_coeff` combines resident unified-memory expert bandwidth cost (`roofline_expert_ms`)
    /// and SLRU NVMe miss cost when `moe_slru_cost_mode` is enabled, and `tile_jump(M)` models
    /// discrete Metal tile-width transitions (`M > 4`, `M > 8`, ...).
    #[inline]
    pub fn roofline_verify_cost(&self, verify_batch_m: usize, slru_hit_rate: f64) -> f64 {
        let m = verify_batch_m.max(1);
        let draft_k = m - 1;
        let hit = if slru_hit_rate.is_finite() {
            slru_hit_rate.clamp(0.0, 1.0)
        } else {
            self.slru_hit_rate_ewma
        };
        let fixed = self.cfg.base_gpu_ms
            + if draft_k > 0 {
                self.cfg.draft_overhead_ms
            } else {
                0.0
            };
        let e_unique = self.expected_unique_experts(draft_k);
        let expert_coeff = self.cfg.roofline_expert_ms.max(0.0)
            + if self.cfg.moe_slru_cost_mode {
                (self.cfg.moe_num_layers as f64) * (1.0 - hit) * self.cfg.nvme_miss_cost_ms
            } else {
                0.0
            };
        let tile_jump = self.roofline_tile_jump_ms(m);
        (fixed + expert_coeff * e_unique + tile_jump).max(1e-3)
    }

    /// Uncalibrated step latency prediction (ms) for draft length `draft_k` and `slru_hit_rate`.
    ///
    /// Uses [`Self::roofline_verify_cost`] when `PUPS_ROOFLINE_COST` is enabled (default ON), or
    /// reverts to the legacy linear GPU + SLRU NVMe formula when disabled (`PUPS_ROOFLINE_COST=0`).
    #[inline]
    pub fn raw_predicted_step_ms(&self, draft_k: usize, slru_hit_rate: f64) -> f64 {
        if self.cfg.roofline_cost_enabled {
            return self.roofline_verify_cost(draft_k.saturating_add(1), slru_hit_rate);
        }
        let hit = if slru_hit_rate.is_finite() {
            slru_hit_rate.clamp(0.0, 1.0)
        } else {
            self.slru_hit_rate_ewma
        };
        let draft_ms = if draft_k > 0 {
            self.cfg.draft_overhead_ms
        } else {
            0.0
        };
        let gpu_ms =
            self.cfg.base_gpu_ms + self.cfg.per_token_gpu_ms * (draft_k as f64) + draft_ms;
        let nvme_ms = if self.cfg.moe_slru_cost_mode {
            (self.cfg.moe_num_layers as f64)
                * self.expected_unique_experts(draft_k)
                * (1.0 - hit)
                * self.cfg.nvme_miss_cost_ms
        } else {
            0.0
        };
        (gpu_ms + nvme_ms).max(1e-3)
    }

    /// Online-calibrated step latency prediction (ms) for draft length `draft_k`:
    /// `raw_predicted_step_ms(draft_k, slru_hit_rate_ewma) * timing_correction_ewma`.
    #[inline]
    pub fn predicted_step_ms(&self, draft_k: usize) -> f64 {
        self.raw_predicted_step_ms(draft_k, self.slru_hit_rate_ewma) * self.timing_correction_ewma
    }

    /// Effective step latency (ms) used for `choose_k_draft`: prefers the live 5-sample winsorized
    /// median in [`PupsRoundCostTable`] for verify batch `M = draft_k + 1` when populated, falling
    /// back to the online-calibrated roofline model [`Self::predicted_step_ms`].
    #[inline]
    pub fn effective_step_ms(&self, draft_k: usize) -> f64 {
        self.round_cost
            .median_ms(draft_k.saturating_add(1))
            .unwrap_or_else(|| self.predicted_step_ms(draft_k))
    }

    /// Calibrate the MoE/SLRU cost model online from an observed step duration `actual_ms`
    /// and SLRU cache hit rate `slru_hit_rate` (`0.0..=1.0`) for `draft_k` drafted tokens.
    ///
    /// Updates `timing_correction_ewma` via an EWMA of `actual_ms / raw_predicted_ms` and updates
    /// `slru_hit_rate_ewma`.
    pub fn update_step_timing(&mut self, draft_k: usize, actual_ms: f64, slru_hit_rate: f64) {
        if !actual_ms.is_finite() || actual_ms <= 0.0 {
            return;
        }
        let hit = if slru_hit_rate.is_finite() {
            slru_hit_rate.clamp(0.0, 1.0)
        } else {
            self.slru_hit_rate_ewma
        };
        let raw_pred = self.raw_predicted_step_ms(draft_k, hit);
        let ratio = (actual_ms / raw_pred.max(1e-6)).clamp(0.25, 4.0);
        let t_alpha = self.cfg.timing_ewma_alpha.clamp(0.01, 1.0);
        self.timing_correction_ewma =
            ((1.0 - t_alpha) * self.timing_correction_ewma + t_alpha * ratio).clamp(0.25, 4.0);

        if self.timing_samples == 0 {
            self.slru_hit_rate_ewma = hit;
        } else {
            let s_alpha = self.cfg.slru_ewma_alpha.clamp(0.01, 1.0);
            self.slru_hit_rate_ewma =
                ((1.0 - s_alpha) * self.slru_hit_rate_ewma + s_alpha * hit).clamp(0.0, 1.0);
        }
        self.timing_samples = self.timing_samples.saturating_add(1);
    }

    /// Select the optimal draft length `k in 0..=max_k` (capped at `DFLASH_NUM_PROPOSALS`).
    ///
    /// - Returns `0` immediately while bypassed/cooled-down or when long-context serial cutoff
    ///   (`kv_len >= 32768`) is active.
    /// - When `PUPS_ROOFLINE_COST` is enabled (default ON) or in MoE/SLRU cost mode, maximizes
    ///   `expected_emitted_tokens(k) / effective_step_ms(k)` across `k in 0..=cap` using the MoE
    ///   roofline verify cost formula (`fixed + expert_coeff * E*(1 - ((E - K)/E)^M) + tile_jump`)
    ///   and live 5-sample winsorized round costs when observed.
    /// - When `PUPS_ROOFLINE_COST=0` and resident mode, reverts to legacy tiered adaptive length
    ///   (`3 / 5 / cap`) based on `ema_acc` for clean paired A/B testing.
    pub fn choose_k_draft(&self, max_k: usize) -> usize {
        if max_k == 0 || self.is_bypassed() || self.round_cost.is_serial_cutoff_active() {
            return 0;
        }
        let mut cap = max_k.min(DFLASH_NUM_PROPOSALS);
        // Honor narrower `V(2)` / `V(4)` bounded re-probe width so wide-verify slowdown cannot
        // suppress narrower recovery probes (`magnitude` `cb94646f`).
        if let Some(probe_width) = self.round_cost.reprobe_pending_width() {
            return probe_width.saturating_sub(1).min(cap).max(1);
        }
        if self.think_gear.is_enabled() {
            if self.think_gear.is_bursting() {
                return cap;
            }
            if self.think_gear.phase() == ThinkPhase::Thinking {
                cap = cap.min(self.think_gear.max_draft_k());
            }
        }
        if !self.cfg.moe_slru_cost_mode && !self.cfg.roofline_cost_enabled {
            return if self.ema_acc < 1.8 {
                3.min(cap)
            } else if self.ema_acc < 3.2 {
                5.min(cap)
            } else {
                cap
            };
        }

        let mut best_k = 0usize;
        let mut best_tps = f64::NEG_INFINITY;
        for k in 0..=cap {
            let step_ms = if self.cfg.roofline_cost_enabled {
                self.effective_step_ms(k)
            } else {
                self.predicted_step_ms(k)
            };
            let tps = self.expected_emitted_tokens(k) / step_ms.max(1e-6);
            if tps > best_tps + 1e-12 {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Select optimal draft length `k in 0..=max_k` using explicit per-slot acceptance
    /// probabilities `slot_probs` under the `expected_emitted_tokens / effective_step_ms` model.
    pub fn choose_k_draft_with_probs(&self, slot_probs: &[f32], max_k: usize) -> usize {
        if max_k == 0 || self.is_bypassed() || self.round_cost.is_serial_cutoff_active() {
            return 0;
        }
        let mut cap = max_k.min(slot_probs.len()).min(DFLASH_NUM_PROPOSALS);
        if self.think_gear.is_enabled() && self.think_gear.phase() == ThinkPhase::Thinking {
            cap = cap.min(self.think_gear.max_draft_k());
        }
        let mut best_k = 0usize;
        let mut best_tps = f64::NEG_INFINITY;
        for k in 0..=cap {
            let emit = Self::expected_emitted_tokens_from_probs(slot_probs, k);
            let step_ms = if self.cfg.roofline_cost_enabled {
                self.effective_step_ms(k)
            } else {
                self.predicted_step_ms(k)
            };
            let tps = emit / step_ms.max(1e-6);
            if tps > best_tps + 1e-12 {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Deterministic per-round `block_gain` / `lone_chances` draft pruning (`PEWTER_BLOCK_GAIN_PRUNE`).
    ///
    /// Uses `self.effective_step_ms(0..=max_k)` and `self.cfg.draft_overhead_ms` to prune `draft_probs`
    /// down to the prefix length maximizing net time saved over serial `T=1`. Returns `max_k`
    /// unchanged when `PEWTER_BLOCK_GAIN_PRUNE=0`.
    pub fn prune_draft_len_with_block_gain(&self, draft_probs: &[f32], max_k: usize) -> usize {
        let cap = max_k.min(draft_probs.len()).min(DFLASH_NUM_PROPOSALS);
        if cap == 0 || !block_gain_prune_enabled() {
            return cap;
        }
        let plain_ms = self.effective_step_ms(0) as f32;
        let head_ms = self.cfg.draft_overhead_ms as f32;
        let mut verify_deltas = [0.0f32; DFLASH_NUM_PROPOSALS];
        for k in 1..=cap {
            let step_k = self.effective_step_ms(k) as f32;
            verify_deltas[k - 1] = (step_k - plain_ms - head_ms).max(0.0);
        }
        prune_draft_len_by_block_gain(&draft_probs[..cap], plain_ms, &verify_deltas[..cap], head_ms)
    }
}

// =============================================================================
// Copy-Only Long-Suffix Fast-Path + Per-Session Exponential Backoff
// (inspired by ashhart/TensorFold)
// =============================================================================

/// Minimum suffix length required for a multi-occurrence corroborated copy-only match.
pub const COPY_ONLY_DEFAULT_MIN_SUFFIX: usize = 4;
/// Minimum agreed continuation prefix length across >= 2 prior occurrences for corroboration.
pub const COPY_ONLY_DEFAULT_MIN_CORROBORATED_CONT: usize = 3;
/// Minimum suffix length for a single-occurrence high-confidence verbatim copy fast-path.
pub const COPY_ONLY_DEFAULT_HIGH_CONF_SUFFIX: usize = 6;
/// Minimum continuation length (`>= 6` tokens) for a single-occurrence high-confidence copy.
pub const COPY_ONLY_DEFAULT_HIGH_CONF_CONT: usize = 6;
/// Maximum backwards scan window for copy-only suffix search (keeps lookup `< 0.05 ms`).
pub const COPY_ONLY_DEFAULT_MAX_SCAN_WINDOW: usize = 32_768;
/// Exponential backoff cap (`2 -> 4 -> 8 -> ... -> 256` rounds).
pub const COPY_ONLY_MAX_BACKOFF: usize = 256;

/// Configuration for [`CopyOnlyFastPath`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyOnlyConfig {
    /// Minimum suffix length for a corroborated multi-occurrence match (default `4`).
    pub min_suffix_len: usize,
    /// Minimum common continuation length agreed by `>= 2` prior occurrences (default `3`).
    pub min_corroborated_cont: usize,
    /// Minimum suffix length for a single-occurrence high-confidence match (default `6`).
    pub high_conf_suffix_len: usize,
    /// Minimum continuation length for a single-occurrence high-confidence match (default `6`).
    pub high_conf_min_cont: usize,
    /// Maximum trailing context tokens scanned backwards (default `32,768`).
    pub max_scan_window: usize,
    /// Maximum exponential backoff rounds (default `256`).
    pub max_backoff_rounds: usize,
}

impl Default for CopyOnlyConfig {
    fn default() -> Self {
        Self {
            min_suffix_len: COPY_ONLY_DEFAULT_MIN_SUFFIX,
            min_corroborated_cont: COPY_ONLY_DEFAULT_MIN_CORROBORATED_CONT,
            high_conf_suffix_len: COPY_ONLY_DEFAULT_HIGH_CONF_SUFFIX,
            high_conf_min_cont: COPY_ONLY_DEFAULT_HIGH_CONF_CONT,
            max_scan_window: COPY_ONLY_DEFAULT_MAX_SCAN_WINDOW,
            max_backoff_rounds: COPY_ONLY_MAX_BACKOFF,
        }
    }
}

/// Returns `true` if matching `[pos..pos+n]` against the active suffix starting at `suffix_start`
/// merely echoes a recent short-period self-repetition cycle.
#[inline]
fn is_copy_self_cycle(context: &[u32], pos: usize, suffix_start: usize, max_period: usize) -> bool {
    let span = suffix_start.saturating_sub(pos);
    if span == 0 {
        return true;
    }
    if span <= max_period
        && pos >= span
        && context[pos - span..pos] == context[pos..suffix_start]
    {
        return true;
    }
    let max_p = max_period.min(span / 2);
    for p in 1..=max_p {
        if span.is_multiple_of(p) {
            let tail_p = &context[suffix_start - p..suffix_start];
            if context[suffix_start - 2 * p..suffix_start - p] == *tail_p
                && context[pos..suffix_start]
                    .chunks_exact(p)
                    .all(|chunk| chunk == tail_p)
            {
                return true;
            }
        }
    }
    false
}

/// Per-session copy-only long-suffix fast-path with exponential backoff (`2 -> 4 -> ... -> 256`).
///
/// When [`Self::propose_copy_only_window`] returns `Some(tokens)`, the caller can skip running
/// the neural DFlash-2 drafter forward pass for that round and verify the verbatim copy window
/// directly on the target model.
///
/// A match qualifies ONLY if it is:
/// - **Corroborated**: at least 2 distinct earlier non-overlapping occurrences of a suffix
///   (`len >= min_suffix_len`) agree on the same continuation prefix (`len >= min_corroborated_cont`), OR
/// - **High-confidence long suffix**: a single earlier occurrence of a suffix of length
///   `>= high_conf_suffix_len` (`6`) with a non-overlapping continuation of `>= high_conf_min_cont` (`6`) tokens.
///
/// Any partial or full target rejection doubles the session backoff (`2 -> 4 -> 8 -> ... -> 256`
/// rounds); a full accept (`accepted >= proposed`) immediately resets failure count and backoff to `0`.
#[derive(Debug, Clone)]
pub struct CopyOnlyFastPath {
    cfg: CopyOnlyConfig,
    failure_count: u32,
    backoff_remaining: usize,
    full_accepts: u64,
    rejections: u64,
}

impl Default for CopyOnlyFastPath {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyOnlyFastPath {
    /// Construct a new copy-only fast-path controller with default thresholds and `2..=256` backoff.
    pub fn new() -> Self {
        Self::with_config(CopyOnlyConfig::default())
    }

    /// Construct with custom [`CopyOnlyConfig`].
    pub fn with_config(cfg: CopyOnlyConfig) -> Self {
        Self {
            cfg,
            failure_count: 0,
            backoff_remaining: 0,
            full_accepts: 0,
            rejections: 0,
        }
    }

    /// Reset per-session failure count, backoff counter, and stats.
    pub fn reset(&mut self) {
        self.failure_count = 0;
        self.backoff_remaining = 0;
        self.full_accepts = 0;
        self.rejections = 0;
    }

    /// Returns `true` when copy-only proposals are currently suppressed by exponential backoff.
    #[inline]
    pub fn is_in_backoff(&self) -> bool {
        self.backoff_remaining > 0
    }

    /// Remaining rounds before copy-only proposals are re-enabled.
    #[inline]
    pub fn backoff_remaining(&self) -> usize {
        self.backoff_remaining
    }

    /// Consecutive partial/full rejection count driving `2^failure_count` backoff.
    #[inline]
    pub fn failure_count(&self) -> u32 {
        self.failure_count
    }

    /// Lifetime `(full_accepts, rejections)` counters for telemetry.
    #[inline]
    pub fn stats(&self) -> (u64, u64) {
        (self.full_accepts, self.rejections)
    }

    /// Advance one decode round, decrementing active exponential backoff by 1 (saturating at `0`).
    #[inline]
    pub fn tick_round(&mut self) {
        self.backoff_remaining = self.backoff_remaining.saturating_sub(1);
    }

    /// Record target verification outcome for a copy-only proposal window:
    /// - Full accept (`accepted >= proposed`): resets `failure_count` and `backoff_remaining` to `0`.
    /// - Partial or full rejection (`accepted < proposed`): increments `failure_count` and sets
    ///   exponential backoff `2 -> 4 -> 8 -> ... -> max_backoff_rounds` (`256`).
    pub fn record_copy_outcome(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        if accepted >= proposed {
            self.failure_count = 0;
            self.backoff_remaining = 0;
            self.full_accepts = self.full_accepts.saturating_add(1);
        } else {
            self.failure_count = self.failure_count.saturating_add(1);
            let shift = self.failure_count.min(30);
            let backoff = 1usize.checked_shl(shift).unwrap_or(usize::MAX);
            self.backoff_remaining = backoff.min(self.cfg.max_backoff_rounds.max(2));
            self.rejections = self.rejections.saturating_add(1);
        }
    }

    /// Propose a verbatim copy-only continuation window (up to `max_len` tokens) from `context`,
    /// allowing the caller to skip the neural DFlash-2 forward pass for this round.
    ///
    /// Returns `None` while in backoff, when `context` is too short, on recent self-repetition
    /// cycles, or when neither a corroborated multi-occurrence match nor a high-confidence
    /// long-suffix (`>= 6` suffix & `>= 6` continuation) match exists.
    pub fn propose_copy_only_window(&self, context: &[u32], max_len: usize) -> Option<Vec<u32>> {
        if max_len == 0 || self.backoff_remaining > 0 {
            return None;
        }
        let len = context.len();
        let min_suffix = self.cfg.min_suffix_len.max(1);
        if len < 2 * min_suffix + 1 {
            return None;
        }

        let max_end = len - min_suffix - 1;
        let min_end = if self.cfg.max_scan_window < len {
            (len - self.cfg.max_scan_window).max(min_suffix - 1)
        } else {
            min_suffix - 1
        };
        if min_end > max_end {
            return None;
        }

        let last_tok = context[len - 1];
        let min_prefix_len = min_suffix - 1;
        let min_prefix = &context[len - min_suffix..len - 1];

        // Collect recent non-overlapping, non-cyclic suffix matches `(matched_n, cont_start, take)`.
        // Keeping up to 16 recent occurrences bounds corroboration checking to O(1).
        const MAX_MATCH_RECORDS: usize = 16;
        let mut matches: Vec<(usize, usize, usize)> = Vec::with_capacity(MAX_MATCH_RECORDS);
        let mut best_high_conf: Option<(usize, usize, usize)> = None;

        let mut end = max_end;
        loop {
            if context[end] == last_tok && context[end - min_prefix_len..end] == *min_prefix {
                // Maximal matching suffix length ending at `end`, bounded so `cont_start < suffix_start`.
                let max_n_here = (end + 1).min(len - 1 - end);
                let mut matched_n = min_suffix;
                while matched_n < max_n_here
                    && context[end - matched_n] == context[len - 1 - matched_n]
                {
                    matched_n += 1;
                }

                // Walk down if the full match overlaps a recent self-repetition cycle.
                let mut valid_n = matched_n;
                let mut accepted_match = None;
                while valid_n >= min_suffix {
                    let pos = end + 1 - valid_n;
                    let suffix_start = len - valid_n;
                    let cont_start = end + 1;
                    let avail = suffix_start.saturating_sub(cont_start);
                    let take = avail.min(max_len);
                    if take > 0
                        && !is_copy_self_cycle(context, pos, suffix_start, max_len + valid_n)
                    {
                        accepted_match = Some((valid_n, cont_start, take));
                        break;
                    }
                    valid_n -= 1;
                }

                if let Some((n, cont_start, take)) = accepted_match {
                    if n >= self.cfg.high_conf_suffix_len && take >= self.cfg.high_conf_min_cont {
                        let better = match best_high_conf {
                            None => true,
                            Some((bn, _, bt)) => n > bn || (n == bn && take > bt),
                        };
                        if better {
                            best_high_conf = Some((n, cont_start, take));
                        }
                    }
                    if matches.len() < MAX_MATCH_RECORDS {
                        matches.push((n, cont_start, take));
                    }
                }
            }

            if end == min_end {
                break;
            }
            end -= 1;
        }

        // Check for corroboration across >= 2 distinct non-overlapping prior occurrences:
        // find the longest agreed continuation prefix `lcp >= min_corroborated_cont`.
        let mut best_corroborated: Option<(usize, usize, usize)> = None; // (lcp, min_n, cont_start)
        let min_corr = self.cfg.min_corroborated_cont.max(1);
        for i in 0..matches.len() {
            let (ni, ci, ti) = matches[i];
            for &(nj, cj, tj) in &matches[i + 1..] {
                let cmp_len = ti.min(tj).min(max_len);
                if cmp_len < min_corr {
                    continue;
                }
                let mut lcp = 0usize;
                while lcp < cmp_len && context[ci + lcp] == context[cj + lcp] {
                    lcp += 1;
                }
                if lcp >= min_corr {
                    let pair_n = ni.min(nj);
                    let better = match best_corroborated {
                        None => true,
                        Some((blcp, bn, _)) => lcp > blcp || (lcp == blcp && pair_n > bn),
                    };
                    if better {
                        best_corroborated = Some((lcp, pair_n, ci));
                    }
                }
            }
        }

        match (best_corroborated, best_high_conf) {
            (Some((lcp, _, c_start)), Some((_, h_start, h_take))) => {
                if h_take > lcp {
                    Some(context[h_start..h_start + h_take].to_vec())
                } else {
                    Some(context[c_start..c_start + lcp].to_vec())
                }
            }
            (Some((lcp, _, c_start)), None) => Some(context[c_start..c_start + lcp].to_vec()),
            (None, Some((_, h_start, h_take))) => Some(context[h_start..h_start + h_take].to_vec()),
            (None, None) => None,
        }
    }

    /// Convenience wrapper querying [`Self::propose_copy_only_window`] directly against the token
    /// history indexed by an incremental [`crate::prompt_lookup::SuffixAutomatonDrafter`].
    #[inline]
    pub fn propose_copy_only_window_with_sam(
        &self,
        sam: &crate::prompt_lookup::SuffixAutomatonDrafter,
        max_len: usize,
    ) -> Option<Vec<u32>> {
        self.propose_copy_only_window(sam.tokens(), max_len)
    }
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
    fn compute_top1_prob_is_numerically_stable_and_exact() {
        assert_eq!(compute_top1_prob(&[]), 0.0);
        assert_eq!(compute_top1_prob(&[f32::NAN, f32::NEG_INFINITY]), 0.0);
        assert!((compute_top1_prob(&[42.0]) - 1.0).abs() < 1e-6);

        // Uniform distribution over 4 tokens -> 0.25
        let p_unif = compute_top1_prob(&[1.0, 1.0, 1.0, 1.0]);
        assert!((p_unif - 0.25).abs() < 1e-6, "got {p_unif}");

        // Large positive shift (+1000) must not overflow exp()
        let p_large = compute_top1_prob(&[1000.0, 1002.0, 998.0, f32::NAN, f32::NEG_INFINITY]);
        let expected = 1.0 / (1.0 + (-2.0f64).exp() + (-4.0f64).exp());
        assert!(
            ((p_large as f64) - expected).abs() < 1e-6,
            "got {p_large}, expected {expected}"
        );

        // Large negative shift (-1000) must not underflow to 0/0
        let p_neg = compute_top1_prob(&[-1000.0, -998.0, -1002.0]);
        assert!(
            ((p_neg as f64) - expected).abs() < 1e-6,
            "got {p_neg}, expected {expected}"
        );

        // Strongly peaked logits -> ~1.0
        let p_peak = compute_top1_prob(&[0.0, 25.0, -5.0, 1.0]);
        assert!(p_peak > 0.9999 && p_peak <= 1.0, "got {p_peak}");
    }

    #[test]
    fn zero_probe_p_top1_wakeup_clears_bypass_immediately() {
        let mut ctrl = DFlashAdaptiveController::new();
        assert!(!ctrl.is_bypassed());
        assert_eq!(ctrl.wakeup_p_top1_threshold(), DEFAULT_WAKEUP_P_TOP1_THRESHOLD);

        // Engage bypass cooldown via 2 consecutive zero-accept rounds
        ctrl.observe_spec_outcome(5, 0);
        assert!(!ctrl.is_bypassed());
        ctrl.observe_spec_outcome(5, 0);
        assert!(ctrl.is_bypassed());
        let initial_cd = ctrl.cooldown_remaining();
        assert!(initial_cd >= 4);
        assert_eq!(ctrl.choose_k_draft(7), 0);

        // Low p_top1 below threshold keeps bypass active and decrements cooldown by 1
        assert!(!ctrl.observe_t1_p_top1(0.35));
        assert!(ctrl.is_bypassed());
        assert_eq!(ctrl.cooldown_remaining(), initial_cd - 1);
        assert_eq!(ctrl.wakeup_count(), 0);
        assert_eq!(ctrl.choose_k_draft(7), 0);

        // High p_top1 >= 0.72 immediately clears bypass/cooldown with zero probe delay!
        assert!(ctrl.observe_t1_p_top1(0.81));
        assert!(!ctrl.is_bypassed());
        assert_eq!(ctrl.cooldown_remaining(), 0);
        assert_eq!(ctrl.wakeup_count(), 1);
        assert!(ctrl.choose_k_draft(7) > 0);

        // Also test indefinite throttled bypass (rounds == 0) + custom threshold
        ctrl.set_wakeup_p_top1_threshold(0.80);
        ctrl.enter_bypass_cooldown(0);
        assert!(ctrl.is_bypassed());
        assert!(!ctrl.observe_t1_p_top1(0.75));
        assert!(ctrl.is_bypassed());
        assert!(ctrl.observe_t1_p_top1(0.80));
        assert!(!ctrl.is_bypassed());
        assert_eq!(ctrl.wakeup_count(), 2);

        // Natural cooldown expiration when p_top1 stays low
        ctrl.enter_bypass_cooldown(2);
        assert!(!ctrl.observe_t1_p_top1(0.20));
        assert!(ctrl.is_bypassed());
        assert_eq!(ctrl.cooldown_remaining(), 1);
        assert!(!ctrl.observe_t1_p_top1(0.20));
        assert!(!ctrl.is_bypassed());
        assert_eq!(ctrl.cooldown_remaining(), 0);
    }

    #[test]
    fn moe_slru_saturation_cost_model_and_ewma_calibration() {
        let mut ctrl = DFlashAdaptiveController::new();
        ctrl.set_moe_slru_cost_mode(true);
        assert!(ctrl.is_moe_slru_cost_mode());

        // 1. Verify exact non-linear MoE unique-expert saturation formula
        let e_tot = 256.0f64;
        let p_miss = 1.0 - 8.0 / e_tot;
        for k in [0usize, 1, 3, 5, 7] {
            let expected = e_tot * (1.0 - p_miss.powi((k + 1) as i32));
            let got = ctrl.expected_unique_experts(k);
            assert!(
                (got - expected).abs() < 1e-9,
                "k={k}: got {got}, expected {expected}"
            );
        }
        // Strictly sub-linear saturation: marginal unique experts shrink with k
        let d01 = ctrl.expected_unique_experts(1) - ctrl.expected_unique_experts(0);
        let d67 = ctrl.expected_unique_experts(7) - ctrl.expected_unique_experts(6);
        assert!(d67 < d01, "Expected concave saturation: d67={d67} >= d01={d01}");

        // 2. Low SLRU hit rate (0.15) with moderate acceptance (0.65) -> avoids wasteful long k!
        ctrl.set_acceptance_alpha(0.65);
        ctrl.update_step_timing(3, ctrl.raw_predicted_step_ms(3, 0.15), 0.15);
        let k_low_hit = ctrl.choose_k_draft(7);
        assert!(
            k_low_hit <= 2,
            "Low SLRU hit rate should pick short draft or bypass (k<=2), got k={k_low_hit}"
        );

        // 3. High SLRU hit rate (0.94) with high acceptance (0.88) -> allows long drafts!
        let mut ctrl_hi = DFlashAdaptiveController::new();
        ctrl_hi.set_moe_slru_cost_mode(true);
        ctrl_hi.set_acceptance_alpha(0.88);
        ctrl_hi.update_step_timing(5, ctrl_hi.raw_predicted_step_ms(5, 0.94), 0.94);
        let k_high_hit = ctrl_hi.choose_k_draft(7);
        assert!(
            k_high_hit >= 5,
            "High SLRU hit rate + high acceptance should pick long draft (k>=5), got k={k_high_hit}"
        );
        assert!(k_high_hit > k_low_hit);

        // 4. Online EWMA timing calibration converges toward 2x slower actual hardware latency
        let mut ctrl_cal = DFlashAdaptiveController::new();
        ctrl_cal.set_moe_slru_cost_mode(true);
        let raw_k4 = ctrl_cal.raw_predicted_step_ms(4, 0.60);
        let target_actual = raw_k4 * 2.0;
        for _ in 0..30 {
            ctrl_cal.update_step_timing(4, target_actual, 0.60);
        }
        assert!(
            (ctrl_cal.timing_correction_ewma() - 2.0).abs() < 0.02,
            "Expected EWMA correction ~2.0, got {}",
            ctrl_cal.timing_correction_ewma()
        );
        assert!(
            (ctrl_cal.predicted_step_ms(4) - target_actual).abs() < target_actual * 0.02,
            "Predicted ms {} did not converge to actual {}",
            ctrl_cal.predicted_step_ms(4),
            target_actual
        );

        // 5. Per-slot probability variant picks k=0 when first slot probability collapses
        let low_probs = [0.05f32, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90];
        assert_eq!(ctrl_hi.choose_k_draft_with_probs(&low_probs, 7), 0);
        let high_probs = [0.95f32; 7];
        assert!(ctrl_hi.choose_k_draft_with_probs(&high_probs, 7) >= 5);
    }

    #[test]
    fn copy_only_fast_path_corroboration_high_conf_and_exponential_backoff() {
        let mut fp = CopyOnlyFastPath::new();

        // 1. Single short 4-gram match is NOT corroborated and < 6 suffix -> None
        let single_4gram = vec![
            1, 2, 10, 20, 30, 40, 101, 102, 103, 104, 105, 106, 107, 999, 10, 20, 30, 40,
        ];
        assert_eq!(fp.propose_copy_only_window(&single_4gram, 7), None);

        // 2. Two occurrences of 4-gram with DISAGREEING continuations -> NOT corroborated -> None
        let conflicting = vec![
            10, 20, 30, 40, 101, 102, 103, 104, 888, 10, 20, 30, 40, 201, 202, 203, 204, 999, 10,
            20, 30, 40,
        ];
        assert_eq!(fp.propose_copy_only_window(&conflicting, 7), None);

        // 3. Corroborated match: 2 distinct occurrences of [10,20,30,40] agreeing on [101,102,103,104]
        let corroborated = vec![
            10, 20, 30, 40, 101, 102, 103, 104, 777, 888, 10, 20, 30, 40, 101, 102, 103, 104, 555,
            999, 10, 20, 30, 40,
        ];
        assert_eq!(
            fp.propose_copy_only_window(&corroborated, 7),
            Some(vec![101, 102, 103, 104])
        );

        // 4. Single high-confidence long suffix (>= 6 tokens) with >= 6 continuation tokens
        let high_conf = vec![
            11, 12, 13, 14, 15, 16, 201, 202, 203, 204, 205, 206, 207, 999, 888, 11, 12, 13, 14,
            15, 16,
        ];
        assert_eq!(
            fp.propose_copy_only_window(&high_conf, 7),
            Some(vec![201, 202, 203, 204, 205, 206, 207])
        );
        // Same 6-token suffix with only 4 tokens of continuation (< 6) -> rejected!
        let short_cont = vec![11, 12, 13, 14, 15, 16, 201, 202, 203, 204, 11, 12, 13, 14, 15, 16];
        assert_eq!(fp.propose_copy_only_window(&short_cont, 7), None);

        // 5. Self-repetition cycles must be rejected
        let mono_cycle = vec![7u32; 32];
        assert_eq!(fp.propose_copy_only_window(&mono_cycle, 7), None);
        let period_cycle: Vec<u32> = [1, 2, 3, 4, 5, 6].repeat(5);
        assert_eq!(fp.propose_copy_only_window(&period_cycle, 7), None);

        // 6. SAM integration helper matches verbatim
        let mut sam = crate::prompt_lookup::SuffixAutomatonDrafter::new();
        sam.feed_slice(&high_conf);
        assert_eq!(
            fp.propose_copy_only_window_with_sam(&sam, 7),
            Some(vec![201, 202, 203, 204, 205, 206, 207])
        );

        // 7. Exponential backoff: 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 256 (capped!)
        let expected_backoffs = [2usize, 4, 8, 16, 32, 64, 128, 256, 256, 256];
        for (i, &exp_bo) in expected_backoffs.iter().enumerate() {
            // Alternate partial and full rejections
            let accepted = if i % 2 == 0 { 3 } else { 0 };
            fp.record_copy_outcome(7, accepted);
            assert!(fp.is_in_backoff());
            assert_eq!(fp.backoff_remaining(), exp_bo, "step {i}");
            assert_eq!(fp.failure_count(), (i + 1) as u32);
            // Suppressed while in backoff
            assert_eq!(fp.propose_copy_only_window(&high_conf, 7), None);
        }

        // Countdown via tick_round() works down to 0 and re-enables proposals
        for rem in (1..=256).rev() {
            assert_eq!(fp.backoff_remaining(), rem);
            fp.tick_round();
        }
        assert!(!fp.is_in_backoff());
        assert_eq!(fp.backoff_remaining(), 0);
        assert!(fp.propose_copy_only_window(&high_conf, 7).is_some());

        // Full accept immediately resets failure_count & backoff to 0!
        fp.record_copy_outcome(7, 7);
        assert_eq!(fp.failure_count(), 0);
        assert_eq!(fp.backoff_remaining(), 0);
        assert!(!fp.is_in_backoff());

        // Next rejection starts fresh at backoff == 2 (not 256!)
        fp.record_copy_outcome(6, 5);
        assert_eq!(fp.failure_count(), 1);
        assert_eq!(fp.backoff_remaining(), 2);
        fp.tick_round();
        assert_eq!(fp.backoff_remaining(), 1);
        assert_eq!(fp.propose_copy_only_window(&high_conf, 7), None);
        fp.tick_round();
        assert_eq!(fp.backoff_remaining(), 0);
        assert!(fp.propose_copy_only_window(&high_conf, 7).is_some());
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

    fn reference_lattice_walk(
        vocab: usize,
        rank: usize,
        pred_q: &[u8],
        pred_s: &[u16],
        succ_q: &[u8],
        succ_s: &[u16],
        cand_ids: &[u32],
        cand_logits: &[f32],
        h_proj_bf16: &[u16],
        anchor_id: u32,
    ) -> [u32; DFLASH_NUM_PROPOSALS] {
        let n_groups = rank / 128;
        let clamp = |t: u32| if (t as usize) < vocab { t as usize } else { 0 };
        let mut pred = clamp(anchor_id);
        let mut out = [0u32; DFLASH_NUM_PROPOSALS];
        for s in 0..DFLASH_NUM_PROPOSALS {
            let mut best_c = 0usize;
            let mut best_sc = f32::NEG_INFINITY;
            for c in 0..DFLASH_SELECTOR_TOPK {
                let sid = clamp(cand_ids[s * DFLASH_SELECTOR_TOPK + c]);
                let mut lane_acc = [0.0f32; 32];
                for lane in 0..32 {
                    let mut r = lane;
                    while r < rank {
                        let g = r >> 7;
                        let pv = ((pred_q[pred * rank + r] as i32 - 127) as f32)
                            * f16::from_bits(pred_s[pred * n_groups + g]).to_f32();
                        let sv = ((succ_q[sid * rank + r] as i32 - 127) as f32)
                            * f16::from_bits(succ_s[sid * n_groups + g]).to_f32();
                        let hp = bf16_to_f32(h_proj_bf16[s * rank + r]);
                        let scaled = bf16_to_f32(f32_to_bf16_rne(pv * hp));
                        lane_acc[lane] = scaled.mul_add(sv, lane_acc[lane]);
                        r += 32;
                    }
                }
                let mut sum16 = [0.0f32; 16];
                for i in 0..16 {
                    sum16[i] = lane_acc[2 * i] + lane_acc[2 * i + 1];
                }
                let mut sum8 = [0.0f32; 8];
                for i in 0..8 {
                    sum8[i] = sum16[2 * i] + sum16[2 * i + 1];
                }
                let mut sum4 = [0.0f32; 4];
                for i in 0..4 {
                    sum4[i] = sum8[2 * i] + sum8[2 * i + 1];
                }
                let acc = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
                let score = cand_logits[s * DFLASH_SELECTOR_TOPK + c] + acc;
                if c == 0 || score > best_sc {
                    best_sc = score;
                    best_c = c;
                }
            }
            let chosen = cand_ids[s * DFLASH_SELECTOR_TOPK + best_c];
            out[s] = chosen;
            pred = clamp(chosen);
        }
        out
    }

    #[test]
    fn ssd_selector_lattice_walk_matches_exact_formula_ties_and_collisions() {
        use std::io::Write;

        for rank in [128usize, 256usize] {
            // Vocab large enough to trigger 3-way set collisions in the 2-way 2048-set cache:
            // tokens 7, 7 + 2048, 7 + 4096 all hash to set 7!
            let vocab = 4200usize;
            let n_groups = rank / 128;
            let mut pred_q = vec![0u8; vocab * rank];
            let mut pred_s = vec![0u16; vocab * n_groups];
            let mut succ_q = vec![0u8; vocab * rank];
            let mut succ_s = vec![0u16; vocab * n_groups];

            for v in 0..vocab {
                for g in 0..n_groups {
                    pred_s[v * n_groups + g] =
                        f16::from_f32(0.005 + 0.0007 * ((v * 3 + g * 11) % 37) as f32).to_bits();
                    succ_s[v * n_groups + g] =
                        f16::from_f32(0.004 + 0.0009 * ((v * 5 + g * 13) % 29) as f32).to_bits();
                }
                for r in 0..rank {
                    pred_q[v * rank + r] = ((v.wrapping_mul(31) + r.wrapping_mul(17) + 5) % 255) as u8;
                    succ_q[v * rank + r] = ((v.wrapping_mul(23) + r.wrapping_mul(13) + 9) % 255) as u8;
                }
            }
            // Force identical rows for tokens 100 and 101 so we can verify tie-breaking!
            for g in 0..n_groups {
                succ_s[101 * n_groups + g] = succ_s[100 * n_groups + g];
            }
            for r in 0..rank {
                succ_q[101 * rank + r] = succ_q[100 * rank + r];
            }

            let scratch_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
            std::fs::create_dir_all(&scratch_dir).unwrap();
            let path = scratch_dir.join(format!(
                "ssd_selector_test_r{rank}_{}.bin",
                std::process::id()
            ));
            let pred_q_off = 0u64;
            let pred_s_off = pred_q.len() as u64;
            let succ_q_off = pred_s_off + (pred_s.len() * 2) as u64;
            let succ_s_off = succ_q_off + succ_q.len() as u64;
            {
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&pred_q).unwrap();
                f.write_all(bytemuck::cast_slice(&pred_s)).unwrap();
                f.write_all(&succ_q).unwrap();
                f.write_all(bytemuck::cast_slice(&succ_s)).unwrap();
                f.flush().unwrap();
            }

            let mut tbl = SsdSelectorTable::open_from_parts(
                &path, vocab, rank, pred_q_off, pred_s_off, succ_q_off, succ_s_off,
            )
            .unwrap();

            let mut cand_ids = vec![0u32; DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK];
            let mut cand_logits = vec![0.0f32; DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK];
            let mut h_proj = vec![0u16; DFLASH_NUM_PROPOSALS * rank];
            for s in 0..DFLASH_NUM_PROPOSALS {
                for c in 0..DFLASH_SELECTOR_TOPK {
                    cand_ids[s * DFLASH_SELECTOR_TOPK + c] =
                        ((s * 97 + c * 19 + 3) % vocab) as u32;
                    cand_logits[s * DFLASH_SELECTOR_TOPK + c] = 5.0 - (c as f32) * 0.12;
                }
                for r in 0..rank {
                    let v = (((s * 43 + r * 7) as f32) * 0.13).sin() * 0.8;
                    h_proj[s * rank + r] = f32_to_bf16_rne(v);
                }
            }
            // Inject 3 colliding tokens in slot 0 (set 7) to test 2-way eviction fallback
            cand_ids[0] = 7;
            cand_ids[1] = 7 + 2048;
            cand_ids[2] = 7 + 4096;
            // Inject an exact tie in slot 1 (candidates 2 and 3 have identical succ row & logit)
            cand_ids[DFLASH_SELECTOR_TOPK + 2] = 100;
            cand_ids[DFLASH_SELECTOR_TOPK + 3] = 101;
            cand_logits[DFLASH_SELECTOR_TOPK + 2] = 999.0;
            cand_logits[DFLASH_SELECTOR_TOPK + 3] = 999.0;

            let expected = reference_lattice_walk(
                vocab, rank, &pred_q, &pred_s, &succ_q, &succ_s, &cand_ids, &cand_logits, &h_proj,
                42,
            );
            // Slot 1 tie MUST pick candidate 2 (tok 100), not candidate 3 (tok 101)
            assert_eq!(expected[1], 100);

            // Cold run
            let got_cold = tbl.lattice_walk_cpu(&cand_ids, &cand_logits, &h_proj, 42).unwrap();
            assert_eq!(got_cold, expected);

            // Warm run (cache hits)
            let got_warm = tbl.lattice_walk_cpu(&cand_ids, &cand_logits, &h_proj, 42).unwrap();
            assert_eq!(got_warm, expected);
            let (ph, _pm, sh, _sm) = tbl.cache_stats();
            assert!(ph >= DFLASH_NUM_PROPOSALS as u64);
            assert!(sh >= (DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK) as u64);

            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    #[ignore = "Requires Metal GPU and local ~/.cache/pups-metal/pack-of-pups-q4h-df4.pupbin"]
    fn ssd_selector_matches_gpu_lattice_walk_and_propose_block_on_pupbin() {
        let Ok(home) = std::env::var("HOME") else {
            return;
        };
        let pupbin_path = std::path::PathBuf::from(home)
            .join(".cache/pups-metal/pack-of-pups-q4h-df4.pupbin");
        if !pupbin_path.exists() {
            eprintln!("Skipping live pupbin parity test: {} not found", pupbin_path.display());
            return;
        }

        let file = crate::format::PupBinFile::open(&pupbin_path).unwrap();
        let mut ctx = MetalContext::new().unwrap();
        let test_shaders: &[(&str, &str)] = &[
            ("common", include_str!("../shaders/common.metal")),
            ("q8_gemv", include_str!("../shaders/q8_gemv.metal")),
            ("q4_q6_gemv", include_str!("../shaders/q4_q6_gemv.metal")),
            ("pup_moe", include_str!("../shaders/pup_moe.metal")),
            ("dflash", include_str!("../shaders/dflash.metal")),
        ];
        ctx.compile_library(test_shaders, None).unwrap();

        let alloc_before = ctx.device.currentAllocatedSize();
        let split_bufs = file.dflash_split_metal_bufs(&ctx.device).unwrap().unwrap();
        let alloc_after_split = ctx.device.currentAllocatedSize();
        let split_metal_alloc = alloc_after_split.saturating_sub(alloc_before);
        let saved_bytes = split_bufs.saved_bytes;
        assert!(split_bufs.is_split(), "Expected middle-gap split on pack-of-pups-q4h-df4.pupbin");
        assert!(
            saved_bytes > 128_000_000,
            "Expected ~129.13 MB saved, got {saved_bytes} bytes"
        );

        let full_buf = file.dflash_metal_buf(&ctx.device).unwrap().unwrap();
        let alloc_after_full = ctx.device.currentAllocatedSize();
        let full_metal_alloc = alloc_after_full.saturating_sub(alloc_after_split);
        let full_bytes = full_buf.len();

        let gpu_drafter = DFlashDrafter::from_manifest(&file.manifest, full_buf.clone()).unwrap();
        let ssd_drafter = DFlashDrafter::from_split_ssd(&file.manifest, split_bufs).unwrap();
        assert!(!gpu_drafter.is_ssd_selector());
        assert!(ssd_drafter.is_ssd_selector());
        assert_eq!(gpu_drafter.resident_bytes() - ssd_drafter.resident_bytes(), saved_bytes);

        // 1. Direct kernel-vs-CPU parity test across 20 diverse candidate sets
        let rank = gpu_drafter.selector_rank;
        let vocab = file.manifest.valid_vocab;
        let pso_lattice = ctx.pipeline("dflash_bilinear_lattice").unwrap();
        let cand_ids_buf =
            MtlBuffer::alloc(&ctx.device, DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK * 4).unwrap();
        let cand_logits_buf =
            MtlBuffer::alloc(&ctx.device, DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK * 4).unwrap();
        let h_proj_buf = MtlBuffer::alloc(&ctx.device, DFLASH_NUM_PROPOSALS * rank * 2).unwrap();
        let draft_out_buf = MtlBuffer::alloc(&ctx.device, DFLASH_NUM_PROPOSALS * 4).unwrap();

        let mut ssd_tbl = SsdSelectorTable::open(&pupbin_path, &file.manifest).unwrap();
        let mut seed: u64 = 0xD1A5_F1A5_1234_5678;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        let mut cold_us_total = 0.0f64;
        let mut warm_us_total = 0.0f64;
        let trials = 20usize;

        for t in 0..trials {
            let anchor = if t < 10 {
                (next_u32() as usize % 4096) as u32
            } else {
                (next_u32() as usize % vocab) as u32
            };
            let mut c_ids = vec![0u32; DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK];
            let mut c_logits = vec![0.0f32; DFLASH_NUM_PROPOSALS * DFLASH_SELECTOR_TOPK];
            let mut hp = vec![0u16; DFLASH_NUM_PROPOSALS * rank];
            for s in 0..DFLASH_NUM_PROPOSALS {
                for c in 0..DFLASH_SELECTOR_TOPK {
                    let tok = if t < 10 && c < 12 {
                        (next_u32() as usize % 4096) as u32
                    } else {
                        (next_u32() as usize % vocab) as u32
                    };
                    c_ids[s * DFLASH_SELECTOR_TOPK + c] = tok;
                    let jitter = ((next_u32() & 0xFFFF) as f32) / 65536.0;
                    c_logits[s * DFLASH_SELECTOR_TOPK + c] = 12.0 - (c as f32) * 0.15 + jitter * 0.25;
                }
                for r in 0..rank {
                    let v = (((next_u32() & 0xFFFF) as f32) / 32768.0 - 1.0) * 1.5;
                    hp[s * rank + r] = f32_to_bf16_rne(v);
                }
            }

            cand_ids_buf
                .as_mut_slice::<u32>(c_ids.len())
                .copy_from_slice(&c_ids);
            cand_logits_buf
                .as_mut_slice::<f32>(c_logits.len())
                .copy_from_slice(&c_logits);
            h_proj_buf
                .as_mut_slice::<u16>(hp.len())
                .copy_from_slice(&hp);

            let lat_p = DFlashLatticeParams {
                s: DFLASH_NUM_PROPOSALS as u32,
                k: DFLASH_SELECTOR_TOPK as u32,
                r: rank as u32,
                anchor_id: anchor,
            };
            let cb = ctx.new_aux_command_buffer();
            let enc = MetalContext::new_concurrent_encoder(&cb);
            MetalContext::dispatch_1d(
                &enc,
                pso_lattice,
                &[
                    (cand_ids_buf.raw(), 0),
                    (cand_logits_buf.raw(), 0),
                    (h_proj_buf.raw(), 0),
                    (full_buf.raw(), gpu_drafter.selector_pred_q_off),
                    (full_buf.raw(), gpu_drafter.selector_pred_s_off),
                    (full_buf.raw(), gpu_drafter.selector_succ_q_off),
                    (full_buf.raw(), gpu_drafter.selector_succ_s_off),
                    (draft_out_buf.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&lat_p))],
                (1, 1, 1),
                (512, 1, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none());

            let mut gpu_out = [0u32; DFLASH_NUM_PROPOSALS];
            gpu_out.copy_from_slice(draft_out_buf.as_slice::<u32>(DFLASH_NUM_PROPOSALS));

            ssd_tbl.clear_cache();
            let t0 = std::time::Instant::now();
            let cpu_cold = ssd_tbl
                .lattice_walk_cpu(&c_ids, &c_logits, &hp, anchor)
                .unwrap();
            cold_us_total += t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(cpu_cold, gpu_out, "Cold mismatch on trial {t}");

            let t1 = std::time::Instant::now();
            let cpu_warm = ssd_tbl
                .lattice_walk_cpu(&c_ids, &c_logits, &hp, anchor)
                .unwrap();
            warm_us_total += t1.elapsed().as_secs_f64() * 1e6;
            assert_eq!(cpu_warm, gpu_out, "Warm mismatch on trial {t}");
        }

        // 2. End-to-end propose_block + append_context_hidden + append_and_propose parity
        let shared_buf = file.shared_metal_buf(&ctx.device).unwrap();
        let embed = EmbedTable::open_ssd(&file).unwrap();
        let lm_head_bits = file.manifest.lm_head_bits;
        let lm_s_off = file.tensor("lm_head.s").unwrap().offset as usize;
        let (lm_q_or_ql_off, lm_qh_off) = if lm_head_bits == 6 {
            (
                file.tensor("lm_head.ql").unwrap().offset as usize,
                file.tensor("lm_head.qh").unwrap().offset as usize,
            )
        } else {
            (file.tensor("lm_head.q").unwrap().offset as usize, 0)
        };

        let mut ring_gpu = DFlashRingState::new(&ctx.device).unwrap();
        let mut ring_ssd = DFlashRingState::new(&ctx.device).unwrap();
        let mut sl_gpu = DFlashShortlist::new(&ctx.device, file.manifest.valid_vocab).unwrap();
        let mut sl_ssd = DFlashShortlist::new(&ctx.device, file.manifest.valid_vocab).unwrap();

        // Feed synthetic context hidden taps [4, 10240] bf16 to test head_buf + tail_buf resolution!
        let n_ctx = 4usize;
        let mut taps = vec![0u16; n_ctx * gpu_drafter.fc_in_dim];
        for (i, v) in taps.iter_mut().enumerate() {
            *v = f32_to_bf16_rne(((i as f32) * 0.017).sin() * 0.25);
        }
        let taps_buf = MtlBuffer::from_slice(&ctx.device, &taps).unwrap();

        gpu_drafter
            .append_context_hidden(&ctx, &mut ring_gpu, &taps_buf, n_ctx)
            .unwrap();
        ssd_drafter
            .append_context_hidden(&ctx, &mut ring_ssd, &taps_buf, n_ctx)
            .unwrap();

        for &anchor in &[15u32, 785, 220, 198, 4097] {
            let d_gpu = gpu_drafter
                .propose_block(
                    &ctx,
                    &shared_buf,
                    &embed,
                    lm_head_bits,
                    lm_q_or_ql_off,
                    lm_qh_off,
                    lm_s_off,
                    &mut ring_gpu,
                    &mut sl_gpu,
                    anchor,
                )
                .unwrap();
            let d_ssd = ssd_drafter
                .propose_block(
                    &ctx,
                    &shared_buf,
                    &embed,
                    lm_head_bits,
                    lm_q_or_ql_off,
                    lm_qh_off,
                    lm_s_off,
                    &mut ring_ssd,
                    &mut sl_ssd,
                    anchor,
                )
                .unwrap();
            assert_eq!(d_ssd, d_gpu, "propose_block mismatch for anchor={anchor}");
        }

        // Also verify chained append_and_propose!
        let d_gpu_ap = gpu_drafter
            .append_and_propose(
                &ctx,
                &shared_buf,
                &embed,
                lm_head_bits,
                lm_q_or_ql_off,
                lm_qh_off,
                lm_s_off,
                &mut ring_gpu,
                &mut sl_gpu,
                &taps_buf,
                2,
                785,
            )
            .unwrap();
        let d_ssd_ap = ssd_drafter
            .append_and_propose(
                &ctx,
                &shared_buf,
                &embed,
                lm_head_bits,
                lm_q_or_ql_off,
                lm_qh_off,
                lm_s_off,
                &mut ring_ssd,
                &mut sl_ssd,
                &taps_buf,
                2,
                785,
            )
            .unwrap();
        assert_eq!(d_ssd_ap, d_gpu_ap, "append_and_propose mismatch");

        eprintln!(
            "[DFlash SSD Selector] full_metal={:.2} MB (MTLDevice alloc {:.2} MB), split_metal={:.2} MB (MTLDevice alloc {:.2} MB), saved={:.2} MB, cpu_cache={:.2} MB | cpu_walk cold={:.1} us, warm={:.1} us (avg over {} trials) | cache_stats={:?} | 100% token-exact parity!",
            full_bytes as f64 / 1e6,
            full_metal_alloc as f64 / 1e6,
            ssd_drafter.resident_bytes() as f64 / 1e6,
            split_metal_alloc as f64 / 1e6,
            saved_bytes as f64 / 1e6,
            ssd_drafter.ssd_selector_cache_bytes() as f64 / 1e6,
            cold_us_total / trials as f64,
            warm_us_total / trials as f64,
            trials,
            ssd_drafter.ssd_selector_cache_stats(),
        );
    }

    #[test]
    fn think_gear_4_gear_transitions_and_close_think_burst() {
        // 1. Glimmer profile: 5 -> 8 -> 12 -> 16 verify width ladder + `to=self` / `to=user` split tokens
        let mut g = ThinkGearTracker::with_enabled(ThinkGearProfile::Glimmer, true);
        assert_eq!(g.phase(), ThinkPhase::Unknown);
        assert_eq!(g.max_verify_width(), 16);
        assert_eq!(g.max_draft_k(), 15);

        // Enter thinking via split BPE chunks "to", "=", "self"
        assert!(!g.observe_text("assistant "));
        assert!(!g.observe_text("to"));
        assert!(!g.observe_text("="));
        assert!(!g.observe_text("self<|message|>"));
        assert_eq!(g.phase(), ThinkPhase::Thinking);
        assert_eq!(g.max_verify_width(), 12); // stepped down from 16 -> 12 on enter

        // Low recent acceptance inside thinking downshifts 12 -> 8 -> 5
        g.observe_acceptance(11, 1);
        assert_eq!(g.max_verify_width(), 8);
        assert_eq!(g.max_draft_k(), 7);

        g.observe_acceptance(7, 0);
        assert_eq!(g.max_verify_width(), 5);
        assert_eq!(g.max_draft_k(), 4);

        // Sustained high acceptance inside thinking climbs back up 5 -> 8 -> 12 -> 16
        g.observe_acceptance(4, 4);
        assert_eq!(g.max_verify_width(), 8);
        g.observe_acceptance(7, 7);
        assert_eq!(g.max_verify_width(), 12);
        g.observe_acceptance(11, 11);
        assert_eq!(g.max_verify_width(), 16);

        // Drop back to tightest gear 5 on low acceptance inside <think>
        g.observe_acceptance(15, 0);
        g.observe_acceptance(11, 0);
        assert_eq!(g.max_verify_width(), 5);
        assert_eq!(g.burst_count(), 0);

        // Transition to `to=user` immediately bursts to full width 16 (k = 15)!
        assert!(!g.observe_text("<|eom|><|start|>assistant to"));
        assert!(g.observe_text("=user<|message|>"));
        assert_eq!(g.phase(), ThinkPhase::Answer);
        assert_eq!(g.max_verify_width(), 16);
        assert_eq!(g.max_draft_k(), 15);
        assert!(g.is_bursting());
        assert_eq!(g.burst_count(), 1);

        // Subsequent non-marker text must NOT re-trigger a second burst
        assert!(!g.observe_text("Here is the final answer."));
        assert_eq!(g.burst_count(), 1);

        // High acceptance after burst keeps full width 16
        for _ in 0..6 {
            g.observe_acceptance(15, 12);
        }
        assert!(!g.is_bursting());
        assert_eq!(g.max_verify_width(), 16);
        assert_eq!(g.max_draft_k(), 15);

        // 2. Pups profile + DFlashAdaptiveController integration via `<think>` / `</think>` IDs
        let mut ctrl = DFlashAdaptiveController::new();
        ctrl.think_gear_mut().set_enabled(true);
        assert_eq!(ctrl.choose_k_draft(7), 7);

        // Enter `<think>` (Qwen4 token ID 248_068)
        assert!(!ctrl.observe_token_ids(&[QWEN4_THINK_OPEN_ID]));
        assert_eq!(ctrl.think_gear().phase(), ThinkPhase::Thinking);
        assert_eq!(ctrl.think_gear().max_verify_width(), 6);

        // Low acceptance tightens verify width to L=4 (k=3) and even engages bypass after 2x 0-acc
        ctrl.observe_spec_outcome(5, 1);
        assert_eq!(ctrl.think_gear().max_verify_width(), 5);
        ctrl.observe_spec_outcome(4, 0);
        assert_eq!(ctrl.think_gear().max_verify_width(), 4);
        assert_eq!(ctrl.choose_k_draft(7), 3);

        ctrl.observe_spec_outcome(3, 0);
        assert!(ctrl.is_bypassed());
        assert_eq!(ctrl.choose_k_draft(7), 0);

        // `</think>` (Qwen4 token ID 248_069) clears bypass and immediately bursts to full L=8 (k=7)!
        assert!(ctrl.observe_token_ids(&[QWEN4_THINK_CLOSE_ID]));
        assert_eq!(ctrl.think_gear().phase(), ThinkPhase::Answer);
        assert!(!ctrl.is_bypassed());
        assert!(ctrl.think_gear().is_bursting());
        assert_eq!(ctrl.think_gear().max_verify_width(), 8);
        assert_eq!(ctrl.choose_k_draft(7), 7);

        // 3. Opt-out (`PEWTER_THINK_GEAR=0` -> enabled=false) always returns full width
        let mut off = ThinkGearTracker::with_enabled(ThinkGearProfile::Glimmer, false);
        off.observe_text("<think>");
        off.observe_acceptance(15, 0);
        off.observe_acceptance(15, 0);
        assert_eq!(off.max_verify_width(), 16);
        assert_eq!(off.max_draft_k(), 15);
        assert!(!off.is_bursting());

        // 4. Empty `<think></think>` prompt ends in Answer phase (full width)
        let mut empty_think = ThinkGearTracker::with_enabled(ThinkGearProfile::Pups, true);
        assert!(empty_think.observe_text("<|im_start|>assistant\n<think></think>"));
        assert_eq!(empty_think.phase(), ThinkPhase::Answer);
        assert_eq!(empty_think.max_verify_width(), 8);
    }

    #[test]
    fn pups_round_cost_table_winsorized_outlier_immunity() {
        let mut tbl = PupsRoundCostTable::new();
        assert_eq!(tbl.median_ms(1), None);
        assert_eq!(tbl.sample_count(1), 0);

        // Invalid samples (0, negative, NaN, Inf, out-of-range width) must be rejected cleanly.
        assert!(!tbl.record_round(0, 1, 20.0, 512));
        assert!(!tbl.record_round(PUPS_COST_MAX_WIDTH + 1, 1, 20.0, 512));
        assert!(!tbl.record_round(1, 1, 0.0, 512));
        assert!(!tbl.record_round(1, 1, -5.0, 512));
        assert!(!tbl.record_round(1, 1, f64::NAN, 512));
        assert!(!tbl.record_round(1, 1, f64::INFINITY, 512));
        assert_eq!(tbl.sample_count(1), 0);

        // 5-sample window with a massive 1000x high outlier and an impossibly tiny low outlier:
        // sorted = [0.05, 21.0, 22.0, 23.0, 25000.0] -> winsorized = [21.0, 21.0, 22.0, 23.0, 23.0] -> median = 22.0
        for &ms in &[22.0, 25_000.0, 21.0, 0.05, 23.0] {
            assert!(tbl.record_round(1, 1, ms, 1024));
        }
        assert_eq!(tbl.sample_count(1), 5);
        assert!((tbl.median_ms(1).unwrap() - 22.0).abs() < 1e-9);

        // Even 2 simultaneous high spikes in a 5-sample window cannot shift median past normal samples:
        // [20.0, 21.0, 21.5, 9000.0, 12000.0] -> median = 21.5
        for &ms in &[20.0, 9000.0, 21.0, 12000.0, 21.5] {
            assert!(tbl.record_round(4, 3, ms, 1024));
        }
        assert_eq!(tbl.sample_count(4), 5);
        assert!((tbl.median_ms(4).unwrap() - 21.5).abs() < 1e-9);

        // Ring buffer rolls over smoothly when > 5 samples arrive:
        // overwrite all 5 slots of width 1 with ~30.0 ms
        for &ms in &[29.0, 30.0, 31.0, 30.5, 29.5] {
            assert!(tbl.record_round(1, 1, ms, 1024));
        }
        assert_eq!(tbl.sample_count(1), 5);
        assert!((tbl.median_ms(1).unwrap() - 30.0).abs() < 1e-9);
    }

    #[test]
    fn pups_round_cost_table_epoch_moved_isolation() {
        let mut tbl = PupsRoundCostTable::new();
        // Establish clean serial baseline (20.0 ms -> 50.0 tok/s)
        for _ in 0..5 {
            assert!(tbl.record_round(1, 1, 20.0, 40_000));
        }
        assert!((tbl.median_ms(1).unwrap() - 20.0).abs() < 1e-9);

        // Arm epoch_moved right after prefill/eviction
        tbl.mark_epoch_moved();
        assert!(tbl.is_epoch_moved());
        assert_eq!(tbl.dropped_epoch_samples(), 0);

        // Next timing observation is a giant async prefill tail (5000 ms, 1 token) -> MUST be dropped!
        assert!(!tbl.record_round(8, 1, 5000.0, 40_000));
        assert!(!tbl.is_epoch_moved());
        assert_eq!(tbl.dropped_epoch_samples(), 1);
        assert_eq!(tbl.sample_count(8), 0);
        assert_eq!(tbl.median_ms(8), None);
        assert_eq!(tbl.trailing_serial_streak(), 0);
        assert!(!tbl.is_serial_cutoff_active());

        // Subsequent steady-state observation is recorded normally
        assert!(tbl.record_round(8, 5, 30.0, 40_000));
        assert_eq!(tbl.sample_count(8), 1);
        assert!((tbl.median_ms(8).unwrap() - 30.0).abs() < 1e-9);

        // Also verify controller wrapper delegates mark_epoch_moved() cleanly
        let mut ctrl = DFlashAdaptiveController::new();
        ctrl.mark_epoch_moved();
        assert!(ctrl.round_cost().is_epoch_moved());
        assert!(!ctrl.record_round_cost(7, 1, 9999.0, 40_000));
        assert_eq!(ctrl.round_cost().dropped_epoch_samples(), 1);
        assert!(ctrl.record_round_cost(7, 5, 28.0, 40_000));
        assert!((ctrl.effective_step_ms(7) - 28.0).abs() < 1e-9);
    }

    #[test]
    fn pups_round_cost_table_adaptive_serial_cutoff_and_kv_bucket_reprobe() {
        assert_eq!(pups_kv_bucket(0), 0);
        assert_eq!(pups_kv_bucket(4095), 0);
        assert_eq!(pups_kv_bucket(4096), 1);
        assert_eq!(pups_kv_bucket(32_767), 3);
        assert_eq!(pups_kv_bucket(32_768), 4);
        assert_eq!(pups_kv_bucket(65_535), 4);
        assert_eq!(pups_kv_bucket(65_536), 5);
        assert_eq!(pups_kv_bucket(131_072), 6);

        let mut ctrl = DFlashAdaptiveController::new();
        // Establish serial baseline: 20.0 ms/tok -> 50.0 tok/s
        for _ in 0..3 {
            assert!(ctrl.record_round_cost(0, 1, 20.0, 16_000));
        }

        // 1. Below kv_len = 32768, slow speculative rounds must NOT trigger serial cutoff
        for _ in 0..5 {
            // 1 token in 40 ms -> 25 tok/s (50% slower than serial), but kv_len < 32768
            assert!(ctrl.record_round_cost(7, 1, 40.0, 32_767));
        }
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert!(ctrl.choose_k_draft(7) > 0);

        // 2. At kv_len >= 32768, trailing by < 5% (48.0 tok/s vs 50.0 tok/s = -4%) does NOT trip cutoff
        for _ in 0..4 {
            // 2 tokens in 41.666 ms -> 48.0 tok/s (> 50 * 0.95 = 47.5 tok/s)
            assert!(ctrl.record_round_cost(5, 2, 41.666, 32_768));
        }
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().trailing_serial_streak(), 0);

        // 3. Two trailing rounds (>= 5% slower: 2 tokens in 44 ms = 45.45 tok/s <= 47.5) followed by
        //    a fast round resets the streak without falling back to serial
        assert!(ctrl.record_round_cost(5, 2, 44.0, 33_000));
        assert!(ctrl.record_round_cost(5, 2, 44.0, 33_010));
        assert_eq!(ctrl.round_cost().trailing_serial_streak(), 2);
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert!(ctrl.record_round_cost(5, 4, 30.0, 33_020)); // 133 tok/s -> resets streak
        assert_eq!(ctrl.round_cost().trailing_serial_streak(), 0);

        // 4. Three consecutive rounds trailing serial by >= 5% at kv_len >= 32768 -> serial fallback!
        assert!(ctrl.record_round_cost(5, 2, 44.0, 34_000));
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert!(ctrl.record_round_cost(5, 2, 44.0, 34_010));
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert!(ctrl.record_round_cost(5, 2, 44.0, 34_020));
        assert!(ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.choose_k_draft(7), 0);
        assert_eq!(ctrl.choose_k_draft_with_probs(&[0.95; 7], 7), 0);

        // Staying inside bucket 4 (32768..65535) keeps serial cutoff engaged
        assert!(!ctrl.observe_kv_len(65_535));
        assert!(ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.choose_k_draft(7), 0);

        // 5. Transitioning to bucket 5 (kv_len >= 65536) automatically triggers re-probe!
        assert!(ctrl.observe_kv_len(65_536));
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().reprobe_count(), 1);
        assert!(ctrl.choose_k_draft(7) > 0);

        // 6. Trigger cutoff again in bucket 5, then shrink KV below 32768 (eviction) -> clears cutoff
        for _ in 0..3 {
            assert!(ctrl.record_round_cost(5, 2, 45.0, 70_000));
        }
        assert!(ctrl.round_cost().is_serial_cutoff_active());
        assert!(ctrl.observe_kv_len(16_384));
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
    }

    #[test]
    fn moe_roofline_cost_formula_monotonic_k_selection_and_env_toggle() {
        // 1. Env parser handles ON/OFF cleanly (default ON, =0 reverts)
        for v in ["1", "true", "TRUE", "on", "yes", ""] {
            assert!(parse_pups_roofline_cost_env(v), "expected true for {v:?}");
        }
        for v in ["0", "false", "FALSE", "off", "no", " Off "] {
            assert!(!parse_pups_roofline_cost_env(v), "expected false for {v:?}");
        }

        // 2. Verify exact roofline formula: cost(M) = fixed + coeff * E * (1 - ((E - K)/E)^M) + tile_jump(M)
        let mut ctrl = DFlashAdaptiveController::with_config(DFlashAdaptiveConfig {
            roofline_cost_enabled: true,
            ..DFlashAdaptiveConfig::default()
        });
        assert!(ctrl.is_roofline_cost_enabled());

        let e_tot = DEFAULT_MOE_TOTAL_EXPERTS as f64;
        let k_top = DEFAULT_MOE_TOP_K as f64;
        let p_miss = (e_tot - k_top) / e_tot;
        for m in 1..=8usize {
            let fixed = 22.0 + if m > 1 { 3.0 } else { 0.0 };
            let e_unique = e_tot * (1.0 - p_miss.powi(m as i32));
            let tile_jump = if m > 4 { DEFAULT_ROOFLINE_TILE_JUMP_MS } else { 0.0 };
            let expected = fixed + DEFAULT_ROOFLINE_EXPERT_MS * e_unique + tile_jump;
            let got = ctrl.roofline_verify_cost(m, 0.55);
            assert!(
                (got - expected).abs() < 1e-9,
                "M={m}: got {got}, expected {expected}"
            );
        }
        // Verify discrete tile_jump between M=4 and M=5
        assert_eq!(ctrl.roofline_tile_jump_ms(4), 0.0);
        assert!((ctrl.roofline_tile_jump_ms(5) - DEFAULT_ROOFLINE_TILE_JUMP_MS).abs() < 1e-9);
        let step_3_to_4 = ctrl.roofline_verify_cost(4, 0.55) - ctrl.roofline_verify_cost(3, 0.55);
        let step_4_to_5 = ctrl.roofline_verify_cost(5, 0.55) - ctrl.roofline_verify_cost(4, 0.55);
        assert!(
            step_4_to_5 > step_3_to_4,
            "Tile boundary M=4->5 must show discrete jump: {step_4_to_5} <= {step_3_to_4}"
        );

        // 3. Monotonic roofline k selection across acceptance alpha in [0.05, 0.95]
        let alphas = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.72, 0.85, 0.95];
        let mut prev_k = 0usize;
        for &a in &alphas {
            ctrl.set_acceptance_alpha(a);
            let k = ctrl.choose_k_draft(7);
            assert!(
                k >= prev_k,
                "Non-monotonic roofline k selection: alpha={a} chose k={k} < prev_k={prev_k}"
            );
            prev_k = k;
        }
        ctrl.set_acceptance_alpha(0.08);
        assert_eq!(ctrl.choose_k_draft(7), 0, "Very low alpha should select k=0");
        ctrl.set_acceptance_alpha(0.90);
        assert_eq!(ctrl.choose_k_draft(7), 7, "High alpha should select full k=7");

        // 4. Clean paired A/B revert when PUPS_ROOFLINE_COST=0 (roofline_cost_enabled = false)
        ctrl.set_roofline_cost_enabled(false);
        assert!(!ctrl.is_roofline_cost_enabled());
        // Resident mode legacy tiered behavior (ema_acc = 4.5 -> cap=7 even at alpha=0.08)
        assert_eq!(ctrl.choose_k_draft(7), 7);
        // Legacy raw_predicted_step_ms uses linear per_token_gpu_ms (22 + 2.5*3 + 3 = 32.5)
        assert!((ctrl.raw_predicted_step_ms(3, 0.55) - 32.5).abs() < 1e-9);
    }

    #[test]
    fn pup_draft_tree_ancestors_conv_sel_and_ple_sel() {
        // 10-node branching tree:
        //   0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6  (spine)
        //   0 -> 7                           (rescue at depth 1)
        //   1 -> 8                           (rescue at depth 2)
        //   3 -> 9                           (rescue at depth 4)
        let tokens = [100, 101, 102, 103, 104, 105, 106, 201, 202, 204];
        let parents = [-1, 0, 1, 2, 3, 4, 5, 0, 1, 3];
        let tree = PupDraftTree::from_nodes(&tokens, &parents).expect("valid tree");

        assert_eq!(tree.len, 10);
        assert_eq!(&tree.depth[..10], &[0, 1, 2, 3, 4, 5, 6, 1, 2, 4]);

        // Ancestor masks (bit j set iff j is ancestor-or-self of i)
        assert_eq!(tree.anc_mask[0], 0b00_0000_0001);
        assert_eq!(tree.anc_mask[1], 0b00_0000_0011);
        assert_eq!(tree.anc_mask[3], 0b00_0000_1111);
        assert_eq!(tree.anc_mask[6], 0b00_0111_1111);
        assert_eq!(tree.anc_mask[7], (1 << 0) | (1 << 7));
        assert_eq!(tree.anc_mask[8], (1 << 0) | (1 << 1) | (1 << 8));
        assert_eq!(tree.anc_mask[9], (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 9));

        // GDN conv_sel = [1-back, 2-back, 3-back]
        assert_eq!(tree.conv_sel[0], [-1, -2, -3]);
        assert_eq!(tree.conv_sel[1], [0, -1, -2]);
        assert_eq!(tree.conv_sel[2], [1, 0, -1]);
        assert_eq!(tree.conv_sel[3], [2, 1, 0]);
        assert_eq!(tree.conv_sel[7], [0, -1, -2]); // rescue child of root 0
        assert_eq!(tree.conv_sel[8], [1, 0, -1]);  // rescue child of node 1
        assert_eq!(tree.conv_sel[9], [3, 2, 1]);   // rescue child of node 3

        // PLE dilated conv_sel = [9-back, 6-back, 3-back]
        assert_eq!(tree.ple_sel[0], [-9, -6, -3]);
        assert_eq!(tree.ple_sel[3], [-6, -3, 0]);
        assert_eq!(tree.ple_sel[6], [-3, 0, 3]);
        assert_eq!(tree.ple_sel[9], [-5, -2, 1]); // path [0,1,2,3,9]: 3-back=1, 6-back=-2, 9-back=-5

        // Conv commit selectors for a rescue path [0, 1, 2, 3, 9] and short path [0, 7]
        assert_eq!(tree.gdn_conv_commit_sel(&[0, 1, 2, 3, 9]), [2, 3, 9]);
        assert_eq!(tree.gdn_conv_commit_sel(&[0, 7]), [-1, 0, 7]);
        assert_eq!(tree.gdn_conv_commit_sel(&[0]), [-2, -1, 0]);
        assert_eq!(
            tree.ple_conv_commit_sel(&[0, 7]),
            [-7, -6, -5, -4, -3, -2, -1, 0, 7]
        );

        // Validation rejects non-topological parent or bad lengths
        assert!(PupDraftTree::from_nodes(&[1], &[-1]).is_err());
        assert!(PupDraftTree::from_nodes(&[1, 2], &[0, 0]).is_err());
        assert!(PupDraftTree::from_nodes(&[1, 2, 3], &[-1, 2, 0]).is_err());
    }

    #[test]
    fn pup_draft_tree_spine_first_builder_and_lossless_greedy_walk() {
        // Spine tokens from DFlash-2 lattice walk
        let anchor = 10u32;
        let spine = [20u32, 30, 40, 50, 60, 70, 80];

        // Construct shortlist top-16 candidates where slot 0 and slot 2 have strong runner-ups
        let mut cand_ids = [[0u32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[-10.0f32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..DFLASH_NUM_PROPOSALS {
            cand_ids[s][0] = spine[s];
            cand_logits[s][0] = 4.0;
            cand_ids[s][1] = 1000 + s as u32;
            cand_logits[s][1] = 1.0; // low runner-up by default
            for j in 2..DFLASH_SELECTOR_TOPK {
                cand_ids[s][j] = 2000 + (s * 16 + j) as u32;
                cand_logits[s][j] = -5.0;
            }
        }
        // Make slot 0 (child of root 0) have a very close runner-up 500, and slot 2 (child of node 2)
        // have a strong runner-up 502!
        cand_ids[0][1] = 500;
        cand_logits[0][1] = 3.8;
        cand_ids[2][1] = 502;
        cand_logits[2][1] = 3.6;

        let tree = PupDraftTree::build_spine_first(anchor, &spine, &cand_ids, &cand_logits, 10, 248_077);
        assert_eq!(tree.len, 10);
        // Nodes 0..=7 must be the full spine
        assert_eq!(tree.tokens[0], anchor);
        assert_eq!(&tree.tokens[1..8], &spine);
        assert_eq!(&tree.parent[0..8], &[-1, 0, 1, 2, 3, 4, 5, 6]);
        // Nodes 8 and 9 must be the two high-value rescues: 500 under parent 0, and 502 under parent 2!
        assert_eq!(tree.tokens[8], 500);
        assert_eq!(tree.parent[8], 0);
        assert_eq!(tree.tokens[9], 502);
        assert_eq!(tree.parent[9], 2);

        // Case 1: Full spine accept (all 7 spine tokens match + bonus 999)
        let mut target_preds = [999u32; 10];
        for s in 0..7 {
            target_preds[s] = spine[s];
        }
        let out_full = verify_tree_greedy(&tree, &target_preds);
        assert_eq!(out_full.accepted_path, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(out_full.emitted_tokens, vec![20, 30, 40, 50, 60, 70, 80, 999]);
        assert_eq!(out_full.bonus_token, 999);
        assert_eq!(out_full.n_accepted, 7);
        assert!(!out_full.took_rescue_branch);

        // Case 2: Rescue branch pivot at depth 2 (node 2 rejects spine 40, picks rescue 502 = node 9,
        //         and node 9 predicts bonus 777!)
        let mut target_rescue = [888u32; 10];
        target_rescue[0] = 20;  // matches spine node 1
        target_rescue[1] = 30;  // matches spine node 2
        target_rescue[2] = 502; // misses spine node 3 (40), hits rescue node 9 (502)!
        target_rescue[9] = 777; // bonus token predicted after node 9
        let out_rescue = verify_tree_greedy(&tree, &target_rescue);
        assert_eq!(out_rescue.accepted_path, vec![0, 1, 2, 9]);
        assert_eq!(out_rescue.emitted_tokens, vec![20, 30, 502, 777]);
        assert_eq!(out_rescue.bonus_token, 777);
        assert_eq!(out_rescue.n_accepted, 3);
        assert!(out_rescue.took_rescue_branch);

        // Case 3: Immediate root reject (root predicts 42, neither 20 nor 500)
        let mut target_rej = [888u32; 10];
        target_rej[0] = 42;
        let out_rej = verify_tree_greedy(&tree, &target_rej);
        assert_eq!(out_rej.accepted_path, vec![0]);
        assert_eq!(out_rej.emitted_tokens, vec![42]);
        assert_eq!(out_rej.bonus_token, 42);
        assert_eq!(out_rej.n_accepted, 0);
        assert!(!out_rej.took_rescue_branch);

        // Env toggle helpers
        assert!(!parse_pups_tree_gdn_env("0"));
        assert!(!parse_pups_tree_gdn_env("false"));
        assert!(parse_pups_tree_gdn_env("1"));
        assert!(parse_pups_tree_gdn_env("true"));
    }

    #[test]
    fn vocab_prefix_guard_two_of_32_oov_delimiter_skip_and_auto_recovery() {
        // Env parsing: 0/false/off disables, valid integers parse cleanly.
        assert_eq!(parse_draft_prefix_rows_env("0"), Some(0));
        assert_eq!(parse_draft_prefix_rows_env("false"), Some(0));
        assert_eq!(parse_draft_prefix_rows_env("off"), Some(0));
        assert_eq!(parse_draft_prefix_rows_env("98304"), Some(98_304));
        assert_eq!(parse_draft_prefix_rows_env("65536"), Some(65_536));
        assert_eq!(parse_draft_prefix_rows_env("not_a_num"), None);

        let full_vocab = 248_320usize;
        let prefix = DEFAULT_DRAFT_PREFIX_ROWS; // 98_304

        // Disabled mode (`prefix_rows == 0`) always scores full vocab.
        let mut disabled = VocabPrefixGuard::new(full_vocab, 0);
        assert!(!disabled.is_prefix_active());
        assert_eq!(disabled.effective_rows(), full_vocab);
        disabled.observe_tokens(&[10, 20, 30]);
        assert_eq!(disabled.effective_rows(), full_vocab);

        // Enabled mode starts active at 98,304 rows.
        let mut g = VocabPrefixGuard::new(full_vocab, prefix);
        assert!(g.is_prefix_active());
        assert_eq!(g.effective_rows(), prefix);
        assert_eq!(g.oov_count(), 0);

        // Built-in special/chat/think delimiters (>= 248_044) & caller delimiters MUST be skipped!
        for _ in 0..10 {
            g.observe_token(QWEN4_THINK_OPEN_ID);
            g.observe_token(QWEN4_THINK_CLOSE_ID);
            g.observe_token(DFLASH_MASK_TOKEN_ID);
            g.observe_token(248_044);
            g.observe_token_checked(150_000, true); // explicit delimiter skip
        }
        assert_eq!(g.window_len(), 0, "delimiters must not advance the 32-token OOV window");
        assert_eq!(g.oov_count(), 0);
        assert!(g.is_prefix_active());
        assert_eq!(g.effective_rows(), prefix);

        // 1 OOV token out of 32 keeps prefix active (< 2 threshold).
        g.observe_token(120_000);
        assert_eq!(g.oov_count(), 1);
        assert!(g.is_prefix_active());
        assert_eq!(g.effective_rows(), prefix);

        // Feed 30 in-vocab tokens: still 1 OOV in 31-token window -> active.
        for i in 0..30u32 {
            g.observe_token(100 + i);
        }
        assert_eq!(g.window_len(), 31);
        assert_eq!(g.oov_count(), 1);
        assert!(g.is_prefix_active());

        // 2nd OOV token at position 32 triggers automatic fallback to full 248,320 vocab!
        g.observe_token(180_000);
        assert_eq!(g.window_len(), 32);
        assert_eq!(g.oov_count(), 2);
        assert!(!g.is_prefix_active());
        assert_eq!(g.effective_rows(), full_vocab);

        // 1 more in-vocab token evicts the 1st OOV (from slot 0) -> oov_count drops to 1 -> auto-recovers!
        g.observe_token(42);
        assert_eq!(g.oov_count(), 1);
        assert!(g.is_prefix_active());
        assert_eq!(g.effective_rows(), prefix);

        // Feed 31 more in-vocab tokens -> evicts 2nd OOV -> oov_count == 0.
        for i in 0..31u32 {
            g.observe_token(500 + i);
        }
        assert_eq!(g.oov_count(), 0);
        assert!(g.is_prefix_active());

        // Reset clears window cleanly.
        g.observe_tokens(&[110_000, 120_000]);
        assert!(!g.is_prefix_active());
        g.reset();
        assert_eq!(g.oov_count(), 0);
        assert_eq!(g.window_len(), 0);
        assert!(g.is_prefix_active());
    }

    #[test]
    fn greedy_tree_rng_zero_temp_never_produces_nan_or_noise() {
        let bad_temps = [0.0f32, -0.0, -1.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
        let edge_u = [0.0f64, 1.0, -0.0, -1.0, 2.0, 0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

        for &temp in &bad_temps {
            for &u in &edge_u {
                let noise = gumbel_noise_for_temperature(u, temp);
                assert_eq!(noise, 0.0, "temp={temp} u={u} produced non-zero noise {noise}");
                assert!(!noise.is_nan());

                let score = apply_temperature_gumbel_score(3.25f32, u, temp);
                assert_eq!(score.to_bits(), 3.25f32.to_bits());
            }
        }

        // Positive finite temperature with boundary u in {0.0, 1.0} must remain finite (no inf/NaN).
        for &u in &edge_u {
            let noise = gumbel_noise_for_temperature(u, 0.7);
            assert!(noise.is_finite(), "temp=0.7 u={u} produced non-finite noise {noise}");
            let score = apply_temperature_gumbel_score(2.5f32, u, 0.7);
            assert!(score.is_finite(), "temp=0.7 u={u} produced non-finite score {score}");
        }

        // Spine-first tree builder remains safe even when candidate logits contain NaN / +/-inf.
        let spine = [10u32, 20, 30, 40, 50, 60, 70];
        let mut cand_ids = [[0u32; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[f32::NAN; DFLASH_SELECTOR_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..DFLASH_NUM_PROPOSALS {
            cand_ids[s][0] = spine[s];
            cand_logits[s][0] = f32::INFINITY;
            cand_ids[s][1] = 100 + s as u32;
            cand_logits[s][1] = f32::NEG_INFINITY;
        }
        let tree = PupDraftTree::build_spine_first(1, &spine, &cand_ids, &cand_logits, 10, 248_077);
        assert!(tree.len >= 8);
        assert_eq!(tree.tokens[0], 1);
        assert_eq!(&tree.tokens[1..8], &spine);
    }

    #[test]
    fn pups_round_cost_table_bounded_exponential_reprobe_and_immediate_win_recovery() {
        let mut ctrl = DFlashAdaptiveController::new();
        ctrl.round_cost_mut().set_serial_cutoff_min_kv_len(0);

        // Establish resident serial baseline: 20.0 ms/tok -> 50.0 tok/s
        for _ in 0..5 {
            assert!(ctrl.record_round_cost(0, 1, 20.0, 2048));
        }
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().next_reprobe_interval(), 64);

        // 3 consecutive slow wide-verify `V(8)` (draft_k = 7) rounds lock into serial `T=1`.
        for _ in 0..3 {
            assert!(ctrl.record_round_cost(7, 1, 35.0, 2048));
        }
        assert!(ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.choose_k_draft(7), 0);

        // Run 63 serial rounds: still locked in serial `T=1`.
        for _ in 0..63 {
            assert!(ctrl.record_round_cost(0, 1, 20.0, 2048));
        }
        assert!(ctrl.round_cost().is_serial_cutoff_active());

        // 64th serial round triggers bounded re-probe at narrower `V(4)` (draft_k = 3),
        // preventing wide `V(8)` slowdown from suppressing narrower `V(4)`/`V(2)` probes!
        assert!(ctrl.record_round_cost(0, 1, 20.0, 2048));
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().reprobe_pending_width(), Some(4));
        assert_eq!(ctrl.choose_k_draft(7), 3);

        // Suppose `V(4)` re-probe still loses -> backoff escalates `64 -> 128`!
        assert!(ctrl.record_round_cost(3, 1, 30.0, 2048));
        assert!(ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().next_reprobe_interval(), 128);

        // 128 serial rounds -> triggers narrower `V(2)` probe!
        for _ in 0..128 {
            assert!(ctrl.record_round_cost(0, 1, 20.0, 2048));
        }
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().reprobe_pending_width(), Some(2));
        assert_eq!(ctrl.choose_k_draft(7), 1);

        // Failed `V(2)` -> escalates `128 -> 256`, then `256 -> 512` (bounded at 512!).
        assert!(ctrl.record_round_cost(1, 1, 30.0, 2048));
        assert_eq!(ctrl.round_cost().next_reprobe_interval(), 256);
        for _ in 0..256 {
            assert!(ctrl.record_round_cost(0, 1, 20.0, 2048));
        }
        assert!(ctrl.record_round_cost(1, 1, 30.0, 2048));
        assert_eq!(ctrl.round_cost().next_reprobe_interval(), 512);

        // 512 serial rounds -> triggers re-probe; now thermal spike is gone and re-probe wins
        // by >5% (`2` tokens in `25 ms` = `80 tok/s` vs `50 tok/s` serial = `+60%`) -> IMMEDIATE recovery!
        for _ in 0..512 {
            assert!(ctrl.record_round_cost(0, 1, 20.0, 2048));
        }
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert!(ctrl.record_round_cost(1, 2, 25.0, 2048));
        assert!(!ctrl.round_cost().is_serial_cutoff_active());
        assert_eq!(ctrl.round_cost().next_reprobe_interval(), 64);
        assert_eq!(ctrl.round_cost().bounded_reprobe_recoveries(), 1);
    }

    #[test]
    fn prune_draft_len_by_block_gain_deterministic_reach_math() {
        assert!(parse_block_gain_prune_env(None));
        assert!(parse_block_gain_prune_env(Some("1")));
        assert!(!parse_block_gain_prune_env(Some("0")));
        assert!(!parse_block_gain_prune_env(Some("false")));

        let plain_ms = 20.0f32;
        let head_ms = 3.0f32;
        let deltas = [1.5f32, 3.0, 4.5, 6.5, 8.5, 10.5, 12.5];

        // 1. High confidence across all 7 slots -> keeps full k = 7!
        let high_probs = [0.96f32; 7];
        assert_eq!(
            prune_draft_len_by_block_gain(&high_probs, plain_ms, &deltas, head_ms),
            7
        );

        // 2. Sharp drop after slot 3 (`p = [0.95, 0.95, 0.95, 0.05, ...]`) -> prunes cleanly to k = 3!
        let drop_probs = [0.95f32, 0.95, 0.95, 0.05, 0.05, 0.05, 0.05];
        assert_eq!(
            prune_draft_len_by_block_gain(&drop_probs, plain_ms, &deltas, head_ms),
            3
        );

        // 3. Very low confidence (`p = [0.10; 7]`): `0.10 * 20 - 1.5 - 3.0 = -2.5 < 0` -> prunes to 0 (serial)!
        let low_probs = [0.10f32; 7];
        assert_eq!(
            prune_draft_len_by_block_gain(&low_probs, plain_ms, &deltas, head_ms),
            0
        );

        // 4. Degenerate / invalid inputs return 0 safely.
        assert_eq!(prune_draft_len_by_block_gain(&[], plain_ms, &deltas, head_ms), 0);
        assert_eq!(prune_draft_len_by_block_gain(&high_probs, 0.0, &deltas, head_ms), 0);
        assert_eq!(
            prune_draft_len_by_block_gain(&high_probs, f32::NAN, &deltas, head_ms),
            0
        );
    }

    #[test]
    fn prompt_index_exact_parity_across_pushes_truncations_and_8k_history() {
        use crate::prompt_lookup::{
            PromptLookupConfig, propose_prompt_lookup_long, propose_prompt_lookup_with_config,
        };

        // 1. Env parser checks (all default ON; 0/false/no/off disable).
        assert!(parse_prompt_index_env_str(None));
        assert!(parse_prompt_index_env_str(Some("1")));
        assert!(!parse_prompt_index_env_str(Some("0")));
        assert!(!parse_prompt_index_env_str(Some("false")));
        assert!(parse_copy_line_norm_env_str(None));
        assert!(!parse_copy_line_norm_env_str(Some("0")));
        assert!(parse_wide_context_copy_env_str(None));
        assert!(!parse_wide_context_copy_env_str(Some("off")));

        // 2. Deterministic pseudo-random 8K token history with planted verbatim repeats,
        //    verifying exact parity against brute-force scan across pushes, truncations & resets!
        let mut lcg = 0xD1A5_F1A5_1234_5678u64;
        let mut next_tok = |vocab: u32| -> u32 {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((lcg >> 33) as u32) % vocab
        };

        let mut idx = PromptIndex::new();
        let mut hist: Vec<u32> = Vec::with_capacity(8192);
        // Vocabulary of 2048 gives ~4 occurrences per token across 8K (well within 64 probes).
        for _ in 0..8192 {
            let t = next_tok(2048);
            hist.push(t);
            idx.push(t);
        }

        // Plant several distinct verbatim code motifs at different depths in the 8K history.
        let motif_a: Vec<u32> = (10_000..10_040).collect();
        let motif_b: Vec<u32> = (20_000..20_032).collect();
        hist.splice(500..540, motif_a.iter().copied());
        hist.splice(4200..4232, motif_b.iter().copied());
        idx.reset();
        idx.push_slice(&hist);
        assert_eq!(idx.len(), hist.len());

        let cfg = PromptLookupConfig::default();

        // Append prefix of motif_a and check exact match vs brute-force!
        let prefix_a = &motif_a[..4];
        hist.extend_from_slice(prefix_a);
        idx.push_slice(prefix_a);
        let cur_a = motif_a[4];
        assert_eq!(
            idx.propose_fixed_indexed(cur_a, 7, cfg),
            propose_prompt_lookup_with_config(&hist, cur_a, 7, cfg)
        );
        assert_eq!(
            idx.propose_long_indexed(cur_a, 31, cfg),
            propose_prompt_lookup_long(&hist, cur_a, 31, cfg)
        );
        assert_eq!(
            idx.propose_long_indexed(cur_a, 31, cfg).as_deref(),
            Some(&motif_a[5..36])
        );

        // Test `propose_tail` (when cur_tok is already pushed at end of index).
        idx.push(cur_a);
        assert_eq!(
            idx.propose_tail_with_config(31, cfg).as_deref(),
            Some(&motif_a[5..36])
        );
        idx.truncate(hist.len());

        // Push 120 more tokens (including a newer occurrence of motif_b prefix), verify parity,
        // then truncate back and verify the older occurrence is recovered identically!
        let snap_len = hist.len();
        let mut extra = Vec::new();
        extra.extend_from_slice(&motif_b[..12]);
        for _ in 0..80 {
            extra.push(next_tok(2048));
        }
        extra.extend_from_slice(&motif_b[..4]);
        hist.extend_from_slice(&extra);
        idx.push_slice(&extra);

        let cur_b = motif_b[4];
        assert_eq!(
            idx.propose_fixed_indexed(cur_b, 7, cfg),
            propose_prompt_lookup_with_config(&hist, cur_b, 7, cfg)
        );
        assert_eq!(
            idx.propose_long_indexed(cur_b, 20, cfg),
            propose_prompt_lookup_long(&hist, cur_b, 20, cfg)
        );

        // Truncate back to `snap_len`, then append `&motif_b[..4]` -> must match original 4200 copy!
        hist.truncate(snap_len);
        idx.truncate(snap_len);
        assert_eq!(idx.tokens(), hist.as_slice());

        hist.extend_from_slice(&motif_b[..4]);
        idx.push_slice(&motif_b[..4]);
        assert_eq!(
            idx.propose_fixed_indexed(cur_b, 7, cfg),
            propose_prompt_lookup_with_config(&hist, cur_b, 7, cfg)
        );
        assert_eq!(
            idx.propose_long_indexed(cur_b, 20, cfg),
            propose_prompt_lookup_long(&hist, cur_b, 20, cfg)
        );
        assert_eq!(
            idx.propose_long_indexed(cur_b, 20, cfg).as_deref(),
            Some(&motif_b[5..25])
        );

        // Sweep 64 random query positions against brute-force scan on the 8K history.
        for _ in 0..64 {
            let q = next_tok(2048);
            assert_eq!(
                idx.propose_fixed_indexed(q, 7, cfg),
                propose_prompt_lookup_with_config(&hist, q, 7, cfg)
            );
            assert_eq!(
                idx.propose_long_indexed(q, 15, cfg),
                propose_prompt_lookup_long(&hist, q, 15, cfg)
            );
        }

        // Truncate all the way to 0 and re-populate cleanly.
        idx.truncate(0);
        assert!(idx.is_empty());
        idx.push_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3]);
        assert_eq!(idx.propose_long_indexed(4, 5, cfg), Some(vec![5, 6, 7, 8, 9]));
    }

    #[test]
    fn context_copy_window_wide_7_15_31_63_and_tool_line_number_stripping() {
        // 1. Multi-tier ContextCopyWindow widening: 7 -> 15 -> 31 -> 63!
        let mut win = ContextCopyWindow::default();
        assert_eq!(win.current_window_with_multi_tier(63, true), 7);
        assert_eq!(win.current_window_with_multi_tier(15, true), 7);

        // 1st full hit (7/7) -> 15
        win.observe(7, 7);
        assert!(win.is_wide());
        assert_eq!(win.current_window_with_multi_tier(63, true), 15);
        assert_eq!(win.current_window_with_multi_tier(15, true), 15);

        // 2nd consecutive full hit (15/15) -> 31 (clamped to 15 for NemoChonk max_k=15!)
        win.observe(15, 15);
        assert_eq!(win.current_window_with_multi_tier(63, true), 31);
        assert_eq!(win.current_window_with_multi_tier(31, true), 31);
        assert_eq!(win.current_window_with_multi_tier(15, true), 15);
        // With multi_tier disabled (PEWTER_WIDE_CONTEXT_COPY=0), stays capped at 15.
        assert_eq!(win.current_window_with_multi_tier(63, false), 15);

        // 3rd consecutive full hit (31/31) -> 63
        win.observe(31, 31);
        assert_eq!(win.current_window_with_multi_tier(63, true), 63);
        assert_eq!(win.current_window_with_multi_tier(31, true), 31);
        assert_eq!(win.current_window_with_multi_tier(15, true), 15);

        // Partial accept resets immediately to 7.
        win.observe(63, 62);
        assert!(!win.is_wide());
        assert_eq!(win.current_window_with_multi_tier(63, true), 7);

        // 2. Tool line-number stripping (`12|fn foo()`, `12\tfn foo()`, `42 | let x = 1;`).
        let piped = "12|fn foo() {\n13|    let x = 1;\n14|}\n";
        let tabbed = "12\tfn foo() {\n13\t    let x = 1;\n14\t}\n";
        let expected = "fn foo() {\n    let x = 1;\n}\n";
        assert_eq!(strip_tool_line_numbers_always(piped), expected);
        assert_eq!(strip_tool_line_numbers_always(tabbed), expected);
        assert_eq!(ContextCopyWindow::strip_tool_line_numbers(piped), expected);

        // 3. Normalized lookup fallback via ContextCopyWindow::propose_normalized.
        let mut raw_idx = PromptIndex::new();
        raw_idx.push_slice(&[900, 901, 902, 903, 904, 905, 906, 907, 1, 2, 3]);
        let mut norm_idx = PromptIndex::new();
        norm_idx.push_slice(&[1, 2, 3, 4, 10, 20, 30, 40, 50, 60, 70, 1, 2, 3]);
        assert_eq!(
            win.propose_normalized(&raw_idx, Some(&norm_idx), 4, 15),
            Some(vec![10, 20, 30, 40, 50, 60, 70])
        );
    }
}
