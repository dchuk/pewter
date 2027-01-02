//! Pre-allocated static GPU state arena for `Pack-of-Pups` (zero per-token allocations).
//!
//! Holds:
//! - 30 GDN recurrent layer states (ping-pong conv states + FP32 SSM states + verify replay buffers)
//! - 10 QSA TurboQuant-4 KV caches + sparse indexer pooled K & tail buffers + rollback snapshots
//! - Layer-1 PLE n-gram context & dilated conv1d state + rollback history
//! - `ScratchArena` for all activations up to `max_chunk` (default 512) and `max_verify` (8)

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use anyhow::{Result, bail};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLDevice, MTLResource};

use crate::engram::ENGRAM_EOS_ID;
use crate::metal::MtlBuffer;

/// Default maximum prefill chunk length allocated in `ScratchArena`.
pub const DEFAULT_MAX_CHUNK: usize = 512;
/// Survivor buffer capacity for T=1 Segmented Cauchy-Schwarz Q8 LM head.
pub const CAUCHY_MAX_SURV: usize = 8192;

/// Maximum supported dynamic prefill chunk length for `ScratchArena::ensure_prefill_capacity`.
/// Supports up to 1024-token chunks (e.g. Low-RAM SLRU prefill in 1 NVMe expert stream instead of 2).
pub const MAX_PREFILL_CHUNK: usize = 1024;

/// Maximum DFlash2 verify / small-batch token count allocated for logits & replay buffers.
pub const MAX_VERIFY_LEN: usize = 8;

/// Default maximum QSA KV sequence length.
pub const DEFAULT_MAX_SEQ: usize = 4096;

/// Number of QSA sparse indexer selected 4-token blocks (`512 * 4 = 2048` tokens).
pub const QSA_K_SEL: usize = 512;

/// Number of DFlash2 tap layers (`[20, 24, 28, 32, 36]`, each 2048 BF16 -> 10240 BF16/tok).
pub const DFLASH_NUM_TAPS: usize = 5;

/// Zero out the full logical byte range of a shared-memory `MtlBuffer`.
#[inline]
fn zero_buf(buf: &MtlBuffer) {
    let len = buf.len();
    if len > 0 {
        unsafe {
            std::ptr::write_bytes(buf.contents_ptr() as *mut u8, 0, len);
        }
    }
}

/// Advise macOS VM that strictly interior full OS pages within `buf[byte_start..byte_end]`
/// may be lazily reclaimed (`MADV_FREE_REUSABLE`) without unmapping or reallocating the
/// backing `StorageModeShared` Metal buffer.
///
/// Only touches pages strictly contained inside `[byte_start..byte_end)` so adjacent live
/// KV data sharing a boundary page is never touched. Returns the exact number of page-aligned
/// bytes advised (`0` if no complete OS page fits inside the range, on non-macOS targets, or
/// if the kernel declines `madvise`).
#[inline]
fn advise_reusable_mtl_range(buf: &MtlBuffer, byte_start: usize, byte_end: usize) -> usize {
    #[cfg(target_os = "macos")]
    {
        let end = byte_end.min(buf.len());
        if byte_start >= end {
            return 0;
        }
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return 0;
        }
        let ps = page_size as usize;
        let base = buf.contents_ptr() as usize;
        if base == 0 {
            return 0;
        }
        let raw_start = base.saturating_add(byte_start);
        let raw_end = base.saturating_add(end);
        let aligned_start = raw_start.next_multiple_of(ps);
        let aligned_end = raw_end & !(ps - 1);
        if aligned_end <= aligned_start {
            return 0;
        }
        let aligned_len = aligned_end - aligned_start;
        let rc = unsafe {
            libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_len,
                libc::MADV_FREE_REUSABLE,
            )
        };
        if rc == 0 { aligned_len } else { 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (buf, byte_start, byte_end);
        0
    }
}

/// Advise unused tail pages of a `[2, cap, row_bytes]` 2-KV-head `StorageModeShared` buffer.
#[inline]
fn advise_reusable_2head_tail(
    buf: &MtlBuffer,
    cap: usize,
    live_tokens: usize,
    row_bytes: usize,
) -> usize {
    if live_tokens == 0 {
        // Completely idle: full interior pages across both KV heads are safe to advise.
        advise_reusable_mtl_range(buf, 0, buf.len())
    } else if live_tokens < cap {
        let head_stride = cap.saturating_mul(row_bytes);
        let live_bytes = live_tokens.saturating_mul(row_bytes);
        let mut advised = 0usize;
        for h in 0..2usize {
            let head_base = h.saturating_mul(head_stride);
            advised += advise_reusable_mtl_range(
                buf,
                head_base.saturating_add(live_bytes),
                head_base.saturating_add(head_stride),
            );
        }
        advised
    } else {
        0
    }
}

/// Recurrent state for one Gated DeltaNet (GDN) layer (`Hk=16, Hv=32, Dk=Dv=128, C=8192, k=4`).
pub struct GdnLayerState {
    /// `[3, 8192]` BF16 active causal conv1d state.
    pub conv_state: MtlBuffer,
    /// `[3, 8192]` BF16 ping-pong destination buffer so conv reads & writes never alias.
    pub conv_state_alt: MtlBuffer,
    /// `[3 + 8, 8192]` BF16 conv history recorded during `capture_snapshots` for verify rollback.
    pub conv_history: MtlBuffer,
    /// `[32, 128, 128]` FP32 recurrent delta-rule state (`2 MiB`).
    pub ssm_state: MtlBuffer,
    /// `[2 * 8, 16, 128]` BF16 double-buffered (banks 0/1) saved L2-normed K for lazy/replay GDN commit.
    pub replay_k: MtlBuffer,
    /// `[2 * 8, 32, 128]` BF16 double-buffered (banks 0/1) saved V for lazy/replay GDN commit.
    pub replay_v: MtlBuffer,
    /// `[2 * 8, 32]` FP32 double-buffered (banks 0/1) saved decay gate `g` for lazy/replay GDN commit.
    pub replay_g: MtlBuffer,
    /// `[2 * 8, 32]` FP32 double-buffered (banks 0/1) saved update rate `beta` for lazy/replay GDN commit.
    pub replay_beta: MtlBuffer,
}

impl GdnLayerState {
    /// Byte size of one replay log bank (`MAX_VERIFY_LEN` tokens) for `replay_k`.
    pub const REPLAY_K_BANK_BYTES: usize = MAX_VERIFY_LEN * 16 * 128 * 2;
    /// Byte size of one replay log bank (`MAX_VERIFY_LEN` tokens) for `replay_v`.
    pub const REPLAY_V_BANK_BYTES: usize = MAX_VERIFY_LEN * 32 * 128 * 2;
    /// Byte size of one replay log bank (`MAX_VERIFY_LEN` tokens) for `replay_g`.
    pub const REPLAY_G_BANK_BYTES: usize = MAX_VERIFY_LEN * 32 * 4;
    /// Byte size of one replay log bank (`MAX_VERIFY_LEN` tokens) for `replay_beta`.
    pub const REPLAY_BETA_BANK_BYTES: usize = MAX_VERIFY_LEN * 32 * 4;

    #[inline]
    pub const fn replay_k_bank_offset(bank: usize) -> usize {
        (bank & 1) * Self::REPLAY_K_BANK_BYTES
    }

    #[inline]
    pub const fn replay_v_bank_offset(bank: usize) -> usize {
        (bank & 1) * Self::REPLAY_V_BANK_BYTES
    }

    #[inline]
    pub const fn replay_g_bank_offset(bank: usize) -> usize {
        (bank & 1) * Self::REPLAY_G_BANK_BYTES
    }

    #[inline]
    pub const fn replay_beta_bank_offset(bank: usize) -> usize {
        (bank & 1) * Self::REPLAY_BETA_BANK_BYTES
    }

    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        Self::new_with_options(device, true)
    }

    pub fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        enable_dflash: bool,
    ) -> Result<Self> {
        let (conv_history, replay_k, replay_v, replay_g, replay_beta) = if enable_dflash {
            (
                MtlBuffer::alloc(device, (3 + MAX_VERIFY_LEN) * 8192 * 2)?,
                MtlBuffer::alloc(device, 2 * Self::REPLAY_K_BANK_BYTES)?,
                MtlBuffer::alloc(device, 2 * Self::REPLAY_V_BANK_BYTES)?,
                MtlBuffer::alloc(device, 2 * Self::REPLAY_G_BANK_BYTES)?,
                MtlBuffer::alloc(device, 2 * Self::REPLAY_BETA_BANK_BYTES)?,
            )
        } else {
            (
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
            )
        };
        Ok(Self {
            conv_state: MtlBuffer::alloc(device, 3 * 8192 * 2)?,
            conv_state_alt: MtlBuffer::alloc(device, 3 * 8192 * 2)?,
            conv_history,
            ssm_state: MtlBuffer::alloc(device, 32 * 128 * 128 * 4)?,
            replay_k,
            replay_v,
            replay_g,
            replay_beta,
        })
    }

    pub fn reset(&mut self) {
        zero_buf(&self.conv_state);
        zero_buf(&self.conv_state_alt);
        zero_buf(&self.conv_history);
        zero_buf(&self.ssm_state);
    }

    pub fn resident_bytes(&self) -> usize {
        self.conv_state.len()
            + self.conv_state_alt.len()
            + self.conv_history.len()
            + self.ssm_state.len()
            + self.replay_k.len()
            + self.replay_v.len()
            + self.replay_g.len()
            + self.replay_beta.len()
    }
}

/// TurboQuant-4 KV cache and sparse indexer state for one QSA full-attention layer.
pub struct QsaLayerState {
    /// Logical maximum sequence length (multiple of 4, default 4096).
    pub max_seq: usize,
    /// Actual allocated Metal KV token capacity (`<= max_seq`; equals `max_seq` when
    /// `kv_gpu_tokens` is `None`, or `max_seq.min(kv_gpu_tokens)` when bounded `O(1)` GPU KV is enabled).
    pub gpu_cap: usize,
    /// `[2, gpu_cap, 128]` u8 packed 4-bit Hadamard-domain K codes.
    pub k_codes: MtlBuffer,
    /// `[2, gpu_cap, 128]` u8 packed 4-bit Hadamard-domain V codes.
    pub v_codes: MtlBuffer,
    /// `[2, gpu_cap, 4]` f16 per-64-dim block K RMS scales.
    pub k_scales: MtlBuffer,
    /// `[2, gpu_cap, 4]` f16 per-64-dim block V RMS scales.
    pub v_scales: MtlBuffer,
    /// `[16, MAX_VERIFY_LEN, 256]` FP32 raw value-space Zero-Drop Cold-Tail Value Moment Residual
    /// (`128 KiB` when HKV bounded GPU KV is enabled, `16 B` dummy when disabled).
    pub hkv_res_v: MtlBuffer,
    /// `[16, MAX_VERIFY_LEN]` FP32 cold-tail `log2(Z)` partition sums (`512 B` when enabled,
    /// `16 B` dummy when disabled; initialized to `-INFINITY` so merge is a no-op until populated).
    pub hkv_res_log2z: MtlBuffer,
    /// `[max_seq / 4, 128]` BF16 pooled, normalized, RoPE'd indexer keys covering full logical context.
    pub idx_pooled_k: MtlBuffer,
    /// `[3 + MAX_VERIFY_LEN, 128]` (or `[4, 128]` without DFlash2) BF16 trailing `< 4`
    /// incomplete raw indexer keys + verify-rollback staging. Full 4-token blocks during
    /// prefill are pooled directly from `ScratchArena::idx_qk`, so this buffer never scales
    /// with `max_chunk`.
    pub idx_raw_tail: MtlBuffer,
    /// Current populated KV length (tokens written in `[0..offset)`).
    pub offset: usize,
    /// Number of complete 4-token blocks populated in `idx_pooled_k[0..n_pooled]`.
    pub n_pooled: usize,
    /// Number of trailing unpooled tokens (`0..3`) currently stored in `idx_raw_tail[0..tail_len]`.
    pub tail_len: usize,
    /// Pre-verify rollback snapshot of `offset`.
    pub snap_offset: usize,
    /// Pre-verify rollback snapshot of `n_pooled`.
    pub snap_n_pooled: usize,
    /// Pre-verify rollback snapshot of `tail_len`.
    pub snap_tail_len: usize,
    /// CPU backup of `(snap_tail_len + verify_len) * 128` BF16 raw indexer keys (`<= 11 * 128` u16).
    pub snap_raw_tail_backup: Vec<u16>,
}

impl QsaLayerState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        max_seq: usize,
        max_chunk: usize,
    ) -> Result<Self> {
        Self::new_with_options(device, max_seq, max_chunk, true)
    }

    pub fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        max_seq: usize,
        max_chunk: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        Self::new_with_options_and_gpu_cap(device, max_seq, max_seq, max_chunk, enable_dflash)
    }

    pub fn new_with_options_and_gpu_cap(
        device: &ProtocolObject<dyn MTLDevice>,
        max_seq: usize,
        gpu_cap: usize,
        max_chunk: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        Self::new_with_hkv_options(
            device,
            max_seq,
            gpu_cap,
            max_chunk,
            enable_dflash,
            gpu_cap < max_seq,
        )
    }

    fn new_with_hkv_options(
        device: &ProtocolObject<dyn MTLDevice>,
        max_seq: usize,
        gpu_cap: usize,
        _max_chunk: usize,
        enable_dflash: bool,
        enable_hkv_residual: bool,
    ) -> Result<Self> {
        if max_seq < 64 || !max_seq.is_multiple_of(4) {
            bail!("QsaLayerState max_seq must be >= 64 and divisible by 4, got {max_seq}");
        }
        if gpu_cap < 64 || !gpu_cap.is_multiple_of(4) {
            bail!("QsaLayerState gpu_cap must be >= 64 and divisible by 4, got {gpu_cap}");
        }
        let gpu_cap = gpu_cap.min(max_seq);

        // Without DFlash2 verify rollback (`capture_snapshots == false`), `idx_raw_tail` holds
        // at most 4 rows (completing one 4-token block when `old_tail in 1..=3`); with DFlash2
        // verify rollback it holds at most `3 + MAX_VERIFY_LEN` (11) rows. Prefill chunks pool
        // complete 4-token blocks directly from `ScratchArena::idx_qk`.
        let tail_rows = if enable_dflash {
            3 + MAX_VERIFY_LEN
        } else {
            4
        };
        let (hkv_res_v, hkv_res_log2z) = if enable_hkv_residual {
            let res_v = MtlBuffer::alloc(device, 16 * MAX_VERIFY_LEN * 256 * 4)?;
            let res_log2z = MtlBuffer::alloc(device, 16 * MAX_VERIFY_LEN * 4)?;
            res_log2z
                .as_mut_slice::<f32>(16 * MAX_VERIFY_LEN)
                .fill(f32::NEG_INFINITY);
            (res_v, res_log2z)
        } else {
            let res_v = MtlBuffer::alloc(device, 16)?;
            let res_log2z = MtlBuffer::alloc(device, 16)?;
            res_log2z.as_mut_slice::<f32>(4).fill(f32::NEG_INFINITY);
            (res_v, res_log2z)
        };
        Ok(Self {
            max_seq,
            gpu_cap,
            k_codes: MtlBuffer::alloc(device, 2 * gpu_cap * 128)?,
            v_codes: MtlBuffer::alloc(device, 2 * gpu_cap * 128)?,
            k_scales: MtlBuffer::alloc(device, 2 * gpu_cap * 4 * 2)?,
            v_scales: MtlBuffer::alloc(device, 2 * gpu_cap * 4 * 2)?,
            hkv_res_v,
            hkv_res_log2z,
            idx_pooled_k: MtlBuffer::alloc(device, (max_seq / 4) * 128 * 2)?,
            idx_raw_tail: MtlBuffer::alloc(device, tail_rows * 128 * 2)?,
            offset: 0,
            n_pooled: 0,
            tail_len: 0,
            snap_offset: 0,
            snap_n_pooled: 0,
            snap_tail_len: 0,
            snap_raw_tail_backup: if enable_dflash {
                Vec::with_capacity((3 + MAX_VERIFY_LEN) * 128)
            } else {
                Vec::new()
            },
        })
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.n_pooled = 0;
        self.tail_len = 0;
        self.snap_offset = 0;
        self.snap_n_pooled = 0;
        self.snap_tail_len = 0;
        self.snap_raw_tail_backup.clear();
        zero_buf(&self.idx_raw_tail);
        zero_buf(&self.hkv_res_v);
        let n_log2z = self.hkv_res_log2z.len() / std::mem::size_of::<f32>();
        if n_log2z > 0 {
            self.hkv_res_log2z
                .as_mut_slice::<f32>(n_log2z)
                .fill(f32::NEG_INFINITY);
        }
    }

    /// Advise macOS `MADV_FREE_REUSABLE` on strictly interior unused tail OS pages of this
    /// layer's `StorageModeShared` TQ4 KV (`k_codes`, `v_codes`, `k_scales`, `v_scales`) and
    /// sparse indexer (`idx_pooled_k`) buffers beyond the live populated prefix.
    ///
    /// Live populated KV tokens `[0..offset)` (and snapshot prefix `[0..snap_offset)`) as well
    /// as live pooled indexer blocks `[0..n_pooled)` are never touched. Returns the exact number
    /// of page-aligned bytes advised.
    pub fn trim_unused_tail(&self) -> usize {
        let live_tokens = self.offset.max(self.snap_offset).min(self.gpu_cap);
        let total_blks = self.max_seq / 4;
        let live_blks = self.n_pooled.max(self.snap_n_pooled).min(total_blks);

        let mut advised = 0usize;
        advised += advise_reusable_2head_tail(&self.k_codes, self.gpu_cap, live_tokens, 128);
        advised += advise_reusable_2head_tail(&self.v_codes, self.gpu_cap, live_tokens, 128);
        advised += advise_reusable_2head_tail(&self.k_scales, self.gpu_cap, live_tokens, 8);
        advised += advise_reusable_2head_tail(&self.v_scales, self.gpu_cap, live_tokens, 8);

        let idx_start = live_blks.saturating_mul(128 * 2);
        advised += advise_reusable_mtl_range(&self.idx_pooled_k, idx_start, self.idx_pooled_k.len());
        advised
    }

    /// Exact resident bytes for the GPU KV cache payload (`k/v_codes`, `k/v_scales`, and HKV
    /// residual buffers), excluding the full-context sparse indexer key table (`idx_pooled_k`).
    pub fn kv_payload_bytes(&self) -> usize {
        self.k_codes.len()
            + self.v_codes.len()
            + self.k_scales.len()
            + self.v_scales.len()
            + self.hkv_res_v.len()
            + self.hkv_res_log2z.len()
    }

    pub fn resident_bytes(&self) -> usize {
        self.kv_payload_bytes() + self.idx_pooled_k.len() + self.idx_raw_tail.len()
    }
}

/// Layer-1 PLE / Engram state (2-token n-gram history + dilated depthwise conv1d state).
pub struct PleState {
    /// Trailing 2 token IDs for `shift_right_ignore_eos` (initialized to `[248044, 248044]`).
    pub ngram_ctx: [i64; 2],
    /// `[9, 8192]` BF16 active dilated conv1d (`k=4, d=3`) state.
    pub conv_state: MtlBuffer,
    /// `[9, 8192]` BF16 ping-pong destination conv state.
    pub conv_state_alt: MtlBuffer,
    /// `[9 + 8, 8192]` BF16 conv history recorded during `capture_snapshots` for verify rollback.
    pub conv_history: MtlBuffer,
    /// `[2 + verify_len]` token history for exact `ngram_ctx` restoration on verify rollback.
    pub snap_ngram_hist: Vec<i64>,
}

impl PleState {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        Self::new_with_options(device, true)
    }

    pub fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        enable_dflash: bool,
    ) -> Result<Self> {
        let conv_history = if enable_dflash {
            MtlBuffer::alloc(device, (9 + MAX_VERIFY_LEN) * 8192 * 2)?
        } else {
            MtlBuffer::alloc(device, 16)?
        };
        Ok(Self {
            ngram_ctx: [ENGRAM_EOS_ID, ENGRAM_EOS_ID],
            conv_state: MtlBuffer::alloc(device, 9 * 8192 * 2)?,
            conv_state_alt: MtlBuffer::alloc(device, 9 * 8192 * 2)?,
            conv_history,
            snap_ngram_hist: if enable_dflash {
                Vec::with_capacity(2 + MAX_VERIFY_LEN)
            } else {
                Vec::new()
            },
        })
    }

    pub fn reset(&mut self) {
        self.ngram_ctx = [ENGRAM_EOS_ID, ENGRAM_EOS_ID];
        zero_buf(&self.conv_state);
        zero_buf(&self.conv_state_alt);
        zero_buf(&self.conv_history);
        self.snap_ngram_hist.clear();
    }

    pub fn resident_bytes(&self) -> usize {
        self.conv_state.len() + self.conv_state_alt.len() + self.conv_history.len()
    }
}

/// Chunk-scaled activation buffers within [`ScratchArena`] that expand on demand for
/// prefill (`T > MAX_VERIFY_LEN`, up to [`MAX_PREFILL_CHUNK`]) and shrink back to
/// decode-only capacity (`MAX_VERIFY_LEN = 8`) on [`ScratchArena::reclaim_prefill_scratch`].
struct ChunkScratchBuffers {
    max_chunk_alloc: usize,
    max_prefill_tiles: usize,

    tokens_u32: MtlBuffer,
    h_4stream: MtlBuffer,
    hc_normed: MtlBuffer,
    hc_inj_w: MtlBuffer,
    hc_down_bf16: MtlBuffer,
    hc_up: MtlBuffer,
    x_mixed: MtlBuffer,
    sub_out: MtlBuffer,

    qkvz: MtlBuffer,
    gdn_q: MtlBuffer,
    gdn_k: MtlBuffer,
    gdn_v: MtlBuffer,
    gdn_ab: MtlBuffer,
    gdn_g: MtlBuffer,
    gdn_beta: MtlBuffer,
    qsa_q_rot: MtlBuffer,
    qsa_gate: MtlBuffer,
    ple_val: MtlBuffer,
    ple_gated: MtlBuffer,
    ple_gated_normed: MtlBuffer,

    attn_y: MtlBuffer,
    qsa_part_o: MtlBuffer,
    idx_qk: MtlBuffer,
    idx_q: MtlBuffer,
    idx_scores: MtlBuffer,
    sel_blocks: MtlBuffer,

    engram_emb: MtlBuffer,
    engram_idx: MtlBuffer,

    moe_router: MtlBuffer,
    moe_sgate: MtlBuffer,
    moe_sgate_bf16: MtlBuffer,
    moe_exp_ids: MtlBuffer,
    moe_exp_w: MtlBuffer,
    moe_x_rot: MtlBuffer,
    moe_gu_out: MtlBuffer,
    moe_mid_rot: MtlBuffer,
    moe_dn_out: MtlBuffer,
    moe_sh_gu: MtlBuffer,
    moe_sh_mid: MtlBuffer,
    moe_sh_out: MtlBuffer,

    moe_prefill_sorted_tok: MtlBuffer,
    moe_prefill_inv_perm: MtlBuffer,
    moe_prefill_tile_e: MtlBuffer,
    moe_prefill_tile_off: MtlBuffer,
    moe_prefill_tile_cnt: MtlBuffer,
}

impl ChunkScratchBuffers {
    /// Maximum `(T * splits)` slots used by `qsa_tq4_attn_decode` (`T=1 -> <=8`, `2<=T<=8 -> <=4`).
    #[inline]
    fn max_qsa_split_slots(smallb_verify: usize) -> usize {
        (smallb_verify * 4).max(8)
    }

    fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        chunk_alloc: usize,
        max_seq: usize,
        smallb_verify: usize,
    ) -> Result<Self> {
        let max_blks = max_seq / 4;
        let is_prefill_alloc = chunk_alloc > MAX_VERIFY_LEN;
        let max_prefill_tiles = if is_prefill_alloc {
            (256 + (chunk_alloc * 8) / 32).max(512)
        } else {
            0
        };
        let qsa_split_slots = Self::max_qsa_split_slots(smallb_verify);

        // Strictly non-overlapping activation scratch pools (verified against `src/model.rs`
        // stage liveness & barrier chains across PLE, HC, GDN, QSA, and MoE):
        //
        // - pool_a (~33.6 MB @ chunk=512, ~0.52 MB @ chunk=8): moe_dn_out, moe_gu_out (separated
        //   from moe_dn_out by barrier(moe_mid_rot)), qkvz, hc_up
        // - pool_b (~8.4 MB @ 512, ~0.13 MB @ 8): hc_normed, ple_gated, gdn_v, qsa_q_rot, moe_mid_rot
        // - pool_c (~8.4 MB @ 512, ~0.13 MB @ 8): ple_gated_normed, qsa_gate, gdn_q, moe_x_rot
        // - pool_d (~4.2 MB @ 512 & seq<=8192, ~64 KiB @ 8): attn_y, idx_scores (separated from
        //   attn_y by barrier(sel_blocks)), ple_val, moe_sh_out
        // - pool_e (~2.1 MB @ 512, ~0.52 MB @ 8): gdn_k, qsa_part_o (`[16, T*splits<=32, 256]` f32),
        //   sub_out (separated from gdn_k / qsa_part_o by barrier(attn_y)), moe_sh_gu
        let pool_a_bytes = (chunk_alloc * 8 * 2048 * 4).max(chunk_alloc * 12288 * 2);
        let pool_b_bytes = (chunk_alloc * 8192 * 2).max(chunk_alloc * 8 * 512 * 2);
        let pool_c_bytes = chunk_alloc * 8192 * 2;
        let pool_d_bytes = (chunk_alloc * 4096 * 2).max(chunk_alloc * max_blks * 4);
        let pool_e_bytes = (chunk_alloc * 2048 * 2).max(16 * qsa_split_slots * 256 * 4);

        let pool_a = MtlBuffer::alloc(device, pool_a_bytes)?;
        let pool_b = MtlBuffer::alloc(device, pool_b_bytes)?;
        let pool_c = MtlBuffer::alloc(device, pool_c_bytes)?;
        let pool_d = MtlBuffer::alloc(device, pool_d_bytes)?;
        let pool_e = MtlBuffer::alloc(device, pool_e_bytes)?;

        let (
            hc_down_bf16,
            moe_prefill_sorted_tok,
            moe_prefill_inv_perm,
            moe_prefill_tile_e,
            moe_prefill_tile_off,
            moe_prefill_tile_cnt,
        ) = if is_prefill_alloc {
            (
                MtlBuffer::alloc(device, chunk_alloc * 256 * 2)?,
                MtlBuffer::alloc(device, chunk_alloc * 8 * 4)?,
                MtlBuffer::alloc(device, chunk_alloc * 8 * 4)?,
                MtlBuffer::alloc(device, max_prefill_tiles * 2)?,
                MtlBuffer::alloc(device, max_prefill_tiles * 4)?,
                MtlBuffer::alloc(device, max_prefill_tiles * 2)?,
            )
        } else {
            (
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
                MtlBuffer::alloc(device, 16)?,
            )
        };

        Ok(Self {
            max_chunk_alloc: chunk_alloc,
            max_prefill_tiles,

            tokens_u32: MtlBuffer::alloc(device, chunk_alloc * 4)?,
            h_4stream: MtlBuffer::alloc(device, chunk_alloc * 8192 * 2)?,
            hc_normed: pool_b.clone(),
            hc_inj_w: MtlBuffer::alloc(device, chunk_alloc * 4 * 2)?,
            hc_down_bf16,
            hc_up: pool_a.clone(),
            x_mixed: MtlBuffer::alloc(device, chunk_alloc * 2048 * 2)?,
            sub_out: pool_e.clone(),

            qkvz: pool_a.clone(),
            gdn_q: pool_c.clone(),
            gdn_k: pool_e.clone(),
            gdn_v: pool_b.clone(),
            gdn_ab: MtlBuffer::alloc(device, chunk_alloc * 64 * 2)?,
            gdn_g: MtlBuffer::alloc(device, chunk_alloc * 32 * 4)?,
            gdn_beta: MtlBuffer::alloc(device, chunk_alloc * 32 * 4)?,
            qsa_q_rot: pool_b.clone(),
            qsa_gate: pool_c.clone(),
            ple_val: pool_d.clone(),
            ple_gated: pool_b.clone(),
            ple_gated_normed: pool_c.clone(),

            attn_y: pool_d.clone(),
            qsa_part_o: pool_e.clone(),
            idx_qk: MtlBuffer::alloc(device, chunk_alloc * 640 * 2)?,
            idx_q: MtlBuffer::alloc(device, chunk_alloc * 4 * 128 * 2)?,
            idx_scores: pool_d.clone(),
            sel_blocks: MtlBuffer::alloc(device, chunk_alloc * QSA_K_SEL * 4)?,

            engram_emb: MtlBuffer::alloc(device, chunk_alloc * 2048 * 2)?,
            engram_idx: MtlBuffer::alloc(device, chunk_alloc * 16 * 4)?,

            moe_router: MtlBuffer::alloc(device, chunk_alloc * 256 * 4)?,
            moe_sgate: MtlBuffer::alloc(device, chunk_alloc * 4)?,
            moe_sgate_bf16: MtlBuffer::alloc(device, chunk_alloc * 2)?,
            moe_exp_ids: MtlBuffer::alloc(device, chunk_alloc * 8 * 4)?,
            moe_exp_w: MtlBuffer::alloc(device, chunk_alloc * 8 * 4)?,
            moe_x_rot: pool_c,
            moe_gu_out: pool_a.clone(),
            moe_mid_rot: pool_b,
            moe_dn_out: pool_a,
            moe_sh_gu: pool_e,
            moe_sh_mid: MtlBuffer::alloc(device, chunk_alloc * 512 * 2)?,
            moe_sh_out: pool_d,

            moe_prefill_sorted_tok,
            moe_prefill_inv_perm,
            moe_prefill_tile_e,
            moe_prefill_tile_off,
            moe_prefill_tile_cnt,
        })
    }
}

/// Pre-allocated activation scratchpad shared across all 40 layers (zero per-token decode
/// allocations, with ephemeral prefill-scratch expansion & reclamation up to 1024 tokens).
pub struct ScratchArena {
    /// Logical maximum prefill chunk length used by chunking callers (default 512, up to 1024).
    pub max_chunk: usize,
    /// Currently allocated token capacity of chunk-scaled Metal scratch buffers (`>= MAX_VERIFY_LEN`).
    pub max_chunk_alloc: usize,
    pub max_verify: usize,
    pub max_seq: usize,
    pub vocab_size: usize,
    pub max_prefill_tiles: usize,
    smallb_verify: usize,

    // Token IDs & HyperConnection streams
    pub tokens_u32: MtlBuffer,
    pub h_4stream: MtlBuffer,
    pub hc_normed: MtlBuffer,
    pub hc_inj_w: MtlBuffer,
    pub hc_down_f32: MtlBuffer,
    pub hc_down_bf16: MtlBuffer,
    pub hc_up: MtlBuffer,
    pub x_mixed: MtlBuffer,
    pub sub_out: MtlBuffer,

    // Shared QKVZ / QKV / PLE projections & intermediate activations
    pub qkvz: MtlBuffer,
    pub gdn_q: MtlBuffer,
    pub gdn_k: MtlBuffer,
    pub gdn_v: MtlBuffer,
    pub gdn_ab: MtlBuffer,
    pub gdn_g: MtlBuffer,
    pub gdn_beta: MtlBuffer,
    pub qsa_q_rot: MtlBuffer,
    pub qsa_gate: MtlBuffer,
    pub ple_val: MtlBuffer,
    pub ple_gated: MtlBuffer,
    pub ple_gated_normed: MtlBuffer,

    // Attention & Split-KV / Sparse Indexer
    pub attn_y: MtlBuffer,
    pub qsa_part_o: MtlBuffer,
    pub qsa_part_m: MtlBuffer,
    pub qsa_part_l: MtlBuffer,
    pub idx_qk: MtlBuffer,
    pub idx_q: MtlBuffer,
    pub idx_scores: MtlBuffer,
    pub sel_blocks: MtlBuffer,

    // Layer-1 Engram gather buffers
    pub engram_emb: MtlBuffer,
    pub engram_idx: MtlBuffer,

    // MoE routing, rotated inputs, expert outputs, shared expert
    pub moe_router: MtlBuffer,
    pub moe_sgate: MtlBuffer,
    pub moe_sgate_bf16: MtlBuffer,
    pub moe_exp_ids: MtlBuffer,
    pub moe_exp_w: MtlBuffer,
    pub moe_x_rot: MtlBuffer,
    pub moe_gu_out: MtlBuffer,
    pub moe_mid_rot: MtlBuffer,
    pub moe_dn_out: MtlBuffer,
    pub moe_sh_gu: MtlBuffer,
    pub moe_sh_mid: MtlBuffer,
    pub moe_sh_out: MtlBuffer,

    // Small-B (2 <= T <= 8) MoE bucketing buffers
    pub moe_smallb_n_active: MtlBuffer,
    pub moe_smallb_slot_e: MtlBuffer,
    pub moe_smallb_slot_off: MtlBuffer,
    pub moe_smallb_slot_cnt: MtlBuffer,
    pub moe_smallb_sorted_tok: MtlBuffer,
    pub moe_smallb_tok_row_map: MtlBuffer,

    // Prefill (T > 8) MoE counting-sort + MMA tile buffers
    pub moe_prefill_sorted_tok: MtlBuffer,
    pub moe_prefill_inv_perm: MtlBuffer,
    pub moe_prefill_n_tiles: MtlBuffer,
    pub moe_prefill_tile_e: MtlBuffer,
    pub moe_prefill_tile_off: MtlBuffer,
    pub moe_prefill_tile_cnt: MtlBuffer,

    // Bounded SLRU expert slot mapping `[256]` u32
    pub slot_map_u32: MtlBuffer,

    // LM head logits (`[max_verify, vocab_size]` f32), 2-stage GPU argmax, and DFlash2 taps
    pub logits_f32: MtlBuffer,
    pub argmax_part_val: MtlBuffer,
    pub argmax_part_idx: MtlBuffer,
    pub out_ids_u32: MtlBuffer,
    pub taps_buf: MtlBuffer,

    // Exact 0-ULP T=1 Segmented Cauchy-Schwarz Q8 LM head scratch (~41 KB total)
    pub cauchy_x_sorted_f32: MtlBuffer,
    pub cauchy_h_norms_f32: MtlBuffer,
    pub cauchy_seg_order_u32: MtlBuffer,
    pub cauchy_meta_u32: MtlBuffer,
    pub cauchy_surv_id_u32: MtlBuffer,
    /// Previous decode step's top-1 token ID used to seed Cauchy-Schwarz `tau` (`u32::MAX` if none).
    pub cauchy_prev_top1: AtomicU32,
    /// Sticky hint set automatically if a caller requests full `logits_slice()` during decode
    /// (e.g. non-greedy sampling, grammar, logprobs), avoiding redundant Cauchy+full work.
    pub prefer_full_logits: AtomicBool,
}

impl ScratchArena {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        max_chunk: usize,
        max_verify: usize,
        max_seq: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        Self::new_with_options(device, max_chunk, max_verify, max_seq, vocab_size, true)
    }

    pub fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        max_chunk: usize,
        max_verify: usize,
        max_seq: usize,
        vocab_size: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        if max_chunk == 0 || max_chunk > MAX_PREFILL_CHUNK {
            bail!(
                "ScratchArena max_chunk must be in 1..={MAX_PREFILL_CHUNK}, got {max_chunk}"
            );
        }
        let max_argmax_parts = vocab_size.div_ceil(8192).max(32);
        let logits_verify = if enable_dflash { max_verify } else { 1 };
        // Short prompts (2 <= T <= 8) still use small-batch HC and QSA split-KV scratch
        // even when DFlash2 verification is disabled.
        let smallb_verify = max_verify.max(MAX_VERIFY_LEN);
        let chunk_alloc = max_chunk.max(MAX_VERIFY_LEN);
        let qsa_split_slots = ChunkScratchBuffers::max_qsa_split_slots(smallb_verify);

        let chunk = ChunkScratchBuffers::alloc(device, chunk_alloc, max_seq, smallb_verify)?;

        let taps_buf = if enable_dflash {
            MtlBuffer::alloc(device, max_verify * DFLASH_NUM_TAPS * 2048 * 2)?
        } else {
            MtlBuffer::alloc(device, 16)?
        };

        Ok(Self {
            max_chunk,
            max_chunk_alloc: chunk.max_chunk_alloc,
            max_verify: logits_verify,
            max_seq,
            vocab_size,
            max_prefill_tiles: chunk.max_prefill_tiles,
            smallb_verify,

            tokens_u32: chunk.tokens_u32,
            h_4stream: chunk.h_4stream,
            hc_normed: chunk.hc_normed,
            hc_inj_w: chunk.hc_inj_w,
            hc_down_f32: MtlBuffer::alloc(device, smallb_verify * 256 * 4)?,
            hc_down_bf16: chunk.hc_down_bf16,
            hc_up: chunk.hc_up,
            x_mixed: chunk.x_mixed,
            sub_out: chunk.sub_out,

            qkvz: chunk.qkvz,
            gdn_q: chunk.gdn_q,
            gdn_k: chunk.gdn_k,
            gdn_v: chunk.gdn_v,
            gdn_ab: chunk.gdn_ab,
            gdn_g: chunk.gdn_g,
            gdn_beta: chunk.gdn_beta,
            qsa_q_rot: chunk.qsa_q_rot,
            qsa_gate: chunk.qsa_gate,
            ple_val: chunk.ple_val,
            ple_gated: chunk.ple_gated,
            ple_gated_normed: chunk.ple_gated_normed,

            attn_y: chunk.attn_y,
            qsa_part_o: chunk.qsa_part_o,
            qsa_part_m: MtlBuffer::alloc(device, 16 * qsa_split_slots * 4)?,
            qsa_part_l: MtlBuffer::alloc(device, 16 * qsa_split_slots * 4)?,
            idx_qk: chunk.idx_qk,
            idx_q: chunk.idx_q,
            idx_scores: chunk.idx_scores,
            sel_blocks: chunk.sel_blocks,

            engram_emb: chunk.engram_emb,
            engram_idx: chunk.engram_idx,

            moe_router: chunk.moe_router,
            moe_sgate: chunk.moe_sgate,
            moe_sgate_bf16: chunk.moe_sgate_bf16,
            moe_exp_ids: chunk.moe_exp_ids,
            moe_exp_w: chunk.moe_exp_w,
            moe_x_rot: chunk.moe_x_rot,
            moe_gu_out: chunk.moe_gu_out,
            moe_mid_rot: chunk.moe_mid_rot,
            moe_dn_out: chunk.moe_dn_out,
            moe_sh_gu: chunk.moe_sh_gu,
            moe_sh_mid: chunk.moe_sh_mid,
            moe_sh_out: chunk.moe_sh_out,

            moe_smallb_n_active: MtlBuffer::alloc(device, 4)?,
            moe_smallb_slot_e: MtlBuffer::alloc(device, 16 * 8 * 2)?,
            moe_smallb_slot_off: MtlBuffer::alloc(device, 16 * 8 * 2)?,
            moe_smallb_slot_cnt: MtlBuffer::alloc(device, 16 * 8 * 2)?,
            moe_smallb_sorted_tok: MtlBuffer::alloc(device, 16 * 8)?,
            moe_smallb_tok_row_map: MtlBuffer::alloc(device, 16 * 8)?,

            moe_prefill_sorted_tok: chunk.moe_prefill_sorted_tok,
            moe_prefill_inv_perm: chunk.moe_prefill_inv_perm,
            moe_prefill_n_tiles: MtlBuffer::alloc(device, 3 * 4)?,
            moe_prefill_tile_e: chunk.moe_prefill_tile_e,
            moe_prefill_tile_off: chunk.moe_prefill_tile_off,
            moe_prefill_tile_cnt: chunk.moe_prefill_tile_cnt,

            slot_map_u32: MtlBuffer::alloc(device, 256 * 4)?,

            logits_f32: MtlBuffer::alloc(device, logits_verify * vocab_size * 4)?,
            argmax_part_val: MtlBuffer::alloc(device, logits_verify * max_argmax_parts * 4)?,
            argmax_part_idx: MtlBuffer::alloc(device, logits_verify * max_argmax_parts * 4)?,
            out_ids_u32: MtlBuffer::alloc(device, logits_verify * 4)?,
            taps_buf,

            cauchy_x_sorted_f32: MtlBuffer::alloc(device, 2048 * 4)?,
            cauchy_h_norms_f32: MtlBuffer::alloc(device, 16 * 4)?,
            cauchy_seg_order_u32: MtlBuffer::alloc(device, 16 * 4)?,
            cauchy_meta_u32: MtlBuffer::alloc(device, 4 * 4)?,
            cauchy_surv_id_u32: MtlBuffer::alloc(device, CAUCHY_MAX_SURV * 4)?,
            cauchy_prev_top1: AtomicU32::new(u32::MAX),
            prefer_full_logits: AtomicBool::new(false),
        })
    }

    /// Replace all chunk-scaled Metal buffers in-place while leaving fixed decode/verify
    /// buffers (`logits_f32`, `argmax_*`, `out_ids_u32`, `taps_buf`, `hc_down_f32`,
    /// `qsa_part_m`/`qsa_part_l`, `moe_smallb_*`, `slot_map_u32`) completely untouched.
    fn apply_chunk_buffers(&mut self, chunk: ChunkScratchBuffers) {
        self.max_chunk_alloc = chunk.max_chunk_alloc;
        self.max_prefill_tiles = chunk.max_prefill_tiles;

        self.tokens_u32 = chunk.tokens_u32;
        self.h_4stream = chunk.h_4stream;
        self.hc_normed = chunk.hc_normed;
        self.hc_inj_w = chunk.hc_inj_w;
        self.hc_down_bf16 = chunk.hc_down_bf16;
        self.hc_up = chunk.hc_up;
        self.x_mixed = chunk.x_mixed;
        self.sub_out = chunk.sub_out;

        self.qkvz = chunk.qkvz;
        self.gdn_q = chunk.gdn_q;
        self.gdn_k = chunk.gdn_k;
        self.gdn_v = chunk.gdn_v;
        self.gdn_ab = chunk.gdn_ab;
        self.gdn_g = chunk.gdn_g;
        self.gdn_beta = chunk.gdn_beta;
        self.qsa_q_rot = chunk.qsa_q_rot;
        self.qsa_gate = chunk.qsa_gate;
        self.ple_val = chunk.ple_val;
        self.ple_gated = chunk.ple_gated;
        self.ple_gated_normed = chunk.ple_gated_normed;

        self.attn_y = chunk.attn_y;
        self.qsa_part_o = chunk.qsa_part_o;
        self.idx_qk = chunk.idx_qk;
        self.idx_q = chunk.idx_q;
        self.idx_scores = chunk.idx_scores;
        self.sel_blocks = chunk.sel_blocks;

        self.engram_emb = chunk.engram_emb;
        self.engram_idx = chunk.engram_idx;

        self.moe_router = chunk.moe_router;
        self.moe_sgate = chunk.moe_sgate;
        self.moe_sgate_bf16 = chunk.moe_sgate_bf16;
        self.moe_exp_ids = chunk.moe_exp_ids;
        self.moe_exp_w = chunk.moe_exp_w;
        self.moe_x_rot = chunk.moe_x_rot;
        self.moe_gu_out = chunk.moe_gu_out;
        self.moe_mid_rot = chunk.moe_mid_rot;
        self.moe_dn_out = chunk.moe_dn_out;
        self.moe_sh_gu = chunk.moe_sh_gu;
        self.moe_sh_mid = chunk.moe_sh_mid;
        self.moe_sh_out = chunk.moe_sh_out;

        self.moe_prefill_sorted_tok = chunk.moe_prefill_sorted_tok;
        self.moe_prefill_inv_perm = chunk.moe_prefill_inv_perm;
        self.moe_prefill_tile_e = chunk.moe_prefill_tile_e;
        self.moe_prefill_tile_off = chunk.moe_prefill_tile_off;
        self.moe_prefill_tile_cnt = chunk.moe_prefill_tile_cnt;
    }

    /// Returns `true` when chunk-scaled prefill pools (`max_chunk_alloc > MAX_VERIFY_LEN`)
    /// are currently allocated in Metal unified memory.
    #[inline]
    pub fn is_prefill_allocated(&self) -> bool {
        self.max_chunk_alloc > MAX_VERIFY_LEN
    }

    /// Ensure all chunk-scaled Metal scratch pools can hold at least `chunk_len` tokens
    /// (up to [`MAX_PREFILL_CHUNK`] = 1024).
    ///
    /// No-op when `self.max_chunk_alloc >= chunk_len.max(MAX_VERIFY_LEN)`.
    /// Preserves all fixed decode/verify buffers (`logits_f32`, `taps_buf`, etc.) untouched.
    pub fn ensure_prefill_capacity(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        chunk_len: usize,
    ) -> Result<()> {
        if chunk_len > MAX_PREFILL_CHUNK {
            bail!(
                "ScratchArena chunk_len {chunk_len} exceeds MAX_PREFILL_CHUNK ({MAX_PREFILL_CHUNK})"
            );
        }
        let target = chunk_len.max(MAX_VERIFY_LEN);
        if self.max_chunk_alloc >= target {
            return Ok(());
        }
        let chunk = ChunkScratchBuffers::alloc(device, target, self.max_seq, self.smallb_verify)?;
        self.apply_chunk_buffers(chunk);
        if target > self.max_chunk {
            self.max_chunk = target;
        }
        Ok(())
    }

    /// Shrink chunk-scaled prefill pools back to decode-only capacity (`MAX_VERIFY_LEN = 8`),
    /// immediately releasing the large prefill `MTLBuffer`s (~71 MB at `chunk=512`, ~145 MB
    /// at `chunk=1024`) during decode and idle time.
    ///
    /// Preserves `self.max_chunk` (logical max prefill chunk size) and leaves `logits_f32`,
    /// `argmax_*`, `out_ids_u32`, `taps_buf`, and all other fixed decode/verify buffers intact.
    /// Returns the exact number of unique Metal bytes freed (`0` if already decode-only).
    ///
    /// # Synchronization
    /// Call only after any GPU command buffer referencing the prefill scratch buffers has
    /// completed (e.g., right after `forward_chunk` waits on its command buffer).
    pub fn reclaim_prefill_scratch(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<usize> {
        if self.max_chunk_alloc <= MAX_VERIFY_LEN {
            return Ok(0);
        }
        let before = self.resident_bytes();
        let chunk =
            ChunkScratchBuffers::alloc(device, MAX_VERIFY_LEN, self.max_seq, self.smallb_verify)?;
        self.apply_chunk_buffers(chunk);
        let after = self.resident_bytes();
        let freed = before.saturating_sub(after);
        // Only purge macOS host malloc magazines when dropping a substantial prefill allocation
        // (>= 32 MiB) so consecutive short multi-turn prefills (T=16..64) don't thrash host pages.
        if freed >= 32 * 1024 * 1024 {
            let _ = crate::sysmon::release_free_host_memory();
        }
        Ok(freed)
    }

    /// Exact unique resident Metal bytes owned by this `ScratchArena` (deduplicated across aliased pools).
    pub fn resident_bytes(&self) -> usize {
        let bufs: [&MtlBuffer; 66] = [
            &self.tokens_u32,
            &self.h_4stream,
            &self.hc_normed,
            &self.hc_inj_w,
            &self.hc_down_f32,
            &self.hc_down_bf16,
            &self.hc_up,
            &self.x_mixed,
            &self.sub_out,
            &self.qkvz,
            &self.gdn_q,
            &self.gdn_k,
            &self.gdn_v,
            &self.gdn_ab,
            &self.gdn_g,
            &self.gdn_beta,
            &self.qsa_q_rot,
            &self.qsa_gate,
            &self.ple_val,
            &self.ple_gated,
            &self.ple_gated_normed,
            &self.attn_y,
            &self.qsa_part_o,
            &self.qsa_part_m,
            &self.qsa_part_l,
            &self.idx_qk,
            &self.idx_q,
            &self.idx_scores,
            &self.sel_blocks,
            &self.engram_emb,
            &self.engram_idx,
            &self.moe_router,
            &self.moe_sgate,
            &self.moe_sgate_bf16,
            &self.moe_exp_ids,
            &self.moe_exp_w,
            &self.moe_x_rot,
            &self.moe_gu_out,
            &self.moe_mid_rot,
            &self.moe_dn_out,
            &self.moe_sh_gu,
            &self.moe_sh_mid,
            &self.moe_sh_out,
            &self.moe_smallb_n_active,
            &self.moe_smallb_slot_e,
            &self.moe_smallb_slot_off,
            &self.moe_smallb_slot_cnt,
            &self.moe_smallb_sorted_tok,
            &self.moe_smallb_tok_row_map,
            &self.moe_prefill_sorted_tok,
            &self.moe_prefill_inv_perm,
            &self.moe_prefill_n_tiles,
            &self.moe_prefill_tile_e,
            &self.moe_prefill_tile_off,
            &self.moe_prefill_tile_cnt,
            &self.slot_map_u32,
            &self.logits_f32,
            &self.argmax_part_val,
            &self.argmax_part_idx,
            &self.out_ids_u32,
            &self.taps_buf,
            &self.cauchy_x_sorted_f32,
            &self.cauchy_h_norms_f32,
            &self.cauchy_seg_order_u32,
            &self.cauchy_meta_u32,
            &self.cauchy_surv_id_u32,
        ];
        let mut seen = HashSet::with_capacity(bufs.len());
        let mut total = 0usize;
        for buf in bufs {
            if seen.insert(buf.contents_ptr() as usize) {
                total += buf.len();
            }
        }
        total
    }
}

/// Lazily-allocated Zero-Rollback Tree-GDN scratchpad (`PUPS_TREE_GDN=1` only; `None` = 0 bytes
/// when `PUPS_TREE_GDN=0`). Holds compact FP32 per-layer GDN delta outputs (`kh`, `vn`, `cum`, `g`),
/// BF16 saved QKV/PLE rows for exact path commit, QSA indexer raw staging, and `T <= 12` logits/argmax/taps.
pub struct TreeGdnScratch {
    /// Per GDN layer (`30`): `[16, 12, 128]` FP32 L2-normalized keys (`~2.95 MB` total).
    pub gdn_kh: Vec<MtlBuffer>,
    /// Per GDN layer (`30`): `[32, 12, 128]` FP32 solved delta vectors `vn` (`~5.90 MB` total).
    pub gdn_vn: Vec<MtlBuffer>,
    /// Per GDN layer (`30`): `[32, 12]` FP32 cumulative path decay `gamma` (`~46 KB` total).
    pub gdn_cum: Vec<MtlBuffer>,
    /// Per GDN layer (`30`): `[12, 32]` FP32 per-node decay gate `g` (`~46 KB` total).
    pub gdn_g: Vec<MtlBuffer>,
    /// Per GDN layer (`30`): `[12, 8192]` BF16 raw QKV inputs for zero-rollback conv commit (`~5.90 MB` total).
    pub gdn_qkv_raw: Vec<MtlBuffer>,
    /// Layer-1 PLE: `[12, 8192]` BF16 saved `gated_normed` rows for zero-rollback PLE conv commit (`~196 KB`).
    pub ple_gated_normed: MtlBuffer,
    /// Per QSA layer (`10`): `[12, 128]` BF16 raw indexer keys for accepted-path pooling (`~30 KB` total).
    pub qsa_idx_raw: Vec<MtlBuffer>,
    /// Per QSA layer (`10`): `[16, 128]` BF16 contiguous staging (`old_tail + n_acc <= 15`) for `qsa_indexer_pool_k` (`~40 KB`).
    pub qsa_idx_pool_stage: Vec<MtlBuffer>,
    /// `[12, vocab_size]` FP32 logits for tree verification (`~11.9 MB`).
    pub logits_f32: MtlBuffer,
    /// `[12, max_argmax_parts]` FP32 partial argmax values.
    pub argmax_part_val: MtlBuffer,
    /// `[12, max_argmax_parts]` u32 partial argmax indices.
    pub argmax_part_idx: MtlBuffer,
    /// `[12]` u32 greedy argmax token IDs for all tree nodes.
    pub out_ids_u32: MtlBuffer,
    /// `[12, 10240]` BF16 DFlash2 taps across all tree nodes (`~245 KB`).
    pub taps_tree: MtlBuffer,
}

impl TreeGdnScratch {
    pub const MAX_TREE_NODES: usize = crate::dflash::PUPS_TREE_MAX_NODES;

    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        num_gdn: usize,
        num_qsa: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        let t_max = Self::MAX_TREE_NODES;
        let max_argmax_parts = vocab_size.div_ceil(8192).max(32);

        let mut gdn_kh = Vec::with_capacity(num_gdn);
        let mut gdn_vn = Vec::with_capacity(num_gdn);
        let mut gdn_cum = Vec::with_capacity(num_gdn);
        let mut gdn_g = Vec::with_capacity(num_gdn);
        let mut gdn_qkv_raw = Vec::with_capacity(num_gdn);
        for _ in 0..num_gdn {
            gdn_kh.push(MtlBuffer::alloc(device, 16 * t_max * 128 * 4)?);
            gdn_vn.push(MtlBuffer::alloc(device, 32 * t_max * 128 * 4)?);
            gdn_cum.push(MtlBuffer::alloc(device, 32 * t_max * 4)?);
            gdn_g.push(MtlBuffer::alloc(device, t_max * 32 * 4)?);
            gdn_qkv_raw.push(MtlBuffer::alloc(device, t_max * 8192 * 2)?);
        }

        let mut qsa_idx_raw = Vec::with_capacity(num_qsa);
        let mut qsa_idx_pool_stage = Vec::with_capacity(num_qsa);
        for _ in 0..num_qsa {
            qsa_idx_raw.push(MtlBuffer::alloc(device, t_max * 128 * 2)?);
            qsa_idx_pool_stage.push(MtlBuffer::alloc(device, 16 * 128 * 2)?);
        }

        Ok(Self {
            gdn_kh,
            gdn_vn,
            gdn_cum,
            gdn_g,
            gdn_qkv_raw,
            ple_gated_normed: MtlBuffer::alloc(device, t_max * 8192 * 2)?,
            qsa_idx_raw,
            qsa_idx_pool_stage,
            logits_f32: MtlBuffer::alloc(device, t_max * vocab_size * 4)?,
            argmax_part_val: MtlBuffer::alloc(device, t_max * max_argmax_parts * 4)?,
            argmax_part_idx: MtlBuffer::alloc(device, t_max * max_argmax_parts * 4)?,
            out_ids_u32: MtlBuffer::alloc(device, t_max * 4)?,
            taps_tree: MtlBuffer::alloc(device, t_max * DFLASH_NUM_TAPS * 2048 * 2)?,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let gdn_b: usize = self.gdn_kh.iter().map(|b| b.len()).sum::<usize>()
            + self.gdn_vn.iter().map(|b| b.len()).sum::<usize>()
            + self.gdn_cum.iter().map(|b| b.len()).sum::<usize>()
            + self.gdn_g.iter().map(|b| b.len()).sum::<usize>()
            + self.gdn_qkv_raw.iter().map(|b| b.len()).sum::<usize>();
        let qsa_b: usize = self.qsa_idx_raw.iter().map(|b| b.len()).sum::<usize>()
            + self.qsa_idx_pool_stage.iter().map(|b| b.len()).sum::<usize>();
        gdn_b
            + qsa_b
            + self.ple_gated_normed.len()
            + self.logits_f32.len()
            + self.argmax_part_val.len()
            + self.argmax_part_idx.len()
            + self.out_ids_u32.len()
            + self.taps_tree.len()
    }
}

/// Target-side hidden-state capture hooks required by `DSpine2` (`Qwen4DSpine2DraftModel`).
///
/// Allocated lazily via [`ModelState::enable_dspine2`] ONLY when `--dspine2` / `PUPS_DSPINE2`
/// is active (`None` = 0 extra RAM, 0 extra dispatches).
pub struct DSpine2TargetHooks {
    /// `[5, 2048]` BF16 (`20 KiB`) committed target `x_mixed` at `a - 1` for layers `[20, 24, 28, 32, 36]`.
    pub aux_prev: MtlBuffer,
    /// `[MAX_VERIFY_LEN, 2048]` BF16 (`32 KiB`) staging for final `x_mixed` before `lm_head`.
    pub h_prev_stage: MtlBuffer,
    /// `[2048]` BF16 (`4 KiB`) committed final `x_mixed` at `a - 1` (`h_prev`).
    pub h_prev: MtlBuffer,
    /// `[2, 3 + MAX_VERIFY_LEN, 2048]` BF16 (`90 KiB`) rolling boundary `x_mixed` history for target
    /// GDN layers 34 (`slot 0`, `gdn_idx = 26`) and 38 (`slot 1`, `gdn_idx = 29`).
    /// Rows `[0..3)` hold `[a-3, a-2, a-1]`; rows `[3..3+T)` stage incoming/verify rows.
    pub gdn_bnd_hist: MtlBuffer,
    /// Number of valid committed boundary rows in `gdn_bnd_hist[slot, 0..3]` (`0..=3`).
    pub gdn_bnd_valid_count: usize,
    /// Pre-verify snapshot of `gdn_bnd_valid_count` for exact rollback.
    pub snap_gdn_bnd_valid_count: usize,
    /// `[5, MAX_VERIFY_LEN, 2048]` BF16 (`160 KiB`) staging for `x_mixed` entering target QSA
    /// layers `[23, 27, 31, 35, 39]` (`qsa_idx = 5..=9`).
    pub qsa_query_stage: MtlBuffer,
    /// `[5, 2048]` BF16 (`20 KiB`) committed `x_mixed` at `a - 1` entering target QSA layers `[23, 27, 31, 35, 39]`.
    pub qsa_query_prev: MtlBuffer,
    /// Tracks whether target GDN layers `gdn[26]` (layer 34) and `gdn[29]` (layer 38) were already
    /// eagerly replayed in `rollback_async` under `use_lazy_gdn`, preventing double-application of
    /// `pending_gdn_accept` on the next target forward pass.
    pub gdn_eager_flushed: [bool; 2],
}

impl DSpine2TargetHooks {
    /// Target GDN indices read by DSpine2 (`layer 34 -> gdn[26]`, `layer 38 -> gdn[29]`).
    pub const GDN_INDICES: [usize; 2] = [26, 29];
    /// Target transformer layer indices for DSpine2 GDN boundary capture.
    pub const GDN_LAYERS: [usize; 2] = [34, 38];
    /// Target transformer layer indices for DSpine2 QSA query capture (`qsa_idx = 5..=9`).
    pub const QSA_LAYERS: [usize; 5] = [23, 27, 31, 35, 39];
    /// Row stride (in rows) per GDN layer inside `gdn_bnd_hist`: `3 + MAX_VERIFY_LEN = 11`.
    pub const GDN_HIST_ROWS: usize = 3 + MAX_VERIFY_LEN;

    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let mut h = Self {
            aux_prev: MtlBuffer::alloc(device, DFLASH_NUM_TAPS * 2048 * 2)?,
            h_prev_stage: MtlBuffer::alloc(device, MAX_VERIFY_LEN * 2048 * 2)?,
            h_prev: MtlBuffer::alloc(device, 2048 * 2)?,
            gdn_bnd_hist: MtlBuffer::alloc(device, 2 * Self::GDN_HIST_ROWS * 2048 * 2)?,
            gdn_bnd_valid_count: 0,
            snap_gdn_bnd_valid_count: 0,
            qsa_query_stage: MtlBuffer::alloc(device, 5 * MAX_VERIFY_LEN * 2048 * 2)?,
            qsa_query_prev: MtlBuffer::alloc(device, 5 * 2048 * 2)?,
            gdn_eager_flushed: [false; 2],
        };
        h.reset();
        Ok(h)
    }

    pub fn reset(&mut self) {
        zero_buf(&self.aux_prev);
        zero_buf(&self.h_prev_stage);
        zero_buf(&self.h_prev);
        zero_buf(&self.gdn_bnd_hist);
        zero_buf(&self.qsa_query_stage);
        zero_buf(&self.qsa_query_prev);
        self.gdn_bnd_valid_count = 0;
        self.snap_gdn_bnd_valid_count = 0;
        self.gdn_eager_flushed = [false; 2];
    }

    /// Returns bitmask of valid boundary rows (`bit i = 1` iff row `i` in `0..3` is populated).
    #[inline]
    pub fn gdn_bnd_valid_mask(&self) -> u32 {
        let mut mask = 0u32;
        if self.gdn_bnd_valid_count >= 3 {
            mask |= 1 << 0;
        }
        if self.gdn_bnd_valid_count >= 2 {
            mask |= 1 << 1;
        }
        if self.gdn_bnd_valid_count >= 1 {
            mask |= 1 << 2;
        }
        mask
    }

    /// Returns `true` if `gdn_idx` was already eagerly replayed during `rollback_async`.
    #[inline]
    pub fn is_gdn_eager_flushed(&self, gdn_idx: usize) -> bool {
        (gdn_idx == Self::GDN_INDICES[0] && self.gdn_eager_flushed[0])
            || (gdn_idx == Self::GDN_INDICES[1] && self.gdn_eager_flushed[1])
    }

    pub fn resident_bytes(&self) -> usize {
        self.aux_prev.len()
            + self.h_prev_stage.len()
            + self.h_prev.len()
            + self.gdn_bnd_hist.len()
            + self.qsa_query_stage.len()
            + self.qsa_query_prev.len()
    }
}

/// Complete mutable inference state for one active generation sequence.
pub struct ModelState {
    pub gdn: Vec<GdnLayerState>,
    pub qsa: Vec<QsaLayerState>,
    pub ple: PleState,
    pub scratch: ScratchArena,
    /// Lazily-allocated Zero-Rollback Tree-GDN scratch (`Some` ONLY when `PUPS_TREE_GDN=1`).
    pub tree_gdn: Option<TreeGdnScratch>,
    /// Lazily-allocated DSpine2 target capture hooks (`Some` ONLY when `--dspine2` / `PUPS_DSPINE2` is active).
    pub dspine2: Option<DSpine2TargetHooks>,
    pub seq_pos: usize,
    pub snap_seq_pos: usize,
    /// Active double-buffered GDN replay log bank (`0` or `1`) for lazy speculative state commit.
    pub gdn_log_bank: usize,
    /// Deferred GDN speculative acceptance `(log_bank, n_keep)` awaiting fold into `ssm_state`.
    pub pending_gdn_accept: Option<(usize, usize)>,
}

impl ModelState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        num_layers: usize,
        max_seq: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        Self::new_with_options(device, num_layers, max_seq, vocab_size, true)
    }

    pub fn new_with_options(
        device: &ProtocolObject<dyn MTLDevice>,
        num_layers: usize,
        max_seq: usize,
        vocab_size: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        Self::new_with_hkv(device, num_layers, max_seq, None, vocab_size, enable_dflash)
    }

    /// Allocate `ModelState` with optional bounded `O(1)` GPU QSA KV capacity (`kv_gpu_tokens`)
    /// and HorizonKV Zero-Drop Cold-Tail Value Moment Residual buffers.
    pub fn new_with_hkv(
        device: &ProtocolObject<dyn MTLDevice>,
        num_layers: usize,
        max_seq: usize,
        kv_gpu_tokens: Option<usize>,
        vocab_size: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        let mut num_gdn = 0usize;
        let mut num_qsa = 0usize;
        for l in 0..num_layers {
            if (l + 1).is_multiple_of(4) {
                num_qsa += 1;
            } else {
                num_gdn += 1;
            }
        }

        let mut gdn = Vec::with_capacity(num_gdn);
        for _ in 0..num_gdn {
            gdn.push(GdnLayerState::new_with_options(device, enable_dflash)?);
        }

        let enable_hkv = kv_gpu_tokens.is_some();
        let gpu_cap = kv_gpu_tokens.unwrap_or(max_seq);

        let mut qsa = Vec::with_capacity(num_qsa);
        for _ in 0..num_qsa {
            qsa.push(QsaLayerState::new_with_hkv_options(
                device,
                max_seq,
                gpu_cap,
                DEFAULT_MAX_CHUNK,
                enable_dflash,
                enable_hkv,
            )?);
        }

        let ple = PleState::new_with_options(device, enable_dflash)?;
        let scratch = ScratchArena::new_with_options(
            device,
            DEFAULT_MAX_CHUNK,
            MAX_VERIFY_LEN,
            max_seq,
            vocab_size,
            enable_dflash,
        )?;

        Ok(Self {
            gdn,
            qsa,
            ple,
            scratch,
            tree_gdn: None,
            dspine2: None,
            seq_pos: 0,
            snap_seq_pos: 0,
            gdn_log_bank: 0,
            pending_gdn_accept: None,
        })
    }

    /// Lazily allocate Zero-Rollback Tree-GDN scratch buffers (`PUPS_TREE_GDN=1` only).
    /// No-op once allocated; never called when `PUPS_TREE_GDN=0` (0 B overhead).
    pub fn ensure_tree_gdn(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> Result<()> {
        if self.tree_gdn.is_none() {
            self.tree_gdn = Some(TreeGdnScratch::new(
                device,
                self.gdn.len(),
                self.qsa.len(),
                self.scratch.vocab_size,
            )?);
        }
        Ok(())
    }

    /// Lazily allocate DSpine2 target capture hooks (`--dspine2` / `PUPS_DSPINE2` only; ~326 KiB).
    /// No-op once allocated; never called when DSpine2 is off (0 B overhead).
    pub fn enable_dspine2(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> Result<()> {
        if self.dspine2.is_none() {
            self.dspine2 = Some(DSpine2TargetHooks::new(device)?);
        }
        Ok(())
    }

    /// Zero all recurrent states, KV cache cursors, and reset PLE n-gram context to `[248044, 248044]`.
    ///
    /// For production-sized contexts (`max_seq >= 4096`), automatically invokes
    /// [`Self::trim_idle_memory`] so idle sessions immediately release unused prefill scratch
    /// and advise unused KV/indexer pages as `MADV_FREE_REUSABLE` while keeping `O(1)` reuse.
    pub fn reset(&mut self) {
        for g in &mut self.gdn {
            g.reset();
        }
        for q in &mut self.qsa {
            q.reset();
        }
        self.ple.reset();
        if let Some(ref mut ds2) = self.dspine2 {
            ds2.reset();
        }
        self.seq_pos = 0;
        self.snap_seq_pos = 0;
        self.gdn_log_bank = 0;
        self.pending_gdn_accept = None;
        self.scratch.cauchy_prev_top1.store(u32::MAX, Ordering::Relaxed);
        self.scratch.prefer_full_logits.store(false, Ordering::Relaxed);

        if self.qsa.first().is_some_and(|q| q.max_seq >= 4096) {
            let _ = self.trim_idle_memory();
        }
    }

    /// Elastic / flexing idle memory trim (inspired by `magnitudedev/magnitude`, Apache-2.0).
    ///
    /// 1. Reclaims any active ephemeral prefill scratch pools back to decode-only capacity
    ///    (`MAX_VERIFY_LEN = 8`).
    /// 2. Advises macOS `MADV_FREE_REUSABLE` on strictly interior unused tail pages of every
    ///    `StorageModeShared` QSA KV (`k_codes`, `v_codes`, `k_scales`, `v_scales`) and sparse
    ///    indexer (`idx_pooled_k`) buffer strictly beyond the live populated prefix (or full
    ///    interior pages when idle at `offset == 0` after [`Self::reset`]).
    /// 3. Relieves macOS malloc zones (`release_free_host_memory`) when `>= 16 MiB` of KV/indexer
    ///    pages were advised.
    ///
    /// Live populated KV data is never touched, and all Metal KV buffers remain allocated for
    /// `O(1)` instant reuse with zero reallocation. Returns approximate total bytes reclaimed/advised.
    ///
    /// # Synchronization
    /// Call only when no GPU command buffer referencing `self` is in flight.
    pub fn trim_idle_memory(&mut self) -> usize {
        let mut reclaimed = 0usize;
        if self.scratch.is_prefill_allocated() {
            let device = self.scratch.tokens_u32.raw().device();
            if let Ok(freed) = self.scratch.reclaim_prefill_scratch(&device) {
                reclaimed = reclaimed.saturating_add(freed);
            }
        }

        let mut advised = 0usize;
        for q in &self.qsa {
            advised = advised.saturating_add(q.trim_unused_tail());
        }

        if advised >= 16 * 1024 * 1024 {
            let _ = crate::sysmon::release_free_host_memory();
        }

        reclaimed.saturating_add(advised)
    }

    /// Ensure `self.scratch` has prefill buffer capacity for at least `chunk_len` tokens
    /// (up to [`MAX_PREFILL_CHUNK`] = 1024).
    pub fn ensure_prefill_capacity(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        chunk_len: usize,
    ) -> Result<()> {
        self.scratch.ensure_prefill_capacity(device, chunk_len)
    }

    /// Reclaim large ephemeral prefill scratch pools back to decode-only capacity
    /// (`MAX_VERIFY_LEN = 8`), returning the exact Metal bytes freed.
    pub fn reclaim_prefill_scratch(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<usize> {
        self.scratch.reclaim_prefill_scratch(device)
    }

    /// Exact total GPU shared-memory bytes across all QSA layers (TQ4 KV caches, HKV residuals,
    /// and sparse indexer buffers).
    pub fn qsa_kv_bytes(&self) -> usize {
        self.qsa.iter().map(|q| q.resident_bytes()).sum()
    }

    /// Exact total GPU shared-memory bytes owned by this `ModelState`.
    pub fn resident_bytes(&self) -> usize {
        let gdn_b: usize = self.gdn.iter().map(|g| g.resident_bytes()).sum();
        let qsa_b = self.qsa_kv_bytes();
        let tree_b = self.tree_gdn.as_ref().map_or(0, |t| t.resident_bytes());
        let ds2_b = self.dspine2.as_ref().map_or(0, |d| d.resident_bytes());
        gdn_b + qsa_b + self.ple.resident_bytes() + self.scratch.resident_bytes() + tree_b + ds2_b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::MetalContext;

    #[test]
    fn scratch_arena_aliasing_and_dflash_options_reduce_ram() {
        let Ok(ctx) = MetalContext::new() else {
            // Headless / sandboxed test runner without Metal GPU access.
            return;
        };
        let vocab = 248_320usize;

        let state_df_4k = ModelState::new_with_options(&ctx.device, 40, 4096, vocab, true)
            .expect("ModelState(dflash=true, 4k)");
        let state_nodf_4k = ModelState::new_with_options(&ctx.device, 40, 4096, vocab, false)
            .expect("ModelState(dflash=false, 4k)");
        let state_df_8k = ModelState::new_with_options(&ctx.device, 40, 8192, vocab, true)
            .expect("ModelState(dflash=true, 8k)");

        let s = &state_df_4k.scratch;
        // Verify mutually exclusive pools share backing MTLBuffers
        assert_eq!(s.moe_dn_out.contents_ptr(), s.qkvz.contents_ptr());
        assert_eq!(s.moe_dn_out.contents_ptr(), s.hc_up.contents_ptr());
        assert_eq!(s.moe_dn_out.contents_ptr(), s.moe_gu_out.contents_ptr());

        assert_eq!(s.hc_normed.contents_ptr(), s.ple_gated.contents_ptr());
        assert_eq!(s.hc_normed.contents_ptr(), s.gdn_v.contents_ptr());
        assert_eq!(s.hc_normed.contents_ptr(), s.qsa_q_rot.contents_ptr());
        assert_eq!(s.hc_normed.contents_ptr(), s.moe_mid_rot.contents_ptr());

        assert_eq!(s.ple_gated_normed.contents_ptr(), s.qsa_gate.contents_ptr());
        assert_eq!(s.ple_gated_normed.contents_ptr(), s.gdn_q.contents_ptr());
        assert_eq!(s.ple_gated_normed.contents_ptr(), s.moe_x_rot.contents_ptr());

        assert_eq!(s.attn_y.contents_ptr(), s.idx_scores.contents_ptr());
        assert_eq!(s.attn_y.contents_ptr(), s.ple_val.contents_ptr());
        assert_eq!(s.attn_y.contents_ptr(), s.moe_sh_out.contents_ptr());

        assert_eq!(s.gdn_k.contents_ptr(), s.qsa_part_o.contents_ptr());
        assert_eq!(s.gdn_k.contents_ptr(), s.sub_out.contents_ptr());
        assert_eq!(s.gdn_k.contents_ptr(), s.moe_sh_gu.contents_ptr());

        // Verify simultaneously live buffers NEVER share a backing MTLBuffer
        // PLE stage: qkvz, ple_gated, ple_gated_normed, ple_val, h_4stream, engram_emb
        assert_ne!(s.qkvz.contents_ptr(), s.ple_gated.contents_ptr());
        assert_ne!(s.qkvz.contents_ptr(), s.ple_gated_normed.contents_ptr());
        assert_ne!(s.ple_gated.contents_ptr(), s.ple_gated_normed.contents_ptr());
        assert_ne!(s.ple_val.contents_ptr(), s.qkvz.contents_ptr());
        assert_ne!(s.ple_val.contents_ptr(), s.ple_gated.contents_ptr());
        assert_ne!(s.ple_val.contents_ptr(), s.ple_gated_normed.contents_ptr());
        // HC stage: hc_normed vs hc_up vs h_4stream vs x_mixed
        assert_ne!(s.hc_normed.contents_ptr(), s.hc_up.contents_ptr());
        assert_ne!(s.hc_normed.contents_ptr(), s.h_4stream.contents_ptr());
        assert_ne!(s.hc_up.contents_ptr(), s.x_mixed.contents_ptr());
        // QSA stage: qkvz, qsa_q_rot, qsa_gate, idx_scores/attn_y, qsa_part_o, sel_blocks
        assert_ne!(s.qsa_q_rot.contents_ptr(), s.qsa_gate.contents_ptr());
        assert_ne!(s.qsa_gate.contents_ptr(), s.attn_y.contents_ptr());
        assert_ne!(s.qsa_q_rot.contents_ptr(), s.attn_y.contents_ptr());
        assert_ne!(s.qsa_part_o.contents_ptr(), s.attn_y.contents_ptr());
        assert_ne!(s.sel_blocks.contents_ptr(), s.attn_y.contents_ptr());
        // MoE stage: moe_dn_out, moe_mid_rot, moe_x_rot, moe_sh_out, moe_sh_gu
        assert_ne!(s.moe_dn_out.contents_ptr(), s.moe_mid_rot.contents_ptr());
        assert_ne!(s.moe_dn_out.contents_ptr(), s.moe_sh_out.contents_ptr());
        assert_ne!(s.moe_gu_out.contents_ptr(), s.moe_x_rot.contents_ptr());
        assert_ne!(s.moe_gu_out.contents_ptr(), s.moe_sh_out.contents_ptr());

        // Deduplicated ScratchArena resident_bytes should be < 90 MB (down from ~159 MB unpooled)
        let scratch_df = state_df_4k.scratch.resident_bytes();
        let scratch_nodf = state_nodf_4k.scratch.resident_bytes();
        assert!(
            scratch_df < 90_000_000,
            "expected pooled ScratchArena(dflash=true) < 90 MB, got {scratch_df}"
        );
        assert!(
            scratch_nodf + 6_500_000 < scratch_df,
            "expected dflash=false to save >= 6.5 MB in ScratchArena (got nodf={scratch_nodf} vs df={scratch_df})"
        );

        // ModelState(dflash=false) saves >= 15 MB vs dflash=true (GDN replay/conv_history + PLE + logits + taps)
        let total_df_4k = state_df_4k.resident_bytes();
        let total_nodf_4k = state_nodf_4k.resident_bytes();
        let total_df_8k = state_df_8k.resident_bytes();
        assert!(
            total_nodf_4k + 15_000_000 < total_df_4k,
            "expected dflash=false to save >= 15 MB total (nodf={total_nodf_4k} vs df={total_df_4k})"
        );
        // 4k max_seq saves >= 24 MB vs 8k max_seq in QSA KV caches
        assert!(
            total_df_4k + 24_000_000 < total_df_8k,
            "expected max_seq=4096 to save >= 24 MB vs 8192 (4k={total_df_4k} vs 8k={total_df_8k})"
        );

        // Non-dflash logits_f32 is sized for 1 row while smallb scratch still supports short prompts <= 8
        assert_eq!(state_nodf_4k.scratch.max_verify, 1);
        assert_eq!(state_nodf_4k.scratch.logits_f32.len(), vocab * 4);
        assert_eq!(state_nodf_4k.scratch.taps_buf.len(), 16);
        assert_eq!(state_nodf_4k.scratch.hc_down_f32.len(), MAX_VERIFY_LEN * 256 * 4);

        // QSA idx_raw_tail is bounded by verify rollback (11 rows) / 4-token block (4 rows), not max_chunk
        assert_eq!(
            state_df_4k.qsa[0].idx_raw_tail.len(),
            (3 + MAX_VERIFY_LEN) * 128 * 2
        );
        assert_eq!(state_nodf_4k.qsa[0].idx_raw_tail.len(), 4 * 128 * 2);
    }

    fn assert_pool_aliasing_invariants(s: &ScratchArena) {
        // Mutually exclusive pools share backing MTLBuffers
        assert_eq!(s.moe_dn_out.contents_ptr(), s.qkvz.contents_ptr());
        assert_eq!(s.moe_dn_out.contents_ptr(), s.hc_up.contents_ptr());
        assert_eq!(s.moe_dn_out.contents_ptr(), s.moe_gu_out.contents_ptr());

        assert_eq!(s.hc_normed.contents_ptr(), s.ple_gated.contents_ptr());
        assert_eq!(s.hc_normed.contents_ptr(), s.gdn_v.contents_ptr());
        assert_eq!(s.hc_normed.contents_ptr(), s.qsa_q_rot.contents_ptr());
        assert_eq!(s.hc_normed.contents_ptr(), s.moe_mid_rot.contents_ptr());

        assert_eq!(s.ple_gated_normed.contents_ptr(), s.qsa_gate.contents_ptr());
        assert_eq!(s.ple_gated_normed.contents_ptr(), s.gdn_q.contents_ptr());
        assert_eq!(s.ple_gated_normed.contents_ptr(), s.moe_x_rot.contents_ptr());

        assert_eq!(s.attn_y.contents_ptr(), s.idx_scores.contents_ptr());
        assert_eq!(s.attn_y.contents_ptr(), s.ple_val.contents_ptr());
        assert_eq!(s.attn_y.contents_ptr(), s.moe_sh_out.contents_ptr());

        assert_eq!(s.gdn_k.contents_ptr(), s.qsa_part_o.contents_ptr());
        assert_eq!(s.gdn_k.contents_ptr(), s.sub_out.contents_ptr());
        assert_eq!(s.gdn_k.contents_ptr(), s.moe_sh_gu.contents_ptr());

        // Simultaneously live buffers never alias
        assert_ne!(s.qkvz.contents_ptr(), s.ple_gated.contents_ptr());
        assert_ne!(s.qkvz.contents_ptr(), s.ple_gated_normed.contents_ptr());
        assert_ne!(s.ple_gated.contents_ptr(), s.ple_gated_normed.contents_ptr());
        assert_ne!(s.ple_val.contents_ptr(), s.qkvz.contents_ptr());
        assert_ne!(s.qsa_q_rot.contents_ptr(), s.qsa_gate.contents_ptr());
        assert_ne!(s.qsa_part_o.contents_ptr(), s.attn_y.contents_ptr());
        assert_ne!(s.moe_dn_out.contents_ptr(), s.moe_mid_rot.contents_ptr());
        assert_ne!(s.moe_dn_out.contents_ptr(), s.moe_sh_out.contents_ptr());
    }

    #[test]
    fn ephemeral_prefill_scratch_reclaim_and_expand_roundtrip() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 248_320usize;

        for enable_dflash in [true, false] {
            let mut state =
                ModelState::new_with_options(&ctx.device, 40, DEFAULT_MAX_SEQ, vocab, enable_dflash)
                    .expect("ModelState::new_with_options");

            let initial_scratch = state.scratch.resident_bytes();
            let initial_total = state.resident_bytes();
            assert_eq!(state.scratch.max_chunk, DEFAULT_MAX_CHUNK);
            assert_eq!(state.scratch.max_chunk_alloc, DEFAULT_MAX_CHUNK);
            assert!(state.scratch.is_prefill_allocated());

            // Write sentinels to fixed decode/verify buffers to prove reclaim/expand never touches them
            let logits_ptr = state.scratch.logits_f32.contents_ptr();
            let taps_ptr = state.scratch.taps_buf.contents_ptr();
            let out_ids_ptr = state.scratch.out_ids_u32.contents_ptr();
            state.scratch.logits_f32.as_mut_slice::<f32>(4).copy_from_slice(&[1.25, -2.5, 3.75, 4.5]);
            state.scratch.out_ids_u32.as_mut_slice::<u32>(1)[0] = 42_1337;

            // 1. Reclaim 512 -> 8 decode-only scratch
            let freed_512 = state
                .reclaim_prefill_scratch(&ctx.device)
                .expect("reclaim_prefill_scratch(512 -> 8)");
            let decode_scratch = state.scratch.resident_bytes();
            assert_eq!(freed_512, initial_scratch - decode_scratch);
            assert!(
                freed_512 >= 71_000_000,
                "expected >= 71 MB reclaimed from chunk=512 (dflash={enable_dflash}), got {freed_512}"
            );
            assert_eq!(state.scratch.max_chunk, DEFAULT_MAX_CHUNK);
            assert_eq!(state.scratch.max_chunk_alloc, MAX_VERIFY_LEN);
            assert_eq!(state.scratch.max_prefill_tiles, 0);
            assert!(!state.scratch.is_prefill_allocated());
            assert_pool_aliasing_invariants(&state.scratch);

            // Fixed decode/verify buffers & contents remain untouched
            assert_eq!(state.scratch.logits_f32.contents_ptr(), logits_ptr);
            assert_eq!(state.scratch.taps_buf.contents_ptr(), taps_ptr);
            assert_eq!(state.scratch.out_ids_u32.contents_ptr(), out_ids_ptr);
            assert_eq!(
                state.scratch.logits_f32.as_slice::<f32>(4),
                &[1.25, -2.5, 3.75, 4.5]
            );
            assert_eq!(state.scratch.out_ids_u32.as_slice::<u32>(1)[0], 42_1337);

            // 2. Idempotent second reclaim frees 0 bytes and does not reallocate
            let h4_ptr_decode = state.scratch.h_4stream.contents_ptr();
            let freed_again = state
                .reclaim_prefill_scratch(&ctx.device)
                .expect("second reclaim_prefill_scratch");
            assert_eq!(freed_again, 0);
            assert_eq!(state.scratch.h_4stream.contents_ptr(), h4_ptr_decode);

            // 3. Partial prefill expand (e.g. 128-token prompt) allocates proportionally
            state
                .ensure_prefill_capacity(&ctx.device, 128)
                .expect("ensure_prefill_capacity(128)");
            assert_eq!(state.scratch.max_chunk, DEFAULT_MAX_CHUNK);
            assert_eq!(state.scratch.max_chunk_alloc, 128);
            assert!(state.scratch.is_prefill_allocated());
            let scratch_128 = state.scratch.resident_bytes();
            assert!(scratch_128 > decode_scratch + 15_000_000);
            assert!(scratch_128 + 50_000_000 < initial_scratch);
            assert_pool_aliasing_invariants(&state.scratch);

            // Smaller request (64 <= 128) is a zero-allocation no-op
            let h4_ptr_128 = state.scratch.h_4stream.contents_ptr();
            state
                .ensure_prefill_capacity(&ctx.device, 64)
                .expect("ensure_prefill_capacity(64) no-op");
            assert_eq!(state.scratch.max_chunk_alloc, 128);
            assert_eq!(state.scratch.h_4stream.contents_ptr(), h4_ptr_128);

            // 4. Re-expand to 512 restores exact initial byte footprint
            state
                .ensure_prefill_capacity(&ctx.device, DEFAULT_MAX_CHUNK)
                .expect("ensure_prefill_capacity(512)");
            assert_eq!(state.scratch.max_chunk_alloc, DEFAULT_MAX_CHUNK);
            assert_eq!(state.scratch.resident_bytes(), initial_scratch);
            assert_eq!(state.resident_bytes(), initial_total);
            assert_pool_aliasing_invariants(&state.scratch);

            // 5. Dynamic expansion up to MAX_PREFILL_CHUNK = 1024 (1-pass SLRU prefill)
            state
                .ensure_prefill_capacity(&ctx.device, MAX_PREFILL_CHUNK)
                .expect("ensure_prefill_capacity(1024)");
            assert_eq!(state.scratch.max_chunk, MAX_PREFILL_CHUNK);
            assert_eq!(state.scratch.max_chunk_alloc, MAX_PREFILL_CHUNK);
            assert!(state.scratch.max_prefill_tiles >= 512);
            assert_eq!(state.scratch.moe_dn_out.len(), MAX_PREFILL_CHUNK * 8 * 2048 * 4);
            assert_eq!(state.scratch.h_4stream.len(), MAX_PREFILL_CHUNK * 8192 * 2);
            assert_eq!(state.scratch.moe_prefill_sorted_tok.len(), MAX_PREFILL_CHUNK * 8 * 4);
            assert_pool_aliasing_invariants(&state.scratch);

            // Reclaiming from 1024 frees >= 144 MB while keeping fixed buffers intact
            let freed_1024 = state
                .reclaim_prefill_scratch(&ctx.device)
                .expect("reclaim_prefill_scratch(1024 -> 8)");
            assert!(
                freed_1024 >= 144_000_000,
                "expected >= 144 MB reclaimed from chunk=1024 (dflash={enable_dflash}), got {freed_1024}"
            );
            assert_eq!(state.scratch.max_chunk, MAX_PREFILL_CHUNK);
            assert_eq!(state.scratch.max_chunk_alloc, MAX_VERIFY_LEN);
            assert_eq!(state.scratch.resident_bytes(), decode_scratch);
            assert_eq!(state.scratch.logits_f32.contents_ptr(), logits_ptr);
            assert_eq!(
                state.scratch.logits_f32.as_slice::<f32>(4),
                &[1.25, -2.5, 3.75, 4.5]
            );

            // 6. Reject out-of-bounds chunk_len > MAX_PREFILL_CHUNK without mutating state
            assert!(
                state
                    .ensure_prefill_capacity(&ctx.device, MAX_PREFILL_CHUNK + 1)
                    .is_err()
            );
            assert_eq!(state.scratch.max_chunk_alloc, MAX_VERIFY_LEN);
        }

        // Constructor bounds validation
        assert!(ScratchArena::new(&ctx.device, 0, MAX_VERIFY_LEN, DEFAULT_MAX_SEQ, vocab).is_err());
        assert!(
            ScratchArena::new(
                &ctx.device,
                MAX_PREFILL_CHUNK + 1,
                MAX_VERIFY_LEN,
                DEFAULT_MAX_SEQ,
                vocab
            )
            .is_err()
        );
    }

    #[test]
    fn bounded_qsa_gpu_kv_caps_metal_bytes_at_128k() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 248_320usize;
        let max_seq = 131_072usize;
        let gpu_cap = 4096usize;

        let (bounded_qsa_bytes, bounded_kv_payload_bytes) = {
            let mut bounded =
                ModelState::new_with_hkv(&ctx.device, 40, max_seq, Some(gpu_cap), vocab, true)
                    .expect("ModelState::new_with_hkv(bounded 4k @ 128k)");
            assert_eq!(bounded.qsa.len(), 10);
            assert_eq!(bounded.qsa[0].gpu_cap, gpu_cap);
            assert_eq!(bounded.qsa[0].max_seq, max_seq);
            assert_eq!(bounded.qsa[0].k_codes.len(), 2 * gpu_cap * 128);
            assert_eq!(bounded.qsa[0].v_codes.len(), 2 * gpu_cap * 128);
            assert_eq!(bounded.qsa[0].k_scales.len(), 2 * gpu_cap * 4 * 2);
            assert_eq!(bounded.qsa[0].v_scales.len(), 2 * gpu_cap * 4 * 2);
            assert_eq!(bounded.qsa[0].idx_pooled_k.len(), (max_seq / 4) * 128 * 2);
            assert_eq!(
                bounded.qsa[0].hkv_res_v.len(),
                16 * MAX_VERIFY_LEN * 256 * 4
            );
            assert_eq!(bounded.qsa[0].hkv_res_log2z.len(), 16 * MAX_VERIFY_LEN * 4);
            assert!(
                bounded.qsa[0]
                    .hkv_res_log2z
                    .as_slice::<f32>(16 * MAX_VERIFY_LEN)
                    .iter()
                    .all(|&v| v == f32::NEG_INFINITY)
            );

            // Mutate residual buffers and verify reset() restores zeroed res_v & -inf res_log2z.
            bounded.qsa[0].hkv_res_v.as_mut_slice::<f32>(4).copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
            bounded.qsa[0].hkv_res_log2z.as_mut_slice::<f32>(4).copy_from_slice(&[0.5, 1.5, -2.0, 3.0]);
            bounded.reset();
            assert_eq!(bounded.qsa[0].hkv_res_v.as_slice::<f32>(4), &[0.0; 4]);
            assert!(
                bounded.qsa[0]
                    .hkv_res_log2z
                    .as_slice::<f32>(16 * MAX_VERIFY_LEN)
                    .iter()
                    .all(|&v| v == f32::NEG_INFINITY)
            );

            let kv_payload: usize = bounded.qsa.iter().map(|q| q.kv_payload_bytes()).sum();
            (bounded.qsa_kv_bytes(), kv_payload)
        };

        let (unbounded_qsa_bytes, unbounded_kv_payload_bytes) = {
            let unbounded = ModelState::new_with_hkv(&ctx.device, 40, max_seq, None, vocab, true)
                .expect("ModelState::new_with_hkv(unbounded @ 128k)");
            assert_eq!(unbounded.qsa[0].gpu_cap, max_seq);
            assert_eq!(unbounded.qsa[0].max_seq, max_seq);
            assert_eq!(unbounded.qsa[0].hkv_res_v.len(), 16);
            assert_eq!(unbounded.qsa[0].hkv_res_log2z.len(), 16);
            let kv_payload: usize = unbounded.qsa.iter().map(|q| q.kv_payload_bytes()).sum();
            (unbounded.qsa_kv_bytes(), kv_payload)
        };

        // Bounded TQ4 KV + HKV residual payload is O(gpu_cap) (~23.6 MB @ 4k vs ~713 MB @ 128k).
        assert!(
            bounded_kv_payload_bytes < 40_000_000,
            "expected bounded KV+HKV payload < 40 MB, got {bounded_kv_payload_bytes}"
        );
        assert!(
            unbounded_kv_payload_bytes > 350_000_000,
            "expected unbounded KV payload > 350 MB, got {unbounded_kv_payload_bytes}"
        );
        // Total QSA resident bytes (including 80 MiB full-context 128K idx_pooled_k across 10 layers)
        // saves > 680 MB vs unbounded (~107.5 MB vs ~796.9 MB).
        assert!(
            bounded_qsa_bytes < 120_000_000,
            "expected bounded total qsa_kv_bytes < 120 MB, got {bounded_qsa_bytes}"
        );
        assert!(
            unbounded_qsa_bytes > 700_000_000,
            "expected unbounded total qsa_kv_bytes > 700 MB, got {unbounded_qsa_bytes}"
        );
        assert!(
            unbounded_qsa_bytes - bounded_qsa_bytes > 680_000_000,
            "expected > 680 MB savings at 128K (bounded={bounded_qsa_bytes}, unbounded={unbounded_qsa_bytes})"
        );
    }

    #[test]
    fn qsa_hkv_residual_merge_kernel_matches_exact_softmax() {
        use bytemuck::{Pod, Zeroable};
        use half::bf16;
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct TestQsaTq4AttnParams {
            l_q: u32,
            k_cap: u32,
            k_sel: i32,
            past_len: i32,
            splits: u32,
            has_sparse: u32,
            has_gate: u32,
            scale: f32,
        }

        fn tq4_sign_cpu(g: u32) -> f32 {
            let mut h = g.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
            h ^= h >> 16;
            h = h.wrapping_mul(0x85EB_CA6B);
            h ^= h >> 13;
            if (h & 1) != 0 { 1.0 } else { -1.0 }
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

        fn sigmoid_f32(x: f32) -> f32 {
            let y = 1.0f32 / (1.0f32 + x.abs().exp());
            if x < 0.0 { y } else { 1.0 - y }
        }

        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let src = include_str!("../shaders/gdn_qsa.metal");
        ctx.compile_library(&[("gdn_qsa.metal", src)], None)
            .expect("compile gdn_qsa.metal");

        let pso_p2 = ctx
            .pipeline("qsa_tq4_attn_decode_p2")
            .expect("qsa_tq4_attn_decode_p2");
        let pso_p2_hkv = ctx
            .pipeline("qsa_tq4_attn_decode_p2_hkv")
            .expect("qsa_tq4_attn_decode_p2_hkv");

        const H: usize = 16;
        const D: usize = 256;

        for (t_len, splits, has_gate) in [(2usize, 4usize, 1u32), (1usize, 1usize, 0u32)] {
            let n_slots = H * t_len * splits;
            let mut part_o = vec![0.0f32; n_slots * D];
            let mut part_m = vec![f32::NEG_INFINITY; n_slots];
            let mut part_l = vec![0.0f32; n_slots];
            let mut gate_u16 = vec![0u16; t_len * H * D];
            let mut res_v = vec![0.0f32; H * t_len * D];
            let res_log2z_inf = vec![f32::NEG_INFINITY; H * t_len];
            let mut res_log2z_fin = vec![0.0f32; H * t_len];

            // Deterministic pseudo-random helper in [-1, 1]
            let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ ((t_len as u64) << 8) ^ (splits as u64);
            let mut next_f32 = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
            };

            for q_h in 0..H {
                for q_idx in 0..t_len {
                    let head_tok = q_h * t_len + q_idx;
                    // Test head 15 with g_l == 0.0 (pure residual fallback path) when splits > 1
                    let empty_exact = splits > 1 && q_h == 15 && q_idx == t_len - 1;
                    let mut g_max = f32::NEG_INFINITY;
                    for sp in 0..splits {
                        let slot = head_tok * splits + sp;
                        if empty_exact {
                            part_m[slot] = f32::NEG_INFINITY;
                            part_l[slot] = 0.0;
                            continue;
                        }
                        let mv = -2.0 + 4.0 * (next_f32() * 0.5 + 0.5);
                        let lv = 0.5 + 3.0 * (next_f32() * 0.5 + 0.5);
                        part_m[slot] = mv;
                        part_l[slot] = lv;
                        if mv > g_max {
                            g_max = mv;
                        }
                        for d in 0..D {
                            // Keep post-FWHT raw values bounded around [-0.2, 0.2] for tight BF16 error
                            part_o[slot * D + d] = next_f32() * 0.08 * lv;
                        }
                    }
                    for d in 0..D {
                        res_v[head_tok * D + d] = next_f32() * 0.20;
                        let g_idx = (q_idx * H + q_h) * D + d;
                        gate_u16[g_idx] = bf16::from_f32(next_f32() * 2.0).to_bits();
                    }
                    // Cover res_log2z < g_max, ~= g_max, > g_max, and empty_exact cases
                    res_log2z_fin[head_tok] = if empty_exact {
                        1.25
                    } else {
                        match q_h % 3 {
                            0 => g_max - 2.5,
                            1 => g_max + 0.25,
                            _ => g_max + 3.0,
                        }
                    };
                }
            }

            let part_o_buf = MtlBuffer::from_slice(&ctx.device, &part_o).unwrap();
            let part_m_buf = MtlBuffer::from_slice(&ctx.device, &part_m).unwrap();
            let part_l_buf = MtlBuffer::from_slice(&ctx.device, &part_l).unwrap();
            let res_v_buf = MtlBuffer::from_slice(&ctx.device, &res_v).unwrap();
            let res_log2z_inf_buf = MtlBuffer::from_slice(&ctx.device, &res_log2z_inf).unwrap();
            let res_log2z_fin_buf = MtlBuffer::from_slice(&ctx.device, &res_log2z_fin).unwrap();
            let gate_buf = MtlBuffer::from_slice(&ctx.device, &gate_u16).unwrap();

            let out_elems = H * t_len * D;
            let out_ref_buf = MtlBuffer::alloc(&ctx.device, out_elems * 2).unwrap();
            let out_hkv_inf_buf = MtlBuffer::alloc(&ctx.device, out_elems * 2).unwrap();
            let out_hkv_fin_buf = MtlBuffer::alloc(&ctx.device, out_elems * 2).unwrap();

            let params = TestQsaTq4AttnParams {
                l_q: t_len as u32,
                k_cap: 64,
                k_sel: 16,
                past_len: 0,
                splits: splits as u32,
                has_sparse: 0,
                has_gate,
                scale: 0.0625,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_p2,
                &[
                    (part_o_buf.raw(), 0),
                    (part_m_buf.raw(), 0),
                    (part_l_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_ref_buf.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&params))],
                (1, H, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_p2_hkv,
                &[
                    (part_o_buf.raw(), 0),
                    (part_m_buf.raw(), 0),
                    (part_l_buf.raw(), 0),
                    (res_v_buf.raw(), 0),
                    (res_log2z_inf_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_hkv_inf_buf.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&params))],
                (1, H, t_len),
                (32, 4, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_p2_hkv,
                &[
                    (part_o_buf.raw(), 0),
                    (part_m_buf.raw(), 0),
                    (part_l_buf.raw(), 0),
                    (res_v_buf.raw(), 0),
                    (res_log2z_fin_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_hkv_fin_buf.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&params))],
                (1, H, t_len),
                (32, 4, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            // 1. With res_log2z == -INFINITY, output must be 0.0 bit-exact with qsa_tq4_attn_decode_p2.
            let out_ref = out_ref_buf.as_slice::<u16>(out_elems);
            let out_inf = out_hkv_inf_buf.as_slice::<u16>(out_elems);
            assert_eq!(
                out_inf, out_ref,
                "res_log2z=-inf must be bit-exact with qsa_tq4_attn_decode_p2 (T={t_len}, splits={splits}, has_gate={has_gate})"
            );

            // 2. With finite (res_v, res_log2z), output must match analytical CPU online log-sum-exp merge.
            let out_fin = out_hkv_fin_buf.as_slice::<u16>(out_elems);
            let mut max_err = 0.0f32;
            for q_h in 0..H {
                for q_idx in 0..t_len {
                    let head_tok = q_h * t_len + q_idx;
                    let base = head_tok * splits;
                    let mut g_max = f32::NEG_INFINITY;
                    for sp in 0..splits {
                        g_max = g_max.max(part_m[base + sp]);
                    }
                    let mut g_l = 0.0f32;
                    let mut acc = [0.0f32; D];
                    for sp in 0..splits {
                        let lv = part_l[base + sp];
                        if lv <= 0.0 {
                            continue;
                        }
                        let w = (part_m[base + sp] - g_max).exp2();
                        g_l += w * lv;
                        for d in 0..D {
                            acc[d] += w * part_o[(base + sp) * D + d];
                        }
                    }
                    let inv_l = if g_l > 0.0 { 1.0 / g_l } else { 0.0 };
                    for x in &mut acc {
                        *x *= inv_l;
                    }
                    let mut raw_v = [0.0f32; D];
                    for blk in 0..4 {
                        let mut seg = [0.0f32; 64];
                        seg.copy_from_slice(&acc[blk * 64..(blk + 1) * 64]);
                        fwht_64_scaled_cpu(&mut seg);
                        for j in 0..64 {
                            let d = blk * 64 + j;
                            raw_v[d] = seg[j] * tq4_sign_cpu(d as u32);
                        }
                    }

                    let r_log2z = res_log2z_fin[head_tok];
                    for d in 0..D {
                        let rv = res_v[head_tok * D + d];
                        let mut merged = if g_l > 0.0 {
                            let new_m = g_max.max(r_log2z);
                            let w_exact = (g_max - new_m).exp2() * g_l;
                            let w_res = (r_log2z - new_m).exp2();
                            (raw_v[d] * w_exact + rv * w_res) / (w_exact + w_res)
                        } else {
                            rv
                        };
                        let out_idx = if has_gate != 0 {
                            let idx = (q_idx * H + q_h) * D + d;
                            let g = bf16::from_bits(gate_u16[idx]).to_f32();
                            merged *= sigmoid_f32(g);
                            idx
                        } else {
                            head_tok * D + d
                        };
                        let gpu_val = bf16::from_bits(out_fin[out_idx]).to_f32();
                        let err = (gpu_val - merged).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
            }
            assert!(
                max_err < 1e-3,
                "HKV residual merge max BF16 error {max_err} >= 1e-3 (T={t_len}, splits={splits}, has_gate={has_gate})"
            );
            // Sanity check: finite residual actually changed output vs -inf reference
            assert_ne!(out_fin, out_ref);
        }
    }

    #[test]
    fn trim_idle_memory_preserves_live_prefix_and_advises_unused_tail() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 248_320usize;
        let max_seq = 8192usize;

        let mut state = ModelState::new_with_options(&ctx.device, 40, max_seq, vocab, false)
            .expect("ModelState::new_with_options(8k)");
        assert!(state.scratch.is_prefill_allocated());

        // Populate a live prefix (e.g. 200 tokens, 50 pooled 4-token blocks) across both KV heads
        // with deterministic non-zero sentinel bytes, plus populate unused tail bytes so pages are faulted.
        let live_tokens = 200usize;
        let live_blks = live_tokens / 4;
        let gpu_cap = state.qsa[0].gpu_cap;
        assert_eq!(gpu_cap, max_seq);

        for (li, q) in state.qsa.iter_mut().enumerate() {
            q.offset = live_tokens;
            q.n_pooled = live_blks;

            let kc = q.k_codes.as_mut_slice::<u8>(2 * gpu_cap * 128);
            let vc = q.v_codes.as_mut_slice::<u8>(2 * gpu_cap * 128);
            let ks = q.k_scales.as_mut_slice::<u16>(2 * gpu_cap * 4);
            let vs = q.v_scales.as_mut_slice::<u16>(2 * gpu_cap * 4);
            for h in 0..2usize {
                let code_base = h * gpu_cap * 128;
                for i in 0..(live_tokens * 128) {
                    kc[code_base + i] = ((li * 31 + h * 17 + i) & 0xFF) as u8;
                    vc[code_base + i] = ((li * 29 + h * 13 + i + 7) & 0xFF) as u8;
                }
                // Touch a tail byte so tail pages are resident prior to trim.
                kc[code_base + (gpu_cap - 1) * 128] = 0xEE;
                vc[code_base + (gpu_cap - 1) * 128] = 0xDD;

                let scale_base = h * gpu_cap * 4;
                for i in 0..(live_tokens * 4) {
                    ks[scale_base + i] = ((li * 101 + h * 53 + i) & 0xFFFF) as u16;
                    vs[scale_base + i] = ((li * 97 + h * 47 + i + 3) & 0xFFFF) as u16;
                }
                ks[scale_base + (gpu_cap - 1) * 4] = 0xBEEF;
                vs[scale_base + (gpu_cap - 1) * 4] = 0xCAFE;
            }

            let idx_k = q.idx_pooled_k.as_mut_slice::<u16>((max_seq / 4) * 128);
            for i in 0..(live_blks * 128) {
                idx_k[i] = ((li * 71 + i + 11) & 0xFFFF) as u16;
            }
            idx_k[(max_seq / 4 - 1) * 128] = 0xABCD;
        }

        let kc_ptr_before = state.qsa[0].k_codes.contents_ptr();
        let idx_ptr_before = state.qsa[0].idx_pooled_k.contents_ptr();

        // 1. Trim while live prefix is active: reclaims prefill scratch + advises unused tail pages.
        let trimmed_live = state.trim_idle_memory();
        assert!(
            !state.scratch.is_prefill_allocated(),
            "trim_idle_memory must reclaim active prefill scratch"
        );
        assert!(
            trimmed_live >= 71_000_000,
            "expected >= 71 MB reclaimed/advised (prefill scratch + unused KV tail), got {trimmed_live}"
        );
        // Zero Metal KV buffer reallocation (O(1) instant reuse).
        assert_eq!(state.qsa[0].k_codes.contents_ptr(), kc_ptr_before);
        assert_eq!(state.qsa[0].idx_pooled_k.contents_ptr(), idx_ptr_before);

        // Verify 100% bit-exact preservation of EVERY live populated prefix byte across both heads
        // and all 10 QSA layers!
        for (li, q) in state.qsa.iter().enumerate() {
            let kc = q.k_codes.as_slice::<u8>(2 * gpu_cap * 128);
            let vc = q.v_codes.as_slice::<u8>(2 * gpu_cap * 128);
            let ks = q.k_scales.as_slice::<u16>(2 * gpu_cap * 4);
            let vs = q.v_scales.as_slice::<u16>(2 * gpu_cap * 4);
            for h in 0..2usize {
                let code_base = h * gpu_cap * 128;
                for i in 0..(live_tokens * 128) {
                    assert_eq!(
                        kc[code_base + i],
                        ((li * 31 + h * 17 + i) & 0xFF) as u8,
                        "k_codes live prefix corrupted at layer={li} head={h} idx={i}"
                    );
                    assert_eq!(
                        vc[code_base + i],
                        ((li * 29 + h * 13 + i + 7) & 0xFF) as u8,
                        "v_codes live prefix corrupted at layer={li} head={h} idx={i}"
                    );
                }
                let scale_base = h * gpu_cap * 4;
                for i in 0..(live_tokens * 4) {
                    assert_eq!(
                        ks[scale_base + i],
                        ((li * 101 + h * 53 + i) & 0xFFFF) as u16,
                        "k_scales live prefix corrupted at layer={li} head={h} idx={i}"
                    );
                    assert_eq!(
                        vs[scale_base + i],
                        ((li * 97 + h * 47 + i + 3) & 0xFFFF) as u16,
                        "v_scales live prefix corrupted at layer={li} head={h} idx={i}"
                    );
                }
            }
            let idx_k = q.idx_pooled_k.as_slice::<u16>((max_seq / 4) * 128);
            for i in 0..(live_blks * 128) {
                assert_eq!(
                    idx_k[i],
                    ((li * 71 + i + 11) & 0xFFFF) as u16,
                    "idx_pooled_k live prefix corrupted at layer={li} idx={i}"
                );
            }
        }

        // 2. Call trim_idle_memory again with scratch already decode-only to verify QSA tail advising alone.
        let advised_tail_only = state.trim_idle_memory();
        #[cfg(target_os = "macos")]
        {
            // Across 10 layers @ max_seq=8192 with 200 live tokens (~7992 unused tokens):
            // ~40 MB of k/v_codes + ~2.5 MB of k/v_scales + ~4.8 MB of idx_pooled_k -> > 40 MB advised.
            assert!(
                advised_tail_only >= 40 * 1024 * 1024,
                "expected >= 40 MiB unused QSA KV/indexer tail advised on macOS, got {advised_tail_only}"
            );
        }

        // 3. Reset clears offsets and trims full interior KV/indexer pages while preserving buffers for O(1) reuse.
        state.reset();
        assert_eq!(state.qsa[0].offset, 0);
        assert_eq!(state.qsa[0].n_pooled, 0);
        assert_eq!(state.qsa[0].k_codes.contents_ptr(), kc_ptr_before);
        let advised_idle = state.trim_idle_memory();
        #[cfg(target_os = "macos")]
        {
            assert!(
                advised_idle > advised_tail_only,
                "full idle trim ({advised_idle}) should advise more pages than partial tail trim ({advised_tail_only})"
            );
        }

        // Writing back into trimmed buffers works immediately with zero reallocation.
        state.qsa[0].k_codes.as_mut_slice::<u8>(64).fill(0x5A);
        assert!(
            state.qsa[0]
                .k_codes
                .as_slice::<u8>(64)
                .iter()
                .all(|&b| b == 0x5A)
        );
    }
}
