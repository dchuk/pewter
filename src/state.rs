//! Pre-allocated static GPU state arena for `Pack-of-Pups` (zero per-token allocations).
//!
//! Holds:
//! - 30 GDN recurrent layer states (ping-pong conv states + FP32 SSM states + verify replay buffers)
//! - 10 QSA TurboQuant-4 KV caches + sparse indexer pooled K & tail buffers + rollback snapshots
//! - Layer-1 PLE n-gram context & dilated conv1d state + rollback history
//! - `ScratchArena` for all activations up to `max_chunk` (default 512) and `max_verify` (8)

use std::collections::HashSet;

use anyhow::{Result, bail};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

use crate::engram::ENGRAM_EOS_ID;
use crate::metal::MtlBuffer;

/// Default maximum prefill chunk length allocated in `ScratchArena`.
pub const DEFAULT_MAX_CHUNK: usize = 512;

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
    /// `[8, 16, 128]` BF16 saved L2-normed K for exact `gdn_replay_ssm(keep)` rollback.
    pub replay_k: MtlBuffer,
    /// `[8, 32, 128]` BF16 saved V for exact `gdn_replay_ssm(keep)` rollback.
    pub replay_v: MtlBuffer,
    /// `[8, 32]` FP32 saved decay gate `g` for exact `gdn_replay_ssm(keep)` rollback.
    pub replay_g: MtlBuffer,
    /// `[8, 32]` FP32 saved update rate `beta` for exact `gdn_replay_ssm(keep)` rollback.
    pub replay_beta: MtlBuffer,
}

impl GdnLayerState {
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
                MtlBuffer::alloc(device, MAX_VERIFY_LEN * 16 * 128 * 2)?,
                MtlBuffer::alloc(device, MAX_VERIFY_LEN * 32 * 128 * 2)?,
                MtlBuffer::alloc(device, MAX_VERIFY_LEN * 32 * 4)?,
                MtlBuffer::alloc(device, MAX_VERIFY_LEN * 32 * 4)?,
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
    /// Allocated KV token capacity (multiple of 4, default 8192).
    pub max_seq: usize,
    /// `[2, max_seq, 128]` u8 packed 4-bit Hadamard-domain K codes.
    pub k_codes: MtlBuffer,
    /// `[2, max_seq, 128]` u8 packed 4-bit Hadamard-domain V codes.
    pub v_codes: MtlBuffer,
    /// `[2, max_seq, 4]` f16 per-64-dim block K RMS scales.
    pub k_scales: MtlBuffer,
    /// `[2, max_seq, 4]` f16 per-64-dim block V RMS scales.
    pub v_scales: MtlBuffer,
    /// `[max_seq / 4, 128]` BF16 pooled, normalized, RoPE'd indexer keys.
    pub idx_pooled_k: MtlBuffer,
    /// `[3 + max_chunk, 128]` BF16 trailing `< 4` incomplete raw indexer keys + staging.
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
        if max_seq < 64 || !max_seq.is_multiple_of(4) {
            bail!("QsaLayerState max_seq must be >= 64 and divisible by 4, got {max_seq}");
        }
        Ok(Self {
            max_seq,
            k_codes: MtlBuffer::alloc(device, 2 * max_seq * 128)?,
            v_codes: MtlBuffer::alloc(device, 2 * max_seq * 128)?,
            k_scales: MtlBuffer::alloc(device, 2 * max_seq * 4 * 2)?,
            v_scales: MtlBuffer::alloc(device, 2 * max_seq * 4 * 2)?,
            idx_pooled_k: MtlBuffer::alloc(device, (max_seq / 4) * 128 * 2)?,
            idx_raw_tail: MtlBuffer::alloc(device, (3 + max_chunk) * 128 * 2)?,
            offset: 0,
            n_pooled: 0,
            tail_len: 0,
            snap_offset: 0,
            snap_n_pooled: 0,
            snap_tail_len: 0,
            snap_raw_tail_backup: Vec::with_capacity((3 + MAX_VERIFY_LEN) * 128),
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
    }

    pub fn resident_bytes(&self) -> usize {
        self.k_codes.len()
            + self.v_codes.len()
            + self.k_scales.len()
            + self.v_scales.len()
            + self.idx_pooled_k.len()
            + self.idx_raw_tail.len()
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

/// Pre-allocated activation scratchpad shared across all 40 layers (zero per-step allocations).
pub struct ScratchArena {
    pub max_chunk: usize,
    pub max_verify: usize,
    pub max_seq: usize,
    pub vocab_size: usize,
    pub max_prefill_tiles: usize,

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
        let max_blks = max_seq / 4;
        let max_prefill_tiles = (256 + (max_chunk * 8) / 32).max(512);
        let max_argmax_parts = vocab_size.div_ceil(8192).max(32);
        let logits_verify = if enable_dflash { max_verify } else { 1 };
        // Short prompts (2 <= T <= 8) still use small-batch HC and QSA split-KV scratch
        // even when DFlash2 verification is disabled.
        let smallb_verify = max_verify.max(MAX_VERIFY_LEN);

        // Strictly non-overlapping activation scratch pools (verified against `src/model.rs`
        // stage liveness & barrier chains across PLE, HC, GDN, QSA, and MoE):
        //
        // - pool_a (~33.6 MB @ chunk=512): moe_dn_out (33.6M), moe_gu_out (16.8M, separated
        //   from moe_dn_out by barrier(moe_mid_rot)), qkvz (12.6M), hc_up (8.4M)
        // - pool_b (~8.4 MB): hc_normed (8.4M), ple_gated (8.4M), gdn_v (4.2M),
        //   qsa_q_rot (4.2M), moe_mid_rot (4.2M)
        // - pool_c (~8.4 MB): ple_gated_normed (8.4M), qsa_gate (4.2M), gdn_q (2.1M),
        //   moe_x_rot (2.1M)
        // - pool_d (~4.2 MB @ seq<=8192): attn_y (4.2M), idx_scores (2.1M@4k / 4.2M@8k,
        //   separated from attn_y by barrier(sel_blocks)), ple_val (2.1M), moe_sh_out (2.1M)
        // - pool_e (~2.1 MB): gdn_k (2.1M), qsa_part_o (2.1M), sub_out (2.1M, separated
        //   from gdn_k / qsa_part_o by barrier(attn_y)), moe_sh_gu (1.05M)
        let pool_a_bytes = (max_chunk * 8 * 2048 * 4).max(max_chunk * 12288 * 2);
        let pool_b_bytes = (max_chunk * 8192 * 2).max(max_chunk * 8 * 512 * 2);
        let pool_c_bytes = max_chunk * 8192 * 2;
        let pool_d_bytes = (max_chunk * 4096 * 2).max(max_chunk * max_blks * 4);
        let pool_e_bytes = (max_chunk * 2048 * 2).max(16 * smallb_verify * 16 * 256 * 4);

        let pool_a = MtlBuffer::alloc(device, pool_a_bytes)?;
        let pool_b = MtlBuffer::alloc(device, pool_b_bytes)?;
        let pool_c = MtlBuffer::alloc(device, pool_c_bytes)?;
        let pool_d = MtlBuffer::alloc(device, pool_d_bytes)?;
        let pool_e = MtlBuffer::alloc(device, pool_e_bytes)?;

        let taps_buf = if enable_dflash {
            MtlBuffer::alloc(device, max_verify * DFLASH_NUM_TAPS * 2048 * 2)?
        } else {
            MtlBuffer::alloc(device, 16)?
        };

        Ok(Self {
            max_chunk,
            max_verify: logits_verify,
            max_seq,
            vocab_size,
            max_prefill_tiles,

            tokens_u32: MtlBuffer::alloc(device, max_chunk * 4)?,
            h_4stream: MtlBuffer::alloc(device, max_chunk * 8192 * 2)?,
            hc_normed: pool_b.clone(),
            hc_inj_w: MtlBuffer::alloc(device, max_chunk * 4 * 2)?,
            hc_down_f32: MtlBuffer::alloc(device, smallb_verify * 256 * 4)?,
            hc_down_bf16: MtlBuffer::alloc(device, max_chunk * 256 * 2)?,
            hc_up: pool_a.clone(),
            x_mixed: MtlBuffer::alloc(device, max_chunk * 2048 * 2)?,
            sub_out: pool_e.clone(),

            qkvz: pool_a.clone(),
            gdn_q: pool_c.clone(),
            gdn_k: pool_e.clone(),
            gdn_v: pool_b.clone(),
            gdn_ab: MtlBuffer::alloc(device, max_chunk * 64 * 2)?,
            gdn_g: MtlBuffer::alloc(device, max_chunk * 32 * 4)?,
            gdn_beta: MtlBuffer::alloc(device, max_chunk * 32 * 4)?,
            qsa_q_rot: pool_b.clone(),
            qsa_gate: pool_c.clone(),
            ple_val: pool_d.clone(),
            ple_gated: pool_b.clone(),
            ple_gated_normed: pool_c.clone(),

            attn_y: pool_d.clone(),
            qsa_part_o: pool_e.clone(),
            qsa_part_m: MtlBuffer::alloc(device, 16 * smallb_verify * 16 * 4)?,
            qsa_part_l: MtlBuffer::alloc(device, 16 * smallb_verify * 16 * 4)?,
            idx_qk: MtlBuffer::alloc(device, max_chunk * 640 * 2)?,
            idx_q: MtlBuffer::alloc(device, max_chunk * 4 * 128 * 2)?,
            idx_scores: pool_d.clone(),
            sel_blocks: MtlBuffer::alloc(device, max_chunk * QSA_K_SEL * 4)?,

            engram_emb: MtlBuffer::alloc(device, max_chunk * 2048 * 2)?,
            engram_idx: MtlBuffer::alloc(device, max_chunk * 16 * 4)?,

            moe_router: MtlBuffer::alloc(device, max_chunk * 256 * 4)?,
            moe_sgate: MtlBuffer::alloc(device, max_chunk * 4)?,
            moe_sgate_bf16: MtlBuffer::alloc(device, max_chunk * 2)?,
            moe_exp_ids: MtlBuffer::alloc(device, max_chunk * 8 * 4)?,
            moe_exp_w: MtlBuffer::alloc(device, max_chunk * 8 * 4)?,
            moe_x_rot: pool_c,
            moe_gu_out: pool_a.clone(),
            moe_mid_rot: pool_b,
            moe_dn_out: pool_a,
            moe_sh_gu: pool_e,
            moe_sh_mid: MtlBuffer::alloc(device, max_chunk * 512 * 2)?,
            moe_sh_out: pool_d,

            moe_smallb_n_active: MtlBuffer::alloc(device, 4)?,
            moe_smallb_slot_e: MtlBuffer::alloc(device, 16 * 8 * 2)?,
            moe_smallb_slot_off: MtlBuffer::alloc(device, 16 * 8 * 2)?,
            moe_smallb_slot_cnt: MtlBuffer::alloc(device, 16 * 8 * 2)?,
            moe_smallb_sorted_tok: MtlBuffer::alloc(device, 16 * 8)?,
            moe_smallb_tok_row_map: MtlBuffer::alloc(device, 16 * 8)?,

            moe_prefill_sorted_tok: MtlBuffer::alloc(device, max_chunk * 8 * 4)?,
            moe_prefill_inv_perm: MtlBuffer::alloc(device, max_chunk * 8 * 4)?,
            moe_prefill_n_tiles: MtlBuffer::alloc(device, 3 * 4)?,
            moe_prefill_tile_e: MtlBuffer::alloc(device, max_prefill_tiles * 2)?,
            moe_prefill_tile_off: MtlBuffer::alloc(device, max_prefill_tiles * 4)?,
            moe_prefill_tile_cnt: MtlBuffer::alloc(device, max_prefill_tiles * 2)?,

            slot_map_u32: MtlBuffer::alloc(device, 256 * 4)?,

            logits_f32: MtlBuffer::alloc(device, logits_verify * vocab_size * 4)?,
            argmax_part_val: MtlBuffer::alloc(device, logits_verify * max_argmax_parts * 4)?,
            argmax_part_idx: MtlBuffer::alloc(device, logits_verify * max_argmax_parts * 4)?,
            out_ids_u32: MtlBuffer::alloc(device, logits_verify * 4)?,
            taps_buf,
        })
    }

    /// Exact unique resident Metal bytes owned by this `ScratchArena` (deduplicated across aliased pools).
    pub fn resident_bytes(&self) -> usize {
        let bufs: [&MtlBuffer; 61] = [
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

/// Complete mutable inference state for one active generation sequence.
pub struct ModelState {
    pub gdn: Vec<GdnLayerState>,
    pub qsa: Vec<QsaLayerState>,
    pub ple: PleState,
    pub scratch: ScratchArena,
    pub seq_pos: usize,
    pub snap_seq_pos: usize,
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

        let mut qsa = Vec::with_capacity(num_qsa);
        for _ in 0..num_qsa {
            qsa.push(QsaLayerState::new(device, max_seq, DEFAULT_MAX_CHUNK)?);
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
            seq_pos: 0,
            snap_seq_pos: 0,
        })
    }

    /// Zero all recurrent states, KV cache cursors, and reset PLE n-gram context to `[248044, 248044]`.
    pub fn reset(&mut self) {
        for g in &mut self.gdn {
            g.reset();
        }
        for q in &mut self.qsa {
            q.reset();
        }
        self.ple.reset();
        self.seq_pos = 0;
        self.snap_seq_pos = 0;
    }

    /// Exact total GPU shared-memory bytes owned by this `ModelState`.
    pub fn resident_bytes(&self) -> usize {
        let gdn_b: usize = self.gdn.iter().map(|g| g.resident_bytes()).sum();
        let qsa_b: usize = self.qsa.iter().map(|q| q.resident_bytes()).sum();
        gdn_b + qsa_b + self.ple.resident_bytes() + self.scratch.resident_bytes()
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
    }
}
