//! Bit-exact hybrid Prefix Checkpoint Bank ("Session Bank") for `pups serve`.
//!
//! Snapshots and restores the complete hybrid inference state (30 GDN recurrent + conv layers,
//! 10 QSA TQ4 Hadamard KV caches + sparse indexer state, Layer-1 PLE n-gram/conv state, and
//! optional DFlash2 KV ring + shortlist) into plain CPU RAM so:
//! - Repeated system prompts + tool definitions restore in ~10-15 ms instead of ~4.4 s cold prefill.
//! - Multiple concurrent agent sessions / tabs share one `pups serve` without thrashing each other.

use crate::dflash::{DFLASH_LAYERS, DFLASH_RING_CAP, DFlashRingState, DFlashShortlist};
use crate::state::ModelState;

/// Default number of cached hybrid prefix checkpoints (0 disables checkpointing).
pub const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;

struct GdnLayerSnap {
    conv_state: Vec<u8>,
    ssm_state: Vec<u8>,
}

struct QsaLayerSnap {
    offset: usize,
    n_pooled: usize,
    tail_len: usize,
    /// Per-head populated K codes `[head0_bytes, head1_bytes]` (`offset * 128` each).
    k_codes_h0: Vec<u8>,
    k_codes_h1: Vec<u8>,
    v_codes_h0: Vec<u8>,
    v_codes_h1: Vec<u8>,
    /// Per-head populated K/V scales (`offset * 4 * 2` bytes each).
    k_scales_h0: Vec<u8>,
    k_scales_h1: Vec<u8>,
    v_scales_h0: Vec<u8>,
    v_scales_h1: Vec<u8>,
    /// Populated pooled indexer keys (`n_pooled * 128 * 2` bytes).
    idx_pooled_k: Vec<u8>,
    /// Populated trailing raw indexer keys (`tail_len * 128 * 2` bytes).
    idx_raw_tail: Vec<u8>,
}

struct PleSnap {
    ngram_ctx: [i64; 2],
    conv_state: Vec<u8>,
}

struct ModelStateSnap {
    seq_pos: usize,
    gdn: Vec<GdnLayerSnap>,
    qsa: Vec<QsaLayerSnap>,
    ple: PleSnap,
}

struct DFlashSnap {
    ctx_len: usize,
    write_head: usize,
    seq_pos: usize,
    /// Per-layer populated ring K/V bytes (`[2, rows, 128]` bf16 where `rows = ctx_len` if unwrapped else `DFLASH_RING_CAP`).
    ring_k: Vec<Vec<u8>>,
    ring_v: Vec<Vec<u8>>,
    full_ring: bool,
    shortlist_tiles: Vec<u32>,
    shortlist_bits: Vec<u64>,
}

struct PrefixCheckpoint {
    tokens: Vec<u32>,
    pinned: bool,
    last_used_tick: u64,
    hits: u64,
    byte_size: usize,
    model: ModelStateSnap,
    dflash: Option<DFlashSnap>,
}

impl ModelStateSnap {
    fn capture(state: &ModelState) -> (Self, usize) {
        let mut bytes = 0usize;

        let mut gdn = Vec::with_capacity(state.gdn.len());
        for g in &state.gdn {
            let cs = g.conv_state.as_slice::<u8>(g.conv_state.len()).to_vec();
            let ss = g.ssm_state.as_slice::<u8>(g.ssm_state.len()).to_vec();
            bytes += cs.len() + ss.len();
            gdn.push(GdnLayerSnap {
                conv_state: cs,
                ssm_state: ss,
            });
        }

        let mut qsa = Vec::with_capacity(state.qsa.len());
        for q in &state.qsa {
            let off = q.offset;
            let code_len = off * 128;
            let code_stride = q.max_seq * 128;
            let scale_len = off * 4 * 2;
            let scale_stride = q.max_seq * 4 * 2;
            let pooled_len = q.n_pooled * 128 * 2;
            let tail_bytes = q.tail_len * 128 * 2;

            let kc = q.k_codes.as_slice::<u8>(q.k_codes.len());
            let vc = q.v_codes.as_slice::<u8>(q.v_codes.len());
            let ks = q.k_scales.as_slice::<u8>(q.k_scales.len());
            let vs = q.v_scales.as_slice::<u8>(q.v_scales.len());

            let k_codes_h0 = kc[..code_len].to_vec();
            let k_codes_h1 = kc[code_stride..code_stride + code_len].to_vec();
            let v_codes_h0 = vc[..code_len].to_vec();
            let v_codes_h1 = vc[code_stride..code_stride + code_len].to_vec();
            let k_scales_h0 = ks[..scale_len].to_vec();
            let k_scales_h1 = ks[scale_stride..scale_stride + scale_len].to_vec();
            let v_scales_h0 = vs[..scale_len].to_vec();
            let v_scales_h1 = vs[scale_stride..scale_stride + scale_len].to_vec();
            let idx_pooled_k = q.idx_pooled_k.as_slice::<u8>(pooled_len).to_vec();
            let idx_raw_tail = q.idx_raw_tail.as_slice::<u8>(tail_bytes).to_vec();

            bytes += k_codes_h0.len()
                + k_codes_h1.len()
                + v_codes_h0.len()
                + v_codes_h1.len()
                + k_scales_h0.len()
                + k_scales_h1.len()
                + v_scales_h0.len()
                + v_scales_h1.len()
                + idx_pooled_k.len()
                + idx_raw_tail.len();

            qsa.push(QsaLayerSnap {
                offset: q.offset,
                n_pooled: q.n_pooled,
                tail_len: q.tail_len,
                k_codes_h0,
                k_codes_h1,
                v_codes_h0,
                v_codes_h1,
                k_scales_h0,
                k_scales_h1,
                v_scales_h0,
                v_scales_h1,
                idx_pooled_k,
                idx_raw_tail,
            });
        }

        let ple_conv = state
            .ple
            .conv_state
            .as_slice::<u8>(state.ple.conv_state.len())
            .to_vec();
        bytes += ple_conv.len();

        (
            Self {
                seq_pos: state.seq_pos,
                gdn,
                qsa,
                ple: PleSnap {
                    ngram_ctx: state.ple.ngram_ctx,
                    conv_state: ple_conv,
                },
            },
            bytes,
        )
    }

    fn restore(&self, state: &mut ModelState) {
        state.seq_pos = self.seq_pos;
        state.snap_seq_pos = self.seq_pos;

        for (dst, src) in state.gdn.iter_mut().zip(self.gdn.iter()) {
            dst.conv_state
                .as_mut_slice::<u8>(src.conv_state.len())
                .copy_from_slice(&src.conv_state);
            dst.ssm_state
                .as_mut_slice::<u8>(src.ssm_state.len())
                .copy_from_slice(&src.ssm_state);
        }

        for (dst, src) in state.qsa.iter_mut().zip(self.qsa.iter()) {
            dst.offset = src.offset;
            dst.n_pooled = src.n_pooled;
            dst.tail_len = src.tail_len;
            dst.snap_offset = src.offset;
            dst.snap_n_pooled = src.n_pooled;
            dst.snap_tail_len = src.tail_len;
            dst.snap_raw_tail_backup.clear();

            let code_len = src.k_codes_h0.len();
            let code_stride = dst.max_seq * 128;
            let scale_len = src.k_scales_h0.len();
            let scale_stride = dst.max_seq * 4 * 2;

            if code_len > 0 {
                let kc = dst.k_codes.as_mut_slice::<u8>(dst.k_codes.len());
                kc[..code_len].copy_from_slice(&src.k_codes_h0);
                kc[code_stride..code_stride + code_len].copy_from_slice(&src.k_codes_h1);

                let vc = dst.v_codes.as_mut_slice::<u8>(dst.v_codes.len());
                vc[..code_len].copy_from_slice(&src.v_codes_h0);
                vc[code_stride..code_stride + code_len].copy_from_slice(&src.v_codes_h1);

                let ks = dst.k_scales.as_mut_slice::<u8>(dst.k_scales.len());
                ks[..scale_len].copy_from_slice(&src.k_scales_h0);
                ks[scale_stride..scale_stride + scale_len].copy_from_slice(&src.k_scales_h1);

                let vs = dst.v_scales.as_mut_slice::<u8>(dst.v_scales.len());
                vs[..scale_len].copy_from_slice(&src.v_scales_h0);
                vs[scale_stride..scale_stride + scale_len].copy_from_slice(&src.v_scales_h1);
            }
            if !src.idx_pooled_k.is_empty() {
                dst.idx_pooled_k
                    .as_mut_slice::<u8>(src.idx_pooled_k.len())
                    .copy_from_slice(&src.idx_pooled_k);
            }
            if !src.idx_raw_tail.is_empty() {
                dst.idx_raw_tail
                    .as_mut_slice::<u8>(src.idx_raw_tail.len())
                    .copy_from_slice(&src.idx_raw_tail);
            }
        }

        state.ple.ngram_ctx = self.ple.ngram_ctx;
        state.ple.snap_ngram_hist.clear();
        state
            .ple
            .conv_state
            .as_mut_slice::<u8>(self.ple.conv_state.len())
            .copy_from_slice(&self.ple.conv_state);
    }
}

impl DFlashSnap {
    fn capture(ring: &DFlashRingState, shortlist: &DFlashShortlist) -> (Self, usize) {
        let mut bytes = 0usize;
        let full_ring = ring.ctx_len >= DFLASH_RING_CAP || ring.write_head < ring.ctx_len;
        let head_stride = DFLASH_RING_CAP * 128 * 2;
        let copy_len = if full_ring {
            head_stride
        } else {
            ring.ctx_len * 128 * 2
        };

        let mut ring_k = Vec::with_capacity(DFLASH_LAYERS);
        let mut ring_v = Vec::with_capacity(DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
            let k_raw = ring.ring_k[l].as_slice::<u8>(ring.ring_k[l].len());
            let v_raw = ring.ring_v[l].as_slice::<u8>(ring.ring_v[l].len());
            let mut ks = Vec::with_capacity(copy_len * 2);
            let mut vs = Vec::with_capacity(copy_len * 2);
            if full_ring {
                ks.extend_from_slice(k_raw);
                vs.extend_from_slice(v_raw);
            } else {
                ks.extend_from_slice(&k_raw[..copy_len]);
                ks.extend_from_slice(&k_raw[head_stride..head_stride + copy_len]);
                vs.extend_from_slice(&v_raw[..copy_len]);
                vs.extend_from_slice(&v_raw[head_stride..head_stride + copy_len]);
            }
            bytes += ks.len() + vs.len();
            ring_k.push(ks);
            ring_v.push(vs);
        }

        let (shortlist_tiles, shortlist_bits) = shortlist.snapshot();
        bytes += shortlist_tiles.len() * 4 + shortlist_bits.len() * 8;

        (
            Self {
                ctx_len: ring.ctx_len,
                write_head: ring.write_head,
                seq_pos: ring.seq_pos,
                ring_k,
                ring_v,
                full_ring,
                shortlist_tiles,
                shortlist_bits,
            },
            bytes,
        )
    }

    fn restore(&self, ring: &mut DFlashRingState, shortlist: &mut DFlashShortlist) {
        ring.ctx_len = self.ctx_len;
        ring.write_head = self.write_head;
        ring.seq_pos = self.seq_pos;
        let head_stride = DFLASH_RING_CAP * 128 * 2;

        for l in 0..DFLASH_LAYERS {
            let k_dst = ring.ring_k[l].as_mut_slice::<u8>(ring.ring_k[l].len());
            let v_dst = ring.ring_v[l].as_mut_slice::<u8>(ring.ring_v[l].len());
            if self.full_ring {
                k_dst.copy_from_slice(&self.ring_k[l]);
                v_dst.copy_from_slice(&self.ring_v[l]);
            } else {
                let half = self.ring_k[l].len() / 2;
                if half > 0 {
                    k_dst[..half].copy_from_slice(&self.ring_k[l][..half]);
                    k_dst[head_stride..head_stride + half].copy_from_slice(&self.ring_k[l][half..]);
                    v_dst[..half].copy_from_slice(&self.ring_v[l][..half]);
                    v_dst[head_stride..head_stride + half].copy_from_slice(&self.ring_v[l][half..]);
                }
            }
        }
        shortlist.restore(&self.shortlist_tiles, &self.shortlist_bits);
    }
}

/// Bounded LRU bank of hybrid prefix checkpoints (`ModelState` + optional `DFlash2` ring).
pub struct PrefixCheckpointBank {
    max_slots: usize,
    tick: u64,
    total_restores: u64,
    total_saved_tokens: u64,
    slots: Vec<PrefixCheckpoint>,
}

impl PrefixCheckpointBank {
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots,
            tick: 0,
            total_restores: 0,
            total_saved_tokens: 0,
            slots: Vec::with_capacity(max_slots),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn total_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.byte_size).sum()
    }

    pub fn total_restores(&self) -> u64 {
        self.total_restores
    }

    pub fn total_saved_tokens(&self) -> u64 {
        self.total_saved_tokens
    }

    pub fn has_exact(&self, tokens: &[u32]) -> bool {
        self.slots.iter().any(|s| s.tokens.as_slice() == tokens)
    }

    /// Find the checkpoint with the longest strict prefix matching `prompt_ids`.
    pub fn find_longest_prefix(&self, prompt_ids: &[u32]) -> Option<usize> {
        if self.max_slots == 0 || prompt_ids.is_empty() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, cp) in self.slots.iter().enumerate() {
            let n = cp.tokens.len();
            if n > 0 && n < prompt_ids.len() && prompt_ids.starts_with(&cp.tokens) {
                if best.is_none_or(|(_, best_len)| n > best_len) {
                    best = Some((idx, n));
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Restore checkpoint `idx` bit-exactly into `state` (+ optional DFlash2 ring/shortlist).
    /// Returns the restored token prefix.
    pub fn restore(
        &mut self,
        idx: usize,
        state: &mut ModelState,
        df_ring: Option<&mut DFlashRingState>,
        df_shortlist: Option<&mut DFlashShortlist>,
    ) -> Vec<u32> {
        self.tick += 1;
        let cp = &mut self.slots[idx];
        cp.last_used_tick = self.tick;
        cp.hits += 1;
        cp.model.restore(state);
        if let (Some(snap_df), Some(ring), Some(sl)) = (cp.dflash.as_ref(), df_ring, df_shortlist) {
            snap_df.restore(ring, sl);
        }
        let toks = cp.tokens.clone();
        self.total_restores += 1;
        self.total_saved_tokens += toks.len() as u64;
        toks
    }

    /// Capture and store the current inference state under `tokens`.
    /// When `pinned == true` (e.g., system prompt + tool definitions), non-pinned session slots are
    /// evicted first before a pinned slot is ever evicted.
    pub fn capture_and_store(
        &mut self,
        tokens: &[u32],
        pinned: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
    ) {
        if self.max_slots == 0 || tokens.is_empty() {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self.slots.iter_mut().find(|s| s.tokens.as_slice() == tokens) {
            existing.last_used_tick = self.tick;
            if pinned {
                existing.pinned = true;
            }
            return;
        }

        // Evict LRU if full: prefer evicting non-pinned slots (leaving room for pinned system prefixes).
        if self.slots.len() >= self.max_slots {
            let evict_idx = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.pinned)
                .min_by_key(|(_, s)| s.last_used_tick)
                .or_else(|| {
                    self.slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.last_used_tick)
                })
                .map(|(i, _)| i);
            if let Some(i) = evict_idx {
                self.slots.swap_remove(i);
            }
        }

        let (model_snap, mut byte_size) = ModelStateSnap::capture(state);
        let dflash_snap = match (df_ring, df_shortlist) {
            (Some(ring), Some(sl)) => {
                let (ds, db) = DFlashSnap::capture(ring, sl);
                byte_size += db;
                Some(ds)
            }
            _ => None,
        };
        byte_size += tokens.len() * 4;

        self.slots.push(PrefixCheckpoint {
            tokens: tokens.to_vec(),
            pinned,
            last_used_tick: self.tick,
            hits: 0,
            byte_size,
            model: model_snap,
            dflash: dflash_snap,
        });
    }
}

/// Find the byte offset immediately after the leading `<|im_start|>system\n...<|im_end|>\n` block
/// in a rendered Qwen4 chat prompt so we can automatically checkpoint shared system+tools prefixes.
pub fn find_system_block_byte_end(rendered_prompt: &str) -> Option<usize> {
    if !rendered_prompt.starts_with("<|im_start|>system\n") {
        return None;
    }
    let marker = "<|im_end|>\n";
    let end = rendered_prompt.find(marker)?;
    Some(end + marker.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::MetalContext;

    #[test]
    fn find_system_block_detects_qwen4_header() {
        let p = "<|im_start|>system\nYou are helpful.\n<tools>...</tools><|im_end|>\n<|im_start|>user\nhi<|im_end|>\n";
        let end = find_system_block_byte_end(p).unwrap();
        assert_eq!(
            &p[..end],
            "<|im_start|>system\nYou are helpful.\n<tools>...</tools><|im_end|>\n"
        );
        assert!(find_system_block_byte_end("<|im_start|>user\nhi").is_none());
    }

    #[test]
    fn checkpoint_bank_roundtrips_model_state_and_evicts_lru() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 12;
        state.ple.ngram_ctx = [42, 99];
        state.ple.conv_state.as_mut_slice::<u16>(8)[3] = 0x3C00;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[5] = 0x4200;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[7] = 3.25;
        state.qsa[0].offset = 12;
        state.qsa[0].n_pooled = 3;
        state.qsa[0].tail_len = 0;
        state.qsa[0].k_codes.as_mut_slice::<u8>(12 * 128)[100] = 0xAB;
        let stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(stride + 12 * 128)[stride + 100] = 0xCD;

        let mut bank = PrefixCheckpointBank::new(2);
        let sys_toks = vec![1, 2, 3, 4];
        bank.capture_and_store(&sys_toks, true, &state, None, None);
        assert_eq!(bank.len(), 1);
        assert!(bank.total_bytes() > 0);

        // Add two more non-pinned checkpoints -> pinned system checkpoint must survive!
        let sess_a = vec![1, 2, 3, 4, 10, 11];
        let sess_b = vec![1, 2, 3, 4, 20, 21];
        bank.capture_and_store(&sess_a, false, &state, None, None);
        bank.capture_and_store(&sess_b, false, &state, None, None);
        assert_eq!(bank.len(), 2);
        assert!(bank.has_exact(&sys_toks));
        assert!(bank.has_exact(&sess_b));
        assert!(!bank.has_exact(&sess_a));

        // Reset GPU state completely and restore from checkpoint!
        state.reset();
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(16)[7], 0.0);

        let query = vec![1, 2, 3, 4, 20, 21, 99];
        let idx = bank.find_longest_prefix(&query).unwrap();
        let restored_toks = bank.restore(idx, &mut state, None, None);
        assert_eq!(restored_toks, sess_b);
        assert_eq!(state.seq_pos, 12);
        assert_eq!(state.ple.ngram_ctx, [42, 99]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[3], 0x3C00);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[5], 0x4200);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(16)[7], 3.25);
        assert_eq!(state.qsa[0].offset, 12);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(12 * 128)[100], 0xAB);
        assert_eq!(
            state.qsa[0].k_codes.as_slice::<u8>(stride + 12 * 128)[stride + 100],
            0xCD
        );
        assert_eq!(bank.total_restores(), 1);
    }
}
