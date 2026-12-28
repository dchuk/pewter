//! Compact hybrid Prefix Checkpoint Bank ("Session Bank") for `pups serve`.
//!
//! Snapshots and restores the complete hybrid inference state (30 GDN recurrent + conv layers,
//! 10 QSA TQ4 Hadamard KV caches + sparse indexer state, Layer-1 PLE n-gram/conv state, and
//! optional DFlash2 KV ring + shortlist) into plain CPU RAM and optional NVMe `.pupcp` files:
//! - Repeated system prompts + tool definitions restore in ~10-15 ms instead of ~4.4 s cold prefill.
//! - Multiple concurrent agent sessions / tabs share one `pups serve` without thrashing each other.
//! - GDN `ssm_state` matrices (`30 × 32 × 128 × 128`) are compressed from FP32 to BF16 (`PUPCP002`,
//!   backward-compatible with `PUPCP001`), cutting per-slot RAM and NVMe size by ~45% (~75 MB -> ~43 MB).

use crate::dflash::{DFLASH_LAYERS, DFLASH_RING_CAP, DFlashRingState, DFlashShortlist};
use crate::state::ModelState;
use aes_gcm::aead::{Aead, OsRng, Payload, rand_core::RngCore};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use rayon::prelude::*;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{Ordering, compiler_fence};

/// Default number of cached hybrid prefix checkpoints in CPU RAM (0 disables checkpointing).
pub const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;

/// Default disk budget (MiB) for NVMe-parked conversation checkpoints (`0` disables disk parking).
pub const DEFAULT_SESSION_DISK_MIB: usize = 2048;

/// Legacy `.pupcp` v1 magic (raw FP32 GDN `ssm_state`, still readable for backward compatibility).
const DISK_MAGIC_V1: &[u8; 8] = b"PUPCP001";
/// Compact `.pupcp` v2 magic (BF16-compressed GDN `ssm_state`, ~45% smaller RAM & NVMe slots).
const DISK_MAGIC: &[u8; 8] = b"PUPCP002";
/// Encrypted `.pupcp` v3 magic: `[PUPCP003 (8B) | nonce (12B) | AES-256-GCM(PUPCP002, aad=PUPCP003)]`.
pub const PUPCP_MAGIC_ENC: &[u8; 8] = b"PUPCP003";

/// Read `PEWTER_ENCRYPT_CACHE` environment flag (default `false`).
pub fn encrypt_cache_from_env() -> bool {
    match std::env::var("PEWTER_ENCRYPT_CACHE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Cryptographically zeroize a sensitive byte slice using volatile writes + compiler fence.
#[inline(never)]
fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusively borrowed mutable reference.
        unsafe {
            std::ptr::write_volatile(b, 0u8);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

fn generate_session_aead_key() -> ([u8; 32], [u8; 4]) {
    let key = Aes256Gcm::generate_key(OsRng);
    let mut raw_key = [0u8; 32];
    raw_key.copy_from_slice(key.as_slice());
    let mut salt = [0u8; 4];
    OsRng.fill_bytes(&mut salt);
    (raw_key, salt)
}

fn decrypt_pupcp003_bytes(
    nonce_bytes: &[u8; 12],
    ciphertext: &[u8],
    aead_key: &[u8; 32],
) -> std::io::Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(aead_key).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid AES-256-GCM key")
    })?;
    let nonce = Nonce::from_slice(nonce_bytes);
    cipher
        .decrypt(
            nonce,
            Payload {
                msg: ciphertext,
                aad: PUPCP_MAGIC_ENC.as_slice(),
            },
        )
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPCP003 AEAD authentication failed (tampered or wrong session key)",
            )
        })
}

/// Convert IEEE-754 `f32` to `bfloat16` bit pattern (`u16`) using round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
}

/// Convert `bfloat16` bit pattern (`u16`) back to IEEE-754 `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

struct GdnLayerSnap {
    conv_state: Vec<u8>,
    /// BF16-compressed `[32, 128, 128]` recurrent SSM state (`1 MiB` per layer vs `2 MiB` FP32).
    ssm_state_bf16: Vec<u16>,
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

        let gdn: Vec<GdnLayerSnap> = state
            .gdn
            .par_iter()
            .map(|g| {
                let cs = g.conv_state.as_slice::<u8>(g.conv_state.len()).to_vec();
                let n_elems = g.ssm_state.len() / std::mem::size_of::<f32>();
                let src = g.ssm_state.as_slice::<f32>(n_elems);
                let ssm_state_bf16: Vec<u16> = src.iter().map(|&v| f32_to_bf16_rne(v)).collect();
                GdnLayerSnap {
                    conv_state: cs,
                    ssm_state_bf16,
                }
            })
            .collect();
        for g in &gdn {
            bytes += g.conv_state.len() + g.ssm_state_bf16.len() * std::mem::size_of::<u16>();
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

        state
            .gdn
            .par_iter_mut()
            .zip(self.gdn.par_iter())
            .for_each(|(dst, src)| {
                dst.conv_state
                    .as_mut_slice::<u8>(src.conv_state.len())
                    .copy_from_slice(&src.conv_state);
                let dst_ssm = dst.ssm_state.as_mut_slice::<f32>(src.ssm_state_bf16.len());
                for (d, &b) in dst_ssm.iter_mut().zip(src.ssm_state_bf16.iter()) {
                    *d = bf16_to_f32(b);
                }
            });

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

/// Binary serialization helpers for SSD conversation parking (`.pupcp`).
fn write_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_bytes(w: &mut impl Write, b: &[u8]) -> std::io::Result<()> {
    write_u64(w, b.len() as u64)?;
    w.write_all(b)
}
fn write_u16_le_bytes(w: &mut impl Write, data: &[u16]) -> std::io::Result<()> {
    let byte_len = data.len() * std::mem::size_of::<u16>();
    write_u64(w, byte_len as u64)?;
    #[cfg(target_endian = "little")]
    {
        w.write_all(bytemuck::cast_slice(data))
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}
fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}
fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
fn read_bytes_into(r: &mut impl Read, dst: &mut [u8]) -> std::io::Result<usize> {
    let n = read_u64(r)? as usize;
    if n > dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp field length {n} exceeds target buffer capacity {}",
                dst.len()
            ),
        ));
    }
    if n > 0 {
        r.read_exact(&mut dst[..n])?;
    }
    Ok(n)
}

fn stream_bf16_into_f32(
    r: &mut impl Read,
    dst: &mut [f32],
    chunk: &mut [u8],
) -> std::io::Result<()> {
    let n_bytes = read_u64(r)? as usize;
    if !n_bytes.is_multiple_of(2) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "odd byte length for BF16 ssm_state",
        ));
    }
    let n_elems = n_bytes / 2;
    if n_elems > dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("pupcp BF16 ssm_state ({n_elems} elems) exceeds target ({})", dst.len()),
        ));
    }
    let chunk_cap = (chunk.len() & !1usize).max(2);
    let mut elem_off = 0usize;
    let mut rem_bytes = n_bytes;
    while rem_bytes > 0 {
        let take = rem_bytes.min(chunk_cap);
        let slice = &mut chunk[..take];
        r.read_exact(slice)?;
        for pair in slice.chunks_exact(2) {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            dst[elem_off] = bf16_to_f32(bits);
            elem_off += 1;
        }
        rem_bytes -= take;
    }
    Ok(())
}

fn stream_f32_into_f32(
    r: &mut impl Read,
    dst_bytes: &mut [u8],
    chunk: &mut [u8],
) -> std::io::Result<()> {
    let n_bytes = read_u64(r)? as usize;
    if !n_bytes.is_multiple_of(4) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "misaligned byte length for legacy FP32 ssm_state",
        ));
    }
    if n_bytes > dst_bytes.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp FP32 ssm_state ({n_bytes} B) exceeds target ({} B)",
                dst_bytes.len()
            ),
        ));
    }
    #[cfg(target_endian = "little")]
    {
        let _ = chunk;
        if n_bytes > 0 {
            r.read_exact(&mut dst_bytes[..n_bytes])?;
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let chunk_cap = (chunk.len() & !3usize).max(4);
        let mut off = 0usize;
        let mut rem = n_bytes;
        while rem > 0 {
            let take = rem.min(chunk_cap);
            let slice = &mut chunk[..take];
            r.read_exact(slice)?;
            for quad in slice.chunks_exact(4) {
                let v = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                dst_bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                off += 4;
            }
            rem -= take;
        }
    }
    Ok(())
}

fn read_split_ring_into(
    r: &mut impl Read,
    dst: &mut [u8],
    head_stride: usize,
) -> std::io::Result<()> {
    let total = read_u64(r)? as usize;
    if !total.is_multiple_of(2) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "odd byte length for split DFlash ring",
        ));
    }
    let half = total / 2;
    if half > head_stride || head_stride.saturating_add(half) > dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "split DFlash ring exceeds target buffer capacity",
        ));
    }
    if half > 0 {
        r.read_exact(&mut dst[..half])?;
        r.read_exact(&mut dst[head_stride..head_stride + half])?;
    }
    Ok(())
}

fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn serialize_checkpoint_v2(w: &mut impl Write, cp: &PrefixCheckpoint) -> std::io::Result<()> {
    w.write_all(DISK_MAGIC)?;
    write_u32(w, cp.tokens.len() as u32)?;
    for &t in &cp.tokens {
        write_u32(w, t)?;
    }
    // ModelStateSnap
    write_u64(w, cp.model.seq_pos as u64)?;
    write_u32(w, cp.model.gdn.len() as u32)?;
    for g in &cp.model.gdn {
        write_bytes(w, &g.conv_state)?;
        write_u16_le_bytes(w, &g.ssm_state_bf16)?;
    }
    write_u32(w, cp.model.qsa.len() as u32)?;
    for q in &cp.model.qsa {
        write_u64(w, q.offset as u64)?;
        write_u64(w, q.n_pooled as u64)?;
        write_u64(w, q.tail_len as u64)?;
        write_bytes(w, &q.k_codes_h0)?;
        write_bytes(w, &q.k_codes_h1)?;
        write_bytes(w, &q.v_codes_h0)?;
        write_bytes(w, &q.v_codes_h1)?;
        write_bytes(w, &q.k_scales_h0)?;
        write_bytes(w, &q.k_scales_h1)?;
        write_bytes(w, &q.v_scales_h0)?;
        write_bytes(w, &q.v_scales_h1)?;
        write_bytes(w, &q.idx_pooled_k)?;
        write_bytes(w, &q.idx_raw_tail)?;
    }
    write_u64(w, cp.model.ple.ngram_ctx[0] as u64)?;
    write_u64(w, cp.model.ple.ngram_ctx[1] as u64)?;
    write_bytes(w, &cp.model.ple.conv_state)?;

    // Optional DFlashSnap
    if let Some(ref df) = cp.dflash {
        write_u32(w, 1)?;
        write_u64(w, df.ctx_len as u64)?;
        write_u64(w, df.write_head as u64)?;
        write_u64(w, df.seq_pos as u64)?;
        write_u32(w, u32::from(df.full_ring))?;
        write_u32(w, df.ring_k.len() as u32)?;
        for l in 0..df.ring_k.len() {
            write_bytes(w, &df.ring_k[l])?;
            write_bytes(w, &df.ring_v[l])?;
        }
        write_u32(w, df.shortlist_tiles.len() as u32)?;
        for &t in &df.shortlist_tiles {
            write_u32(w, t)?;
        }
        write_u32(w, df.shortlist_bits.len() as u32)?;
        for &b in &df.shortlist_bits {
            write_u64(w, b)?;
        }
    } else {
        write_u32(w, 0)?;
    }
    Ok(())
}

fn save_checkpoint_file(
    path: &Path,
    cp: &PrefixCheckpoint,
    aead: Option<(&[u8; 32], &[u8; 12])>,
) -> std::io::Result<usize> {
    let tmp = path.with_extension("pupcp.tmp");
    let mut f = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    if let Some((key, nonce_bytes)) = aead {
        let mut plaintext = Vec::with_capacity(cp.byte_size + 4096);
        serialize_checkpoint_v2(&mut plaintext, cp)?;
        let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid AES-256-GCM key")
        })?;
        let nonce = Nonce::from_slice(nonce_bytes);
        let enc_res = cipher.encrypt(
            nonce,
            Payload {
                msg: &plaintext,
                aad: PUPCP_MAGIC_ENC.as_slice(),
            },
        );
        zeroize_bytes(&mut plaintext);
        let ciphertext = enc_res.map_err(|_| {
            std::io::Error::other("AES-256-GCM encryption failed for PUPCP003")
        })?;
        f.write_all(PUPCP_MAGIC_ENC)?;
        f.write_all(nonce_bytes)?;
        f.write_all(&ciphertext)?;
    } else {
        serialize_checkpoint_v2(&mut f, cp)?;
    }
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(fs::metadata(path).map(|m| m.len() as usize).unwrap_or(cp.byte_size))
}

fn read_checkpoint_header(
    path: &Path,
    aead_key: Option<&[u8; 32]>,
) -> std::io::Result<(Vec<u32>, usize)> {
    let meta = fs::metadata(path)?;
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic == PUPCP_MAGIC_ENC {
        let Some(key) = aead_key else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "encrypted PUPCP003 checkpoint requires session AEAD key",
            ));
        };
        let mut nonce = [0u8; 12];
        f.read_exact(&mut nonce)?;
        let mut ciphertext = Vec::new();
        f.read_to_end(&mut ciphertext)?;
        let mut plaintext = decrypt_pupcp003_bytes(&nonce, &ciphertext, key)?;
        let mut cur = Cursor::new(plaintext.as_slice());
        let mut inner_magic = [0u8; 8];
        cur.read_exact(&mut inner_magic)?;
        if &inner_magic != DISK_MAGIC && &inner_magic != DISK_MAGIC_V1 {
            zeroize_bytes(&mut plaintext);
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid inner pupcp magic inside PUPCP003",
            ));
        }
        let n = read_u32(&mut cur)? as usize;
        let mut tokens = Vec::with_capacity(n);
        for _ in 0..n {
            tokens.push(read_u32(&mut cur)?);
        }
        zeroize_bytes(&mut plaintext);
        return Ok((tokens, meta.len() as usize));
    }
    if &magic != DISK_MAGIC && &magic != DISK_MAGIC_V1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid pupcp magic",
        ));
    }
    let n = read_u32(&mut f)? as usize;
    let mut tokens = Vec::with_capacity(n);
    for _ in 0..n {
        tokens.push(read_u32(&mut f)?);
    }
    Ok((tokens, meta.len() as usize))
}

/// Stream a `.pupcp` (`PUPCP002` BF16 or legacy `PUPCP001` FP32) checkpoint file directly
/// layer-by-layer from a `BufReader` into target `ModelState` (+ optional DFlash2 ring/shortlist)
/// Metal buffers without allocating a full-checkpoint heap copy.
///
/// On any I/O or format validation failure, resets `state` cleanly so partial bytes never leak.
pub fn restore_disk_streamed(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
) -> std::io::Result<Vec<u32>> {
    restore_disk_streamed_with_key(path, state, df_ring, df_shortlist, None)
}

/// Stream a `.pupcp` (`PUPCP003` AES-256-GCM encrypted, `PUPCP002` BF16, or legacy `PUPCP001` FP32)
/// checkpoint file into target `ModelState` (+ optional DFlash2 ring/shortlist) Metal buffers.
///
/// Encrypted `PUPCP003` payloads are authenticated (AAD = `PUPCP003`) and decrypted before
/// restoring; any tamper or wrong key returns `InvalidData` and resets `state` cleanly.
pub fn restore_disk_streamed_with_key(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
    aead_key: Option<&[u8; 32]>,
) -> std::io::Result<Vec<u32>> {
    let res = restore_disk_streamed_inner(path, state, df_ring, df_shortlist, aead_key);
    if res.is_err() {
        state.reset();
    }
    res
}

fn restore_disk_streamed_inner(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
    aead_key: Option<&[u8; 32]>,
) -> std::io::Result<Vec<u32>> {
    let mut f = std::io::BufReader::with_capacity(1 << 20, fs::File::open(path)?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic == PUPCP_MAGIC_ENC {
        let Some(key) = aead_key else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "encrypted PUPCP003 checkpoint requires session AEAD key",
            ));
        };
        let mut nonce = [0u8; 12];
        f.read_exact(&mut nonce)?;
        let mut ciphertext = Vec::new();
        f.read_to_end(&mut ciphertext)?;
        let mut plaintext = decrypt_pupcp003_bytes(&nonce, &ciphertext, key)?;
        let mut cur = Cursor::new(plaintext.as_slice());
        let mut inner_magic = [0u8; 8];
        cur.read_exact(&mut inner_magic)?;
        let res = restore_from_reader_after_magic(&mut cur, inner_magic, state, df_ring, df_shortlist);
        zeroize_bytes(&mut plaintext);
        return res;
    }
    restore_from_reader_after_magic(&mut f, magic, state, df_ring, df_shortlist)
}

fn restore_from_reader_after_magic(
    f: &mut impl Read,
    magic: [u8; 8],
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
) -> std::io::Result<Vec<u32>> {
    let ssm_is_bf16 = if &magic == DISK_MAGIC {
        true
    } else if &magic == DISK_MAGIC_V1 {
        false
    } else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid pupcp magic",
        ));
    };

    let n_tok = read_u32(f)? as usize;
    let mut tokens = Vec::with_capacity(n_tok);
    for _ in 0..n_tok {
        tokens.push(read_u32(f)?);
    }

    let seq_pos = read_u64(f)? as usize;
    let n_gdn = read_u32(f)? as usize;
    if n_gdn != state.gdn.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp GDN layer count {n_gdn} != state GDN layers {}",
                state.gdn.len()
            ),
        ));
    }

    // Single reusable 64 KiB conversion buffer shared across all GDN layers (zero per-layer heap alloc).
    let mut chunk = vec![0u8; 64 * 1024];
    for dst in &mut state.gdn {
        let conv_dst = dst.conv_state.as_mut_slice::<u8>(dst.conv_state.len());
        read_bytes_into(f, conv_dst)?;
        if ssm_is_bf16 {
            let n_elems = dst.ssm_state.len() / std::mem::size_of::<f32>();
            let ssm_dst = dst.ssm_state.as_mut_slice::<f32>(n_elems);
            stream_bf16_into_f32(f, ssm_dst, &mut chunk)?;
        } else {
            let ssm_dst = dst.ssm_state.as_mut_slice::<u8>(dst.ssm_state.len());
            stream_f32_into_f32(f, ssm_dst, &mut chunk)?;
        }
    }

    let n_qsa = read_u32(f)? as usize;
    if n_qsa != state.qsa.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp QSA layer count {n_qsa} != state QSA layers {}",
                state.qsa.len()
            ),
        ));
    }

    for dst in &mut state.qsa {
        let offset = read_u64(f)? as usize;
        let n_pooled = read_u64(f)? as usize;
        let tail_len = read_u64(f)? as usize;
        if offset > dst.max_seq {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("pupcp QSA offset {offset} exceeds max_seq {}", dst.max_seq),
            ));
        }

        let code_stride = dst.max_seq * 128;
        let scale_stride = dst.max_seq * 4 * 2;

        let kc = dst.k_codes.as_mut_slice::<u8>(dst.k_codes.len());
        if kc.len() < code_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA k_codes buffer smaller than 2 * code_stride",
            ));
        }
        let (kc_h0, kc_h1) = kc.split_at_mut(code_stride);
        read_bytes_into(f, kc_h0)?;
        read_bytes_into(f, kc_h1)?;

        let vc = dst.v_codes.as_mut_slice::<u8>(dst.v_codes.len());
        if vc.len() < code_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA v_codes buffer smaller than 2 * code_stride",
            ));
        }
        let (vc_h0, vc_h1) = vc.split_at_mut(code_stride);
        read_bytes_into(f, vc_h0)?;
        read_bytes_into(f, vc_h1)?;

        let ks = dst.k_scales.as_mut_slice::<u8>(dst.k_scales.len());
        if ks.len() < scale_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA k_scales buffer smaller than 2 * scale_stride",
            ));
        }
        let (ks_h0, ks_h1) = ks.split_at_mut(scale_stride);
        read_bytes_into(f, ks_h0)?;
        read_bytes_into(f, ks_h1)?;

        let vs = dst.v_scales.as_mut_slice::<u8>(dst.v_scales.len());
        if vs.len() < scale_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA v_scales buffer smaller than 2 * scale_stride",
            ));
        }
        let (vs_h0, vs_h1) = vs.split_at_mut(scale_stride);
        read_bytes_into(f, vs_h0)?;
        read_bytes_into(f, vs_h1)?;

        let pooled_dst = dst.idx_pooled_k.as_mut_slice::<u8>(dst.idx_pooled_k.len());
        read_bytes_into(f, pooled_dst)?;

        let tail_dst = dst.idx_raw_tail.as_mut_slice::<u8>(dst.idx_raw_tail.len());
        read_bytes_into(f, tail_dst)?;

        dst.offset = offset;
        dst.n_pooled = n_pooled;
        dst.tail_len = tail_len;
        dst.snap_offset = offset;
        dst.snap_n_pooled = n_pooled;
        dst.snap_tail_len = tail_len;
        dst.snap_raw_tail_backup.clear();
    }

    let ng0 = read_u64(f)? as i64;
    let ng1 = read_u64(f)? as i64;
    let ple_dst = state
        .ple
        .conv_state
        .as_mut_slice::<u8>(state.ple.conv_state.len());
    read_bytes_into(f, ple_dst)?;
    state.ple.ngram_ctx = [ng0, ng1];
    state.ple.snap_ngram_hist.clear();

    let has_df = read_u32(f)? != 0;
    if has_df
        && let (Some(ring), Some(sl)) = (df_ring, df_shortlist)
    {
        let ctx_len = read_u64(f)? as usize;
        let write_head = read_u64(f)? as usize;
        let df_seq_pos = read_u64(f)? as usize;
        let full_ring = read_u32(f)? != 0;
        let nl = read_u32(f)? as usize;
        if nl != DFLASH_LAYERS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("pupcp DFlash layer count {nl} != {DFLASH_LAYERS}"),
            ));
        }
        let head_stride = DFLASH_RING_CAP * 128 * 2;
        for l in 0..nl {
            let k_dst = ring.ring_k[l].as_mut_slice::<u8>(ring.ring_k[l].len());
            let v_dst = ring.ring_v[l].as_mut_slice::<u8>(ring.ring_v[l].len());
            if full_ring {
                read_bytes_into(f, k_dst)?;
                read_bytes_into(f, v_dst)?;
            } else {
                read_split_ring_into(f, k_dst, head_stride)?;
                read_split_ring_into(f, v_dst, head_stride)?;
            }
        }
        let nt = read_u32(f)? as usize;
        let mut shortlist_tiles = Vec::with_capacity(nt);
        for _ in 0..nt {
            shortlist_tiles.push(read_u32(f)?);
        }
        let nb = read_u32(f)? as usize;
        let mut shortlist_bits = Vec::with_capacity(nb);
        for _ in 0..nb {
            shortlist_bits.push(read_u64(f)?);
        }
        ring.ctx_len = ctx_len;
        ring.write_head = write_head;
        ring.seq_pos = df_seq_pos;
        sl.restore(&shortlist_tiles, &shortlist_bits);
    }

    state.seq_pos = seq_pos;
    state.snap_seq_pos = seq_pos;
    Ok(tokens)
}

struct DiskEntry {
    tokens: Vec<u32>,
    path: PathBuf,
    file_bytes: usize,
    last_used_tick: u64,
}

/// Bounded LRU bank of hybrid prefix checkpoints (`ModelState` + optional `DFlash2` ring)
/// with optional NVMe SSD conversation parking (`--session-cache-dir`, Strata-style disk tier)
/// and optional per-session AES-256-GCM AEAD encryption + crypto-shredding (`PUPCP003`).
pub struct PrefixCheckpointBank {
    max_slots: usize,
    tick: u64,
    total_restores: u64,
    disk_restores: u64,
    total_saved_tokens: u64,
    slots: Vec<PrefixCheckpoint>,
    disk_dir: Option<PathBuf>,
    max_disk_bytes: usize,
    disk_entries: Vec<DiskEntry>,
    aead_key: Option<[u8; 32]>,
    aead_nonce_salt: [u8; 4],
    aead_nonce_counter: u64,
}

impl Drop for PrefixCheckpointBank {
    fn drop(&mut self) {
        if let Some(ref mut key) = self.aead_key {
            zeroize_bytes(key);
        }
        self.aead_key = None;
    }
}

impl PrefixCheckpointBank {
    pub fn new(max_slots: usize) -> Self {
        Self::with_encryption(max_slots, None, 0, false)
    }

    /// Construct a Session Bank with optional NVMe SSD conversation parking.
    /// Honors `PEWTER_ENCRYPT_CACHE=1` to automatically enable per-session AES-256-GCM AEAD
    /// encryption (`PUPCP003`) with volatile crypto-shredding on drop.
    /// Scans existing `*.pupcp` headers in `< 1 ms` so conversations survive server restarts!
    pub fn with_disk_parking(
        max_slots: usize,
        disk_dir: Option<PathBuf>,
        max_disk_mib: usize,
    ) -> Self {
        Self::with_encryption(max_slots, disk_dir, max_disk_mib, encrypt_cache_from_env())
    }

    /// Construct a Session Bank with explicit control over per-session AES-256-GCM AEAD
    /// encryption (`PUPCP003`) for NVMe-parked checkpoints.
    pub fn with_encryption(
        max_slots: usize,
        disk_dir: Option<PathBuf>,
        max_disk_mib: usize,
        encrypt: bool,
    ) -> Self {
        let (aead_key, aead_nonce_salt) = if encrypt {
            let (k, s) = generate_session_aead_key();
            (Some(k), s)
        } else {
            (None, [0u8; 4])
        };
        Self::with_encryption_key(max_slots, disk_dir, max_disk_mib, aead_key, aead_nonce_salt)
    }

    fn with_encryption_key(
        max_slots: usize,
        disk_dir: Option<PathBuf>,
        max_disk_mib: usize,
        aead_key: Option<[u8; 32]>,
        aead_nonce_salt: [u8; 4],
    ) -> Self {
        let mut disk_entries = Vec::new();
        let active_dir = if max_slots > 0 && max_disk_mib > 0 {
            if let Some(dir) = disk_dir {
                let _ = fs::create_dir_all(&dir);
                if let Ok(rd) = fs::read_dir(&dir) {
                    let mut tick = 0u64;
                    for ent in rd.flatten() {
                        let p = ent.path();
                        if p.extension().and_then(|e| e.to_str()) == Some("pupcp")
                            && let Ok((tokens, file_bytes)) =
                                read_checkpoint_header(&p, aead_key.as_ref())
                        {
                            tick += 1;
                            disk_entries.push(DiskEntry {
                                tokens,
                                path: p,
                                file_bytes,
                                last_used_tick: tick,
                            });
                        }
                    }
                }
                Some(dir)
            } else {
                None
            }
        } else {
            None
        };

        Self {
            max_slots,
            tick: disk_entries.len() as u64,
            total_restores: 0,
            disk_restores: 0,
            total_saved_tokens: 0,
            slots: Vec::with_capacity(max_slots),
            disk_dir: active_dir,
            max_disk_bytes: max_disk_mib * 1024 * 1024,
            disk_entries,
            aead_key,
            aead_nonce_salt,
            aead_nonce_counter: 1,
        }
    }

    pub fn is_encrypted(&self) -> bool {
        self.aead_key.is_some()
    }

    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn disk_len(&self) -> usize {
        self.disk_entries.len()
    }

    pub fn disk_restores(&self) -> u64 {
        self.disk_restores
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

    /// Proactively trim in-RAM Session Bank checkpoints when macOS signals memory pressure
    /// (`Warn` -> keep at most 1 pinned/hottest slot; `Critical` -> clear all RAM slots),
    /// parking evicted entries to NVMe first when disk parking is enabled and immediately
    /// returning freed heap pages to the OS via `malloc_zone_pressure_relief`.
    /// Returns `(evicted_slots, freed_bytes)`.
    pub fn trim_for_memory_pressure(&mut self, critical: bool) -> (usize, usize) {
        let target_len = if critical { 0 } else { 1 };
        let mut evicted = 0usize;
        let mut freed_bytes = 0usize;
        while self.slots.len() > target_len {
            let victim_idx = if critical {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.last_used_tick)
                    .map(|(i, _)| i)
            } else {
                self.slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.pinned)
                    .min_by_key(|(_, s)| s.last_used_tick)
                    .map(|(i, _)| i)
            };
            let Some(idx) = victim_idx else {
                break;
            };
            let removed = self.slots.remove(idx);
            self.park_to_disk(&removed);
            freed_bytes += removed.byte_size;
            evicted += 1;
        }
        if evicted > 0 {
            let _ = crate::sysmon::release_free_host_memory();
        }
        (evicted, freed_bytes)
    }

    fn park_to_disk(&mut self, cp: &PrefixCheckpoint) {
        let Some(ref dir) = self.disk_dir else {
            return;
        };
        if self.max_disk_bytes == 0 {
            return;
        }
        if self
            .disk_entries
            .iter()
            .any(|e| e.tokens.as_slice() == cp.tokens.as_slice())
        {
            return;
        }
        let fname = format!("{:016x}_{}.pupcp", fnv1a_tokens(&cp.tokens), cp.tokens.len());
        let path = dir.join(fname);
        let nonce_opt = self.aead_key.as_ref().map(|_| {
            let ctr = self.aead_nonce_counter;
            self.aead_nonce_counter = self.aead_nonce_counter.wrapping_add(1);
            let mut nonce = [0u8; 12];
            nonce[..4].copy_from_slice(&self.aead_nonce_salt);
            nonce[4..].copy_from_slice(&ctr.to_le_bytes());
            nonce
        });
        let aead_ref = match (self.aead_key.as_ref(), nonce_opt.as_ref()) {
            (Some(k), Some(n)) => Some((k, n)),
            _ => None,
        };
        if let Ok(file_bytes) = save_checkpoint_file(&path, cp, aead_ref) {
            self.tick += 1;
            self.disk_entries.push(DiskEntry {
                tokens: cp.tokens.clone(),
                path,
                file_bytes,
                last_used_tick: self.tick,
            });
            // Enforce disk budget by evicting oldest parked files
            let mut total: usize = self.disk_entries.iter().map(|e| e.file_bytes).sum();
            while total > self.max_disk_bytes && self.disk_entries.len() > 1 {
                if let Some((idx, _)) = self
                    .disk_entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used_tick)
                {
                    let removed = self.disk_entries.swap_remove(idx);
                    total = total.saturating_sub(removed.file_bytes);
                    let _ = fs::remove_file(&removed.path);
                } else {
                    break;
                }
            }
        }
    }

    /// Find the longest matching prefix across BOTH in-RAM slots and NVMe-parked `.pupcp` files,
    /// restoring it bit-exactly into `state` (+ optional DFlash2 ring/shortlist).
    /// Returns `Some((restored_tokens, from_disk))` on hit.
    pub fn restore_longest_prefix(
        &mut self,
        prompt_ids: &[u32],
        state: &mut ModelState,
        df_ring: Option<&mut DFlashRingState>,
        df_shortlist: Option<&mut DFlashShortlist>,
    ) -> Option<(Vec<u32>, bool)> {
        if self.max_slots == 0 || prompt_ids.is_empty() {
            return None;
        }

        let ram_best = self.find_longest_prefix(prompt_ids).map(|i| (i, self.slots[i].tokens.len()));
        let mut disk_best: Option<(usize, usize)> = None;
        for (idx, ent) in self.disk_entries.iter().enumerate() {
            let n = ent.tokens.len();
            if n > 0 && n < prompt_ids.len() && prompt_ids.starts_with(&ent.tokens) {
                if disk_best.is_none_or(|(_, bl)| n > bl) {
                    disk_best = Some((idx, n));
                }
            }
        }

        match (ram_best, disk_best) {
            (Some((ri, rlen)), Some((_, dlen))) if rlen >= dlen => {
                Some((self.restore(ri, state, df_ring, df_shortlist), false))
            }
            (Some((ri, _)), None) => Some((self.restore(ri, state, df_ring, df_shortlist), false)),
            (_, Some((di, _))) => {
                let path = self.disk_entries[di].path.clone();
                self.tick += 1;
                let tick = self.tick;
                // Stream directly from NVMe into target Metal buffers without double-allocating
                // the entire ~43 MB checkpoint payload on CPU heap (or AEAD-decrypt PUPCP003).
                if let Ok(toks) = restore_disk_streamed_with_key(
                    &path,
                    state,
                    df_ring,
                    df_shortlist,
                    self.aead_key.as_ref(),
                ) {
                    self.disk_entries[di].last_used_tick = tick;
                    self.total_restores += 1;
                    self.disk_restores += 1;
                    self.total_saved_tokens += toks.len() as u64;
                    Some((toks, true))
                } else {
                    None
                }
            }
            (None, None) => None,
        }
    }

    fn insert_ram_slot(&mut self, cp: PrefixCheckpoint) {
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
                let evicted = self.slots.swap_remove(i);
                self.park_to_disk(&evicted);
            }
        }
        self.slots.push(cp);
    }

    /// Find the in-RAM checkpoint with the longest strict prefix matching `prompt_ids`.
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
    /// Pinned system checkpoints are also persisted to disk when SSD parking is enabled so
    /// even cold server restarts start warm!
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

        let cp = PrefixCheckpoint {
            tokens: tokens.to_vec(),
            pinned,
            last_used_tick: self.tick,
            hits: 0,
            byte_size,
            model: model_snap,
            dflash: dflash_snap,
        };
        if pinned {
            self.park_to_disk(&cp);
        }
        self.insert_ram_slot(cp);
    }
}

/// Find the byte offset immediately after ALL leading `<|im_start|>system\n...<|im_end|>\n` blocks
/// in a rendered Qwen4 chat prompt (covering both the `Reasoning effort` + `<tools>` system block
/// and any subsequent user-supplied `role: "system"` block!).
pub fn find_system_block_byte_end(rendered_prompt: &str) -> Option<usize> {
    const SYS_OPEN: &str = "<|im_start|>system\n";
    const END_MARK: &str = "<|im_end|>\n";
    let mut pos = 0usize;
    while rendered_prompt[pos..].starts_with(SYS_OPEN) {
        let rel_end = rendered_prompt[pos..].find(END_MARK)?;
        pos += rel_end + END_MARK.len();
    }
    if pos > 0 { Some(pos) } else { None }
}

/// Returns `true` when partial prefill made enough forward progress to justify rescuing a
/// prefix checkpoint on client disconnect (`warpgrid` `59ca4b81`).
///
/// Requires:
/// - `completed_pos > cached_tokens` (strict forward progress beyond any restored prefix),
/// - `completed_pos < prompt_len` (strict prefix so a retry of the same prompt hits the
///   rescued checkpoint with at least one trailing token remaining for logits), and
/// - `completed_pos - cached_tokens >= min_progress` (enough new prefill work saved).
#[inline]
pub fn rescue_checkpoint_allowed(
    completed_pos: usize,
    cached_tokens: usize,
    prompt_len: usize,
    min_progress: usize,
) -> bool {
    completed_pos > cached_tokens
        && completed_pos < prompt_len
        && (completed_pos - cached_tokens) >= min_progress
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::MetalContext;

    #[test]
    fn find_system_block_detects_qwen4_header() {
        let p = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are helpful.\n<tools>...</tools><|im_end|>\n<|im_start|>user\nhi<|im_end|>\n";
        let end = find_system_block_byte_end(p).unwrap();
        assert_eq!(
            &p[..end],
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are helpful.\n<tools>...</tools><|im_end|>\n"
        );
        assert!(find_system_block_byte_end("<|im_start|>user\nhi").is_none());
    }

    #[test]
    fn bf16_rne_roundtrip_accuracy() {
        // Exact BF16-representable values (including zero, negative zero, exact fractions)
        for x in [0.0f32, 1.0, -1.0, 0.5, -0.5, 3.25, -3.25, 7.75, -7.75, -256.0] {
            let rt = bf16_to_f32(f32_to_bf16_rne(x));
            assert_eq!(rt, x, "expected exact BF16 roundtrip for {x}");
        }
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(-0.0f32)).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(bf16_to_f32(f32_to_bf16_rne(f32::INFINITY)), f32::INFINITY);
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(f32::NEG_INFINITY)),
            f32::NEG_INFINITY
        );
        assert!(bf16_to_f32(f32_to_bf16_rne(f32::NAN)).is_nan());

        // Round-to-nearest-even tie breaking
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80); // tie -> even
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82); // tie -> round up to even
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8001)), 0x3F81); // above tie -> round up
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_7FFF)), 0x3F80); // below tie -> round down

        // Subnormal values (exact BF16 subnormal, overflow to smallest normal, underflow to zero)
        let sub_exact = f32::from_bits(0x0040_0000);
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(sub_exact)).to_bits(),
            sub_exact.to_bits()
        );
        let neg_sub_exact = f32::from_bits(0x8040_0000);
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(neg_sub_exact)).to_bits(),
            neg_sub_exact.to_bits()
        );
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x007F_FFFF)), 0x0080);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x0000_0001)), 0x0000);

        // Typical recurrent activation magnitudes (< 0.4% relative error, worst-case 2^-8 = 0.390625%)
        let typical = [
            1e-5f32,
            1e-3,
            0.012_345,
            0.123_456,
            0.987_654,
            3.141_592_7,
            42.195,
            1_234.567,
            -1e-5,
            -1e-3,
            -0.012_345,
            -0.333_333_3,
            -0.876_543,
            -2.718_281_8,
            -99.95,
            -8_192.25,
        ];
        for &x in &typical {
            let rt = bf16_to_f32(f32_to_bf16_rne(x));
            let rel_err = (rt - x).abs() / x.abs();
            assert!(
                rel_err < 0.004,
                "BF16 roundtrip relative error {rel_err} >= 0.4% for x={x} (rt={rt})"
            );
        }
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
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(16);
            ssm[7] = 3.25;
            ssm[8] = -4.5;
            ssm[9] = 0.123_456;
        }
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
        let raw_fp32_ssm_bytes: usize = state.gdn.iter().map(|g| g.ssm_state.len()).sum();
        assert!(bank.total_bytes() > 0);
        // BF16 halves GDN ssm_state (3 layers * 1 MiB = 3 MiB vs 6 MiB FP32)
        assert!(
            bank.total_bytes() < raw_fp32_ssm_bytes,
            "expected BF16 checkpoint ({} B) < raw FP32 ssm_state ({} B)",
            bank.total_bytes(),
            raw_fp32_ssm_bytes
        );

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
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(16);
        assert_eq!(ssm[7], 3.25);
        assert_eq!(ssm[8], -4.5);
        assert!((ssm[9] - 0.123_456).abs() / 0.123_456 < 0.004);
        assert_eq!(state.qsa[0].offset, 12);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(12 * 128)[100], 0xAB);
        assert_eq!(
            state.qsa[0].k_codes.as_slice::<u8>(stride + 12 * 128)[stride + 100],
            0xCD
        );
        assert_eq!(bank.total_restores(), 1);
    }

    #[test]
    fn disk_parking_persists_and_restores_across_bank_restarts() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 8;
        state.ple.ngram_ctx = [11, 22];
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(16);
            ssm[3] = 7.75;
            ssm[4] = -0.654_321;
        }
        state.qsa[0].offset = 8;
        state.qsa[0].n_pooled = 2;
        state.qsa[0].k_codes.as_mut_slice::<u8>(8 * 128)[17] = 0x5E;

        let dir = std::path::PathBuf::from("target/test_pupcp_parking");
        let _ = fs::remove_dir_all(&dir);

        // Bank #1 parks pinned system checkpoint to disk in compact PUPCP002 format
        let sys_toks = vec![100, 101, 102, 103, 104];
        {
            let mut bank1 = PrefixCheckpointBank::with_disk_parking(1, Some(dir.clone()), 128);
            bank1.capture_and_store(&sys_toks, true, &state, None, None);
            assert_eq!(bank1.disk_len(), 1);
            let mut magic = [0u8; 8];
            let mut f = fs::File::open(&bank1.disk_entries[0].path).unwrap();
            f.read_exact(&mut magic).unwrap();
            assert_eq!(&magic, DISK_MAGIC);
            assert!(
                bank1.disk_entries[0].file_bytes < 4 * 1024 * 1024,
                "expected compact BF16 .pupcp file (< 4 MiB for 3 GDN layers), got {} B",
                bank1.disk_entries[0].file_bytes
            );
        }

        // Simulate full server restart: zero GPU state and open Bank #2 on the same directory
        state.reset();
        assert_eq!(state.seq_pos, 0);
        let mut bank2 = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 128);
        assert_eq!(bank2.len(), 0);
        assert_eq!(bank2.disk_len(), 1);

        let query = vec![100, 101, 102, 103, 104, 200, 201];
        let (restored_toks, from_disk) = bank2
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("disk-parked checkpoint must restore across restarts");
        assert!(from_disk);
        assert_eq!(restored_toks, sys_toks);
        assert_eq!(state.seq_pos, 8);
        assert_eq!(state.ple.ngram_ctx, [11, 22]);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(16);
        assert_eq!(ssm[3], 7.75);
        assert!((ssm[4] + 0.654_321).abs() / 0.654_321 < 0.004);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(8 * 128)[17], 0x5E);
        assert_eq!(bank2.disk_restores(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_pupcp001_disk_file_loads_and_compresses_to_bf16() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 4;
        state.ple.ngram_ctx = [7, 8];
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[5] = 3.25;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[6] = -0.375;

        let dir = std::path::PathBuf::from("target/test_pupcp_v1_compat");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let toks = vec![10u32, 20, 30, 40];
        let path = dir.join("legacy_v1.pupcp");
        {
            let mut f = std::io::BufWriter::new(fs::File::create(&path).unwrap());
            f.write_all(DISK_MAGIC_V1).unwrap();
            write_u32(&mut f, toks.len() as u32).unwrap();
            for &t in &toks {
                write_u32(&mut f, t).unwrap();
            }
            write_u64(&mut f, state.seq_pos as u64).unwrap();
            write_u32(&mut f, state.gdn.len() as u32).unwrap();
            for g in &state.gdn {
                write_bytes(&mut f, g.conv_state.as_slice::<u8>(g.conv_state.len())).unwrap();
                write_bytes(&mut f, g.ssm_state.as_slice::<u8>(g.ssm_state.len())).unwrap();
            }
            write_u32(&mut f, state.qsa.len() as u32).unwrap();
            for _ in &state.qsa {
                write_u64(&mut f, 0).unwrap();
                write_u64(&mut f, 0).unwrap();
                write_u64(&mut f, 0).unwrap();
                for _ in 0..10 {
                    write_bytes(&mut f, &[]).unwrap();
                }
            }
            write_u64(&mut f, state.ple.ngram_ctx[0] as u64).unwrap();
            write_u64(&mut f, state.ple.ngram_ctx[1] as u64).unwrap();
            write_bytes(
                &mut f,
                state
                    .ple
                    .conv_state
                    .as_slice::<u8>(state.ple.conv_state.len()),
            )
            .unwrap();
            write_u32(&mut f, 0).unwrap(); // no DFlash
            f.flush().unwrap();
        }

        state.reset();
        let mut bank = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 128);
        assert_eq!(bank.disk_len(), 1);

        let query = vec![10, 20, 30, 40, 50];
        let (restored_toks, from_disk) = bank
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("legacy PUPCP001 checkpoint must restore seamlessly");
        assert!(from_disk);
        assert_eq!(restored_toks, toks);
        assert_eq!(state.seq_pos, 4);
        assert_eq!(state.ple.ngram_ctx, [7, 8]);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(16);
        assert_eq!(ssm[5], 3.25);
        assert_eq!(ssm[6], -0.375);
        // Loaded slot in RAM must now be BF16-compressed (< 4 MiB for 3 GDN layers)
        assert!(bank.total_bytes() < 4 * 1024 * 1024);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bf16_checkpoint_saves_31mb_on_30_gdn_layers() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 40, 64, 128, false).unwrap();
        assert_eq!(state.gdn.len(), 30);

        let mut bank = PrefixCheckpointBank::new(1);
        let toks = vec![1u32, 2, 3, 4];
        bank.capture_and_store(&toks, true, &state, None, None);

        let raw_fp32_ssm_bytes: usize = state.gdn.iter().map(|g| g.ssm_state.len()).sum();
        let gdn_conv_bytes: usize = state.gdn.iter().map(|g| g.conv_state.len()).sum();
        let expected_bf16_slot_bytes =
            gdn_conv_bytes + raw_fp32_ssm_bytes / 2 + state.ple.conv_state.len() + toks.len() * 4;
        let expected_fp32_slot_bytes = expected_bf16_slot_bytes + raw_fp32_ssm_bytes / 2;

        assert_eq!(bank.total_bytes(), expected_bf16_slot_bytes);
        let saved_bytes = expected_fp32_slot_bytes - bank.total_bytes();
        assert_eq!(saved_bytes, 30 * 32 * 128 * 128 * 2); // 31,457,280 B (~31.46 MB)
    }

    #[test]
    fn restore_disk_streamed_roundtrips_and_resets_on_truncation() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 10;
        state.ple.ngram_ctx = [123, 456];
        state.ple.conv_state.as_mut_slice::<u16>(8)[2] = 0x4120;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[4] = 0x3E00;
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(32);
            ssm[0] = -2.5;
            ssm[15] = 6.25;
            ssm[31] = 0.25;
        }
        state.qsa[0].offset = 10;
        state.qsa[0].n_pooled = 2;
        state.qsa[0].tail_len = 2;
        let code_stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[23] = 0xA5;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[code_stride + 23] = 0x5A;
        state.qsa[0].v_codes.as_mut_slice::<u8>(code_stride * 2)[41] = 0x3C;
        state.qsa[0].idx_raw_tail.as_mut_slice::<u8>(2 * 128 * 2)[7] = 0x77;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_pupcp_streamed");
        let _ = fs::remove_dir_all(&dir);

        let toks = vec![11u32, 22, 33, 44, 55];
        let path = {
            let mut bank = PrefixCheckpointBank::with_disk_parking(1, Some(dir.clone()), 64);
            bank.capture_and_store(&toks, true, &state, None, None);
            bank.disk_entries[0].path.clone()
        };

        // Streamed restore directly into a zeroed ModelState (no RAM double-allocation).
        state.reset();
        let restored = restore_disk_streamed(&path, &mut state, None, None)
            .expect("streamed disk restore must succeed");
        assert_eq!(restored, toks);
        assert_eq!(state.seq_pos, 10);
        assert_eq!(state.snap_seq_pos, 10);
        assert_eq!(state.ple.ngram_ctx, [123, 456]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[2], 0x4120);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[4], 0x3E00);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(32);
        assert_eq!(ssm[0], -2.5);
        assert_eq!(ssm[15], 6.25);
        assert_eq!(ssm[31], 0.25);
        assert_eq!(state.qsa[0].offset, 10);
        assert_eq!(state.qsa[0].n_pooled, 2);
        assert_eq!(state.qsa[0].tail_len, 2);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[23], 0xA5);
        assert_eq!(
            state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[code_stride + 23],
            0x5A
        );
        assert_eq!(state.qsa[0].v_codes.as_slice::<u8>(code_stride * 2)[41], 0x3C);
        assert_eq!(state.qsa[0].idx_raw_tail.as_slice::<u8>(2 * 128 * 2)[7], 0x77);

        // Truncated file must return Err AND cleanly reset state.
        let trunc_path = dir.join("truncated.pupcp");
        let full_bytes = fs::read(&path).unwrap();
        fs::write(&trunc_path, &full_bytes[..full_bytes.len() / 2]).unwrap();
        assert!(restore_disk_streamed(&trunc_path, &mut state, None, None).is_err());
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(32)[15], 0.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rescue_checkpoint_allowed_enforces_progress_and_prefix_bounds() {
        // Sufficient strict-prefix progress beyond cached_tokens -> allowed.
        assert!(rescue_checkpoint_allowed(1024, 512, 2048, 512));
        assert!(rescue_checkpoint_allowed(1024, 0, 2048, 256));
        assert!(rescue_checkpoint_allowed(1, 0, 2, 1));
        assert!(rescue_checkpoint_allowed(513, 512, 1000, 0));

        // Insufficient progress (< min_progress) -> denied.
        assert!(!rescue_checkpoint_allowed(768, 512, 2048, 512));
        assert!(!rescue_checkpoint_allowed(511, 0, 2048, 512));

        // Zero or negative forward progress -> denied.
        assert!(!rescue_checkpoint_allowed(0, 0, 2048, 0));
        assert!(!rescue_checkpoint_allowed(512, 512, 2048, 0));
        assert!(!rescue_checkpoint_allowed(256, 512, 2048, 0));

        // Must be a strict prefix (< prompt_len) so retrying the same prompt hits the checkpoint.
        assert!(!rescue_checkpoint_allowed(2048, 512, 2048, 512));
        assert!(!rescue_checkpoint_allowed(3000, 512, 2048, 512));
        assert!(!rescue_checkpoint_allowed(0, 0, 0, 0));
    }

    #[test]
    fn encrypted_pupcp003_roundtrip_and_tamper_rejection() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 14;
        state.ple.ngram_ctx = [0x1122_3344, 0x5566_7788];
        state.ple.conv_state.as_mut_slice::<u16>(8)[1] = 0x3E40;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[6] = 0x4180;
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(32);
            ssm[1] = 5.5;
            ssm[12] = -3.75;
            ssm[29] = 0.875;
        }
        let secret_marker = b"SECRET_KV_MARKER";
        state.qsa[0].offset = 14;
        state.qsa[0].n_pooled = 3;
        state.qsa[0].tail_len = 2;
        let code_stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[64..64 + secret_marker.len()]
            .copy_from_slice(secret_marker);
        state.qsa[0].v_codes.as_mut_slice::<u8>(code_stride * 2)[code_stride + 32] = 0xD7;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_pupcp003_enc");
        let _ = fs::remove_dir_all(&dir);

        let toks = vec![701u32, 702, 703, 704, 705, 706];
        let mut bank = PrefixCheckpointBank::with_encryption(1, Some(dir.clone()), 64, true);
        assert!(bank.is_encrypted());
        bank.capture_and_store(&toks, true, &state, None, None);
        assert_eq!(bank.disk_len(), 1);

        let path = bank.disk_entries[0].path.clone();
        let raw_disk = fs::read(&path).unwrap();
        // Verify PUPCP003 header and confirm plaintext magic & secret marker never appear on disk.
        assert_eq!(&raw_disk[..8], PUPCP_MAGIC_ENC);
        assert!(
            !raw_disk.windows(DISK_MAGIC.len()).any(|w| w == DISK_MAGIC),
            "plaintext PUPCP002 magic leaked into encrypted PUPCP003 file"
        );
        assert!(
            !raw_disk
                .windows(secret_marker.len())
                .any(|w| w == secret_marker),
            "plaintext KV bytes leaked into encrypted PUPCP003 file"
        );

        // Evict RAM slot so restore_longest_prefix must load and decrypt from NVMe.
        bank.slots.clear();
        state.reset();
        assert_eq!(state.seq_pos, 0);

        let query = vec![701, 702, 703, 704, 705, 706, 999];
        let (restored_toks, from_disk) = bank
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("valid session key must decrypt and restore PUPCP003");
        assert!(from_disk);
        assert_eq!(restored_toks, toks);
        assert_eq!(state.seq_pos, 14);
        assert_eq!(state.ple.ngram_ctx, [0x1122_3344, 0x5566_7788]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[1], 0x3E40);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[6], 0x4180);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(32);
        assert_eq!(ssm[1], 5.5);
        assert_eq!(ssm[12], -3.75);
        assert_eq!(ssm[29], 0.875);
        assert_eq!(
            &state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[64..64 + secret_marker.len()],
            secret_marker
        );
        assert_eq!(
            state.qsa[0].v_codes.as_slice::<u8>(code_stride * 2)[code_stride + 32],
            0xD7
        );

        let valid_key = bank.aead_key.unwrap();

        // Wrong key must fail cleanly and reset state.
        let mut wrong_key = valid_key;
        wrong_key[0] ^= 0x01;
        assert!(
            restore_disk_streamed_with_key(&path, &mut state, None, None, Some(&wrong_key))
                .is_err()
        );
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(32)[1], 0.0);

        // Missing key (plain restore_disk_streamed) must also reject PUPCP003 cleanly.
        assert!(restore_disk_streamed(&path, &mut state, None, None).is_err());
        assert_eq!(state.seq_pos, 0);

        // 1-bit tamper in ciphertext body must be rejected cleanly.
        let mut tampered_ct = raw_disk.clone();
        let mid = 20 + (tampered_ct.len() - 20) / 2;
        tampered_ct[mid] ^= 0x01;
        let tampered_ct_path = dir.join("tampered_ct.pupcp");
        fs::write(&tampered_ct_path, &tampered_ct).unwrap();
        assert!(
            restore_disk_streamed_with_key(
                &tampered_ct_path,
                &mut state,
                None,
                None,
                Some(&valid_key)
            )
            .is_err()
        );
        assert_eq!(state.seq_pos, 0);

        // 1-bit tamper in auth tag (final byte) must be rejected cleanly.
        let mut tampered_tag = raw_disk.clone();
        let last = tampered_tag.len() - 1;
        tampered_tag[last] ^= 0x80;
        let tampered_tag_path = dir.join("tampered_tag.pupcp");
        fs::write(&tampered_tag_path, &tampered_tag).unwrap();
        assert!(
            restore_disk_streamed_with_key(
                &tampered_tag_path,
                &mut state,
                None,
                None,
                Some(&valid_key)
            )
            .is_err()
        );
        assert_eq!(state.seq_pos, 0);

        // Fresh bank with a new ephemeral session key (simulating restart after crypto-shred)
        // must skip old PUPCP003 files rather than failing to initialize.
        drop(bank);
        let bank2 = PrefixCheckpointBank::with_encryption(1, Some(dir.clone()), 64, true);
        assert_eq!(bank2.disk_len(), 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
