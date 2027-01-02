//! HorizonKV v0.7.0 — Clean-room Rust tiered cold-KV engine with certified Moment-Box bounds,
//! Zero-Drop Value Moment Residual estimation, mean-centered FWHT 4-bit / 3-bit / Int8 codecs,
//! 4 KiB-aligned `F_NOCACHE` NVMe L4 offload, staggered 1-step-ahead prefetch, and per-session
//! AES-256-GCM AEAD encryption with crypto-shredding on drop.
//!
//! Clean-room Rust implementation inspired by HorizonKV v0.7.0 (MIT attribution: `ashhart/HKV`).

use aes_gcm::aead::{Aead, OsRng, Payload, rand_core::RngCore};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};
use rayon::prelude::*;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering, compiler_fence};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::metal::{MetalContext, MtlBuffer};

/// Default cold-KV block granularity (tokens per MomentBox & NVMe cold block).
pub const HKV_BLOCK_TOKENS: usize = 64;

/// Default Quest Level-2 Super-Box fanout (16 contiguous 64-token pages = 1,024 tokens/Super-Box).
pub const QUEST_SUPERBOX_FANOUT: usize = 16;

/// Default Quest staggered refresh interval (`ri = 16`: refresh layer `l` at step `t` when
/// `(t + l) % ri == 0`, overridable via `PEWTER_QUEST_RI`).
pub const QUEST_DEFAULT_RI: usize = 16;

/// NVMe direct-I/O sector alignment (4 KiB).
pub const NVME_SECTOR_BYTES: usize = 4096;

/// Composite key identifying a cold KV block: `(layer, kv_head, block_id)`.
pub type ColdBlockKey = (u16, u16, u32);

/// Magic header for serialized `EncodedColdBlock` payloads.
const COLD_PAYLOAD_MAGIC: [u8; 4] = *b"HKV1";

/// Magic header for disk-backed `.mbox` serialized `MomentBox` records.
const MBOX_RECORD_MAGIC: [u8; 4] = *b"MBX1";

/// Minimum non-contiguous page batch size to fan out parallel rayon decode/AEAD.
const PARALLEL_READ_BATCH_MIN: usize = 8;

/// Minimum non-contiguous L4 disk block batch size to fan out 4-worker parallel `F_NOCACHE`
/// `pread` gather (`PEWTER_HKV_PARALLEL_PREAD`, default `true` ON; `Strata` `2985f5b`).
pub const HKV_PARALLEL_PREAD_MIN_BLOCKS: usize = 4;

/// Maximum concurrent scoped worker threads for scattered L4 cold-KV `pread` gather.
pub const HKV_PARALLEL_PREAD_MAX_WORKERS: usize = 4;

/// 16 KiB Apple Silicon VM page alignment for host `F_NOCACHE` staging buffers (strictly
/// satisfies both 4 KiB NVMe sector alignment and 16 KiB XNU VM page alignment).
const HKV_STAGE_ALIGN_BYTES: usize = 16_384;

pub(crate) fn parse_hkv_parallel_pread_env(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Whether 4-worker parallel `F_NOCACHE` `pread` gather for `>= 4` scattered L4 cold-KV blocks
/// (`PEWTER_HKV_PARALLEL_PREAD`) is enabled (default `true` ON; `=0` reverts to sequential gather).
pub fn hkv_parallel_pread_enabled() -> bool {
    std::env::var("PEWTER_HKV_PARALLEL_PREAD")
        .ok()
        .map(|v| parse_hkv_parallel_pread_env(&v))
        .unwrap_or(true)
}

/// Maximum per-thread retained capacity in the reusable 4 KiB-aligned direct-I/O buffer pool.
const MAX_POOLED_ALIGNED_4K_BYTES: usize = 16 * 1024 * 1024;

/// Maximum coalesced single `pread` span in bytes (`16 MiB`).
const MAX_COALESCED_READ_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of pre-fetched decoded-ready payloads buffered in the async staging cache.
const PREFETCH_STAGING_CAP: usize = 64;

// =============================================================================
// 1. Per-Session AES-256-GCM AEAD + Crypto-Shredding
// =============================================================================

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

/// Build an 8-byte little-endian AAD binding `(layer, kv_head, block_id)` to a cold KV block.
#[inline]
pub fn build_block_aad(layer: u16, kv_head: u16, block_id: u32) -> [u8; 8] {
    let mut aad = [0u8; 8];
    aad[0..2].copy_from_slice(&layer.to_le_bytes());
    aad[2..4].copy_from_slice(&kv_head.to_le_bytes());
    aad[4..8].copy_from_slice(&block_id.to_le_bytes());
    aad
}

/// Build a domain-separated 12-byte AAD binding `(layer, kv_head, block_id)` to a spilled `.mbox` record.
#[inline]
pub fn build_mbox_aad(layer: u16, kv_head: u16, block_id: u32) -> [u8; 12] {
    let mut aad = [0u8; 12];
    aad[0..4].copy_from_slice(&MBOX_RECORD_MAGIC);
    aad[4..6].copy_from_slice(&layer.to_le_bytes());
    aad[6..8].copy_from_slice(&kv_head.to_le_bytes());
    aad[8..12].copy_from_slice(&block_id.to_le_bytes());
    aad
}

/// Read `PEWTER_HKV_MBOX_SPILL` environment flag (default `false`).
pub fn hkv_mbox_spill_from_env() -> bool {
    match std::env::var("PEWTER_HKV_MBOX_SPILL") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Cryptographically zeroize a byte buffer via volatile writes + compiler fence.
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

/// Per-session AES-256-GCM AEAD key with collision-free 96-bit nonces (`salt || atomic_counter`)
/// and volatile crypto-shredding on `Drop`.
pub struct SessionAeadKey {
    raw_key: [u8; 32],
    cipher: Aes256Gcm,
    nonce_salt: [u8; 4],
    nonce_counter: AtomicU64,
}

impl SessionAeadKey {
    /// Generate a fresh 256-bit ephemeral session key and 32-bit random nonce salt from `OsRng`.
    pub fn generate() -> Self {
        let key = Aes256Gcm::generate_key(OsRng);
        let mut raw_key = [0u8; 32];
        raw_key.copy_from_slice(key.as_slice());
        Self::from_bytes(raw_key)
    }

    /// Construct a `SessionAeadKey` from an explicit 32-byte key (with fresh random nonce salt).
    pub fn from_bytes(raw_key: [u8; 32]) -> Self {
        let cipher =
            Aes256Gcm::new_from_slice(&raw_key).expect("32-byte key is always valid for AES-256");
        let mut nonce_salt = [0u8; 4];
        OsRng.fill_bytes(&mut nonce_salt);
        Self {
            raw_key,
            cipher,
            nonce_salt,
            nonce_counter: AtomicU64::new(1),
        }
    }

    /// Encrypt `plaintext` with `aad` using a unique 96-bit nonce `[salt(4B) || counter(8B)]`.
    /// Returns `[nonce (12B) || ciphertext || gcm_tag (16B)]`.
    pub fn encrypt_block(&self, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>> {
        let ctr = self.nonce_counter.fetch_add(1, Ordering::Relaxed);
        if ctr == u64::MAX {
            bail!("SessionAeadKey nonce counter exhausted");
        }
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[..4].copy_from_slice(&self.nonce_salt);
        nonce_bytes[4..].copy_from_slice(&ctr.to_le_bytes());

        let nonce = Nonce::from_slice(&nonce_bytes);
        let ciphertext = self
            .cipher
            .encrypt(
                nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|_| anyhow!("AES-256-GCM block encryption failed"))?;

        let mut out = Vec::with_capacity(12 + ciphertext.len());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    /// Authenticate `aad` + 16-byte GCM tag and decrypt `[nonce (12B) || ciphertext || tag]`.
    pub fn decrypt_block(&self, aad: &[u8], payload: &[u8]) -> Result<Vec<u8>> {
        if payload.len() < 12 + 16 {
            bail!(
                "encrypted block payload too short ({} B < 28 B)",
                payload.len()
            );
        }
        let nonce = Nonce::from_slice(&payload[..12]);
        let ciphertext = &payload[12..];
        self.cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|_| anyhow!("AES-256-GCM block authentication failed (tampered or wrong AAD/key)"))
    }
}

impl Drop for SessionAeadKey {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.raw_key);
        zeroize_bytes(&mut self.nonce_salt);
    }
}

// =============================================================================
// 2. Mean-Centered Fast Walsh-Hadamard 4-bit / 3-bit / Int8 Cold-KV Codec
// =============================================================================

/// Cold-KV quantization format for host RAM and NVMe L4 blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColdQuant {
    /// Mean-centered FWHT + symmetric per-token Int8 (1 byte/elem).
    Int8 = 0,
    /// Mean-centered FWHT + 4-bit Gaussian Lloyd-Max (2 codes/byte).
    Wht4 = 1,
    /// Mean-centered FWHT + 3-bit Gaussian Lloyd-Max (8 codes -> 3 bytes).
    Wht3 = 2,
}

impl ColdQuant {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Int8),
            1 => Ok(Self::Wht4),
            2 => Ok(Self::Wht3),
            _ => bail!("unknown ColdQuant tag {v}"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Int8 => "Int8",
            Self::Wht4 => "Wht4",
            Self::Wht3 => "Wht3",
        }
    }
}

/// Exact 16-level standard normal $\mathcal{N}(0, 1)$ Lloyd-Max centroids (matching `kTq4Centroids`
/// in `shaders/common.metal`).
pub const LLOYD_MAX_4BIT_CENTROIDS: [f32; 16] = [
    -2.7325896, -2.0690172, -1.6180464, -1.2562312,
    -0.9423405, -0.6567591, -0.3880483, -0.1283950,
     0.1283950,  0.3880483,  0.6567591,  0.9423405,
     1.2562312,  1.6180464,  2.0690172,  2.7325896,
];

/// Exact 8-level standard normal $\mathcal{N}(0, 1)$ Lloyd-Max centroids (Max, 1960).
pub const LLOYD_MAX_3BIT_CENTROIDS: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560052, -0.2450942,
     0.2450942,  0.7560052,  1.3439093,  2.1519457,
];

#[inline]
fn quantize_wht4_scalar(w: f32) -> u8 {
    let a = w.abs();
    let mag = u8::from(a >= 0.2582217)
        + u8::from(a >= 0.5224037)
        + u8::from(a >= 0.7995498)
        + u8::from(a >= 1.0992858)
        + u8::from(a >= 1.4371388)
        + u8::from(a >= 1.8435318)
        + u8::from(a >= 2.4008034);
    if w >= 0.0 { 8 + mag } else { 7 - mag }
}

#[inline]
fn quantize_wht3_scalar(w: f32) -> u8 {
    let a = w.abs();
    let mag = u8::from(a >= 0.5005497) + u8::from(a >= 1.0499573) + u8::from(a >= 1.7479275);
    if w >= 0.0 { 4 + mag } else { 3 - mag }
}

/// In-place exact orthonormal Sylvester FWHT on a power-of-2 slice (`H_n * H_n = I_n`).
#[inline]
fn fwht_pow2_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        for chunk in buf.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(h);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let x = *a;
                let y = *b;
                *a = x + y;
                *b = x - y;
            }
        }
        h = step;
    }
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for x in buf.iter_mut() {
        *x *= inv_sqrt;
    }
}

/// Decompose any multiple-of-8 head dimension (e.g., `64`, `96 = 64 + 32`, `128`, `192 = 128 + 64`,
/// `256`) into largest power-of-2 chunks (`256`, `128`, `64`, `32`, `16`, `8`) and apply the exact
/// orthonormal, involutory FWHT (`1 / sqrt(chunk_len)`) to each chunk in place.
pub fn fwht_chunked_inplace(v: &mut [f32]) {
    let mut off = 0usize;
    let total = v.len();
    while off < total {
        let rem = total - off;
        let pow2 = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        let chunk = pow2.min(256);
        fwht_pow2_inplace(&mut v[off..off + chunk]);
        off += chunk;
    }
}

/// Outward-ceiling `f16` quantization for non-negative finite `f32`:
/// guarantees `f16_ceil_pos(x) >= x` strictly for all finite `x >= 0`.
#[inline]
pub fn f16_ceil_pos(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x > f16::MAX.to_f32() {
        return x;
    }
    let h = f16::from_f32(x);
    let mut bits = h.to_bits();
    if h.to_f32() < x && bits < f16::MAX.to_bits() {
        bits += 1;
    }
    f16::from_bits(bits).to_f32()
}

/// Pack 3-bit codes (`0..=7`) tightly into a byte stream (8 codes -> 3 bytes).
fn pack_wht3(codes: &[u8], out: &mut Vec<u8>) {
    let mut chunks = codes.chunks_exact(8);
    for c in &mut chunks {
        let bits: u32 = (c[0] as u32 & 7)
            | ((c[1] as u32 & 7) << 3)
            | ((c[2] as u32 & 7) << 6)
            | ((c[3] as u32 & 7) << 9)
            | ((c[4] as u32 & 7) << 12)
            | ((c[5] as u32 & 7) << 15)
            | ((c[6] as u32 & 7) << 18)
            | ((c[7] as u32 & 7) << 21);
        out.push((bits & 0xFF) as u8);
        out.push(((bits >> 8) & 0xFF) as u8);
        out.push(((bits >> 16) & 0xFF) as u8);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut bits = 0u32;
        for (i, &code) in rem.iter().enumerate() {
            bits |= (code as u32 & 7) << (3 * i);
        }
        let n_bytes = (rem.len() * 3).div_ceil(8);
        for b in 0..n_bytes {
            out.push(((bits >> (8 * b)) & 0xFF) as u8);
        }
    }
}

/// Unpack `n_codes` tightly packed 3-bit codes (`0..=7`) from `packed`.
fn unpack_wht3(packed: &[u8], n_codes: usize, dst: &mut [u8]) {
    let full_groups = n_codes / 8;
    for g in 0..full_groups {
        let b = g * 3;
        let bits = (packed[b] as u32)
            | ((packed[b + 1] as u32) << 8)
            | ((packed[b + 2] as u32) << 16);
        let o = g * 8;
        dst[o] = (bits & 7) as u8;
        dst[o + 1] = ((bits >> 3) & 7) as u8;
        dst[o + 2] = ((bits >> 6) & 7) as u8;
        dst[o + 3] = ((bits >> 9) & 7) as u8;
        dst[o + 4] = ((bits >> 12) & 7) as u8;
        dst[o + 5] = ((bits >> 15) & 7) as u8;
        dst[o + 6] = ((bits >> 18) & 7) as u8;
        dst[o + 7] = ((bits >> 21) & 7) as u8;
    }
    let rem_start = full_groups * 8;
    let rem_codes = n_codes - rem_start;
    if rem_codes > 0 {
        let b0 = full_groups * 3;
        let rem_bytes = (rem_codes * 3).div_ceil(8);
        let mut bits = 0u32;
        for b in 0..rem_bytes {
            bits |= (packed[b0 + b] as u32) << (8 * b);
        }
        for i in 0..rem_codes {
            dst[rem_start + i] = ((bits >> (3 * i)) & 7) as u8;
        }
    }
}

fn coded_bytes_for(quant: ColdQuant, n_tok: usize, dim: usize) -> usize {
    let n_elems = n_tok * dim;
    match quant {
        ColdQuant::Int8 => n_elems,
        ColdQuant::Wht4 => n_elems.div_ceil(2),
        ColdQuant::Wht3 => (n_elems * 3).div_ceil(8),
    }
}

fn encode_tensor_block(
    data: &[f32],
    n_tok: usize,
    dim: usize,
    quant: ColdQuant,
) -> (Vec<u16>, Vec<u16>, Vec<u8>) {
    let mut mean_f64 = vec![0.0f64; dim];
    for t in 0..n_tok {
        let row = &data[t * dim..(t + 1) * dim];
        for (m, &x) in mean_f64.iter_mut().zip(row.iter()) {
            *m += x as f64;
        }
    }
    let inv_n = if n_tok > 0 { 1.0 / (n_tok as f64) } else { 0.0 };
    let mut mean_f16_bits = Vec::with_capacity(dim);
    let mut mean_hat = Vec::with_capacity(dim);
    for &m in &mean_f64 {
        let h = f16::from_f32((m * inv_n) as f32);
        mean_f16_bits.push(h.to_bits());
        mean_hat.push(h.to_f32());
    }

    let mut scales_f16_bits = Vec::with_capacity(n_tok);
    let mut codes = Vec::with_capacity(coded_bytes_for(quant, n_tok, dim));
    let mut work = vec![0.0f32; dim];
    let mut tmp_codes = if quant == ColdQuant::Wht3 {
        vec![0u8; dim]
    } else {
        Vec::new()
    };

    for t in 0..n_tok {
        let row = &data[t * dim..(t + 1) * dim];
        for j in 0..dim {
            work[j] = row[j] - mean_hat[j];
        }
        fwht_chunked_inplace(&mut work);

        match quant {
            ColdQuant::Int8 => {
                let mut absmax = 0.0f32;
                for &w in &work {
                    absmax = absmax.max(w.abs());
                }
                let sc = f16_ceil_pos(absmax / 127.0);
                let sc_h = f16::from_f32(sc);
                let sc_eff = sc_h.to_f32();
                scales_f16_bits.push(sc_h.to_bits());
                let inv_sc = if sc_eff > 0.0 { 1.0 / sc_eff } else { 0.0 };
                for &w in &work {
                    let q = (w * inv_sc).round().clamp(-127.0, 127.0) as i8;
                    codes.push(q as u8);
                }
            }
            ColdQuant::Wht4 => {
                let mut sq_sum = 0.0f64;
                for &w in &work {
                    sq_sum += (w as f64) * (w as f64);
                }
                let rms = (sq_sum / (dim.max(1) as f64)).sqrt() as f32;
                let sc_h = f16::from_f32(rms);
                let sc_eff = sc_h.to_f32();
                scales_f16_bits.push(sc_h.to_bits());
                let inv_sc = if sc_eff > 0.0 { 1.0 / sc_eff } else { 0.0 };
                let mut pairs = work.chunks_exact(2);
                for p in &mut pairs {
                    let c0 = quantize_wht4_scalar(p[0] * inv_sc);
                    let c1 = quantize_wht4_scalar(p[1] * inv_sc);
                    codes.push((c0 & 0x0F) | ((c1 & 0x0F) << 4));
                }
                if let Some(&last) = pairs.remainder().first() {
                    codes.push(quantize_wht4_scalar(last * inv_sc) & 0x0F);
                }
            }
            ColdQuant::Wht3 => {
                let mut sq_sum = 0.0f64;
                for &w in &work {
                    sq_sum += (w as f64) * (w as f64);
                }
                let rms = (sq_sum / (dim.max(1) as f64)).sqrt() as f32;
                let sc_h = f16::from_f32(rms);
                let sc_eff = sc_h.to_f32();
                scales_f16_bits.push(sc_h.to_bits());
                let inv_sc = if sc_eff > 0.0 { 1.0 / sc_eff } else { 0.0 };
                for (dst, &w) in tmp_codes.iter_mut().zip(work.iter()) {
                    *dst = quantize_wht3_scalar(w * inv_sc);
                }
                pack_wht3(&tmp_codes, &mut codes);
            }
        }
    }

    (mean_f16_bits, scales_f16_bits, codes)
}

fn decode_tensor_block(
    mean_f16_bits: &[u16],
    scales_f16_bits: &[u16],
    codes: &[u8],
    n_tok: usize,
    dim: usize,
    quant: ColdQuant,
    out: &mut [f32],
) {
    debug_assert_eq!(mean_f16_bits.len(), dim);
    debug_assert_eq!(scales_f16_bits.len(), n_tok);
    debug_assert!(out.len() >= n_tok * dim);

    let mut mean_hat = Vec::with_capacity(dim);
    for &b in mean_f16_bits {
        mean_hat.push(f16::from_bits(b).to_f32());
    }

    let row_code_bytes = coded_bytes_for(quant, 1, dim);
    let mut unpack_buf = if quant == ColdQuant::Wht3 {
        vec![0u8; dim]
    } else {
        Vec::new()
    };

    for t in 0..n_tok {
        let sc = f16::from_bits(scales_f16_bits[t]).to_f32();
        let row_out = &mut out[t * dim..(t + 1) * dim];
        let row_codes = &codes[t * row_code_bytes..(t + 1) * row_code_bytes];

        match quant {
            ColdQuant::Int8 => {
                for (dst, &c) in row_out.iter_mut().zip(row_codes.iter()) {
                    *dst = (c as i8 as f32) * sc;
                }
            }
            ColdQuant::Wht4 => {
                let mut idx = 0usize;
                for &byte in row_codes {
                    if idx < dim {
                        row_out[idx] = LLOYD_MAX_4BIT_CENTROIDS[(byte & 0x0F) as usize] * sc;
                        idx += 1;
                    }
                    if idx < dim {
                        row_out[idx] =
                            LLOYD_MAX_4BIT_CENTROIDS[((byte >> 4) & 0x0F) as usize] * sc;
                        idx += 1;
                    }
                }
            }
            ColdQuant::Wht3 => {
                unpack_wht3(row_codes, dim, &mut unpack_buf);
                for (dst, &c) in row_out.iter_mut().zip(unpack_buf.iter()) {
                    *dst = LLOYD_MAX_3BIT_CENTROIDS[(c & 7) as usize] * sc;
                }
            }
        }

        fwht_chunked_inplace(row_out);
        for (dst, &m) in row_out.iter_mut().zip(mean_hat.iter()) {
            *dst += m;
        }
    }
}

/// Encoded cold-KV block containing compact mean-centered FWHT codes and the exact `MomentBox`.
#[derive(Debug, Clone)]
pub struct EncodedColdBlock {
    pub quant: ColdQuant,
    pub n_tok: u16,
    pub dim: u16,
    /// Per-channel K mean (`f16` raw bits, length `dim`).
    pub k_mean: Vec<u16>,
    /// Per-channel V mean (`f16` raw bits, length `dim`).
    pub v_mean: Vec<u16>,
    /// Per-token K scales (`f16` raw bits, length `n_tok`).
    pub k_scales: Vec<u16>,
    /// Per-token V scales (`f16` raw bits, length `n_tok`).
    pub v_scales: Vec<u16>,
    /// Quantized K payload (`Int8`, packed `Wht4`, or bit-packed `Wht3`).
    pub k_codes: Vec<u8>,
    /// Quantized V payload (`Int8`, packed `Wht4`, or bit-packed `Wht3`).
    pub v_codes: Vec<u8>,
    /// Certified Theorem 1 / Theorem 2b `MomentBox` summary for this block.
    pub moment_box: MomentBox,
}

impl EncodedColdBlock {
    /// Serialized byte size of the cold KV payload (excluding the resident `MomentBox`).
    pub fn payload_byte_len(&self) -> usize {
        10 + (self.k_mean.len() + self.v_mean.len() + self.k_scales.len() + self.v_scales.len())
            * 2
            + self.k_codes.len()
            + self.v_codes.len()
    }

    /// Serialize cold KV payload (without `MomentBox`) into a compact byte buffer for RAM/NVMe.
    pub fn to_payload_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.payload_byte_len());
        out.extend_from_slice(&COLD_PAYLOAD_MAGIC);
        out.push(self.quant as u8);
        out.push(0u8); // reserved
        out.extend_from_slice(&self.n_tok.to_le_bytes());
        out.extend_from_slice(&self.dim.to_le_bytes());
        for &b in &self.k_mean {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &b in &self.v_mean {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &b in &self.k_scales {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &b in &self.v_scales {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out.extend_from_slice(&self.k_codes);
        out.extend_from_slice(&self.v_codes);
        out
    }
}

/// Encode a cold KV block (`n_tok <= 64`, head dim `dim`) using `quant`, also computing and
/// returning the exact certified `MomentBox`.
pub fn encode_block(
    k: &[f32],
    v: &[f32],
    n_tok: usize,
    dim: usize,
    quant: ColdQuant,
) -> EncodedColdBlock {
    assert!(n_tok <= u16::MAX as usize && dim <= u16::MAX as usize);
    assert!(k.len() >= n_tok * dim && v.len() >= n_tok * dim);

    let moment_box = MomentBox::from_block(k, v, n_tok, dim);
    let (k_mean, k_scales, k_codes) = encode_tensor_block(k, n_tok, dim, quant);
    let (v_mean, v_scales, v_codes) = encode_tensor_block(v, n_tok, dim, quant);

    EncodedColdBlock {
        quant,
        n_tok: n_tok as u16,
        dim: dim as u16,
        k_mean,
        v_mean,
        k_scales,
        v_scales,
        k_codes,
        v_codes,
        moment_box,
    }
}

/// Decode an `EncodedColdBlock` back to FP32 `k_out` and `v_out` (exact inverse: dequant ->
/// inverse FWHT -> add back channel mean).
pub fn decode_block(enc: &EncodedColdBlock, k_out: &mut [f32], v_out: &mut [f32]) {
    let n_tok = enc.n_tok as usize;
    let dim = enc.dim as usize;
    decode_tensor_block(
        &enc.k_mean,
        &enc.k_scales,
        &enc.k_codes,
        n_tok,
        dim,
        enc.quant,
        k_out,
    );
    decode_tensor_block(
        &enc.v_mean,
        &enc.v_scales,
        &enc.v_codes,
        n_tok,
        dim,
        enc.quant,
        v_out,
    );
}

/// Decode a serialized cold KV payload directly into FP32 `k_out` and `v_out`.
/// Returns `(n_tok, dim)`.
pub fn decode_payload_bytes(
    payload: &[u8],
    k_out: &mut [f32],
    v_out: &mut [f32],
) -> Result<(usize, usize)> {
    if payload.len() < 10 || payload[0..4] != COLD_PAYLOAD_MAGIC {
        bail!("invalid HKV cold block payload header");
    }
    let quant = ColdQuant::from_u8(payload[4])?;
    let n_tok = u16::from_le_bytes([payload[6], payload[7]]) as usize;
    let dim = u16::from_le_bytes([payload[8], payload[9]]) as usize;
    let code_bytes = coded_bytes_for(quant, n_tok, dim);
    let expected_len = 10 + (2 * dim + 2 * n_tok) * 2 + 2 * code_bytes;
    if payload.len() != expected_len {
        bail!(
            "HKV cold block payload length mismatch: got {}, expected {}",
            payload.len(),
            expected_len
        );
    }
    if k_out.len() < n_tok * dim || v_out.len() < n_tok * dim {
        bail!("output buffer too small for decoded HKV cold block");
    }

    let mut off = 10usize;
    let read_u16s = |src: &[u8], start: &mut usize, count: usize| -> Vec<u16> {
        let mut dst = Vec::with_capacity(count);
        for _ in 0..count {
            dst.push(u16::from_le_bytes([src[*start], src[*start + 1]]));
            *start += 2;
        }
        dst
    };
    let k_mean = read_u16s(payload, &mut off, dim);
    let v_mean = read_u16s(payload, &mut off, dim);
    let k_scales = read_u16s(payload, &mut off, n_tok);
    let v_scales = read_u16s(payload, &mut off, n_tok);
    let k_codes = &payload[off..off + code_bytes];
    off += code_bytes;
    let v_codes = &payload[off..off + code_bytes];

    decode_tensor_block(&k_mean, &k_scales, k_codes, n_tok, dim, quant, k_out);
    decode_tensor_block(&v_mean, &v_scales, v_codes, n_tok, dim, quant, v_out);
    Ok((n_tok, dim))
}

// =============================================================================
// 3. Certified Moment-Box & Zero-Drop Value Moment Estimator (Theorem 1 & 2b)
// =============================================================================

/// Compact certified bounding box + spherical moment summary of a cold KV block (`n_tok <= 64`).
///
/// Guarantees:
/// - `k_min[j] * k_scale <= k_{i,j} <= k_max[j] * k_scale` for all tokens `i` and channels `j`.
/// - `||k_i - k_mu_hat||_2 <= r_k` for all tokens `i`.
/// - `||v_i - v_bar_hat||_2 <= rho_v` for all tokens `i`.
#[derive(Debug, Clone)]
pub struct MomentBox {
    pub dim: usize,
    pub n_tok: u16,
    pub k_min: Vec<i8>,
    pub k_max: Vec<i8>,
    pub k_mu: Vec<i8>,
    pub v_bar: Vec<i8>,
    /// Outward-ceiling `f16`-quantized key scale so `|k_{i,j}| <= 127 * k_scale` strictly.
    pub k_scale: f32,
    /// Outward-ceiling `f16`-quantized value mean scale so `|v_bar_j| <= 127 * v_scale` strictly.
    pub v_scale: f32,
    /// Outward-ceiling `f16`-quantized Euclidean key radius: `max_i ||k_i - k_mu_hat||_2 <= r_k`.
    pub r_k: f32,
    /// Outward-ceiling `f16`-quantized Euclidean value radius: `max_i ||v_i - v_bar_hat||_2 <= rho_v`.
    pub rho_v: f32,
}

/// Certified Theorem 1 bounds on a single block's dot products and log-partition function `log Z_b(q)`.
#[derive(Debug, Clone, Copy)]
pub struct BlockCertBounds {
    pub u_box: f32,
    pub u_ball: f32,
    pub u_dot: f32,
    pub l_jensen: f32,
    pub log_z_min: f32,
    pub log_z_max: f32,
    pub log_z_est: f32,
}

/// Collapsed virtual residual representing ALL pruned cold blocks, ready to plug directly into
/// Metal / CPU `exp2` online softmax, paired with a certified Theorem 2b L2 output error bound.
#[derive(Debug, Clone)]
pub struct ColdTailResidual {
    pub v_res: Vec<f32>,
    /// Base-2 log partition of the collapsed cold tail (`ln(Z_res) * LOG2_E`).
    pub log2_z_res: f32,
    /// Certified upper bound on `||o_exact - o_zero_drop||_2` (Theorem 2 / 2b).
    pub l2_cert_bound: f32,
    /// Number of pruned cold blocks collapsed into this residual.
    pub pruned_blocks: usize,
}

impl MomentBox {
    /// Approximate resident host memory footprint of this `MomentBox` in bytes.
    pub fn heap_bytes(&self) -> usize {
        self.dim * 4 + std::mem::size_of::<Self>()
    }

    /// Serialize this `MomentBox` into a compact bit-exact binary record (`MBX1`) for `.mbox` spilling.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(28 + self.dim * 4);
        out.extend_from_slice(&MBOX_RECORD_MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&self.n_tok.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.k_scale.to_le_bytes());
        out.extend_from_slice(&self.v_scale.to_le_bytes());
        out.extend_from_slice(&self.r_k.to_le_bytes());
        out.extend_from_slice(&self.rho_v.to_le_bytes());
        out.extend(self.k_min.iter().map(|&v| v as u8));
        out.extend(self.k_max.iter().map(|&v| v as u8));
        out.extend(self.k_mu.iter().map(|&v| v as u8));
        out.extend(self.v_bar.iter().map(|&v| v as u8));
        out
    }

    /// Deserialize a bit-exact `MomentBox` from a `.mbox` binary record (`MBX1`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 28 || bytes[0..4] != MBOX_RECORD_MAGIC {
            bail!("invalid HKV .mbox MomentBox header");
        }
        let dim = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let n_tok = u16::from_le_bytes([bytes[8], bytes[9]]);
        let expected_len = 28 + dim * 4;
        if bytes.len() != expected_len {
            bail!(
                "HKV .mbox record length mismatch: got {}, expected {}",
                bytes.len(),
                expected_len
            );
        }
        let k_scale = f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let v_scale = f32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let r_k = f32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let rho_v = f32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);

        let mut off = 28usize;
        let k_min = bytes[off..off + dim].iter().map(|&b| b as i8).collect();
        off += dim;
        let k_max = bytes[off..off + dim].iter().map(|&b| b as i8).collect();
        off += dim;
        let k_mu = bytes[off..off + dim].iter().map(|&b| b as i8).collect();
        off += dim;
        let v_bar = bytes[off..off + dim].iter().map(|&b| b as i8).collect();

        Ok(Self {
            dim,
            n_tok,
            k_min,
            k_max,
            k_mu,
            v_bar,
            k_scale,
            v_scale,
            r_k,
            rho_v,
        })
    }

    /// Build a strictly certified `MomentBox` from a contiguous block of `n_tok` keys and values
    /// (`[n_tok, dim]`).
    pub fn from_block(k: &[f32], v: &[f32], n_tok: usize, dim: usize) -> Self {
        assert!(n_tok > 0 && n_tok <= u16::MAX as usize);
        assert!(k.len() >= n_tok * dim && v.len() >= n_tok * dim);

        let mut k_min_ex = vec![f32::INFINITY; dim];
        let mut k_max_ex = vec![f32::NEG_INFINITY; dim];
        let mut k_sum = vec![0.0f64; dim];
        let mut v_sum = vec![0.0f64; dim];

        for t in 0..n_tok {
            let k_row = &k[t * dim..(t + 1) * dim];
            let v_row = &v[t * dim..(t + 1) * dim];
            for j in 0..dim {
                let kj = k_row[j];
                if kj < k_min_ex[j] {
                    k_min_ex[j] = kj;
                }
                if kj > k_max_ex[j] {
                    k_max_ex[j] = kj;
                }
                k_sum[j] += kj as f64;
                v_sum[j] += v_row[j] as f64;
            }
        }

        let inv_n = 1.0 / (n_tok as f64);
        let mut k_mu_ex = vec![0.0f32; dim];
        let mut v_bar_ex = vec![0.0f32; dim];
        let mut k_absmax = 0.0f32;
        let mut v_absmax = 0.0f32;
        for j in 0..dim {
            k_mu_ex[j] = (k_sum[j] * inv_n) as f32;
            v_bar_ex[j] = (v_sum[j] * inv_n) as f32;
            k_absmax = k_absmax.max(k_min_ex[j].abs()).max(k_max_ex[j].abs());
            v_absmax = v_absmax.max(v_bar_ex[j].abs());
        }

        let mut k_scale = f16_ceil_pos(k_absmax / 127.0);
        if k_absmax > 0.0 && 127.0 * k_scale < k_absmax {
            k_scale = f16_ceil_pos(k_scale * (1.0 + 1e-3));
        }
        let mut v_scale = f16_ceil_pos(v_absmax / 127.0);
        if v_absmax > 0.0 && 127.0 * v_scale < v_absmax {
            v_scale = f16_ceil_pos(v_scale * (1.0 + 1e-3));
        }

        let mut k_min = vec![0i8; dim];
        let mut k_max = vec![0i8; dim];
        let mut k_mu = vec![0i8; dim];
        let mut v_bar = vec![0i8; dim];

        if k_scale > 0.0 {
            let inv_ks = 1.0 / k_scale;
            for j in 0..dim {
                let mut q_lo = (k_min_ex[j] * inv_ks).floor().clamp(-127.0, 127.0) as i8;
                while (q_lo as f32) * k_scale > k_min_ex[j] && q_lo > -127 {
                    q_lo -= 1;
                }
                let mut q_hi = (k_max_ex[j] * inv_ks).ceil().clamp(-127.0, 127.0) as i8;
                while (q_hi as f32) * k_scale < k_max_ex[j] && q_hi < 127 {
                    q_hi += 1;
                }
                let q_mu = (k_mu_ex[j] * inv_ks).round().clamp(-127.0, 127.0) as i8;
                k_min[j] = q_lo;
                k_max[j] = q_hi;
                k_mu[j] = q_mu;
            }
        }
        if v_scale > 0.0 {
            let inv_vs = 1.0 / v_scale;
            for j in 0..dim {
                v_bar[j] = (v_bar_ex[j] * inv_vs).round().clamp(-127.0, 127.0) as i8;
            }
        }

        // Exact outward-ceiling Euclidean radii around the quantized centers k_mu_hat & v_bar_hat.
        let mut max_rk_sq = 0.0f64;
        let mut max_rv_sq = 0.0f64;
        for t in 0..n_tok {
            let k_row = &k[t * dim..(t + 1) * dim];
            let v_row = &v[t * dim..(t + 1) * dim];
            let mut dk_sq = 0.0f64;
            let mut dv_sq = 0.0f64;
            for j in 0..dim {
                let dk = (k_row[j] as f64) - ((k_mu[j] as f64) * (k_scale as f64));
                let dv = (v_row[j] as f64) - ((v_bar[j] as f64) * (v_scale as f64));
                dk_sq += dk * dk;
                dv_sq += dv * dv;
            }
            if dk_sq > max_rk_sq {
                max_rk_sq = dk_sq;
            }
            if dv_sq > max_rv_sq {
                max_rv_sq = dv_sq;
            }
        }
        // Tiny upward safety factor (1 + 2^-20) covers f64->f32 sqrt rounding before f16_ceil_pos.
        let r_k = f16_ceil_pos((max_rk_sq.sqrt() * (1.0 + 1e-6)) as f32);
        let rho_v = f16_ceil_pos((max_rv_sq.sqrt() * (1.0 + 1e-6)) as f32);

        Self {
            dim,
            n_tok: n_tok as u16,
            k_min,
            k_max,
            k_mu,
            v_bar,
            k_scale,
            v_scale,
            r_k,
            rho_v,
        }
    }

    /// Theorem 1 certified lower/upper bounds on `log Z_b(q) = ln(sum_{i in b} exp(attn_scale * q · k_i))`.
    pub fn certified_bounds(&self, q: &[f32], attn_scale: f32) -> BlockCertBounds {
        debug_assert_eq!(q.len(), self.dim);
        let d = self.dim;
        let c_d = ((d + 4) as f64) * (2.0f64).powi(-22);
        let ks = self.k_scale as f64;

        let mut u_box_raw = 0.0f64;
        let mut box_abs_sum = 0.0f64;
        let mut q_dot_mu = 0.0f64;
        let mut mu_abs_sum = 0.0f64;
        let mut q_norm_sq = 0.0f64;

        for j in 0..d {
            let qj = q[j] as f64;
            let qa = qj.abs();
            q_norm_sq += qj * qj;

            let k_lo = (self.k_min[j] as f64) * ks;
            let k_hi = (self.k_max[j] as f64) * ks;
            let k_m = (self.k_mu[j] as f64) * ks;

            u_box_raw += if qj >= 0.0 { qj * k_hi } else { qj * k_lo };
            box_abs_sum += qa * k_lo.abs().max(k_hi.abs());
            q_dot_mu += qj * k_m;
            mu_abs_sum += qa * k_m.abs();
        }

        let q_norm = q_norm_sq.sqrt();
        let u_box = u_box_raw + c_d * box_abs_sum;
        let ball_rad = q_norm * (self.r_k as f64);
        let u_ball = q_dot_mu + ball_rad + c_d * (mu_abs_sum + ball_rad);
        let u_dot = u_box.min(u_ball);

        // Jensen lower bound accounting for i8 quantization error ||k_mu_hat - k_mu_exact||_2 <= 0.5*sqrt(d)*k_scale
        // plus Higham inner-product rounding margin.
        let quant_margin = 0.5 * (d as f64).sqrt() * ks * q_norm;
        let l_jensen = q_dot_mu - quant_margin - c_d * mu_abs_sum;

        let ln_n = (self.n_tok as f64).ln();
        let tau = attn_scale as f64;
        // Outward f64->f32 safety margin (1e-5 relative + 1e-6 absolute) guarantees strict f32 soundness.
        let log_z_min_raw = ln_n + tau * l_jensen;
        let log_z_max_raw = ln_n + tau * u_dot;
        let slack = 1e-6 + 1e-6 * log_z_min_raw.abs().max(log_z_max_raw.abs());
        let log_z_min = (log_z_min_raw - slack) as f32;
        let log_z_max = (log_z_max_raw + slack) as f32;
        let log_z_est = ((ln_n + tau * q_dot_mu) as f32).clamp(log_z_min, log_z_max);

        BlockCertBounds {
            u_box: u_box as f32,
            u_ball: u_ball as f32,
            u_dot: u_dot as f32,
            l_jensen: l_jensen as f32,
            log_z_min,
            log_z_max,
            log_z_est,
        }
    }
}

/// Collapse ALL unselected (`!selected_mask[b]`) cold blocks into a single Zero-Drop virtual
/// residual `(v_res, log2_z_res)` plus an exact Theorem 2 / 2b certified L2 output error bound.
pub fn compute_zero_drop_residual(
    boxes: &[MomentBox],
    selected_mask: &[bool],
    q: &[f32],
    attn_scale: f32,
) -> ColdTailResidual {
    assert_eq!(boxes.len(), selected_mask.len());
    let dim = q.len();
    let pruned_blocks = selected_mask.iter().filter(|&&sel| !sel).count();
    if pruned_blocks == 0 || boxes.is_empty() {
        return ColdTailResidual {
            v_res: vec![0.0f32; dim],
            log2_z_res: f32::NEG_INFINITY,
            l2_cert_bound: 0.0,
            pruned_blocks: 0,
        };
    }

    let bounds: Vec<BlockCertBounds> = boxes
        .iter()
        .map(|b| b.certified_bounds(q, attn_scale))
        .collect();

    // 1. Collapse pruned blocks in log-space for v_res and log2_z_res.
    let mut max_est_p = f64::NEG_INFINITY;
    for (b, &sel) in selected_mask.iter().enumerate() {
        if !sel {
            max_est_p = max_est_p.max(bounds[b].log_z_est as f64);
        }
    }
    let mut sum_exp_p = 0.0f64;
    for (b, &sel) in selected_mask.iter().enumerate() {
        if !sel {
            sum_exp_p += ((bounds[b].log_z_est as f64) - max_est_p).exp();
        }
    }
    let ln_z_res = max_est_p + sum_exp_p.ln();
    let log2_z_res = (ln_z_res * std::f64::consts::LOG2_E) as f32;

    let mut v_res_f64 = vec![0.0f64; dim];
    for (b, &sel) in selected_mask.iter().enumerate() {
        if !sel {
            let w = ((bounds[b].log_z_est as f64) - ln_z_res).exp();
            let vs = boxes[b].v_scale as f64;
            for j in 0..dim {
                v_res_f64[j] += w * (boxes[b].v_bar[j] as f64) * vs;
            }
        }
    }
    let v_res: Vec<f32> = v_res_f64.iter().map(|&x| x as f32).collect();

    // 2. Certified Theorem 2 / 2b L2 output error bound:
    //    o* - o_hat = (1 / (Z_S + Z_P)) * [ sum_{b in P} (A_b - Z_b * v_bar_b)
    //                                     + sum_{b in P} (Z_b - Z_hat_b) * (v_bar_b - o_hat) ]
    // Shift all log-partition values by max(log_z_max) across all blocks so exponentials never overflow.
    let mut shift = f64::NEG_INFINITY;
    for bnd in &bounds {
        shift = shift.max(bnd.log_z_max as f64);
    }

    let mut z_s_min = 0.0f64;
    let mut z_p_min = 0.0f64;
    let mut z_p_max = 0.0f64;
    let mut max_rho_p = 0.0f64;

    // Also build a reference center v_ref (estimated global output) for O(B*d) diameter bounding.
    let mut max_est_all = f64::NEG_INFINITY;
    for bnd in &bounds {
        max_est_all = max_est_all.max(bnd.log_z_est as f64);
    }
    let mut sum_est_all = 0.0f64;
    for bnd in &bounds {
        sum_est_all += ((bnd.log_z_est as f64) - max_est_all).exp();
    }
    let mut v_ref = vec![0.0f64; dim];
    for (b, bnd) in bounds.iter().enumerate() {
        let w = ((bnd.log_z_est as f64) - max_est_all).exp() / sum_est_all;
        let vs = boxes[b].v_scale as f64;
        for j in 0..dim {
            v_ref[j] += w * (boxes[b].v_bar[j] as f64) * vs;
        }
    }

    let mut r_all = 0.0f64;
    let mut dist_to_ref = vec![0.0f64; boxes.len()];
    for (b, bx) in boxes.iter().enumerate() {
        let vs = bx.v_scale as f64;
        let mut d_sq = 0.0f64;
        for j in 0..dim {
            let diff = (bx.v_bar[j] as f64) * vs - v_ref[j];
            d_sq += diff * diff;
        }
        let dist = d_sq.sqrt();
        dist_to_ref[b] = dist;
        // o_hat is a convex combination of {v_i : i in S} U {v_bar_hat_b : b in P}.
        let rad = if selected_mask[b] {
            dist + (bx.rho_v as f64)
        } else {
            dist
        };
        if rad > r_all {
            r_all = rad;
        }

        let z_lo = ((bounds[b].log_z_min as f64) - shift).exp();
        let z_hi = ((bounds[b].log_z_max as f64) - shift).exp();
        if selected_mask[b] {
            z_s_min += z_lo;
        } else {
            z_p_min += z_lo;
            z_p_max += z_hi;
            max_rho_p = max_rho_p.max(bx.rho_v as f64);
        }
    }

    let denom_base = z_s_min + z_p_min;
    let mut term_val_sum = 0.0f64;
    let mut term_mass_sum = 0.0f64;

    for (b, &sel) in selected_mask.iter().enumerate() {
        if sel {
            continue;
        }
        let z_lo = ((bounds[b].log_z_min as f64) - shift).exp();
        let z_est = ((bounds[b].log_z_est as f64) - shift).exp();
        let z_hi = ((bounds[b].log_z_max as f64) - shift).exp();

        let denom_hi = (denom_base + (z_hi - z_lo)).max(1e-300);
        let denom_lo = denom_base.max(1e-300);

        // Max value-dispersion ratio for block b: Z_b / (Z_S + Z_P) <= z_hi / (z_s_min + z_p_min + (z_hi - z_lo))
        term_val_sum += (z_hi / denom_hi) * (boxes[b].rho_v as f64);

        // Max mass-estimation error ratio |Z_b - Z_hat_b| / (Z_S + Z_P):
        let ratio_pos = (z_hi - z_est).max(0.0) / denom_hi;
        let ratio_neg = (z_est - z_lo).max(0.0) / denom_lo;
        let m_b = dist_to_ref[b] + r_all;
        term_mass_sum += ratio_pos.max(ratio_neg) * m_b;
    }

    // Tighter global value-dispersion envelope: (Z_P_max / (Z_S_min + Z_P_max)) * max_{b in P} rho_{v,b}.
    let term_val_env = if (z_s_min + z_p_max) > 0.0 {
        (z_p_max / (z_s_min + z_p_max)) * max_rho_p
    } else {
        max_rho_p
    };
    let term_val = term_val_sum.min(term_val_env);

    // Diameter cap: both o* and o_hat lie in the ball around v_ref of radius max_c (dist_c + rho_c).
    let mut r_star = r_all;
    for (b, bx) in boxes.iter().enumerate() {
        r_star = r_star.max(dist_to_ref[b] + (bx.rho_v as f64));
    }
    let raw_bound = (term_val + term_mass_sum).min(r_all + r_star);
    let l2_cert_bound = (raw_bound * (1.0 + 1e-5) + 1e-6) as f32;

    ColdTailResidual {
        v_res,
        log2_z_res,
        l2_cert_bound,
        pruned_blocks,
    }
}

/// Exact 4-line online log-sum-exp merge of a `ColdTailResidual` into an unnormalized
/// FlashAttention / Metal `exp2` online softmax accumulator `(o, m_log2, l)` (final output `o / l`).
#[inline]
pub fn merge_residual_online_f32(
    o: &mut [f32],
    m_log2: &mut f32,
    l: &mut f32,
    res: &ColdTailResidual,
) {
    if res.pruned_blocks == 0 || !res.log2_z_res.is_finite() {
        return;
    }
    debug_assert_eq!(o.len(), res.v_res.len());
    let m_new = m_log2.max(res.log2_z_res);
    let alpha = if m_log2.is_finite() {
        (*m_log2 - m_new).exp2()
    } else {
        0.0
    };
    let beta = (res.log2_z_res - m_new).exp2();
    let l_new = *l * alpha + beta;
    for (oi, &vi) in o.iter_mut().zip(res.v_res.iter()) {
        *oi = *oi * alpha + beta * vi;
    }
    *m_log2 = m_new;
    *l = l_new;
}

// =============================================================================
// 4. Adaptive Tiered Host-RAM / 4 KiB-Aligned F_NOCACHE NVMe L4 Cold Store
// =============================================================================

#[inline]
fn align_up_4k(n: usize) -> usize {
    (n.max(1) + (NVME_SECTOR_BYTES - 1)) & !(NVME_SECTOR_BYTES - 1)
}

/// 16 KiB-aligned (and 4 KiB sector-aligned) heap buffer for direct / `F_NOCACHE` NVMe `pread`/`pwrite`.
struct Aligned4kBuf {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

impl Aligned4kBuf {
    fn new(len: usize) -> Result<Self> {
        let aligned_len = (len.max(1) + (HKV_STAGE_ALIGN_BYTES - 1)) & !(HKV_STAGE_ALIGN_BYTES - 1);
        let layout = Layout::from_size_align(aligned_len, HKV_STAGE_ALIGN_BYTES)
            .context("invalid 16 KiB aligned buffer layout")?;
        // SAFETY: `aligned_len >= 16384 > 0` and alignment is a power of two.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            bail!("failed to allocate {aligned_len}-byte 16 KiB-aligned buffer");
        }
        Ok(Self {
            ptr,
            len: aligned_len,
            layout,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid for `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Aligned4kBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `self.layout` in `Aligned4kBuf::new`.
        unsafe {
            dealloc(self.ptr, self.layout);
        }
    }
}

// Thread-local reusable 4 KiB-aligned direct-I/O buffer pool eliminating per-call
// `alloc_zeroed`/`dealloc` heap churn on `F_NOCACHE` NVMe `pread`/`pwrite` paths.
thread_local! {
    static ALIGNED_4K_POOL: RefCell<Option<Aligned4kBuf>> = const { RefCell::new(None) };
}

static ALIGNED_4K_POOL_HITS: AtomicU64 = AtomicU64::new(0);
static ALIGNED_4K_POOL_ALLOCS: AtomicU64 = AtomicU64::new(0);

/// Borrow a thread-local 4 KiB-aligned direct-I/O buffer of at least `min_len` bytes, growing
/// only when needed and returning buffers up to `MAX_POOLED_ALIGNED_4K_BYTES` back to the pool.
fn with_aligned_4k_buf<R>(
    min_len: usize,
    f: impl FnOnce(&mut Aligned4kBuf) -> Result<R>,
) -> Result<R> {
    let needed = align_up_4k(min_len);
    let mut buf = ALIGNED_4K_POOL.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(existing) = slot.take() {
            if existing.len >= needed {
                ALIGNED_4K_POOL_HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(existing);
            }
        }
        ALIGNED_4K_POOL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        Aligned4kBuf::new(needed)
    })?;
    let res = f(&mut buf);
    if buf.len <= MAX_POOLED_ALIGNED_4K_BYTES {
        ALIGNED_4K_POOL.with(|cell| {
            let mut slot = cell.borrow_mut();
            let keep_new = slot.as_ref().is_none_or(|cur| buf.len >= cur.len);
            if keep_new {
                *slot = Some(buf);
            }
        });
    }
    res
}

/// 4 KiB sector-aligned `F_NOCACHE` NVMe backing file with a dedicated `O_RDONLY + F_NOCACHE`
/// read fd alongside the `O_RDWR + F_NOCACHE` write fd (eliminating APFS RW vnode lock contention
/// on concurrent reads), unlinking itself cleanly on `Drop`.
struct NvmeBackingFile {
    path: PathBuf,
    write_file: File,
    read_file: File,
    next_offset: AtomicU64,
}

static NVME_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

impl NvmeBackingFile {
    fn create(dir: &Path) -> Result<Self> {
        Self::create_with_ext(dir, "bin")
    }

    fn create_with_ext(dir: &Path, ext: &str) -> Result<Self> {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create HorizonKV NVMe dir {}", dir.display()))?;
        let seq = NVME_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = dir.join(format!("hkv_l4_{pid}_{seq}.{ext}"));
        let write_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("failed to create HorizonKV NVMe file {}", path.display()))?;

        // Open a dedicated `O_RDONLY` fd on the same inode so concurrent `pread`s never contend
        // on APFS's RW vnode lock (`NakliTechie/mlx-nvme` 4a3fd29b73 / c65ab128ad).
        let read_file = match OpenOptions::new().read(true).open(&path) {
            Ok(f) => f,
            Err(err) => {
                let _ = fs::remove_file(&path);
                return Err(err).with_context(|| {
                    format!("failed to open O_RDONLY fd on HorizonKV file {}", path.display())
                });
            }
        };

        #[cfg(target_os = "macos")]
        {
            // Bypass macOS unified buffer cache on BOTH write and read fds so cold KV traffic
            // never pressures GPU/host RAM.
            for (label, fd) in [
                ("write", write_file.as_raw_fd()),
                ("read", read_file.as_raw_fd()),
            ] {
                // SAFETY: `fd` is an open file descriptor owned by `write_file`/`read_file`.
                let rc = unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) };
                if rc == -1 {
                    let err = std::io::Error::last_os_error();
                    let _ = fs::remove_file(&path);
                    return Err(err).with_context(|| {
                        format!("fcntl(F_NOCACHE, 1) failed on HorizonKV {label} fd")
                    });
                }
            }
        }

        Ok(Self {
            path,
            write_file,
            read_file,
            next_offset: AtomicU64::new(0),
        })
    }

    fn pwrite_all(&self, file_offset: u64, slice: &[u8]) -> Result<()> {
        let fd = self.write_file.as_raw_fd();
        let total = slice.len();
        let mut written = 0usize;
        while written < total {
            // SAFETY: `fd` is open and `slice[written..]` is valid for `total - written` bytes.
            let n = unsafe {
                libc::pwrite(
                    fd,
                    slice.as_ptr().add(written).cast(),
                    total - written,
                    (file_offset + written as u64) as libc::off_t,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err).context("HorizonKV NVMe pwrite failed");
            }
            if n == 0 {
                bail!("HorizonKV NVMe pwrite returned 0 bytes");
            }
            written += n as usize;
        }
        Ok(())
    }

    fn pread_exact_into(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        let fd = self.read_file.as_raw_fd();
        let total = dst.len();
        let mut read_so_far = 0usize;
        while read_so_far < total {
            // SAFETY: `fd` is open and `dst[read_so_far..]` is valid for `total - read_so_far`.
            let n = unsafe {
                libc::pread(
                    fd,
                    dst.as_mut_ptr().add(read_so_far).cast(),
                    total - read_so_far,
                    (file_offset + read_so_far as u64) as libc::off_t,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err).context("HorizonKV NVMe pread failed");
            }
            if n == 0 {
                bail!("unexpected EOF during HorizonKV NVMe pread at offset {file_offset}");
            }
            read_so_far += n as usize;
        }
        Ok(())
    }

    /// Write `data` padded to a 4 KiB sector boundary at the next aligned offset via `pwrite`
    /// using the thread-local 4 KiB-aligned direct-I/O buffer pool.
    /// Returns `(file_offset, aligned_len)`.
    fn write_aligned(&self, data: &[u8]) -> Result<(u64, usize)> {
        let aligned_len = align_up_4k(data.len());
        let file_offset = self
            .next_offset
            .fetch_add(aligned_len as u64, Ordering::Relaxed);
        with_aligned_4k_buf(aligned_len, |buf| {
            let dst = &mut buf.as_mut_slice()[..aligned_len];
            dst[..data.len()].copy_from_slice(data);
            dst[data.len()..aligned_len].fill(0);
            self.pwrite_all(file_offset, dst)
        })?;
        Ok((file_offset, aligned_len))
    }

    /// Coalesce a contiguous batch of block payloads into a single 4 KiB-aligned `pwrite()`.
    /// Each payload is individually 4 KiB sector-aligned inside the coalesced run so subsequent
    /// single-block `read_aligned()` calls work identically without extra framing.
    fn write_aligned_batch(&self, payloads: &[&[u8]]) -> Result<Vec<(u64, usize)>> {
        if payloads.is_empty() {
            return Ok(Vec::new());
        }
        if payloads.len() == 1 {
            return Ok(vec![self.write_aligned(payloads[0])?]);
        }
        let mut total_aligned = 0usize;
        let mut metas = Vec::with_capacity(payloads.len());
        for p in payloads {
            let alen = align_up_4k(p.len());
            metas.push((total_aligned as u64, alen));
            total_aligned = total_aligned
                .checked_add(alen)
                .ok_or_else(|| anyhow!("HorizonKV coalesced batch size overflow"))?;
        }
        let base_offset = self
            .next_offset
            .fetch_add(total_aligned as u64, Ordering::Relaxed);
        with_aligned_4k_buf(total_aligned, |buf| {
            let dst = &mut buf.as_mut_slice()[..total_aligned];
            for (p, &(rel_off, alen)) in payloads.iter().zip(metas.iter()) {
                let start = rel_off as usize;
                dst[start..start + p.len()].copy_from_slice(p);
                dst[start + p.len()..start + alen].fill(0);
            }
            self.pwrite_all(base_offset, dst)
        })?;
        for (off, _) in &mut metas {
            *off += base_offset;
        }
        Ok(metas)
    }

    fn read_aligned_no_guard(
        &self,
        file_offset: u64,
        payload_len: usize,
        aligned_len: usize,
    ) -> Result<Vec<u8>> {
        debug_assert!(payload_len <= aligned_len);
        with_aligned_4k_buf(aligned_len, |buf| {
            let dst = &mut buf.as_mut_slice()[..aligned_len];
            self.pread_exact_into(file_offset, dst)?;
            Ok(dst[..payload_len].to_vec())
        })
    }

    /// Read `aligned_len` bytes from `file_offset` via thread-safe `O_RDONLY + F_NOCACHE` `pread`
    /// using the thread-local 4 KiB-aligned buffer pool and return the leading `payload_len` bytes.
    fn read_aligned(
        &self,
        file_offset: u64,
        payload_len: usize,
        aligned_len: usize,
    ) -> Result<Vec<u8>> {
        let _prio_guard = crate::expert_cache::enter_high_prio_nvme_io();
        self.read_aligned_no_guard(file_offset, payload_len, aligned_len)
    }

    /// Batch read `(file_offset, payload_len, aligned_len)` entries:
    /// - Coalesces contiguous runs (`<= 16 MiB`) into a single `O_RDONLY + F_NOCACHE` `pread`.
    /// - For `>= 4` non-contiguous L4 blocks when `PEWTER_HKV_PARALLEL_PREAD` is enabled (default),
    ///   fans out reads across up to 4 scoped threads using 16 KiB-aligned `F_NOCACHE` staging
    ///   (`Strata` `2985f5b`), preserving exact output order and bit-exact data.
    fn read_aligned_batch(&self, requests: &[(u64, usize, usize)]) -> Result<Vec<Vec<u8>>> {
        self.read_aligned_batch_with_parallel(requests, hkv_parallel_pread_enabled())
    }

    fn read_aligned_batch_with_parallel(
        &self,
        requests: &[(u64, usize, usize)],
        parallel_enabled: bool,
    ) -> Result<Vec<Vec<u8>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let _prio_guard = crate::expert_cache::enter_high_prio_nvme_io();
        if requests.len() == 1 {
            let (off, plen, alen) = requests[0];
            return Ok(vec![self.read_aligned_no_guard(off, plen, alen)?]);
        }

        // Check whether the entire batch is a single contiguous sector-aligned extent.
        let mut is_contiguous = true;
        let mut total_aligned = 0usize;
        for (i, &(off, _, alen)) in requests.iter().enumerate() {
            total_aligned = total_aligned.saturating_add(alen);
            if i + 1 < requests.len() && off.saturating_add(alen as u64) != requests[i + 1].0 {
                is_contiguous = false;
                break;
            }
        }
        if is_contiguous && total_aligned <= MAX_COALESCED_READ_BYTES {
            let base_off = requests[0].0;
            return with_aligned_4k_buf(total_aligned, |buf| {
                let dst = &mut buf.as_mut_slice()[..total_aligned];
                self.pread_exact_into(base_off, dst)?;
                let mut out = Vec::with_capacity(requests.len());
                let mut rel = 0usize;
                for &(_, plen, alen) in requests {
                    out.push(dst[rel..rel + plen].to_vec());
                    rel += alen;
                }
                Ok(out)
            });
        }

        if parallel_enabled && requests.len() >= HKV_PARALLEL_PREAD_MIN_BLOCKS {
            let fd = self.read_file.as_raw_fd();
            let use_aligned_16k = crate::gguf::aligned_nocache_enabled();
            let n_workers = requests.len().min(HKV_PARALLEL_PREAD_MAX_WORKERS);
            let chunk_size = requests.len().div_ceil(n_workers);
            let mut results: Vec<Result<Vec<u8>>> =
                (0..requests.len()).map(|_| Ok(Vec::new())).collect();

            thread::scope(|s| {
                for (req_chunk, out_chunk) in requests
                    .chunks(chunk_size)
                    .zip(results.chunks_mut(chunk_size))
                {
                    s.spawn(move || {
                        for (&(off, plen, alen), slot) in
                            req_chunk.iter().zip(out_chunk.iter_mut())
                        {
                            *slot = if use_aligned_16k {
                                let mut payload = vec![0u8; plen];
                                crate::gguf::pread_aligned_nocache(fd, off, &mut payload)
                                    .with_context(|| {
                                        format!(
                                            "HorizonKV 4-worker aligned pread failed at offset {off} (len={plen})"
                                        )
                                    })
                                    .map(|()| payload)
                            } else {
                                self.read_aligned_no_guard(off, plen, alen)
                            };
                        }
                    });
                }
            });

            results.into_iter().collect()
        } else {
            requests
                .iter()
                .map(|&(off, plen, alen)| self.read_aligned_no_guard(off, plen, alen))
                .collect()
        }
    }
}

impl Drop for NvmeBackingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Configuration for `HorizonKvStore`.
#[derive(Debug, Clone)]
pub struct HorizonKvConfig {
    pub head_dim: usize,
    pub quant: ColdQuant,
    /// Host RAM tier budget in bytes (`0` = pure NVMe L4 offload mode).
    pub ram_budget_bytes: usize,
    /// Directory for 4 KiB-aligned `F_NOCACHE` NVMe L4 backing files (defaults to `~/.cache/pewter/hkv_l4/`).
    pub nvme_dir: Option<PathBuf>,
    /// Enable per-session AES-256-GCM AEAD encryption + crypto-shredding for NVMe cold blocks.
    pub encrypt: bool,
    /// Active bounded GPU KV cache size in bytes (reported in `HkvStats`).
    pub gpu_kv_bytes: usize,
}

impl HorizonKvConfig {
    /// Default NVMe L4 offload directory (`~/.cache/pewter/hkv_l4/`).
    pub fn default_nvme_dir() -> PathBuf {
        if let Some(home) = std::env::var_os("HOME") {
            PathBuf::from(home)
                .join(".cache")
                .join("pewter")
                .join("hkv_l4")
        } else {
            PathBuf::from("hkv_l4")
        }
    }
}

/// Telemetry counters for `HorizonKvStore`.
#[derive(Debug, Clone, Copy)]
pub struct HkvStats {
    pub gpu_kv_bytes: usize,
    pub ram_tier_bytes: usize,
    pub nvme_bytes: usize,
    pub moment_box_bytes: usize,
    pub total_cold_blocks: usize,
    pub prefetch_hits: u64,
    pub encrypted: bool,
}

#[derive(Debug, Clone, Copy)]
struct NvmeSlotMeta {
    file_offset: u64,
    payload_len: usize,
    aligned_len: usize,
    encrypted: bool,
}

enum BlockLocation {
    Ram { payload: Vec<u8>, lru_tick: u64 },
    Nvme(NvmeSlotMeta),
}

enum MomentBoxStorage {
    Resident(MomentBox),
    Spilled(NvmeSlotMeta),
}

struct ColdBlockSlot {
    moment_box: MomentBoxStorage,
    location: BlockLocation,
}

enum PrefetchMsg {
    Prefetch(Vec<ColdBlockKey>),
    Shutdown,
}

struct PrefetchShared {
    nvme: Arc<NvmeBackingFile>,
    aead: Option<Arc<SessionAeadKey>>,
    nvme_index: RwLock<HashMap<ColdBlockKey, NvmeSlotMeta>>,
    staging: Mutex<HashMap<ColdBlockKey, Vec<u8>>>,
}

/// Metadata entry for a prefix checkpoint tracked inside [`HorizonKvStore`]'s bounded LRU
/// two-point shallow + deep prefix index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HkvPrefixCheckpoint {
    pub tokens: Vec<u32>,
    pub prefix_hash: u64,
    pub n_blocks: usize,
    pub is_shallow: bool,
    pub approx_bytes: usize,
    pub lru_tick: u64,
    pub hits: u64,
}

/// Bounded LRU + byte-budget index of shallow and deep prefix checkpoints tracked alongside
/// HorizonKV cold blocks (`is_shallow` entries participate fairly in LRU eviction).
#[derive(Debug, Clone)]
pub struct HkvPrefixCheckpointIndex {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    entries: Vec<HkvPrefixCheckpoint>,
    shallow_hits: u64,
}

impl HkvPrefixCheckpointIndex {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            tick: 0,
            entries: Vec::new(),
            shallow_hits: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn shallow_count(&self) -> usize {
        self.entries.iter().filter(|e| e.is_shallow).count()
    }

    #[inline]
    pub fn shallow_hits(&self) -> u64 {
        self.shallow_hits
    }

    pub fn set_limits(&mut self, max_entries: usize, max_bytes: usize) {
        self.max_entries = max_entries;
        self.max_bytes = max_bytes;
        self.enforce_limits();
    }

    /// Returns `true` if an exact checkpoint for `prefix_tokens` (verified by hash + equality) exists.
    pub fn has_exact(&self, prefix_tokens: &[u32]) -> bool {
        let h = crate::checkpoint::hash_token_prefix(prefix_tokens);
        self.entries.iter().any(|e| {
            e.tokens.len() == prefix_tokens.len()
                && e.prefix_hash == h
                && e.tokens.as_slice() == prefix_tokens
        })
    }

    /// Return `Some(boundary)` when a shallow checkpoint should be captured at `boundary` for
    /// `prompt_tokens` starting from `reused_tokens` (skipping if already present in this index).
    pub fn shallow_checkpoint_target(
        &self,
        prompt_tokens: &[u32],
        reused_tokens: usize,
        shallow_boundary: usize,
    ) -> Option<usize> {
        if self.max_entries == 0 {
            return None;
        }
        let b = crate::checkpoint::plan_shallow_checkpoint_boundary(
            prompt_tokens.len(),
            reused_tokens,
            shallow_boundary,
        )?;
        if self.has_exact(&prompt_tokens[..b]) {
            None
        } else {
            Some(b)
        }
    }

    /// Insert or refresh a shallow or deep prefix checkpoint, evicting LRU entries as needed to
    /// respect both `max_entries` and `max_bytes`.
    pub fn insert(
        &mut self,
        prefix_tokens: &[u32],
        is_shallow: bool,
        approx_bytes: usize,
    ) -> bool {
        if self.max_entries == 0 || prefix_tokens.is_empty() {
            return false;
        }
        let h = crate::checkpoint::hash_token_prefix(prefix_tokens);
        self.tick += 1;
        if let Some(existing) = self.entries.iter_mut().find(|e| {
            e.tokens.len() == prefix_tokens.len()
                && e.prefix_hash == h
                && e.tokens.as_slice() == prefix_tokens
        }) {
            existing.lru_tick = self.tick;
            if !is_shallow {
                existing.is_shallow = false;
            }
            return true;
        }
        let n_blocks = prefix_tokens.len().div_ceil(HKV_BLOCK_TOKENS);
        self.total_bytes = self.total_bytes.saturating_add(approx_bytes);
        self.entries.push(HkvPrefixCheckpoint {
            tokens: prefix_tokens.to_vec(),
            prefix_hash: h,
            n_blocks,
            is_shallow,
            approx_bytes,
            lru_tick: self.tick,
            hits: 0,
        });
        self.enforce_limits();
        true
    }

    /// Match the longest strict prefix of `prompt_tokens`, bumping its LRU tick & hit counters.
    pub fn match_longest_prefix(&mut self, prompt_tokens: &[u32]) -> Option<HkvPrefixCheckpoint> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, ent) in self.entries.iter().enumerate() {
            let n = ent.tokens.len();
            if n > 0 && n < prompt_tokens.len() && prompt_tokens.starts_with(&ent.tokens) {
                if best.is_none_or(|(_, bl)| n > bl) {
                    best = Some((idx, n));
                }
            }
        }
        let (idx, _) = best?;
        self.tick += 1;
        let ent = &mut self.entries[idx];
        ent.lru_tick = self.tick;
        ent.hits += 1;
        if ent.is_shallow {
            self.shallow_hits += 1;
        }
        Some(ent.clone())
    }

    fn enforce_limits(&mut self) {
        while self.entries.len() > self.max_entries
            || (self.max_bytes > 0 && self.total_bytes > self.max_bytes && self.entries.len() > 1)
        {
            let Some((victim, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.lru_tick)
            else {
                break;
            };
            let removed = self.entries.swap_remove(victim);
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
        }
    }
}

/// Adaptive Tiered Host-RAM / 4 KiB-Aligned `F_NOCACHE` NVMe L4 Cold Store with
/// resident or `.mbox`-spilled `MomentBox` index, optional per-session AES-256-GCM AEAD +
/// crypto-shredding, coalesced batch spills, and staggered 1-step-ahead async NVMe prefetching.
pub struct HorizonKvStore {
    config: HorizonKvConfig,
    nvme_dir: PathBuf,
    slots: HashMap<ColdBlockKey, ColdBlockSlot>,
    prefix_index: HkvPrefixCheckpointIndex,
    lru_tick: u64,
    ram_tier_bytes: usize,
    nvme_bytes: usize,
    moment_box_bytes: usize,
    mbox_spill_enabled: bool,
    mbox_file: Option<Arc<NvmeBackingFile>>,
    mbox_nvme_bytes: usize,
    prefetch_hits: u64,
    shared: Arc<PrefetchShared>,
    prefetch_tx: Option<Sender<PrefetchMsg>>,
    prefetch_worker: Option<JoinHandle<()>>,
}

impl HorizonKvStore {
    /// Create a new `HorizonKvStore` with an ephemeral `F_NOCACHE` NVMe backing file and
    /// background 1-step-ahead prefetch worker.
    pub fn new(config: HorizonKvConfig) -> Result<Self> {
        let nvme_dir = config
            .nvme_dir
            .clone()
            .unwrap_or_else(HorizonKvConfig::default_nvme_dir);
        let nvme = Arc::new(NvmeBackingFile::create(&nvme_dir)?);
        let aead = if config.encrypt {
            Some(Arc::new(SessionAeadKey::generate()))
        } else {
            None
        };

        let shared = Arc::new(PrefetchShared {
            nvme,
            aead,
            nvme_index: RwLock::new(HashMap::new()),
            staging: Mutex::new(HashMap::new()),
        });

        let (tx, rx) = mpsc::channel::<PrefetchMsg>();
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("hkv-prefetch".to_string())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        PrefetchMsg::Shutdown => break,
                        PrefetchMsg::Prefetch(keys) => {
                            // Filter to keys not already staged and present on NVMe.
                            let work: Vec<(ColdBlockKey, NvmeSlotMeta)> = {
                                let st = worker_shared.staging.lock().unwrap();
                                let idx = worker_shared.nvme_index.read().unwrap();
                                keys.into_iter()
                                    .filter(|k| !st.contains_key(k))
                                    .filter_map(|k| idx.get(&k).copied().map(|m| (k, m)))
                                    .collect()
                            };
                            if work.is_empty() {
                                continue;
                            }
                            let reqs: Vec<(u64, usize, usize)> = work
                                .iter()
                                .map(|&(_, m)| (m.file_offset, m.payload_len, m.aligned_len))
                                .collect();
                            let raw_results: Vec<Option<Vec<u8>>> =
                                match worker_shared.nvme.read_aligned_batch(&reqs) {
                                    Ok(v) => v.into_iter().map(Some).collect(),
                                    Err(_) => work
                                        .iter()
                                        .map(|&(_, m)| {
                                            worker_shared
                                                .nvme
                                                .read_aligned(
                                                    m.file_offset,
                                                    m.payload_len,
                                                    m.aligned_len,
                                                )
                                                .ok()
                                        })
                                        .collect(),
                                };
                            let decoded: Vec<(ColdBlockKey, Vec<u8>)> =
                                if work.len() >= PARALLEL_READ_BATCH_MIN {
                                    work.par_iter()
                                        .zip(raw_results.into_par_iter())
                                        .filter_map(|(&(key, meta), raw_opt)| {
                                            let raw = raw_opt?;
                                            let pt = if meta.encrypted {
                                                let aead_key = worker_shared.aead.as_ref()?;
                                                let aad = build_block_aad(key.0, key.1, key.2);
                                                aead_key.decrypt_block(&aad, &raw).ok()?
                                            } else {
                                                raw
                                            };
                                            Some((key, pt))
                                        })
                                        .collect()
                                } else {
                                    work.iter()
                                        .zip(raw_results.into_iter())
                                        .filter_map(|(&(key, meta), raw_opt)| {
                                            let raw = raw_opt?;
                                            let pt = if meta.encrypted {
                                                let aead_key = worker_shared.aead.as_ref()?;
                                                let aad = build_block_aad(key.0, key.1, key.2);
                                                aead_key.decrypt_block(&aad, &raw).ok()?
                                            } else {
                                                raw
                                            };
                                            Some((key, pt))
                                        })
                                        .collect()
                                };
                            let mut st = worker_shared.staging.lock().unwrap();
                            for (key, plaintext) in decoded {
                                if st.len() >= PREFETCH_STAGING_CAP {
                                    if let Some(evict_k) = st.keys().next().copied() {
                                        st.remove(&evict_k);
                                    }
                                }
                                st.insert(key, plaintext);
                            }
                        }
                    }
                }
            })
            .context("failed to spawn HorizonKV prefetch worker thread")?;

        let prefix_budget = config.ram_budget_bytes;
        Ok(Self {
            config,
            nvme_dir,
            slots: HashMap::new(),
            prefix_index: HkvPrefixCheckpointIndex::new(
                crate::checkpoint::DEFAULT_PREFIX_CACHE_SLOTS * 2,
                prefix_budget,
            ),
            lru_tick: 0,
            ram_tier_bytes: 0,
            nvme_bytes: 0,
            moment_box_bytes: 0,
            mbox_spill_enabled: hkv_mbox_spill_from_env(),
            mbox_file: None,
            mbox_nvme_bytes: 0,
            prefetch_hits: 0,
            shared,
            prefetch_tx: Some(tx),
            prefetch_worker: Some(worker),
        })
    }

    /// Enable or disable automatic disk-backed `.mbox` MomentBox spilling.
    pub fn set_mbox_spill(&mut self, enabled: bool) {
        self.mbox_spill_enabled = enabled;
    }

    /// Builder-style toggle for disk-backed `.mbox` MomentBox spilling.
    pub fn with_mbox_spill(mut self, enabled: bool) -> Self {
        self.mbox_spill_enabled = enabled;
        self
    }

    /// Total NVMe bytes currently stored in the sidecar `.mbox` MomentBox spill file.
    pub fn mbox_nvme_bytes(&self) -> usize {
        self.mbox_nvme_bytes
    }

    fn ensure_mbox_file(&mut self) -> Result<Arc<NvmeBackingFile>> {
        if let Some(ref f) = self.mbox_file {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(NvmeBackingFile::create_with_ext(&self.nvme_dir, "mbox")?);
        self.mbox_file = Some(Arc::clone(&f));
        Ok(f)
    }

    fn remove_prior_slot(&mut self, key: ColdBlockKey) {
        if let Some(prev) = self.slots.remove(&key) {
            match prev.moment_box {
                MomentBoxStorage::Resident(mb) => {
                    self.moment_box_bytes = self.moment_box_bytes.saturating_sub(mb.heap_bytes());
                }
                MomentBoxStorage::Spilled(m) => {
                    self.mbox_nvme_bytes = self.mbox_nvme_bytes.saturating_sub(m.aligned_len);
                }
            }
            match prev.location {
                BlockLocation::Ram { payload: p, .. } => {
                    self.ram_tier_bytes = self.ram_tier_bytes.saturating_sub(p.len());
                }
                BlockLocation::Nvme(m) => {
                    self.nvme_bytes = self.nvme_bytes.saturating_sub(m.aligned_len);
                    self.shared.nvme_index.write().unwrap().remove(&key);
                }
            }
            self.shared.staging.lock().unwrap().remove(&key);
        }
    }

    fn spill_single_mbox(&mut self, key: ColdBlockKey, mb: &MomentBox) -> Result<NvmeSlotMeta> {
        let raw = mb.to_bytes();
        let (wire, encrypted) = if let Some(ref aead) = self.shared.aead {
            let aad = build_mbox_aad(key.0, key.1, key.2);
            (aead.encrypt_block(&aad, &raw)?, true)
        } else {
            (raw, false)
        };
        let mbox_file = self.ensure_mbox_file()?;
        let (file_offset, aligned_len) = mbox_file.write_aligned(&wire)?;
        self.mbox_nvme_bytes += aligned_len;
        Ok(NvmeSlotMeta {
            file_offset,
            payload_len: wire.len(),
            aligned_len,
            encrypted,
        })
    }

    /// Encode and spill a cold KV block (`n_tok <= 64`) into the Host-RAM LRU tier or directly
    /// onto the 4 KiB-aligned `F_NOCACHE` NVMe L4 tier (optionally AES-256-GCM encrypted).
    pub fn spill_block(
        &mut self,
        layer: u16,
        kv_head: u16,
        block_id: u32,
        k_f32: &[f32],
        v_f32: &[f32],
        n_tok: usize,
    ) -> Result<()> {
        let key: ColdBlockKey = (layer, kv_head, block_id);
        let enc = encode_block(k_f32, v_f32, n_tok, self.config.head_dim, self.config.quant);
        let payload = enc.to_payload_bytes();

        self.remove_prior_slot(key);

        let location = if self.config.ram_budget_bytes > 0
            && payload.len() <= self.config.ram_budget_bytes
        {
            while self.ram_tier_bytes + payload.len() > self.config.ram_budget_bytes {
                if !self.evict_oldest_ram_block_to_nvme()? {
                    break;
                }
            }
            self.lru_tick += 1;
            self.ram_tier_bytes += payload.len();
            BlockLocation::Ram {
                payload,
                lru_tick: self.lru_tick,
            }
        } else {
            let meta = self.write_payload_to_nvme(key, &payload)?;
            BlockLocation::Nvme(meta)
        };

        let moment_box = if self.mbox_spill_enabled {
            let meta = self.spill_single_mbox(key, &enc.moment_box)?;
            MomentBoxStorage::Spilled(meta)
        } else {
            self.moment_box_bytes += enc.moment_box.heap_bytes();
            MomentBoxStorage::Resident(enc.moment_box)
        };

        self.slots.insert(
            key,
            ColdBlockSlot {
                moment_box,
                location,
            },
        );
        Ok(())
    }

    /// Batch-encode and spill multiple cold KV blocks with coalesced single-`pwrite()` NVMe I/O
    /// and parallel rayon AES-256-GCM encryption when `--encrypt-cache` is enabled.
    pub fn spill_blocks_batch(
        &mut self,
        blocks: &[(u16, u16, u32, &[f32], &[f32], usize)],
    ) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        if blocks.len() == 1 {
            let (l, h, b, k, v, nt) = blocks[0];
            return self.spill_block(l, h, b, k, v, nt);
        }

        let head_dim = self.config.head_dim;
        let quant = self.config.quant;
        let encoded: Vec<(ColdBlockKey, Vec<u8>, MomentBox)> = blocks
            .par_iter()
            .map(|&(l, h, b, k, v, nt)| {
                let enc = encode_block(k, v, nt, head_dim, quant);
                let payload = enc.to_payload_bytes();
                ((l, h, b), payload, enc.moment_box)
            })
            .collect();

        for &(key, _, _) in &encoded {
            self.remove_prior_slot(key);
        }

        // Split into RAM-resident vs NVMe-bound blocks.
        let mut ram_items: Vec<(ColdBlockKey, Vec<u8>, MomentBox)> = Vec::new();
        let mut nvme_items: Vec<(ColdBlockKey, Vec<u8>, MomentBox)> = Vec::new();
        if self.config.ram_budget_bytes == 0 {
            nvme_items = encoded;
        } else {
            for item in encoded {
                if item.1.len() <= self.config.ram_budget_bytes {
                    ram_items.push(item);
                } else {
                    nvme_items.push(item);
                }
            }
        }

        // Spill all NVMe-bound blocks with parallel rayon AEAD encryption + one coalesced pwrite().
        let mut pending_mboxes: Vec<(ColdBlockKey, MomentBox, BlockLocation)> =
            Vec::with_capacity(ram_items.len() + nvme_items.len());

        if !nvme_items.is_empty() {
            let aead_opt = self.shared.aead.as_ref();
            let encrypted = aead_opt.is_some();
            let wire_payloads: Vec<Vec<u8>> = if let Some(aead) = aead_opt {
                nvme_items
                    .par_iter()
                    .map(|(key, payload, _)| {
                        let aad = build_block_aad(key.0, key.1, key.2);
                        aead.encrypt_block(&aad, payload)
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                nvme_items.iter().map(|(_, p, _)| p.clone()).collect()
            };
            let slices: Vec<&[u8]> = wire_payloads.iter().map(|v| v.as_slice()).collect();
            let locs = self.shared.nvme.write_aligned_batch(&slices)?;
            let mut idx_w = self.shared.nvme_index.write().unwrap();
            for (((key, _payload, mb), wire), (file_offset, aligned_len)) in
                nvme_items.into_iter().zip(wire_payloads.iter()).zip(locs)
            {
                let meta = NvmeSlotMeta {
                    file_offset,
                    payload_len: wire.len(),
                    aligned_len,
                    encrypted,
                };
                self.nvme_bytes += aligned_len;
                idx_w.insert(key, meta);
                pending_mboxes.push((key, mb, BlockLocation::Nvme(meta)));
            }
        }

        for (key, payload, mb) in ram_items {
            while self.ram_tier_bytes + payload.len() > self.config.ram_budget_bytes {
                if !self.evict_oldest_ram_block_to_nvme()? {
                    break;
                }
            }
            self.lru_tick += 1;
            self.ram_tier_bytes += payload.len();
            pending_mboxes.push((
                key,
                mb,
                BlockLocation::Ram {
                    payload,
                    lru_tick: self.lru_tick,
                },
            ));
        }

        if self.mbox_spill_enabled && !pending_mboxes.is_empty() {
            let aead_opt = self.shared.aead.as_ref();
            let encrypted = aead_opt.is_some();
            let wire_mboxes: Vec<Vec<u8>> = if let Some(aead) = aead_opt {
                pending_mboxes
                    .par_iter()
                    .map(|(key, mb, _)| {
                        let aad = build_mbox_aad(key.0, key.1, key.2);
                        aead.encrypt_block(&aad, &mb.to_bytes())
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                pending_mboxes.iter().map(|(_, mb, _)| mb.to_bytes()).collect()
            };
            let slices: Vec<&[u8]> = wire_mboxes.iter().map(|v| v.as_slice()).collect();
            let mbox_file = self.ensure_mbox_file()?;
            let locs = mbox_file.write_aligned_batch(&slices)?;
            for (((key, _mb, loc), wire), (file_offset, aligned_len)) in
                pending_mboxes.into_iter().zip(wire_mboxes.iter()).zip(locs)
            {
                self.mbox_nvme_bytes += aligned_len;
                let meta = NvmeSlotMeta {
                    file_offset,
                    payload_len: wire.len(),
                    aligned_len,
                    encrypted,
                };
                self.slots.insert(
                    key,
                    ColdBlockSlot {
                        moment_box: MomentBoxStorage::Spilled(meta),
                        location: loc,
                    },
                );
            }
        } else {
            for (key, mb, loc) in pending_mboxes {
                self.moment_box_bytes += mb.heap_bytes();
                self.slots.insert(
                    key,
                    ColdBlockSlot {
                        moment_box: MomentBoxStorage::Resident(mb),
                        location: loc,
                    },
                );
            }
        }

        Ok(())
    }

    /// Spill all currently resident `MomentBox`es to the disk-backed `.mbox` sidecar file
    /// in a single coalesced `pwrite()` (with parallel rayon AEAD encryption if enabled),
    /// freeing host RAM. Returns the number of spilled `MomentBox` records.
    pub fn spill_moment_boxes_to_disk(&mut self) -> Result<usize> {
        let keys_and_bytes: Vec<(ColdBlockKey, Vec<u8>, usize)> = self
            .slots
            .iter()
            .filter_map(|(&key, slot)| match slot.moment_box {
                MomentBoxStorage::Resident(ref mb) => Some((key, mb.to_bytes(), mb.heap_bytes())),
                MomentBoxStorage::Spilled(_) => None,
            })
            .collect();
        if keys_and_bytes.is_empty() {
            return Ok(0);
        }
        let aead_opt = self.shared.aead.as_ref();
        let encrypted = aead_opt.is_some();
        let wire_records: Vec<Vec<u8>> = if let Some(aead) = aead_opt {
            keys_and_bytes
                .par_iter()
                .map(|(key, raw, _)| {
                    let aad = build_mbox_aad(key.0, key.1, key.2);
                    aead.encrypt_block(&aad, raw)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            keys_and_bytes.iter().map(|(_, raw, _)| raw.clone()).collect()
        };
        let slices: Vec<&[u8]> = wire_records.iter().map(|v| v.as_slice()).collect();
        let mbox_file = self.ensure_mbox_file()?;
        let locs = mbox_file.write_aligned_batch(&slices)?;
        let count = keys_and_bytes.len();
        for (((key, _, heap_b), wire), (file_offset, aligned_len)) in
            keys_and_bytes.into_iter().zip(wire_records.iter()).zip(locs)
        {
            self.moment_box_bytes = self.moment_box_bytes.saturating_sub(heap_b);
            self.mbox_nvme_bytes += aligned_len;
            if let Some(slot) = self.slots.get_mut(&key) {
                slot.moment_box = MomentBoxStorage::Spilled(NvmeSlotMeta {
                    file_offset,
                    payload_len: wire.len(),
                    aligned_len,
                    encrypted,
                });
            }
        }
        Ok(count)
    }

    /// Load a bit-exact `MomentBox` for `(layer, kv_head, block_id)` whether currently resident in
    /// host RAM or spilled to the `.mbox` sidecar file.
    pub fn load_moment_box(
        &self,
        layer: u16,
        kv_head: u16,
        block_id: u32,
    ) -> Result<Option<MomentBox>> {
        let key: ColdBlockKey = (layer, kv_head, block_id);
        let Some(slot) = self.slots.get(&key) else {
            return Ok(None);
        };
        match slot.moment_box {
            MomentBoxStorage::Resident(ref mb) => Ok(Some(mb.clone())),
            MomentBoxStorage::Spilled(meta) => {
                let mbox_file = self
                    .mbox_file
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing .mbox backing file for spilled MomentBox"))?;
                let raw = mbox_file.read_aligned(
                    meta.file_offset,
                    meta.payload_len,
                    meta.aligned_len,
                )?;
                let plaintext = if meta.encrypted {
                    let aead = self
                        .shared
                        .aead
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing SessionAeadKey for encrypted .mbox"))?;
                    let aad = build_mbox_aad(layer, kv_head, block_id);
                    aead.decrypt_block(&aad, &raw)?
                } else {
                    raw
                };
                Ok(Some(MomentBox::from_bytes(&plaintext)?))
            }
        }
    }

    /// Restore all disk-spilled `.mbox` records back into resident host RAM.
    pub fn restore_moment_boxes_from_disk(&mut self) -> Result<usize> {
        let spilled: Vec<(ColdBlockKey, NvmeSlotMeta)> = self
            .slots
            .iter()
            .filter_map(|(&key, slot)| match slot.moment_box {
                MomentBoxStorage::Spilled(meta) => Some((key, meta)),
                MomentBoxStorage::Resident(_) => None,
            })
            .collect();
        if spilled.is_empty() {
            return Ok(0);
        }
        let mbox_file = self
            .mbox_file
            .as_ref()
            .ok_or_else(|| anyhow!("missing .mbox backing file"))?;
        let reqs: Vec<(u64, usize, usize)> = spilled
            .iter()
            .map(|&(_, m)| (m.file_offset, m.payload_len, m.aligned_len))
            .collect();
        let raw_vec = mbox_file.read_aligned_batch(&reqs)?;
        let aead_opt = self.shared.aead.as_ref();
        let decoded: Vec<(ColdBlockKey, MomentBox, usize)> = spilled
            .par_iter()
            .zip(raw_vec.into_par_iter())
            .map(|(&(key, meta), raw)| -> Result<(ColdBlockKey, MomentBox, usize)> {
                let pt = if meta.encrypted {
                    let aead = aead_opt
                        .ok_or_else(|| anyhow!("missing SessionAeadKey for encrypted .mbox"))?;
                    let aad = build_mbox_aad(key.0, key.1, key.2);
                    aead.decrypt_block(&aad, &raw)?
                } else {
                    raw
                };
                let mb = MomentBox::from_bytes(&pt)?;
                Ok((key, mb, meta.aligned_len))
            })
            .collect::<Result<Vec<_>>>()?;
        let count = decoded.len();
        for (key, mb, aligned_len) in decoded {
            self.mbox_nvme_bytes = self.mbox_nvme_bytes.saturating_sub(aligned_len);
            self.moment_box_bytes += mb.heap_bytes();
            if let Some(slot) = self.slots.get_mut(&key) {
                slot.moment_box = MomentBoxStorage::Resident(mb);
            }
        }
        Ok(count)
    }

    /// Batch-fetch and decode multiple cold KV blocks, coalescing contiguous NVMe reads and
    /// parallelizing non-contiguous multi-page batches (`>= 8` blocks) + AEAD decryption via rayon.
    pub fn fetch_blocks_batch(
        &mut self,
        keys: &[ColdBlockKey],
    ) -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let dim = self.config.head_dim;
        let mut results: Vec<Option<(usize, Vec<f32>, Vec<f32>)>> = vec![None; keys.len()];
        let mut nvme_misses: Vec<(usize, ColdBlockKey, NvmeSlotMeta)> = Vec::new();

        {
            let mut staging = self.shared.staging.lock().unwrap();
            for (idx, &key) in keys.iter().enumerate() {
                if let Some(staged_payload) = staging.remove(&key) {
                    self.prefetch_hits += 1;
                    let mut k_out = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                    let mut v_out = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                    let (n_tok, _) = decode_payload_bytes(&staged_payload, &mut k_out, &mut v_out)?;
                    k_out.truncate(n_tok * dim);
                    v_out.truncate(n_tok * dim);
                    results[idx] = Some((n_tok, k_out, v_out));
                    continue;
                }
                let slot = self
                    .slots
                    .get_mut(&key)
                    .ok_or_else(|| anyhow!("HorizonKV cold block {:?} not found", key))?;
                match slot.location {
                    BlockLocation::Ram {
                        ref payload,
                        ref mut lru_tick,
                    } => {
                        self.lru_tick += 1;
                        *lru_tick = self.lru_tick;
                        let mut k_out = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                        let mut v_out = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                        let (n_tok, _) = decode_payload_bytes(payload, &mut k_out, &mut v_out)?;
                        k_out.truncate(n_tok * dim);
                        v_out.truncate(n_tok * dim);
                        results[idx] = Some((n_tok, k_out, v_out));
                    }
                    BlockLocation::Nvme(meta) => {
                        nvme_misses.push((idx, key, meta));
                    }
                }
            }
        }

        if !nvme_misses.is_empty() {
            let reqs: Vec<(u64, usize, usize)> = nvme_misses
                .iter()
                .map(|&(_, _, m)| (m.file_offset, m.payload_len, m.aligned_len))
                .collect();
            let raw_blocks = self.shared.nvme.read_aligned_batch(&reqs)?;
            let aead_opt = self.shared.aead.as_ref();
            let decode_one = |(&(idx, key, meta), raw): (&(usize, ColdBlockKey, NvmeSlotMeta), Vec<u8>)|
             -> Result<(usize, usize, Vec<f32>, Vec<f32>)> {
                let pt = if meta.encrypted {
                    let aead = aead_opt
                        .ok_or_else(|| anyhow!("missing SessionAeadKey for encrypted NVMe block"))?;
                    let aad = build_block_aad(key.0, key.1, key.2);
                    aead.decrypt_block(&aad, &raw)?
                } else {
                    raw
                };
                let mut k_out = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                let mut v_out = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                let (n_tok, _) = decode_payload_bytes(&pt, &mut k_out, &mut v_out)?;
                k_out.truncate(n_tok * dim);
                v_out.truncate(n_tok * dim);
                Ok((idx, n_tok, k_out, v_out))
            };
            let decoded = if nvme_misses.len() >= PARALLEL_READ_BATCH_MIN {
                nvme_misses
                    .par_iter()
                    .zip(raw_blocks.into_par_iter())
                    .map(decode_one)
                    .collect::<Result<Vec<_>>>()?
            } else {
                nvme_misses
                    .iter()
                    .zip(raw_blocks.into_iter())
                    .map(decode_one)
                    .collect::<Result<Vec<_>>>()?
            };
            for (idx, n_tok, k_out, v_out) in decoded {
                results[idx] = Some((n_tok, k_out, v_out));
            }
        }

        results
            .into_iter()
            .map(|r| r.ok_or_else(|| anyhow!("missing decoded batch entry")))
            .collect()
    }

    fn write_payload_to_nvme(&mut self, key: ColdBlockKey, payload: &[u8]) -> Result<NvmeSlotMeta> {
        let (wire_bytes, encrypted) = if let Some(ref aead) = self.shared.aead {
            let aad = build_block_aad(key.0, key.1, key.2);
            (aead.encrypt_block(&aad, payload)?, true)
        } else {
            (payload.to_vec(), false)
        };
        let (file_offset, aligned_len) = self.shared.nvme.write_aligned(&wire_bytes)?;
        let meta = NvmeSlotMeta {
            file_offset,
            payload_len: wire_bytes.len(),
            aligned_len,
            encrypted,
        };
        self.nvme_bytes += aligned_len;
        self.shared.nvme_index.write().unwrap().insert(key, meta);
        Ok(meta)
    }

    fn evict_oldest_ram_block_to_nvme(&mut self) -> Result<bool> {
        let victim = self
            .slots
            .iter()
            .filter_map(|(&k, slot)| match slot.location {
                BlockLocation::Ram { lru_tick, .. } => Some((k, lru_tick)),
                BlockLocation::Nvme(_) => None,
            })
            .min_by_key(|&(_, tick)| tick)
            .map(|(k, _)| k);

        let Some(victim_key) = victim else {
            return Ok(false);
        };

        let ram_payload = {
            let slot = self.slots.get_mut(&victim_key).unwrap();
            let mut extracted = Vec::new();
            if let BlockLocation::Ram { ref mut payload, .. } = slot.location {
                std::mem::swap(payload, &mut extracted);
            }
            extracted
        };
        self.ram_tier_bytes = self.ram_tier_bytes.saturating_sub(ram_payload.len());
        let meta = self.write_payload_to_nvme(victim_key, &ram_payload)?;
        if let Some(slot) = self.slots.get_mut(&victim_key) {
            slot.location = BlockLocation::Nvme(meta);
        }
        Ok(true)
    }

    /// Queue predicted next-step cold block keys for asynchronous 1-step-ahead NVMe prefetching.
    pub fn prefetch_blocks_async(&self, keys: Vec<ColdBlockKey>) {
        if keys.is_empty() {
            return;
        }
        if let Some(ref tx) = self.prefetch_tx {
            let _ = tx.send(PrefetchMsg::Prefetch(keys));
        }
    }

    /// Fetch and decode a cold KV block back into FP32 `k_out` and `v_out`.
    /// Checks: (1) async prefetch staging cache -> (2) Host-RAM LRU tier -> (3) `F_NOCACHE` NVMe
    /// `pread` (+ AEAD decrypt if enabled). Returns `n_tok`.
    pub fn fetch_block(
        &mut self,
        layer: u16,
        kv_head: u16,
        block_id: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<usize> {
        let key: ColdBlockKey = (layer, kv_head, block_id);

        // 1. Async prefetch staging hit?
        if let Some(staged_payload) = self.shared.staging.lock().unwrap().remove(&key) {
            self.prefetch_hits += 1;
            let (n_tok, _) = decode_payload_bytes(&staged_payload, k_out, v_out)?;
            return Ok(n_tok);
        }

        // 2. Host-RAM LRU tier or synchronous NVMe L4 read.
        let slot = self
            .slots
            .get_mut(&key)
            .ok_or_else(|| anyhow!("HorizonKV cold block {:?} not found", key))?;

        match slot.location {
            BlockLocation::Ram {
                ref payload,
                ref mut lru_tick,
            } => {
                self.lru_tick += 1;
                *lru_tick = self.lru_tick;
                let (n_tok, _) = decode_payload_bytes(payload, k_out, v_out)?;
                Ok(n_tok)
            }
            BlockLocation::Nvme(meta) => {
                let raw = self.shared.nvme.read_aligned(
                    meta.file_offset,
                    meta.payload_len,
                    meta.aligned_len,
                )?;
                let plaintext = if meta.encrypted {
                    let aead = self
                        .shared
                        .aead
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing SessionAeadKey for encrypted NVMe block"))?;
                    let aad = build_block_aad(layer, kv_head, block_id);
                    aead.decrypt_block(&aad, &raw)?
                } else {
                    raw
                };
                let (n_tok, _) = decode_payload_bytes(&plaintext, k_out, v_out)?;
                Ok(n_tok)
            }
        }
    }

    /// Look up the resident certified `MomentBox` for a cold block.
    pub fn moment_box(&self, layer: u16, kv_head: u16, block_id: u32) -> Option<&MomentBox> {
        self.slots
            .get(&(layer, kv_head, block_id))
            .and_then(|s| match s.moment_box {
                MomentBoxStorage::Resident(ref mb) => Some(mb),
                MomentBoxStorage::Spilled(_) => None,
            })
    }

    /// Return all resident `(block_id, &MomentBox)` entries for `(layer, kv_head)` sorted by `block_id`.
    pub fn moment_boxes_for_head(&self, layer: u16, kv_head: u16) -> Vec<(u32, &MomentBox)> {
        let mut out: Vec<(u32, &MomentBox)> = self
            .slots
            .iter()
            .filter_map(|(&(l, h, b), slot)| {
                if l == layer && h == kv_head {
                    match slot.moment_box {
                        MomentBoxStorage::Resident(ref mb) => Some((b, mb)),
                        MomentBoxStorage::Spilled(_) => None,
                    }
                } else {
                    None
                }
            })
            .collect();
        out.sort_unstable_by_key(|&(b, _)| b);
        out
    }

    /// Access the bounded LRU shallow + deep prefix checkpoint index for this HorizonKV store.
    #[inline]
    pub fn prefix_index(&self) -> &HkvPrefixCheckpointIndex {
        &self.prefix_index
    }

    /// Mutably access the bounded LRU shallow + deep prefix checkpoint index.
    #[inline]
    pub fn prefix_index_mut(&mut self) -> &mut HkvPrefixCheckpointIndex {
        &mut self.prefix_index
    }

    /// Returns `true` if `prefix_tokens` is already registered in HorizonKV's prefix checkpoint index.
    pub fn has_prefix_checkpoint(&self, prefix_tokens: &[u32]) -> bool {
        self.prefix_index.has_exact(prefix_tokens)
    }

    /// Register a shallow (`is_shallow = true`) or deep (`is_shallow = false`) prefix checkpoint
    /// in HorizonKV's bounded LRU prefix index.
    pub fn register_prefix_checkpoint(
        &mut self,
        prefix_tokens: &[u32],
        is_shallow: bool,
        approx_bytes: usize,
    ) -> bool {
        self.prefix_index
            .insert(prefix_tokens, is_shallow, approx_bytes)
    }

    /// Find the longest strict matching prefix checkpoint in HorizonKV's prefix index.
    pub fn match_longest_prefix_checkpoint(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Option<HkvPrefixCheckpoint> {
        self.prefix_index.match_longest_prefix(prompt_tokens)
    }

    /// Snapshot current memory, NVMe, MomentBox, prefetch, and encryption telemetry.
    pub fn stats(&self) -> HkvStats {
        HkvStats {
            gpu_kv_bytes: self.config.gpu_kv_bytes,
            ram_tier_bytes: self.ram_tier_bytes,
            nvme_bytes: self.nvme_bytes,
            moment_box_bytes: self.moment_box_bytes,
            total_cold_blocks: self.slots.len(),
            prefetch_hits: self.prefetch_hits,
            encrypted: self.shared.aead.is_some(),
        }
    }
}

impl Drop for HorizonKvStore {
    fn drop(&mut self) {
        if let Some(tx) = self.prefetch_tx.take() {
            let _ = tx.send(PrefetchMsg::Shutdown);
        }
        if let Some(handle) = self.prefetch_worker.take() {
            let _ = handle.join();
        }
    }
}

// =============================================================================
// 4b. Training-Free Quest Level-2 Super-Box + Staggered Refresh (ri=16)
//     + 32-Thread SIMD-Group Metal Kernel (`quest_score_boxes_f16`)
// =============================================================================

/// Read `PEWTER_QUEST_RI` staggered refresh interval (default `16`, minimum `1`).
pub fn quest_ri_from_env() -> usize {
    std::env::var("PEWTER_QUEST_RI")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 1)
        .unwrap_or(QUEST_DEFAULT_RI)
}

/// Outward-ceiling signed `f32 -> f16` conversion: guarantees `f16_ceil(x).to_f32() >= x`
/// strictly for every non-NaN `f32` (including negative values and subnormals).
#[inline]
pub fn f16_ceil(x: f32) -> f16 {
    if x.is_nan() {
        return f16::NAN;
    }
    if x > f16::MAX.to_f32() {
        return f16::INFINITY;
    }
    if x < f16::MIN.to_f32() {
        return f16::MIN;
    }
    let h = f16::from_f32(x);
    if h.to_f32() >= x {
        return h;
    }
    let bits = h.to_bits();
    let next_bits = if bits == 0x8000 {
        0x0001u16 // -0.0 -> +min_subnormal
    } else if (bits & 0x8000) != 0 {
        bits - 1 // negative: smaller magnitude moves toward +inf
    } else {
        bits + 1 // positive / +0.0: larger magnitude moves toward +inf
    };
    f16::from_bits(next_bits)
}

/// Outward-flooring signed `f32 -> f16` conversion: guarantees `f16_floor(x).to_f32() <= x`
/// strictly for every non-NaN `f32` (including negative values and subnormals).
#[inline]
pub fn f16_floor(x: f32) -> f16 {
    if x.is_nan() {
        return f16::NAN;
    }
    -f16_ceil(-x)
}

/// Exact admissible Quest upper-bound score on FP32 box bounds:
/// `score(q, box) = sum_i max(q[i] * k_min[i], q[i] * k_max[i])`.
#[inline]
pub fn quest_score_box_f32(q: &[f32], k_min: &[f32], k_max: &[f32]) -> f32 {
    debug_assert_eq!(q.len(), k_min.len());
    debug_assert_eq!(q.len(), k_max.len());
    let mut acc = 0.0f32;
    for i in 0..q.len() {
        let qv = q[i];
        let lo = qv * k_min[i];
        let hi = qv * k_max[i];
        acc += lo.max(hi);
    }
    acc
}

/// Exact admissible Quest upper-bound score on compact outward-rounded FP16 box bounds:
/// `score(q, box) = sum_i max(q[i] * k_min[i], q[i] * k_max[i])`.
#[inline]
pub fn quest_score_box_f16(q: &[f32], k_min: &[f16], k_max: &[f16]) -> f32 {
    debug_assert_eq!(q.len(), k_min.len());
    debug_assert_eq!(q.len(), k_max.len());
    let mut acc = 0.0f32;
    for i in 0..q.len() {
        let qv = q[i];
        let lo = qv * k_min[i].to_f32();
        let hi = qv * k_max[i].to_f32();
        acc += lo.max(hi);
    }
    acc
}

/// Compact Level-1 Quest page bounding box for a single 64-token cold KV page in outward-rounded
/// FP16 (`k_min[j] <= k_{t,j} <= k_max[j]` for every token `t` in the page).
#[derive(Debug, Clone)]
pub struct QuestPageBox {
    pub dim: usize,
    pub k_min: Vec<f16>,
    pub k_max: Vec<f16>,
}

impl QuestPageBox {
    /// Build a strictly admissible L1 page box from FP32 element-wise `(k_min, k_max)`.
    pub fn from_bounds_f32(k_min: &[f32], k_max: &[f32]) -> Self {
        assert_eq!(k_min.len(), k_max.len());
        let dim = k_min.len();
        let mut lo = Vec::with_capacity(dim);
        let mut hi = Vec::with_capacity(dim);
        for j in 0..dim {
            let a = k_min[j].min(k_max[j]);
            let b = k_min[j].max(k_max[j]);
            lo.push(f16_floor(a));
            hi.push(f16_ceil(b));
        }
        Self {
            dim,
            k_min: lo,
            k_max: hi,
        }
    }

    /// Build a strictly admissible L1 page box directly from `[n_tok, dim]` FP32 keys.
    pub fn from_keys_f32(k: &[f32], n_tok: usize, dim: usize) -> Self {
        assert!(n_tok > 0 && k.len() >= n_tok * dim);
        let mut k_min = vec![f32::INFINITY; dim];
        let mut k_max = vec![f32::NEG_INFINITY; dim];
        for t in 0..n_tok {
            let row = &k[t * dim..(t + 1) * dim];
            for j in 0..dim {
                let v = row[j];
                if v < k_min[j] {
                    k_min[j] = v;
                }
                if v > k_max[j] {
                    k_max[j] = v;
                }
            }
        }
        Self::from_bounds_f32(&k_min, &k_max)
    }

    /// Build a strictly admissible L1 page box from an existing HorizonKV `MomentBox`.
    pub fn from_moment_box(mb: &MomentBox) -> Self {
        let mut k_min = Vec::with_capacity(mb.dim);
        let mut k_max = Vec::with_capacity(mb.dim);
        for j in 0..mb.dim {
            k_min.push((mb.k_min[j] as f32) * mb.k_scale);
            k_max.push((mb.k_max[j] as f32) * mb.k_scale);
        }
        Self::from_bounds_f32(&k_min, &k_max)
    }

    /// Exact admissible Quest upper bound `score(q, page) >= max_{t in page} q · k_t`.
    #[inline]
    pub fn score(&self, q: &[f32]) -> f32 {
        quest_score_box_f16(q, &self.k_min, &self.k_max)
    }

    /// Approximate heap footprint in bytes.
    pub fn heap_bytes(&self) -> usize {
        self.dim * 4 + std::mem::size_of::<Self>()
    }
}

/// Level-2 Quest Super-Box aggregating `QUEST_SUPERBOX_FANOUT` (16) contiguous 64-token cold KV
/// pages (1,024 tokens) via element-wise `k_min[d]`, `k_max[d]` in compact outward-rounded FP16.
///
/// Satisfies the 100% mathematically admissible upper-bound chain:
/// `score(q, superbox) >= max_{p in page_range} score(q, page_p) >= max_{t in p} q · k_t`.
#[derive(Debug, Clone)]
pub struct QuestSuperBox {
    pub dim: usize,
    pub k_min: Vec<f16>,
    pub k_max: Vec<f16>,
    pub page_range: Range<usize>,
}

impl QuestSuperBox {
    fn from_first_page(page_id: usize, page: &QuestPageBox) -> Self {
        Self {
            dim: page.dim,
            k_min: page.k_min.clone(),
            k_max: page.k_max.clone(),
            page_range: page_id..(page_id + 1),
        }
    }

    fn extend_with_page(&mut self, page_id: usize, page: &QuestPageBox) {
        debug_assert_eq!(self.dim, page.dim);
        debug_assert_eq!(self.page_range.end, page_id);
        for j in 0..self.dim {
            if page.k_min[j].to_f32() < self.k_min[j].to_f32() {
                self.k_min[j] = page.k_min[j];
            }
            if page.k_max[j].to_f32() > self.k_max[j].to_f32() {
                self.k_max[j] = page.k_max[j];
            }
        }
        self.page_range.end = page_id + 1;
    }

    /// Exact admissible Quest upper bound `score(q, superbox) >= max_{p in superbox} score(q, p)`.
    #[inline]
    pub fn score(&self, q: &[f32]) -> f32 {
        quest_score_box_f16(q, &self.k_min, &self.k_max)
    }

    /// Approximate heap footprint in bytes.
    pub fn heap_bytes(&self) -> usize {
        self.dim * 4 + std::mem::size_of::<Self>()
    }
}

/// Live pruning and staggered-refresh telemetry for `QuestL2Index` and `QuestStaggerScheduler`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuestStats {
    pub l2_superboxes_total: u64,
    pub l2_superboxes_pruned: u64,
    pub l1_pages_scored: u64,
    pub l1_pages_skipped: u64,
    pub stagger_cache_hits: u64,
    pub stagger_refreshes: u64,
}

impl QuestStats {
    /// Fraction of L1 pages skipped by Level-2 Super-Box pruning (`0.0..=1.0`).
    pub fn l1_skip_ratio(&self) -> f64 {
        let total = self.l1_pages_scored + self.l1_pages_skipped;
        if total == 0 {
            0.0
        } else {
            (self.l1_pages_skipped as f64) / (total as f64)
        }
    }

    /// Fraction of L2 Super-Boxes pruned (`0.0..=1.0`).
    pub fn l2_prune_ratio(&self) -> f64 {
        if self.l2_superboxes_total == 0 {
            0.0
        } else {
            (self.l2_superboxes_pruned as f64) / (self.l2_superboxes_total as f64)
        }
    }

    /// Fraction of per-head decode steps served from the staggered refresh cache (`0.0..=1.0`).
    pub fn stagger_hit_ratio(&self) -> f64 {
        let total = self.stagger_cache_hits + self.stagger_refreshes;
        if total == 0 {
            0.0
        } else {
            (self.stagger_cache_hits as f64) / (total as f64)
        }
    }

    fn accumulate_delta(&mut self, before: QuestStats, after: QuestStats) {
        self.l2_superboxes_total += after.l2_superboxes_total - before.l2_superboxes_total;
        self.l2_superboxes_pruned += after.l2_superboxes_pruned - before.l2_superboxes_pruned;
        self.l1_pages_scored += after.l1_pages_scored - before.l1_pages_scored;
        self.l1_pages_skipped += after.l1_pages_skipped - before.l1_pages_skipped;
    }
}

/// Heap element ordered so the *worst* retained top-K page (smallest score; on tie, largest
/// `page_id`) sits at the top of Rust's max-`BinaryHeap` for O(1) branch-and-bound pruning.
#[derive(Debug, Clone, Copy)]
struct TopKHeapEntry {
    score: f32,
    page_id: usize,
}

impl PartialEq for TopKHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.page_id == other.page_id
    }
}

impl Eq for TopKHeapEntry {}

impl PartialOrd for TopKHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKHeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Smaller score = higher heap priority (closer to root); ties break to larger page_id.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.page_id.cmp(&other.page_id))
    }
}

/// Training-Free Quest Level-2 Super-Box Hierarchical Index.
///
/// Incrementally aggregates every `QUEST_SUPERBOX_FANOUT` (16) contiguous L1 cold KV pages
/// (64 tokens/page -> 1,024 tokens/Super-Box) into an L2 `QuestSuperBox`, maintaining contiguous
/// FP16 flat slabs ready for zero-copy Apple Metal `quest_score_boxes_f16` dispatch.
#[derive(Debug, Clone)]
pub struct QuestL2Index {
    dim: usize,
    fanout: usize,
    pages: Vec<QuestPageBox>,
    superboxes: Vec<QuestSuperBox>,
    /// Contiguous `[num_pages, dim]` FP16 raw bits for Metal `quest_score_boxes_f16`.
    l1_k_min_bits: Vec<u16>,
    /// Contiguous `[num_pages, dim]` FP16 raw bits for Metal `quest_score_boxes_f16`.
    l1_k_max_bits: Vec<u16>,
    /// Contiguous `[num_superboxes, dim]` FP16 raw bits for Metal `quest_score_boxes_f16`.
    l2_k_min_bits: Vec<u16>,
    /// Contiguous `[num_superboxes, dim]` FP16 raw bits for Metal `quest_score_boxes_f16`.
    l2_k_max_bits: Vec<u16>,
    stats: QuestStats,
}

impl QuestL2Index {
    /// Create an empty `QuestL2Index` for `dim`-dimensional keys with default fanout `16`.
    pub fn new(dim: usize) -> Self {
        Self::with_fanout(dim, QUEST_SUPERBOX_FANOUT)
    }

    /// Create an empty `QuestL2Index` with explicit Super-Box fanout (`>= 1`).
    pub fn with_fanout(dim: usize, fanout: usize) -> Self {
        assert!(dim > 0, "QuestL2Index dim must be > 0");
        assert!(fanout > 0, "QuestL2Index fanout must be > 0");
        Self {
            dim,
            fanout,
            pages: Vec::new(),
            superboxes: Vec::new(),
            l1_k_min_bits: Vec::new(),
            l1_k_max_bits: Vec::new(),
            l2_k_min_bits: Vec::new(),
            l2_k_max_bits: Vec::new(),
            stats: QuestStats::default(),
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn fanout(&self) -> usize {
        self.fanout
    }

    #[inline]
    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    #[inline]
    pub fn num_superboxes(&self) -> usize {
        self.superboxes.len()
    }

    #[inline]
    pub fn pages(&self) -> &[QuestPageBox] {
        &self.pages
    }

    #[inline]
    pub fn superboxes(&self) -> &[QuestSuperBox] {
        &self.superboxes
    }

    /// Flat `[num_pages, dim]` FP16 raw bit slices `(k_min, k_max)` for Metal dispatch.
    #[inline]
    pub fn l1_flat_f16_bits(&self) -> (&[u16], &[u16]) {
        (&self.l1_k_min_bits, &self.l1_k_max_bits)
    }

    /// Flat `[num_superboxes, dim]` FP16 raw bit slices `(k_min, k_max)` for Metal dispatch.
    #[inline]
    pub fn l2_flat_f16_bits(&self) -> (&[u16], &[u16]) {
        (&self.l2_k_min_bits, &self.l2_k_max_bits)
    }

    #[inline]
    pub fn stats(&self) -> QuestStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = QuestStats::default();
    }

    fn push_page_box(&mut self, page: QuestPageBox) -> usize {
        assert_eq!(page.dim, self.dim);
        let page_id = self.pages.len();

        for &h in &page.k_min {
            self.l1_k_min_bits.push(h.to_bits());
        }
        for &h in &page.k_max {
            self.l1_k_max_bits.push(h.to_bits());
        }

        if page_id % self.fanout == 0 {
            let sb = QuestSuperBox::from_first_page(page_id, &page);
            for &h in &sb.k_min {
                self.l2_k_min_bits.push(h.to_bits());
            }
            for &h in &sb.k_max {
                self.l2_k_max_bits.push(h.to_bits());
            }
            self.superboxes.push(sb);
        } else {
            let sb_off = (self.superboxes.len() - 1) * self.dim;
            let sb = self.superboxes.last_mut().expect("non-empty superboxes");
            sb.extend_with_page(page_id, &page);
            for j in 0..self.dim {
                self.l2_k_min_bits[sb_off + j] = sb.k_min[j].to_bits();
                self.l2_k_max_bits[sb_off + j] = sb.k_max[j].to_bits();
            }
        }

        self.pages.push(page);
        page_id
    }

    /// Incrementally append one cold KV page from its FP32 `(k_min, k_max)` bounds,
    /// updating or creating the parent L2 `QuestSuperBox`. Returns the assigned `page_id`.
    pub fn push_page(&mut self, k_min: &[f32], k_max: &[f32]) -> usize {
        assert_eq!(k_min.len(), self.dim);
        assert_eq!(k_max.len(), self.dim);
        let page = QuestPageBox::from_bounds_f32(k_min, k_max);
        self.push_page_box(page)
    }

    /// Incrementally append one cold KV page directly from `[n_tok, dim]` FP32 keys.
    pub fn push_page_keys(&mut self, k: &[f32], n_tok: usize) -> usize {
        let page = QuestPageBox::from_keys_f32(k, n_tok, self.dim);
        self.push_page_box(page)
    }

    /// Incrementally append one cold KV page directly from a HorizonKV `MomentBox`.
    pub fn push_moment_box(&mut self, mb: &MomentBox) -> usize {
        assert_eq!(mb.dim, self.dim);
        let page = QuestPageBox::from_moment_box(mb);
        self.push_page_box(page)
    }

    /// Score all L1 pages on CPU (flat scan).
    pub fn score_all_pages_flat(&self, q: &[f32]) -> Vec<f32> {
        assert_eq!(q.len(), self.dim);
        self.pages.iter().map(|p| p.score(q)).collect()
    }

    /// Score all L2 Super-Boxes on CPU.
    pub fn score_all_superboxes(&self, q: &[f32]) -> Vec<f32> {
        assert_eq!(q.len(), self.dim);
        self.superboxes.iter().map(|sb| sb.score(q)).collect()
    }

    /// Reference brute-force flat L1 scan returning the top `top_k_pages` as `(page_id, score)`
    /// ordered by `(score DESC, page_id ASC)`.
    pub fn select_top_k_pages_brute_force(
        &self,
        q: &[f32],
        top_k_pages: usize,
    ) -> Vec<(usize, f32)> {
        assert_eq!(q.len(), self.dim);
        if self.pages.is_empty() || top_k_pages == 0 {
            return Vec::new();
        }
        let k = top_k_pages.min(self.pages.len());
        let mut heap: BinaryHeap<TopKHeapEntry> = BinaryHeap::with_capacity(k + 1);
        for (page_id, page) in self.pages.iter().enumerate() {
            let entry = TopKHeapEntry {
                score: page.score(q),
                page_id,
            };
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek()
                && entry < worst
            {
                heap.pop();
                heap.push(entry);
            }
        }
        let mut out: Vec<(usize, f32)> = heap.into_iter().map(|e| (e.page_id, e.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Hierarchical Level-2 Super-Box -> Level-1 Page selection using admissible branch-and-bound.
    ///
    /// - Scores all L2 Super-Boxes (`N / 16` boxes), sorts them descending by upper-bound score.
    /// - Expands up to `top_k_superboxes` Super-Boxes (pass `0` or `>= num_superboxes()` for
    ///   unbounded **100% exact** branch-and-bound with guaranteed 100% top-K recall parity vs
    ///   brute-force L1 scan).
    /// - Prunes any remaining Super-Box immediately once `top_k_pages` are filled and
    ///   `superbox_score < tau` (current K-th best L1 page score), because admissibility guarantees
    ///   no page inside a pruned Super-Box can beat `tau`.
    /// - Updates live `QuestStats`.
    pub fn select_top_k_pages(
        &mut self,
        q: &[f32],
        top_k_superboxes: usize,
        top_k_pages: usize,
    ) -> Vec<(usize, f32)> {
        assert_eq!(q.len(), self.dim);
        if self.pages.is_empty() || top_k_pages == 0 {
            return Vec::new();
        }
        let n_sb = self.superboxes.len();
        let k = top_k_pages.min(self.pages.len());
        let sb_limit = if top_k_superboxes == 0 {
            n_sb
        } else {
            top_k_superboxes.min(n_sb)
        };

        let mut sb_scores: Vec<(usize, f32)> = self
            .superboxes
            .iter()
            .enumerate()
            .map(|(sb_id, sb)| (sb_id, sb.score(q)))
            .collect();
        sb_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut heap: BinaryHeap<TopKHeapEntry> = BinaryHeap::with_capacity(k + 1);
        let mut expanded_sb = 0usize;
        let mut scored_pages = 0usize;

        for &(sb_id, sb_score) in &sb_scores {
            if expanded_sb >= sb_limit {
                break;
            }
            if heap.len() == k
                && let Some(&worst) = heap.peek()
                && sb_score < worst.score
            {
                // Exact admissible branch-and-bound termination:
                // all remaining Super-Boxes have upper bound <= sb_score < worst.score.
                break;
            }
            expanded_sb += 1;
            let range = self.superboxes[sb_id].page_range.clone();
            for page_id in range {
                scored_pages += 1;
                let entry = TopKHeapEntry {
                    score: self.pages[page_id].score(q),
                    page_id,
                };
                if heap.len() < k {
                    heap.push(entry);
                } else if let Some(&worst) = heap.peek()
                    && entry < worst
                {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        self.stats.l2_superboxes_total += n_sb as u64;
        self.stats.l2_superboxes_pruned += (n_sb - expanded_sb) as u64;
        self.stats.l1_pages_scored += scored_pages as u64;
        self.stats.l1_pages_skipped += (self.pages.len() - scored_pages) as u64;

        let mut out: Vec<(usize, f32)> = heap.into_iter().map(|e| (e.page_id, e.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Pure exact admissible branch-and-bound L2->L1 selection (`top_k_superboxes = 0`, unbounded),
    /// mathematically guaranteed to return the exact same top-`top_k_pages` as brute-force L1 scan.
    pub fn select_top_k_pages_exact(
        &mut self,
        q: &[f32],
        top_k_pages: usize,
    ) -> Vec<(usize, f32)> {
        self.select_top_k_pages(q, 0, top_k_pages)
    }

    /// Two-stage Apple Metal GPU hierarchical selection using `quest_score_boxes_f16`:
    /// Stage 1 scores all L2 Super-Boxes on GPU (`use_indices = 0`), selects the top
    /// `top_k_superboxes`, then Stage 2 gathers and scores ONLY the surviving L1 pages on GPU
    /// (`use_indices = 1`).
    pub fn select_top_k_pages_metal(
        &mut self,
        scorer: &MetalQuestScorer,
        q: &[f32],
        top_k_superboxes: usize,
        top_k_pages: usize,
    ) -> Result<Vec<(usize, f32)>> {
        assert_eq!(q.len(), self.dim);
        if self.pages.is_empty() || top_k_pages == 0 {
            return Ok(Vec::new());
        }
        let n_sb = self.superboxes.len();
        let k = top_k_pages.min(self.pages.len());
        let sb_keep = if top_k_superboxes == 0 {
            n_sb
        } else {
            top_k_superboxes.min(n_sb)
        };

        let l2_scores = scorer.score_boxes_f16(
            q,
            &self.l2_k_min_bits,
            &self.l2_k_max_bits,
            1,
            n_sb,
            self.dim,
        )?;
        let mut sb_ranked: Vec<(usize, f32)> = l2_scores.into_iter().enumerate().collect();
        sb_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut cand_indices = Vec::with_capacity(sb_keep * self.fanout);
        for &(sb_id, _) in sb_ranked.iter().take(sb_keep) {
            for pid in self.superboxes[sb_id].page_range.clone() {
                cand_indices.push(pid as u32);
            }
        }
        let l1_scores = scorer.score_boxes_indexed_f16(
            q,
            &self.l1_k_min_bits,
            &self.l1_k_max_bits,
            &cand_indices,
            1,
            self.pages.len(),
            cand_indices.len(),
            self.dim,
        )?;

        self.stats.l2_superboxes_total += n_sb as u64;
        self.stats.l2_superboxes_pruned += (n_sb - sb_keep) as u64;
        self.stats.l1_pages_scored += cand_indices.len() as u64;
        self.stats.l1_pages_skipped += (self.pages.len() - cand_indices.len()) as u64;

        let mut ranked: Vec<(usize, f32)> = cand_indices
            .iter()
            .zip(l1_scores.iter())
            .map(|(&pid, &sc)| (pid as usize, sc))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        Ok(ranked)
    }
}

#[derive(Debug, Clone)]
struct StaggerHeadCache {
    active_pages: Vec<usize>,
    last_page_count: usize,
}

/// Staggered Refresh Scheduler (`ri = 16` by default, overridable via `PEWTER_QUEST_RI`).
///
/// For layer `l` at decode step `t`, refreshes cold KV page selection ONLY when:
/// - `(t + l) % ri == 0`, OR
/// - first query for `(layer, kv_head)`, OR
/// - a new cold page was appended to the index (`current_page_count != last_page_count`), OR
/// - `force_refresh == true`.
///
/// Across the remaining `ri - 1` steps, cached active page IDs are reused with zero scoring and
/// zero NVMe prefetch traffic so only `1 / ri` of layers refresh per decode token.
#[derive(Debug, Clone)]
pub struct QuestStaggerScheduler {
    ri: usize,
    caches: HashMap<(usize, usize), StaggerHeadCache>,
    stats: QuestStats,
}

impl QuestStaggerScheduler {
    /// Create a staggered refresh scheduler with explicit interval `ri` (clamped to `>= 1`).
    pub fn new(ri: usize) -> Self {
        Self {
            ri: ri.max(1),
            caches: HashMap::new(),
            stats: QuestStats::default(),
        }
    }

    /// Create a staggered refresh scheduler reading `PEWTER_QUEST_RI` (default `16`).
    pub fn from_env() -> Self {
        Self::new(quest_ri_from_env())
    }

    #[inline]
    pub fn ri(&self) -> usize {
        self.ri
    }

    /// Return `true` if `(layer, kv_head)` must refresh its active cold page set at `decode_step`.
    pub fn should_refresh(
        &self,
        layer: usize,
        kv_head: usize,
        decode_step: usize,
        current_page_count: usize,
        force_refresh: bool,
    ) -> bool {
        if force_refresh {
            return true;
        }
        let Some(entry) = self.caches.get(&(layer, kv_head)) else {
            return true;
        };
        if entry.last_page_count != current_page_count {
            return true;
        }
        (decode_step + layer) % self.ri == 0
    }

    /// Return `(active_page_ids, did_refresh)` for `(layer, kv_head)` at `decode_step`.
    /// Reuses cached active page IDs on stagger hits and re-runs `index.select_top_k_pages`
    /// only on scheduled/forced/new-page refreshes.
    #[allow(clippy::too_many_arguments)]
    pub fn select_or_reuse(
        &mut self,
        layer: usize,
        kv_head: usize,
        decode_step: usize,
        index: &mut QuestL2Index,
        q: &[f32],
        top_k_superboxes: usize,
        top_k_pages: usize,
        force_refresh: bool,
    ) -> (&[usize], bool) {
        let cur_pages = index.num_pages();
        let refresh = self.should_refresh(layer, kv_head, decode_step, cur_pages, force_refresh);
        if refresh {
            let before = index.stats();
            let selected = index.select_top_k_pages(q, top_k_superboxes, top_k_pages);
            let after = index.stats();
            self.stats.accumulate_delta(before, after);
            self.stats.stagger_refreshes += 1;

            let active_pages: Vec<usize> = selected.into_iter().map(|(pid, _)| pid).collect();
            let entry = self
                .caches
                .entry((layer, kv_head))
                .or_insert_with(|| StaggerHeadCache {
                    active_pages: Vec::new(),
                    last_page_count: 0,
                });
            entry.active_pages = active_pages;
            entry.last_page_count = cur_pages;
            (&entry.active_pages, true)
        } else {
            self.stats.stagger_cache_hits += 1;
            let entry = self
                .caches
                .get(&(layer, kv_head))
                .expect("cached entry must exist when refresh == false");
            (&entry.active_pages, false)
        }
    }

    /// Invalidate cached page selection for a single `(layer, kv_head)`.
    pub fn invalidate_head(&mut self, layer: usize, kv_head: usize) {
        self.caches.remove(&(layer, kv_head));
    }

    /// Clear all cached selections and reset stats.
    pub fn reset(&mut self) {
        self.caches.clear();
        self.stats = QuestStats::default();
    }

    #[inline]
    pub fn stats(&self) -> QuestStats {
        self.stats
    }
}

const QUEST_GDN_QSA_METAL_SRC: &str = include_str!("../shaders/gdn_qsa.metal");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuestScoreParams {
    n_boxes: u32,
    head_dim: u32,
    n_heads: u32,
    box_stride: u32,
    use_indices: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Reusable Apple Metal compute runner for the 32-thread SIMD-group `quest_score_boxes_f16`
/// kernel in `shaders/gdn_qsa.metal` (1 SIMD-group of 32 threads per box/superbox, zero barriers).
pub struct MetalQuestScorer {
    ctx: MetalContext,
}

impl MetalQuestScorer {
    /// Initialize Apple Metal and compile `shaders/gdn_qsa.metal` (including `quest_score_boxes_f16`).
    pub fn new() -> Result<Self> {
        let mut ctx = MetalContext::new()?;
        ctx.compile_library(&[("gdn_qsa", QUEST_GDN_QSA_METAL_SRC)], None)?;
        let _ = ctx.pipeline("quest_score_boxes_f16")?;
        Ok(Self { ctx })
    }

    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    pub fn metal_target_tag(&self) -> String {
        self.ctx.metal_target_tag()
    }

    /// Dispatch `quest_score_boxes_f16` densely across `[n_heads, n_boxes]` FP16 boxes.
    pub fn score_boxes_f16(
        &self,
        q: &[f32],
        k_min_f16_bits: &[u16],
        k_max_f16_bits: &[u16],
        n_heads: usize,
        n_boxes: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>> {
        if n_heads == 0 || n_boxes == 0 {
            return Ok(Vec::new());
        }
        assert_eq!(q.len(), n_heads * head_dim);
        assert_eq!(k_min_f16_bits.len(), n_heads * n_boxes * head_dim);
        assert_eq!(k_max_f16_bits.len(), n_heads * n_boxes * head_dim);

        let q_buf = MtlBuffer::from_slice(&self.ctx.device, q)?;
        let min_buf = MtlBuffer::from_slice(&self.ctx.device, k_min_f16_bits)?;
        let max_buf = MtlBuffer::from_slice(&self.ctx.device, k_max_f16_bits)?;
        let idx_buf = MtlBuffer::alloc(&self.ctx.device, 16)?;
        let out_buf = MtlBuffer::alloc(&self.ctx.device, n_heads * n_boxes * 4)?;

        let pso = self.ctx.pipeline("quest_score_boxes_f16")?;
        let params = QuestScoreParams {
            n_boxes: n_boxes as u32,
            head_dim: head_dim as u32,
            n_heads: n_heads as u32,
            box_stride: n_boxes as u32,
            use_indices: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        // 4 SIMD-groups (128 threads) per threadgroup -> 4 boxes/TG, 32 threads/box, 0 barriers.
        let sgs_per_tg = 4usize;
        let grid_tgs = (n_boxes.div_ceil(sgs_per_tg), n_heads, 1);
        let tg_size = (32 * sgs_per_tg, 1, 1);

        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso,
            &[
                (q_buf.raw(), 0),
                (min_buf.raw(), 0),
                (max_buf.raw(), 0),
                (idx_buf.raw(), 0),
                (out_buf.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            grid_tgs,
            tg_size,
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        Ok(out_buf.as_slice::<f32>(n_heads * n_boxes).to_vec())
    }

    /// Dispatch `quest_score_boxes_f16` in Stage-2 indexed gather mode (`use_indices = 1`)
    /// scoring only `box_indices[n_heads, n_selected]` out of `[n_heads, box_stride]` L1 boxes.
    #[allow(clippy::too_many_arguments)]
    pub fn score_boxes_indexed_f16(
        &self,
        q: &[f32],
        k_min_f16_bits: &[u16],
        k_max_f16_bits: &[u16],
        box_indices: &[u32],
        n_heads: usize,
        box_stride: usize,
        n_selected: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>> {
        if n_heads == 0 || n_selected == 0 {
            return Ok(Vec::new());
        }
        assert_eq!(q.len(), n_heads * head_dim);
        assert_eq!(k_min_f16_bits.len(), n_heads * box_stride * head_dim);
        assert_eq!(k_max_f16_bits.len(), n_heads * box_stride * head_dim);
        assert_eq!(box_indices.len(), n_heads * n_selected);

        let q_buf = MtlBuffer::from_slice(&self.ctx.device, q)?;
        let min_buf = MtlBuffer::from_slice(&self.ctx.device, k_min_f16_bits)?;
        let max_buf = MtlBuffer::from_slice(&self.ctx.device, k_max_f16_bits)?;
        let idx_buf = MtlBuffer::from_slice(&self.ctx.device, box_indices)?;
        let out_buf = MtlBuffer::alloc(&self.ctx.device, n_heads * n_selected * 4)?;

        let pso = self.ctx.pipeline("quest_score_boxes_f16")?;
        let params = QuestScoreParams {
            n_boxes: n_selected as u32,
            head_dim: head_dim as u32,
            n_heads: n_heads as u32,
            box_stride: box_stride as u32,
            use_indices: 1,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        let sgs_per_tg = 4usize;
        let grid_tgs = (n_selected.div_ceil(sgs_per_tg), n_heads, 1);
        let tg_size = (32 * sgs_per_tg, 1, 1);

        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso,
            &[
                (q_buf.raw(), 0),
                (min_buf.raw(), 0),
                (max_buf.raw(), 0),
                (idx_buf.raw(), 0),
                (out_buf.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            grid_tgs,
            tg_size,
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        Ok(out_buf.as_slice::<f32>(n_heads * n_selected).to_vec())
    }

    /// Measure steady-state on-GPU kernel latency (us/dispatch) for `quest_score_boxes_f16` on
    /// pre-allocated unified-memory Metal buffers, returning `(scores, avg_us_per_dispatch)`.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_score_boxes_us(
        &self,
        q: &[f32],
        k_min_f16_bits: &[u16],
        k_max_f16_bits: &[u16],
        box_indices: Option<&[u32]>,
        n_heads: usize,
        box_stride: usize,
        n_boxes: usize,
        head_dim: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, f64)> {
        if n_heads == 0 || n_boxes == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let q_buf = MtlBuffer::from_slice(&self.ctx.device, q)?;
        let min_buf = MtlBuffer::from_slice(&self.ctx.device, k_min_f16_bits)?;
        let max_buf = MtlBuffer::from_slice(&self.ctx.device, k_max_f16_bits)?;
        let (idx_buf, use_indices) = match box_indices {
            Some(ids) => (MtlBuffer::from_slice(&self.ctx.device, ids)?, 1u32),
            None => (MtlBuffer::alloc(&self.ctx.device, 16)?, 0u32),
        };
        let out_buf = MtlBuffer::alloc(&self.ctx.device, n_heads * n_boxes * 4)?;

        let pso = self.ctx.pipeline("quest_score_boxes_f16")?;
        let params = QuestScoreParams {
            n_boxes: n_boxes as u32,
            head_dim: head_dim as u32,
            n_heads: n_heads as u32,
            box_stride: box_stride as u32,
            use_indices,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let sgs_per_tg = 4usize;
        let grid_tgs = (n_boxes.div_ceil(sgs_per_tg), n_heads, 1);
        let tg_size = (32 * sgs_per_tg, 1, 1);

        let run_batch = |reps: usize| {
            let cb = self.ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            for _ in 0..reps {
                MetalContext::dispatch_2d(
                    &enc,
                    pso,
                    &[
                        (q_buf.raw(), 0),
                        (min_buf.raw(), 0),
                        (max_buf.raw(), 0),
                        (idx_buf.raw(), 0),
                        (out_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&params))],
                    grid_tgs,
                    tg_size,
                );
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        };

        if warmup > 0 {
            run_batch(warmup);
        }
        let reps = iters.max(1);
        let t0 = Instant::now();
        run_batch(reps);
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (reps as f64);
        let scores = out_buf.as_slice::<f32>(n_heads * n_boxes).to_vec();
        Ok((scores, avg_us))
    }
}

/// Result row produced by `bench_quest_l2_metal` for one `(context_tokens, head_dim)` point.
#[derive(Debug, Clone)]
pub struct QuestMetalBenchRow {
    pub context_tokens: usize,
    pub num_pages: usize,
    pub num_superboxes: usize,
    pub head_dim: usize,
    pub top_k_pages: usize,
    pub admissibility_checks: usize,
    pub false_prune_violations: usize,
    pub l1_skip_ratio: f64,
    pub cpu_flat_l1_us: f64,
    pub cpu_l2_superbox_us: f64,
    pub gpu_flat_l1_us: f64,
    pub gpu_l2_hier_us: f64,
    pub gpu_cpu_max_abs_err: f32,
    pub amortized_cpu_l2_us_ri16: f64,
    pub amortized_gpu_l2_us_ri16: f64,
}

/// Build a segment-coherent long-context `QuestL2Index` (modeling real LLM document/paragraph
/// locality + 20x sink channel bias + RoPE phase locality) and matching test queries.
fn build_coherent_quest_fixture(
    num_pages: usize,
    head_dim: usize,
    num_queries: usize,
    seed: u64,
) -> (QuestL2Index, Vec<Vec<f32>>) {
    let mut rng = SplitMix64(seed);
    let mut idx = QuestL2Index::new(head_dim);
    let n_sb = num_pages.div_ceil(QUEST_SUPERBOX_FANOUT);

    // 20x sink channel offsets (shared across sequence, as in real LLM keys).
    let chan_bias: Vec<f32> = (0..head_dim)
        .map(|j| if j % 8 == 0 { 12.0 } else { 1.5 } * rng.next_normal())
        .collect();

    // Per-Super-Box topic centroids (contiguous 1,024-token document segments).
    let mut sb_centroids = Vec::with_capacity(n_sb);
    for _ in 0..n_sb {
        let c: Vec<f32> = (0..head_dim).map(|_| 0.85 * rng.next_normal()).collect();
        sb_centroids.push(c);
    }

    let mut k_min = vec![0.0f32; head_dim];
    let mut k_max = vec![0.0f32; head_dim];
    for p in 0..num_pages {
        let sb = p / QUEST_SUPERBOX_FANOUT;
        let centroid = &sb_centroids[sb];
        for j in 0..head_dim {
            let page_center = chan_bias[j] + centroid[j] + 0.08 * rng.next_normal();
            let half_w = 0.06 + 0.08 * rng.next_f32_unit();
            k_min[j] = page_center - half_w;
            k_max[j] = page_center + half_w;
        }
        idx.push_page(&k_min, &k_max);
    }

    // Queries attending to 2-3 scattered relevant segments + random noise, normalized to ||q||_2 = 1.
    let mut queries = Vec::with_capacity(num_queries);
    for qi in 0..num_queries {
        let t0 = (qi * 17 + 3) % n_sb;
        let t1 = (qi * 43 + 11) % n_sb;
        let mut q = vec![0.0f32; head_dim];
        let mut norm_sq = 0.0f64;
        for j in 0..head_dim {
            let v = 0.72 * sb_centroids[t0][j] + 0.38 * sb_centroids[t1][j] + 0.20 * rng.next_normal();
            q[j] = v;
            norm_sq += (v as f64) * (v as f64);
        }
        let inv_n = 1.0 / (norm_sq.sqrt().max(1e-9) as f32);
        for v in &mut q {
            *v *= inv_n;
        }
        queries.push(q);
    }

    (idx, queries)
}

/// Run the Quest Level-2 Super-Box + Metal 32-thread SIMD-group benchmark across 64K / 128K / 256K
/// context (`1024 / 2048 / 4096` pages of 64 tokens) for a given `head_dim` (e.g. `128` or `256`),
/// verifying CPU-vs-GPU parity (`< 1e-3`) and `0.0%` false-prune admissibility violations.
pub fn bench_quest_l2_metal(
    scorer: &MetalQuestScorer,
    head_dim: usize,
    top_k_pages: usize,
    ri: usize,
) -> Result<Vec<QuestMetalBenchRow>> {
    let ri_f = ri.max(1) as f64;
    let mut rows = Vec::new();
    let num_queries = 16usize;

    for &num_pages in &[1024usize, 2048, 4096] {
        let (mut idx, queries) = build_coherent_quest_fixture(
            num_pages,
            head_dim,
            num_queries,
            0x5155_4553_5400_0000 ^ (num_pages as u64) ^ ((head_dim as u64) << 16),
        );

        // 1. Exact admissibility & recall parity vs brute-force L1 scan across all queries.
        let mut false_prune_violations = 0usize;
        for q in &queries {
            let exact_bf = idx.select_top_k_pages_brute_force(q, top_k_pages);
            let exact_l2 = idx.select_top_k_pages_exact(q, top_k_pages);
            if exact_bf != exact_l2 {
                false_prune_violations += 1;
            }
        }
        let l1_skip_ratio = idx.stats().l1_skip_ratio();

        // 2. CPU flat L1 scan latency (us/query).
        let cpu_iters = 16usize;
        let t_flat = Instant::now();
        for i in 0..cpu_iters {
            let res = idx.select_top_k_pages_brute_force(&queries[i % num_queries], top_k_pages);
            std::hint::black_box(res.len());
        }
        let cpu_flat_l1_us = t_flat.elapsed().as_secs_f64() * 1e6 / (cpu_iters as f64);

        // 3. CPU L2 Super-Box branch-and-bound latency (us/query).
        idx.reset_stats();
        let t_l2 = Instant::now();
        for i in 0..cpu_iters {
            let res = idx.select_top_k_pages_exact(&queries[i % num_queries], top_k_pages);
            std::hint::black_box(res.len());
        }
        let cpu_l2_superbox_us = t_l2.elapsed().as_secs_f64() * 1e6 / (cpu_iters as f64);
        let mean_l1_scored = ((idx.stats().l1_pages_scored as f64) / (cpu_iters as f64))
            .ceil()
            .max(top_k_pages as f64) as usize;

        // 4. Metal 32-thread SIMD-group kernel (`quest_score_boxes_f16`):
        //    Verify CPU-vs-GPU max absolute error on BOTH L1 pages and L2 Super-Boxes,
        //    and benchmark full L1 GPU + L2-hierarchical GPU latency.
        let q0 = &queries[0];
        let cpu_l1_scores = idx.score_all_pages_flat(q0);
        let cpu_l2_scores = idx.score_all_superboxes(q0);
        let (l1_min, l1_max) = idx.l1_flat_f16_bits();
        let (l2_min, l2_max) = idx.l2_flat_f16_bits();

        let (gpu_l1_scores, gpu_flat_l1_us) = scorer.bench_score_boxes_us(
            q0,
            l1_min,
            l1_max,
            None,
            1,
            num_pages,
            num_pages,
            head_dim,
            4,
            64,
        )?;
        let (gpu_l2_scores, gpu_l2_stage1_us) = scorer.bench_score_boxes_us(
            q0,
            l2_min,
            l2_max,
            None,
            1,
            idx.num_superboxes(),
            idx.num_superboxes(),
            head_dim,
            4,
            64,
        )?;

        let surv_count = mean_l1_scored.min(num_pages);
        let surv_indices: Vec<u32> = (0..surv_count as u32).collect();
        let (gpu_stage2_scores, gpu_l2_stage2_us) = scorer.bench_score_boxes_us(
            q0,
            l1_min,
            l1_max,
            Some(&surv_indices),
            1,
            num_pages,
            surv_count,
            head_dim,
            4,
            64,
        )?;

        let mut max_abs_err = 0.0f32;
        for (&c, &g) in cpu_l1_scores.iter().zip(gpu_l1_scores.iter()) {
            max_abs_err = max_abs_err.max((c - g).abs());
        }
        for (&c, &g) in cpu_l2_scores.iter().zip(gpu_l2_scores.iter()) {
            max_abs_err = max_abs_err.max((c - g).abs());
        }
        for (&pid, &g) in surv_indices.iter().zip(gpu_stage2_scores.iter()) {
            max_abs_err = max_abs_err.max((cpu_l1_scores[pid as usize] - g).abs());
        }

        let gpu_l2_hier_us = gpu_l2_stage1_us + gpu_l2_stage2_us;

        rows.push(QuestMetalBenchRow {
            context_tokens: num_pages * HKV_BLOCK_TOKENS,
            num_pages,
            num_superboxes: idx.num_superboxes(),
            head_dim,
            top_k_pages,
            admissibility_checks: num_queries,
            false_prune_violations,
            l1_skip_ratio,
            cpu_flat_l1_us,
            cpu_l2_superbox_us,
            gpu_flat_l1_us,
            gpu_l2_hier_us,
            gpu_cpu_max_abs_err: max_abs_err,
            amortized_cpu_l2_us_ri16: cpu_l2_superbox_us / ri_f,
            amortized_gpu_l2_us_ri16: gpu_l2_hier_us / ri_f,
        });
    }

    Ok(rows)
}

// =============================================================================
// 5. Built-in M1 Pro Benchmark Entry Point (`run_hkv_bench`)
// =============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in (0, 1)
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32_unit();
        let u2 = self.next_f32_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn l2_err_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        s += d * d;
    }
    s.sqrt()
}

struct ScratchDirGuard(PathBuf);

impl Drop for ScratchDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Run the built-in HorizonKV v0.7.0 benchmark suite (~2-4 seconds on Apple Silicon):
/// 1. Active GPU KV RAM table (`4K / 32K / 128K / 256K / 1M` virtual context)
/// 2. Multi-head attention with `20x` key channel offsets (`D=256`, `8,192` tokens = 128 blocks,
///    top-16 selected + 112 pruned): Exact vs Naive Drop vs Zero-Drop Residual + Theorem 1/2b check
/// 3. Cold-KV codec comparison (`FP16` vs `Int8` vs `Wht4` vs `Wht3`)
/// 4. `F_NOCACHE` 4 KiB NVMe L4 spill & fetch latency + AES-256-GCM AEAD throughput
/// 5. Training-Free Quest Level-2 Super-Box + Staggered Refresh (`ri=16`) + Metal SIMD-Group Kernel
pub fn run_hkv_bench(encrypt: bool) -> Result<()> {
    println!("================================================================================");
    println!(" HorizonKV v0.7.0 Benchmark (Clean-Room Rust, MIT attribution: ashhart/HKV)");
    println!(
        " AES-256-GCM Cache Encryption: {}",
        if encrypt { "ENABLED" } else { "OFF (pass --encrypt-cache or PEWTER_ENCRYPT_CACHE=1)" }
    );
    println!("================================================================================\n");

    // -------------------------------------------------------------------------
    // Section 1: Active GPU KV RAM Table (4K / 32K / 128K / 256K / 1M)
    // -------------------------------------------------------------------------
    println!("[1/5] Active GPU KV RAM Table (Bounded 4K GPU Window + HorizonKV L4 Cold Store)");
    println!(
        "{:<8} | {:>12} {:>12} | {:>12} {:>12} | {:>10} {:>10}",
        "Context",
        "Pups Stock",
        "Pups HKV-4K",
        "Glim Stock",
        "Glim HKV-4K",
        "MBox RAM",
        "NVMe Wht4"
    );
    println!("{}", "-".repeat(90));

    // Pack-of-Pups QSA: 10 QSA layers, 2 KV heads, D=256, TQ4 (~0.53125 B/elem K+V -> ~272 B/tok/head/layer)
    // Muse Glimmer Global: 12 global layers, 4 KV heads, D=256, FP16 (2 B/elem K+V -> 1024 B/tok/head/layer)
    let gpu_win = 4096usize;
    let pups_b_per_tok_fp16_or_tq4 = 10.0 * 2.0 * 2.0 * (256.0 * 0.5 + 8.0); // 10L * 2H * K&V * (128B codes + 8B scales) = 5,440 B/tok
    let glim_b_per_tok = 12.0 * 4.0 * 2.0 * (256.0 * 2.0); // 12L * 4H * K&V * 512B = 49,152 B/tok
    // MomentBox per 64-tok block (D=256): 1,056 B per (layer, head, block).
    // Wht4 payload per 64-tok block (D=256): ~17,674 B -> 5 * 4 KiB sectors = 20,480 B on NVMe.
    let mbox_per_cold_tok_glim = (12.0 * 4.0 * 1056.0) / 64.0;
    let nvme_wht4_per_cold_tok_glim = (12.0 * 4.0 * 20480.0) / 64.0;

    for &ctx_toks in &[4_096usize, 32_768, 131_072, 262_144, 1_048_576] {
        let cold_toks = ctx_toks.saturating_sub(gpu_win);
        let pups_stock_mib = (ctx_toks as f64) * pups_b_per_tok_fp16_or_tq4 / (1024.0 * 1024.0);
        let pups_hkv_mib = (ctx_toks.min(gpu_win) as f64) * pups_b_per_tok_fp16_or_tq4 / (1024.0 * 1024.0);
        let glim_stock_mib = (ctx_toks as f64) * glim_b_per_tok / (1024.0 * 1024.0);
        let glim_hkv_mib = (ctx_toks.min(gpu_win) as f64) * glim_b_per_tok / (1024.0 * 1024.0);
        let mbox_mib = (cold_toks as f64) * mbox_per_cold_tok_glim / (1024.0 * 1024.0);
        let nvme_gib = (cold_toks as f64) * nvme_wht4_per_cold_tok_glim / (1024.0 * 1024.0 * 1024.0);
        let ctx_lbl = if ctx_toks >= 1_048_576 {
            "1M".to_string()
        } else {
            format!("{}K", ctx_toks / 1024)
        };
        println!(
            "{:<8} | {:>9.1} MiB {:>9.1} MiB | {:>9.1} MiB {:>9.1} MiB | {:>7.1} MiB {:>7.2} GiB",
            ctx_lbl, pups_stock_mib, pups_hkv_mib, glim_stock_mib, glim_hkv_mib, mbox_mib, nvme_gib
        );
    }
    println!();

    // -------------------------------------------------------------------------
    // Section 2: Realistic Multi-Head Attention (20x Key Channel Offsets)
    // -------------------------------------------------------------------------
    let dim = 256usize;
    let n_blocks = 128usize;
    let block_toks = HKV_BLOCK_TOKENS;
    let total_toks = n_blocks * block_toks; // 8,192 tokens
    let top_k_blocks = 16usize;
    let n_queries = 32usize;
    let attn_scale = 1.0f32 / (dim as f32).sqrt();

    let mut rng = SplitMix64(0x484B_5630_3730_BEEF);

    // 20x channel offsets on keys (simulating real LLM RoPE / sink channel DC biases).
    let mut key_channel_bias = vec![0.0f32; dim];
    for j in 0..dim {
        let mag = if j % 8 == 0 { 20.0 } else { 3.0 };
        key_channel_bias[j] = mag * rng.next_normal();
    }

    let mut all_k = vec![0.0f32; total_toks * dim];
    let mut all_v = vec![0.0f32; total_toks * dim];
    let mut boxes = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        // Subtle per-block topic drift + token variance so cold blocks carry meaningful mass.
        let mut blk_k_drift = vec![0.0f32; dim];
        let mut blk_v_drift = vec![0.0f32; dim];
        for j in 0..dim {
            blk_k_drift[j] = 0.35 * rng.next_normal();
            blk_v_drift[j] = 0.60 * rng.next_normal();
        }
        let blk_start = b * block_toks;
        for t in 0..block_toks {
            let row_off = (blk_start + t) * dim;
            for j in 0..dim {
                all_k[row_off + j] =
                    key_channel_bias[j] + blk_k_drift[j] + 0.55 * rng.next_normal();
                all_v[row_off + j] = blk_v_drift[j] + 0.25 * rng.next_normal();
            }
        }
        boxes.push(MomentBox::from_block(
            &all_k[blk_start * dim..(blk_start + block_toks) * dim],
            &all_v[blk_start * dim..(blk_start + block_toks) * dim],
            block_toks,
            dim,
        ));
    }

    let mut thm1_checks = 0usize;
    let mut thm1_violations = 0usize;
    let mut thm2b_violations = 0usize;

    let mut naive_cos_sum = 0.0f64;
    let mut hkv_cos_sum = 0.0f64;
    let mut naive_l2_sum = 0.0f64;
    let mut hkv_l2_sum = 0.0f64;
    let mut cert_l2_sum = 0.0f64;
    let mut naive_kl_sum = 0.0f64;
    let mut hkv_kl_sum = 0.0f64;

    for _ in 0..n_queries {
        // Construct a realistic query (aligned modestly with a subset of blocks + noise).
        let mut q = vec![0.0f32; dim];
        for j in 0..dim {
            q[j] = 0.35 * rng.next_normal();
        }

        // Exact per-block logZ and value sums, plus MomentBox Theorem 1 verification.
        let mut exact_block_log_z = vec![0.0f64; n_blocks];
        let mut exact_block_v = vec![vec![0.0f64; dim]; n_blocks];
        let mut cert_scores = Vec::with_capacity(n_blocks);

        for b in 0..n_blocks {
            let cb = boxes[b].certified_bounds(&q, attn_scale);
            cert_scores.push((b, cb.log_z_max));

            let blk_start = b * block_toks;
            let mut logits = [0.0f64; HKV_BLOCK_TOKENS];
            let mut m_blk = f64::NEG_INFINITY;
            for t in 0..block_toks {
                let row = &all_k[(blk_start + t) * dim..(blk_start + t + 1) * dim];
                let mut dot = 0.0f64;
                for j in 0..dim {
                    dot += (q[j] as f64) * (row[j] as f64);
                }
                let s = (attn_scale as f64) * dot;
                logits[t] = s;
                if s > m_blk {
                    m_blk = s;
                }
            }
            let mut z_shift = 0.0f64;
            for t in 0..block_toks {
                let w = (logits[t] - m_blk).exp();
                z_shift += w;
                let vrow = &all_v[(blk_start + t) * dim..(blk_start + t + 1) * dim];
                for j in 0..dim {
                    exact_block_v[b][j] += w * (vrow[j] as f64);
                }
            }
            let log_z_exact = m_blk + z_shift.ln();
            exact_block_log_z[b] = log_z_exact;
            for j in 0..dim {
                exact_block_v[b][j] /= z_shift; // exact conditional mean value in block b
            }

            thm1_checks += 1;
            if (log_z_exact as f32) < cb.log_z_min || (log_z_exact as f32) > cb.log_z_max {
                thm1_violations += 1;
            }
        }

        // Select top-16 blocks by certified upper bound `log_z_max`.
        cert_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut selected = vec![false; n_blocks];
        for &(b, _) in cert_scores.iter().take(top_k_blocks) {
            selected[b] = true;
        }

        // Exact full attention output & block probability distribution.
        let mut max_all = f64::NEG_INFINITY;
        for &lz in &exact_block_log_z {
            max_all = max_all.max(lz);
        }
        let mut z_all = 0.0f64;
        for &lz in &exact_block_log_z {
            z_all += (lz - max_all).exp();
        }
        let mut o_exact = vec![0.0f32; dim];
        let mut p_exact_sel = 0.0f64;
        let mut p_exact_blocks = vec![0.0f64; n_blocks];
        for b in 0..n_blocks {
            let p_b = (exact_block_log_z[b] - max_all).exp() / z_all;
            p_exact_blocks[b] = p_b;
            if selected[b] {
                p_exact_sel += p_b;
            }
            for j in 0..dim {
                o_exact[j] += (p_b * exact_block_v[b][j]) as f32;
            }
        }

        // Online softmax over selected blocks (Naive Drop).
        let mut o_acc = vec![0.0f32; dim];
        let mut m_log2 = f32::NEG_INFINITY;
        let mut l_acc = 0.0f32;
        for b in 0..n_blocks {
            if !selected[b] {
                continue;
            }
            let blk_start = b * block_toks;
            for t in 0..block_toks {
                let krow = &all_k[(blk_start + t) * dim..(blk_start + t + 1) * dim];
                let vrow = &all_v[(blk_start + t) * dim..(blk_start + t + 1) * dim];
                let mut dot = 0.0f32;
                for j in 0..dim {
                    dot += q[j] * krow[j];
                }
                let s_log2 = attn_scale * dot * std::f32::consts::LOG2_E;
                let m_new = m_log2.max(s_log2);
                let alpha = if m_log2.is_finite() {
                    (m_log2 - m_new).exp2()
                } else {
                    0.0
                };
                let beta = (s_log2 - m_new).exp2();
                l_acc = l_acc * alpha + beta;
                for j in 0..dim {
                    o_acc[j] = o_acc[j] * alpha + beta * vrow[j];
                }
                m_log2 = m_new;
            }
        }
        let o_naive: Vec<f32> = o_acc.iter().map(|&x| x / l_acc).collect();

        // Zero-Drop Residual merge into the exact same online accumulator!
        let residual = compute_zero_drop_residual(&boxes, &selected, &q, attn_scale);
        let ln_z_sel_exact = max_all + (p_exact_sel * z_all).ln();
        let ln_z_res = (residual.log2_z_res as f64) * std::f64::consts::LN_2;
        merge_residual_online_f32(&mut o_acc, &mut m_log2, &mut l_acc, &residual);
        let o_hkv: Vec<f32> = o_acc.iter().map(|&x| x / l_acc).collect();

        // Block-level KL(P_exact || P_approx) on (selected blocks + collapsed tail mass):
        // Naive Drop puts 0 mass on pruned tail (capped at eps=1e-12 for finite KL display).
        let p_tail_exact = (1.0 - p_exact_sel).max(1e-15);
        let naive_kl = {
            let mut kl = 0.0f64;
            for b in 0..n_blocks {
                if selected[b] && p_exact_blocks[b] > 0.0 {
                    let q_b = p_exact_blocks[b] / p_exact_sel.max(1e-15);
                    kl += p_exact_blocks[b] * (p_exact_blocks[b] / q_b).ln();
                }
            }
            kl + p_tail_exact * (p_tail_exact / 1e-12).ln()
        };
        let hkv_kl = {
            let m_two = ln_z_sel_exact.max(ln_z_res);
            let z_s_n = (ln_z_sel_exact - m_two).exp();
            let z_r_n = (ln_z_res - m_two).exp();
            let z_tot_n = z_s_n + z_r_n;
            let q_sel_tot = (z_s_n / z_tot_n).max(1e-15);
            let q_tail_tot = (z_r_n / z_tot_n).max(1e-15);
            let mut kl = 0.0f64;
            for b in 0..n_blocks {
                if selected[b] && p_exact_blocks[b] > 0.0 {
                    let q_b = q_sel_tot * (p_exact_blocks[b] / p_exact_sel.max(1e-15));
                    kl += p_exact_blocks[b] * (p_exact_blocks[b] / q_b).ln();
                }
            }
            kl + p_tail_exact * (p_tail_exact / q_tail_tot).ln()
        };

        let naive_l2 = l2_err_f32(&o_exact, &o_naive);
        let hkv_l2 = l2_err_f32(&o_exact, &o_hkv);
        if (hkv_l2 as f32) > residual.l2_cert_bound {
            thm2b_violations += 1;
        }

        naive_cos_sum += cosine_sim_f32(&o_exact, &o_naive);
        hkv_cos_sum += cosine_sim_f32(&o_exact, &o_hkv);
        naive_l2_sum += naive_l2;
        hkv_l2_sum += hkv_l2;
        cert_l2_sum += residual.l2_cert_bound as f64;
        naive_kl_sum += naive_kl;
        hkv_kl_sum += hkv_kl;
    }

    let nq = n_queries as f64;
    let thm1_viol_pct = 100.0 * (thm1_violations as f64) / (thm1_checks.max(1) as f64);
    let thm2b_viol_pct = 100.0 * (thm2b_violations as f64) / nq;

    println!(
        "[2/5] Multi-Head Attention with 20x Key Channel Offsets (D={dim}, {total_toks} tok = {n_blocks} blks, top-{top_k_blocks} + {} pruned)",
        n_blocks - top_k_blocks
    );
    println!(
        "{:<22} | {:>10} | {:>10} | {:>10} | {:>14}",
        "Method", "KL Div", "Cosine", "L2 Error", "Cert Violation"
    );
    println!("{}", "-".repeat(78));
    println!(
        "{:<22} | {:>10.5} | {:>10.6} | {:>10.5} | {:>14}",
        "Exact (Full 8,192)", 0.0, 1.0, 0.0, "n/a"
    );
    println!(
        "{:<22} | {:>10.5} | {:>10.6} | {:>10.5} | {:>14}",
        "Naive Drop (Top-16)",
        naive_kl_sum / nq,
        naive_cos_sum / nq,
        naive_l2_sum / nq,
        "uncertified"
    );
    println!(
        "{:<22} | {:>10.5} | {:>10.6} | {:>10.5} | Thm1 {:>4.1}% / 2b {:>4.1}%",
        "Zero-Drop Residual",
        hkv_kl_sum / nq,
        hkv_cos_sum / nq,
        hkv_l2_sum / nq,
        thm1_viol_pct,
        thm2b_viol_pct
    );
    println!(
        "  -> Mean Theorem 2b Certified L2 Bound: {:.5} (actual mean L2: {:.5}, {thm1_checks} Thm1 checks)\n",
        cert_l2_sum / nq,
        hkv_l2_sum / nq
    );

    // -------------------------------------------------------------------------
    // Section 3: Cold-KV Codec Comparison (FP16 vs Int8 vs Wht4 vs Wht3)
    // -------------------------------------------------------------------------
    println!("[3/5] Cold-KV Codec Comparison ({n_blocks} blocks x {block_toks} tok x D={dim}, K+V)");
    println!(
        "{:<8} | {:>10} | {:>7} | {:>8} | {:>8} | {:>11} | {:>11}",
        "Codec", "Bytes/Blk", "vs FP16", "K Cosine", "V Cosine", "Encode MB/s", "Decode MB/s"
    );
    println!("{}", "-".repeat(82));

    let fp16_bytes_per_blk = 2 * block_toks * dim * 2;
    let fp32_total_mb = (2 * total_toks * dim * 4) as f64 / (1024.0 * 1024.0);
    println!(
        "{:<8} | {:>10} | {:>6.2}x | {:>8.5} | {:>8.5} | {:>11} | {:>11}",
        "FP16", fp16_bytes_per_blk, 1.0, 1.0, 1.0, "baseline", "baseline"
    );

    let mut k_dec = vec![0.0f32; block_toks * dim];
    let mut v_dec = vec![0.0f32; block_toks * dim];
    for quant in [ColdQuant::Int8, ColdQuant::Wht4, ColdQuant::Wht3] {
        let t0 = Instant::now();
        let mut encoded = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let s = b * block_toks * dim;
            let e = s + block_toks * dim;
            encoded.push(encode_block(&all_k[s..e], &all_v[s..e], block_toks, dim, quant));
        }
        let enc_s = t0.elapsed().as_secs_f64().max(1e-9);

        let t1 = Instant::now();
        let mut k_cos = 0.0f64;
        let mut v_cos = 0.0f64;
        for (b, enc) in encoded.iter().enumerate() {
            decode_block(enc, &mut k_dec, &mut v_dec);
            let s = b * block_toks * dim;
            let e = s + block_toks * dim;
            k_cos += cosine_sim_f32(&all_k[s..e], &k_dec);
            v_cos += cosine_sim_f32(&all_v[s..e], &v_dec);
        }
        let dec_s = t1.elapsed().as_secs_f64().max(1e-9);

        let blk_bytes = encoded[0].payload_byte_len();
        let ratio = (fp16_bytes_per_blk as f64) / (blk_bytes as f64);
        println!(
            "{:<8} | {:>10} | {:>6.2}x | {:>8.5} | {:>8.5} | {:>11.1} | {:>11.1}",
            quant.label(),
            blk_bytes,
            ratio,
            k_cos / (n_blocks as f64),
            v_cos / (n_blocks as f64),
            fp32_total_mb / enc_s,
            fp32_total_mb / dec_s
        );
    }
    println!();

    // -------------------------------------------------------------------------
    // Section 4: F_NOCACHE 4 KiB NVMe L4 Spill & Fetch + AES-256-GCM AEAD
    // -------------------------------------------------------------------------
    let bench_dir = PathBuf::from("target/scratch").join(format!("hkv_bench_{}", std::process::id()));
    let _guard = ScratchDirGuard(bench_dir.clone());

    println!("[4/5] F_NOCACHE 4 KiB NVMe L4 Spill/Fetch & AES-256-GCM AEAD Throughput ({n_blocks} Wht4 blocks)");

    // Pure AEAD microbenchmark on serialized Wht4 payloads
    let sample_enc = encode_block(
        &all_k[0..block_toks * dim],
        &all_v[0..block_toks * dim],
        block_toks,
        dim,
        ColdQuant::Wht4,
    );
    let sample_payload = sample_enc.to_payload_bytes();
    let aead = SessionAeadKey::generate();
    let aad = build_block_aad(0, 0, 0);
    let aead_iters = 256usize;
    let aead_mb = (aead_iters * sample_payload.len()) as f64 / (1024.0 * 1024.0);

    let t_ae_enc = Instant::now();
    let mut last_ct = Vec::new();
    for _ in 0..aead_iters {
        last_ct = aead.encrypt_block(&aad, &sample_payload)?;
    }
    let ae_enc_s = t_ae_enc.elapsed().as_secs_f64().max(1e-9);

    let t_ae_dec = Instant::now();
    for _ in 0..aead_iters {
        let pt = aead.decrypt_block(&aad, &last_ct)?;
        std::hint::black_box(pt.len());
    }
    let ae_dec_s = t_ae_dec.elapsed().as_secs_f64().max(1e-9);

    println!(
        "  AES-256-GCM ({} B/blk): encrypt {:.1} MB/s ({:.1} us/blk) | decrypt {:.1} MB/s ({:.1} us/blk)",
        sample_payload.len(),
        aead_mb / ae_enc_s,
        ae_enc_s * 1e6 / (aead_iters as f64),
        aead_mb / ae_dec_s,
        ae_dec_s * 1e6 / (aead_iters as f64),
    );

    // Pure NVMe L4 store benchmark (ram_budget_bytes = 0)
    for &enc_mode in if encrypt { &[false, true][..] } else { &[false][..] } {
        let mode_dir = bench_dir.join(if enc_mode { "nvme_enc" } else { "nvme_plain" });
        let mut store = HorizonKvStore::new(HorizonKvConfig {
            head_dim: dim,
            quant: ColdQuant::Wht4,
            ram_budget_bytes: 0,
            nvme_dir: Some(mode_dir),
            encrypt: enc_mode,
            gpu_kv_bytes: gpu_win * 2 * dim * 2,
        })?;

        let t_spill = Instant::now();
        for b in 0..n_blocks {
            let s = b * block_toks * dim;
            let e = s + block_toks * dim;
            store.spill_block(0, 0, b as u32, &all_k[s..e], &all_v[s..e], block_toks)?;
        }
        let spill_s = t_spill.elapsed().as_secs_f64().max(1e-9);

        let t_fetch = Instant::now();
        for b in 0..n_blocks {
            let n = store.fetch_block(0, 0, b as u32, &mut k_dec, &mut v_dec)?;
            std::hint::black_box(n);
        }
        let fetch_s = t_fetch.elapsed().as_secs_f64().max(1e-9);

        // 1-step-ahead prefetch test on 16 blocks
        let pf_keys: Vec<ColdBlockKey> = (0..16u32).map(|b| (0, 0, b)).collect();
        store.prefetch_blocks_async(pf_keys.clone());
        thread::sleep(std::time::Duration::from_millis(15));
        let t_pf = Instant::now();
        for &(_, _, b) in &pf_keys {
            let n = store.fetch_block(0, 0, b, &mut k_dec, &mut v_dec)?;
            std::hint::black_box(n);
        }
        let pf_s = t_pf.elapsed().as_secs_f64().max(1e-9);

        let st = store.stats();
        let nvme_mb = (st.nvme_bytes as f64) / (1024.0 * 1024.0);
        println!(
            "  NVMe L4 [{}]: spill {:.1} us/blk ({:.1} MB/s) | fetch {:.1} us/blk ({:.1} MB/s) | prefetched {:.1} us/blk (hits={}/16) | nvme={:.2} MiB, mbox={:.1} KiB",
            if st.encrypted { "AES-256-GCM" } else { "Plaintext  " },
            spill_s * 1e6 / (n_blocks as f64),
            nvme_mb / spill_s,
            fetch_s * 1e6 / (n_blocks as f64),
            nvme_mb / fetch_s,
            pf_s * 1e6 / 16.0,
            st.prefetch_hits,
            nvme_mb,
            (st.moment_box_bytes as f64) / 1024.0,
        );
    }
    println!();

    // -------------------------------------------------------------------------
    // Section 5: Quest Level-2 Super-Box + Staggered Refresh (ri=16)
    //            + 32-Thread SIMD-Group Metal Kernel (64K-256K)
    // -------------------------------------------------------------------------
    let ri = quest_ri_from_env();
    let scorer = MetalQuestScorer::new()?;
    println!(
        "[5/5] Quest Level-2 Super-Box (fanout={}) + Staggered Refresh (ri={ri}) + Metal 32-Thread SIMD Kernel ({}, Metal {})",
        QUEST_SUPERBOX_FANOUT,
        scorer.device_name(),
        scorer.metal_target_tag(),
    );
    println!(
        "{:<12} | {:>5} | {:>6} | {:>9} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9} | {:>9}",
        "Context",
        "Dim",
        "False%",
        "L1 Skip%",
        "CPU Flat",
        "CPU L2",
        "GPU Flat",
        "GPU L2",
        "GPU Err",
        "Amort/tok"
    );
    println!("{}", "-".repeat(116));

    let top_k_pages = 16usize;
    for &(label_dim, head_dim) in &[("D=128", 128usize), ("D=256", 256usize)] {
        let rows = bench_quest_l2_metal(&scorer, head_dim, top_k_pages, ri)?;
        for r in &rows {
            let false_pct =
                100.0 * (r.false_prune_violations as f64) / (r.admissibility_checks.max(1) as f64);
            let ctx_lbl = format!("{}K ({}p)", r.context_tokens / 1024, r.num_pages);
            println!(
                "{:<12} | {:>5} | {:>5.1}% | {:>8.2}% | {:>7.1} us | {:>7.1} us | {:>7.2} us | {:>7.2} us | {:>9.2e} | {:>6.2} us",
                ctx_lbl,
                label_dim,
                false_pct,
                r.l1_skip_ratio * 100.0,
                r.cpu_flat_l1_us,
                r.cpu_l2_superbox_us,
                r.gpu_flat_l1_us,
                r.gpu_l2_hier_us,
                r.gpu_cpu_max_abs_err,
                r.amortized_gpu_l2_us_ri16,
            );
        }
    }

    // Staggered refresh (ri=16) simulation across 10 QSA layers & 13 Glimmer layers over 64 steps.
    let (mut stagger_idx, stagger_qs) = build_coherent_quest_fixture(2048, 256, 64, 0x5354_4147_4745_5231);
    for &(arch_name, n_layers) in &[("Pack-of-Pups QSA (10L)", 10usize), ("Muse Glimmer (13L)", 13usize)] {
        let mut sched = QuestStaggerScheduler::new(ri);
        // Prime step 0 (first query for every layer), then measure steady-state steps 1..=64.
        for l in 0..n_layers {
            let _ = sched.select_or_reuse(l, 0, 0, &mut stagger_idx, &stagger_qs[0], 0, top_k_pages, false);
        }
        let steady_before = sched.stats();
        let mut max_layers_refreshed_per_step = 0usize;
        for step in 1..=64usize {
            let mut refreshed_this_step = 0usize;
            for l in 0..n_layers {
                let (_, refreshed) = sched.select_or_reuse(
                    l,
                    0,
                    step,
                    &mut stagger_idx,
                    &stagger_qs[step % stagger_qs.len()],
                    0,
                    top_k_pages,
                    false,
                );
                if refreshed {
                    refreshed_this_step += 1;
                }
            }
            max_layers_refreshed_per_step = max_layers_refreshed_per_step.max(refreshed_this_step);
        }
        let steady_after = sched.stats();
        let hits = steady_after.stagger_cache_hits - steady_before.stagger_cache_hits;
        let refs = steady_after.stagger_refreshes - steady_before.stagger_refreshes;
        let hit_pct = 100.0 * (hits as f64) / ((hits + refs).max(1) as f64);
        println!(
            "  Stagger ri={ri} [{arch_name}]: steady-state hits={hits}/{}, hit_rate={hit_pct:.2}%, max_layers_refreshed/tok={max_layers_refreshed_per_step}, L1_skip={:.2}%",
            hits + refs,
            steady_after.l1_skip_ratio() * 100.0,
        );
    }

    Ok(())
}

// =============================================================================
// 6. Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_aead_roundtrip_aad_and_tamper_rejection() {
        let key = SessionAeadKey::generate();
        let aad = build_block_aad(3, 1, 42);
        let msg = b"horizonkv-cold-block-secret-payload-0123456789";

        let ct1 = key.encrypt_block(&aad, msg).unwrap();
        let ct2 = key.encrypt_block(&aad, msg).unwrap();
        // Distinct nonces must produce distinct ciphertexts for identical plaintext.
        assert_ne!(ct1[..12], ct2[..12]);
        assert_ne!(ct1, ct2);
        assert!(!ct1.windows(12).any(|w| w == &msg[..12]));

        // Valid decrypt succeeds.
        assert_eq!(key.decrypt_block(&aad, &ct1).unwrap(), msg);
        assert_eq!(key.decrypt_block(&aad, &ct2).unwrap(), msg);

        // Wrong AAD fails.
        let wrong_aad = build_block_aad(3, 1, 43);
        assert!(key.decrypt_block(&wrong_aad, &ct1).is_err());

        // 1-bit tamper in ciphertext fails.
        let mut bad_ct = ct1.clone();
        bad_ct[16] ^= 0x01;
        assert!(key.decrypt_block(&aad, &bad_ct).is_err());

        // 1-bit tamper in tag fails.
        let mut bad_tag = ct1.clone();
        let last = bad_tag.len() - 1;
        bad_tag[last] ^= 0x80;
        assert!(key.decrypt_block(&aad, &bad_tag).is_err());

        // Wrong key fails.
        let other = SessionAeadKey::generate();
        assert!(other.decrypt_block(&aad, &ct1).is_err());
    }

    #[test]
    fn fwht_chunked_is_orthonormal_and_involutory() {
        let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
        for dim in [64usize, 96, 128, 192, 256] {
            let orig: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
            let norm_before: f64 = orig.iter().map(|&x| (x as f64) * (x as f64)).sum();

            let mut v = orig.clone();
            fwht_chunked_inplace(&mut v);
            let norm_after: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
            assert!(
                (norm_before - norm_after).abs() / norm_before.max(1e-9) < 1e-5,
                "FWHT norm not preserved for dim={dim}: {norm_before} vs {norm_after}"
            );

            // Second application is exact inverse.
            fwht_chunked_inplace(&mut v);
            for (i, (&a, &b)) in orig.iter().zip(v.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "FWHT involutory mismatch at dim={dim}, idx={i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn cold_codec_roundtrip_and_wht3_packing() {
        // Exact 3-bit bit-packer test across all 8 code values.
        let sample_codes: Vec<u8> = (0..96).map(|i| (i % 8) as u8).collect();
        let mut packed = Vec::new();
        pack_wht3(&sample_codes, &mut packed);
        assert_eq!(packed.len(), 36); // 96 * 3 / 8 = 36 bytes
        let mut unpacked = vec![0u8; 96];
        unpack_wht3(&packed, 96, &mut unpacked);
        assert_eq!(unpacked, sample_codes);

        // Realistic 20x channel-offset KV block encode/decode accuracy check.
        let mut rng = SplitMix64(0xCAFE_BABE_DEAD_BEEF);
        let n_tok = 64usize;
        for dim in [64usize, 96, 256] {
            let bias: Vec<f32> = (0..dim).map(|j| if j % 4 == 0 { 20.0 } else { 2.0 } * rng.next_normal()).collect();
            let mut k = vec![0.0f32; n_tok * dim];
            let mut v = vec![0.0f32; n_tok * dim];
            for t in 0..n_tok {
                for j in 0..dim {
                    k[t * dim + j] = bias[j] + 0.8 * rng.next_normal();
                    v[t * dim + j] = 0.5 * rng.next_normal();
                }
            }

            let mut k_out = vec![0.0f32; n_tok * dim];
            let mut v_out = vec![0.0f32; n_tok * dim];

            for (quant, min_k_cos, min_v_cos) in [
                (ColdQuant::Int8, 0.999, 0.999),
                (ColdQuant::Wht4, 0.995, 0.985),
                (ColdQuant::Wht3, 0.990, 0.955),
            ] {
                let enc = encode_block(&k, &v, n_tok, dim, quant);
                decode_block(&enc, &mut k_out, &mut v_out);
                let kc = cosine_sim_f32(&k, &k_out);
                let vc = cosine_sim_f32(&v, &v_out);
                assert!(
                    kc > min_k_cos && vc > min_v_cos,
                    "{quant:?} dim={dim}: k_cos={kc:.5} (min {min_k_cos}), v_cos={vc:.5} (min {min_v_cos})"
                );

                // Verify serialized payload decode matches decode_block bit-exactly.
                let payload = enc.to_payload_bytes();
                let mut k_out2 = vec![0.0f32; n_tok * dim];
                let mut v_out2 = vec![0.0f32; n_tok * dim];
                let (nt, d) = decode_payload_bytes(&payload, &mut k_out2, &mut v_out2).unwrap();
                assert_eq!((nt, d), (n_tok, dim));
                assert_eq!(k_out, k_out2);
                assert_eq!(v_out, v_out2);
            }
        }
    }

    #[test]
    fn moment_box_theorem1_and_theorem2b_zero_violations() {
        let mut rng = SplitMix64(0x9988_7766_5544_3322);
        let dim = 128usize;
        let n_blocks = 32usize;
        let block_toks = 64usize;
        let attn_scale = 1.0 / (dim as f32).sqrt();

        let bias: Vec<f32> = (0..dim).map(|j| if j % 8 == 0 { 20.0 } else { 2.0 } * rng.next_normal()).collect();
        let mut all_k = vec![0.0f32; n_blocks * block_toks * dim];
        let mut all_v = vec![0.0f32; n_blocks * block_toks * dim];
        let mut boxes = Vec::with_capacity(n_blocks);

        for b in 0..n_blocks {
            let v_drift: Vec<f32> = (0..dim).map(|_| 0.8 * rng.next_normal()).collect();
            let s = b * block_toks;
            for t in 0..block_toks {
                for j in 0..dim {
                    all_k[(s + t) * dim + j] = bias[j] + 0.6 * rng.next_normal();
                    all_v[(s + t) * dim + j] = v_drift[j] + 0.25 * rng.next_normal();
                }
            }
            boxes.push(MomentBox::from_block(
                &all_k[s * dim..(s + block_toks) * dim],
                &all_v[s * dim..(s + block_toks) * dim],
                block_toks,
                dim,
            ));
        }

        let mut naive_err_sum = 0.0f64;
        let mut hkv_err_sum = 0.0f64;

        for _ in 0..24 {
            let q: Vec<f32> = (0..dim).map(|_| 0.35 * rng.next_normal()).collect();

            let mut exact_log_z = vec![0.0f64; n_blocks];
            let mut exact_v = vec![vec![0.0f64; dim]; n_blocks];
            let mut scores = Vec::with_capacity(n_blocks);

            for b in 0..n_blocks {
                let cb = boxes[b].certified_bounds(&q, attn_scale);
                scores.push((b, cb.log_z_max));

                let s = b * block_toks;
                let mut m = f64::NEG_INFINITY;
                let mut logits = [0.0f64; 64];
                for t in 0..block_toks {
                    let row = &all_k[(s + t) * dim..(s + t + 1) * dim];
                    let dot: f64 = q.iter().zip(row.iter()).map(|(&a, &c)| (a as f64) * (c as f64)).sum();
                    logits[t] = (attn_scale as f64) * dot;
                    m = m.max(logits[t]);
                }
                let mut z = 0.0f64;
                for t in 0..block_toks {
                    let w = (logits[t] - m).exp();
                    z += w;
                    let vrow = &all_v[(s + t) * dim..(s + t + 1) * dim];
                    for j in 0..dim {
                        exact_v[b][j] += w * (vrow[j] as f64);
                    }
                }
                let lz = m + z.ln();
                exact_log_z[b] = lz;
                for j in 0..dim {
                    exact_v[b][j] /= z;
                }

                // Theorem 1 strict soundness check:
                assert!(
                    (lz as f32) >= cb.log_z_min && (lz as f32) <= cb.log_z_max,
                    "Theorem 1 violation on block {b}: exact={lz} not in [{}, {}]",
                    cb.log_z_min,
                    cb.log_z_max
                );
            }

            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut selected = vec![false; n_blocks];
            for &(b, _) in scores.iter().take(6) {
                selected[b] = true;
            }

            // Exact full output
            let m_all = exact_log_z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z_all: f64 = exact_log_z.iter().map(|&lz| (lz - m_all).exp()).sum();
            let mut o_exact = vec![0.0f32; dim];
            for b in 0..n_blocks {
                let p = (exact_log_z[b] - m_all).exp() / z_all;
                for j in 0..dim {
                    o_exact[j] += (p * exact_v[b][j]) as f32;
                }
            }

            // Online softmax over selected blocks
            let mut o_acc = vec![0.0f32; dim];
            let mut m_log2 = f32::NEG_INFINITY;
            let mut l_acc = 0.0f32;
            for b in 0..n_blocks {
                if !selected[b] {
                    continue;
                }
                let s = b * block_toks;
                for t in 0..block_toks {
                    let krow = &all_k[(s + t) * dim..(s + t + 1) * dim];
                    let vrow = &all_v[(s + t) * dim..(s + t + 1) * dim];
                    let dot: f32 = q.iter().zip(krow.iter()).map(|(&a, &c)| a * c).sum();
                    let sl2 = attn_scale * dot * std::f32::consts::LOG2_E;
                    let m_new = m_log2.max(sl2);
                    let alpha = if m_log2.is_finite() { (m_log2 - m_new).exp2() } else { 0.0 };
                    let beta = (sl2 - m_new).exp2();
                    l_acc = l_acc * alpha + beta;
                    for j in 0..dim {
                        o_acc[j] = o_acc[j] * alpha + beta * vrow[j];
                    }
                    m_log2 = m_new;
                }
            }
            let o_naive: Vec<f32> = o_acc.iter().map(|&x| x / l_acc).collect();

            let res = compute_zero_drop_residual(&boxes, &selected, &q, attn_scale);
            merge_residual_online_f32(&mut o_acc, &mut m_log2, &mut l_acc, &res);
            let o_hkv: Vec<f32> = o_acc.iter().map(|&x| x / l_acc).collect();

            let naive_err = l2_err_f32(&o_exact, &o_naive);
            let hkv_err = l2_err_f32(&o_exact, &o_hkv);
            assert!(
                (hkv_err as f32) <= res.l2_cert_bound,
                "Theorem 2b violation: actual L2={hkv_err} > cert={}",
                res.l2_cert_bound
            );
            naive_err_sum += naive_err;
            hkv_err_sum += hkv_err;
        }

        assert!(
            hkv_err_sum < naive_err_sum,
            "Zero-Drop Residual mean L2 ({hkv_err_sum}) should beat Naive Drop ({naive_err_sum})"
        );
    }

    #[test]
    fn online_residual_merge_matches_direct_softmax() {
        let dim = 16usize;
        let q: Vec<f32> = (0..dim).map(|i| 0.1 * (i as f32 - 7.5)).collect();
        let k_sel: Vec<f32> = (0..4 * dim).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let v_sel: Vec<f32> = (0..4 * dim).map(|i| ((i * 11) % 17) as f32 * 0.08 - 0.5).collect();
        let res = ColdTailResidual {
            v_res: (0..dim).map(|i| (i as f32) * 0.05 - 0.3).collect(),
            log2_z_res: 2.35,
            l2_cert_bound: 0.1,
            pruned_blocks: 3,
        };
        let scale = 1.0 / (dim as f32).sqrt();

        // Online accumulator over 4 selected tokens + residual merge
        let mut o_acc = vec![0.0f32; dim];
        let mut m_log2 = f32::NEG_INFINITY;
        let mut l_acc = 0.0f32;
        let mut logits_ln = Vec::new();
        for t in 0..4 {
            let dot: f32 = q
                .iter()
                .zip(&k_sel[t * dim..(t + 1) * dim])
                .map(|(&a, &b)| a * b)
                .sum();
            let s_ln = scale * dot;
            logits_ln.push(s_ln);
            let sl2 = s_ln * std::f32::consts::LOG2_E;
            let m_new = m_log2.max(sl2);
            let alpha = if m_log2.is_finite() {
                (m_log2 - m_new).exp2()
            } else {
                0.0
            };
            let beta = (sl2 - m_new).exp2();
            l_acc = l_acc * alpha + beta;
            for j in 0..dim {
                o_acc[j] = o_acc[j] * alpha + beta * v_sel[t * dim + j];
            }
            m_log2 = m_new;
        }
        merge_residual_online_f32(&mut o_acc, &mut m_log2, &mut l_acc, &res);
        let o_online: Vec<f32> = o_acc.iter().map(|&x| x / l_acc).collect();

        // Direct FP64 reference combining 4 selected tokens + 1 virtual residual token
        let ln_z_res = (res.log2_z_res as f64) * std::f64::consts::LN_2;
        let max_ln = logits_ln
            .iter()
            .map(|&x| x as f64)
            .fold(ln_z_res, f64::max);
        let mut z_tot = (ln_z_res - max_ln).exp();
        let mut num = vec![0.0f64; dim];
        for j in 0..dim {
            num[j] += z_tot * (res.v_res[j] as f64);
        }
        for t in 0..4 {
            let w = ((logits_ln[t] as f64) - max_ln).exp();
            z_tot += w;
            for j in 0..dim {
                num[j] += w * (v_sel[t * dim + j] as f64);
            }
        }
        for j in 0..dim {
            let expected = (num[j] / z_tot) as f32;
            assert!(
                (o_online[j] - expected).abs() < 1e-6,
                "online merge mismatch at j={j}: {} vs {expected}",
                o_online[j]
            );
        }
    }

    #[test]
    fn horizon_kv_store_tiered_ram_nvme_encrypted_and_prefetch() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("target/scratch/test_hkv_store_{}", std::process::id()));
        let _guard = ScratchDirGuard(dir.clone());

        let dim = 64usize;
        let n_tok = 64usize;
        let mut rng = SplitMix64(0x1122_3344_5566_7788);

        let make_block = |rng: &mut SplitMix64| -> (Vec<f32>, Vec<f32>) {
            let k = (0..n_tok * dim).map(|_| rng.next_normal()).collect();
            let v = (0..n_tok * dim).map(|_| rng.next_normal()).collect();
            (k, v)
        };

        let (k0, v0) = make_block(&mut rng);
        let (k1, v1) = make_block(&mut rng);
        let (k2, v2) = make_block(&mut rng);

        // RAM budget enough for ~1 block (~4.5 KiB) so spilling 3 blocks evicts oldest 2 to NVMe!
        let mut store = HorizonKvStore::new(HorizonKvConfig {
            head_dim: dim,
            quant: ColdQuant::Wht4,
            ram_budget_bytes: 5 * 1024,
            nvme_dir: Some(dir.clone()),
            encrypt: true,
            gpu_kv_bytes: 4096 * dim * 4,
        })
        .unwrap();

        store.spill_block(0, 0, 0, &k0, &v0, n_tok).unwrap();
        store.spill_block(0, 0, 1, &k1, &v1, n_tok).unwrap();
        store.spill_block(0, 0, 2, &k2, &v2, n_tok).unwrap();

        let st = store.stats();
        assert!(st.encrypted);
        assert_eq!(st.total_cold_blocks, 3);
        assert!(st.ram_tier_bytes > 0);
        assert!(st.nvme_bytes >= 2 * NVME_SECTOR_BYTES);
        assert!(store.moment_box(0, 0, 0).is_some());
        assert_eq!(store.moment_boxes_for_head(0, 0).len(), 3);

        // Prefetch NVMe-resident block 0 asynchronously and verify staging hit.
        store.prefetch_blocks_async(vec![(0, 0, 0)]);
        thread::sleep(std::time::Duration::from_millis(25));

        let mut k_out = vec![0.0f32; n_tok * dim];
        let mut v_out = vec![0.0f32; n_tok * dim];

        assert_eq!(store.fetch_block(0, 0, 0, &mut k_out, &mut v_out).unwrap(), n_tok);
        assert!(cosine_sim_f32(&k0, &k_out) > 0.985);
        assert!(cosine_sim_f32(&v0, &v_out) > 0.985);
        assert_eq!(store.stats().prefetch_hits, 1);

        // Synchronous NVMe fetch (block 1) and RAM tier fetch (block 2).
        assert_eq!(store.fetch_block(0, 0, 1, &mut k_out, &mut v_out).unwrap(), n_tok);
        assert!(cosine_sim_f32(&k1, &k_out) > 0.985);
        assert_eq!(store.fetch_block(0, 0, 2, &mut k_out, &mut v_out).unwrap(), n_tok);
        assert!(cosine_sim_f32(&k2, &k_out) > 0.985);

        let nvme_path = store.shared.nvme.path.clone();
        assert!(nvme_path.exists());
        drop(store);
        // Backing file must be unlinked cleanly on Drop!
        assert!(!nvme_path.exists());
    }

    #[test]
    fn f16_outward_rounding_bounds_are_exact() {
        let mut rng = SplitMix64(0xF160_CE11_F100_0001);
        let mut samples = vec![
            0.0f32,
            -0.0,
            1e-10,
            -1e-10,
            5.9604645e-8,
            -5.9604645e-8,
            1e-5,
            -1e-5,
            0.33333334,
            -0.33333334,
            1.0001,
            -1.0001,
            -0.9999,
            20.123456,
            -20.123456,
            1023.75,
            -1023.75,
            65504.0,
            -65504.0,
        ];
        for _ in 0..2048 {
            samples.push(rng.next_normal() * 25.0);
        }
        for &x in &samples {
            let lo = f16_floor(x);
            let hi = f16_ceil(x);
            assert!(
                lo.to_f32() <= x,
                "f16_floor({x}) = {} > {x}",
                lo.to_f32()
            );
            assert!(
                hi.to_f32() >= x,
                "f16_ceil({x}) = {} < {x}",
                hi.to_f32()
            );
            assert!(
                lo.to_f32() <= hi.to_f32(),
                "f16_floor({x}) > f16_ceil({x})"
            );
        }
    }

    #[test]
    fn quest_l2_admissibility_zero_violations() {
        let mut rng = SplitMix64(0xADAD_1551_B111_7701);
        for dim in [128usize, 256] {
            let n_pages = 64usize; // 4 full L2 Super-Boxes of 16 pages each
            let n_tok = HKV_BLOCK_TOKENS;
            let mut idx = QuestL2Index::new(dim);
            let mut all_pages_k: Vec<Vec<f32>> = Vec::with_capacity(n_pages);

            let bias: Vec<f32> = (0..dim)
                .map(|j| if j % 8 == 0 { 20.0 } else { 2.0 } * rng.next_normal())
                .collect();

            for _ in 0..n_pages {
                let mut page_k = vec![0.0f32; n_tok * dim];
                for t in 0..n_tok {
                    for j in 0..dim {
                        page_k[t * dim + j] = bias[j] + 1.2 * rng.next_normal();
                    }
                }
                idx.push_page_keys(&page_k, n_tok);
                all_pages_k.push(page_k);
            }

            // Also test a 1-token edge-case page in a partial trailing Super-Box.
            let single_k: Vec<f32> = (0..dim).map(|_| rng.next_normal() * 5.0).collect();
            idx.push_page_keys(&single_k, 1);
            all_pages_k.push(single_k);

            assert_eq!(idx.num_pages(), n_pages + 1);
            assert_eq!(idx.num_superboxes(), (n_pages + 1).div_ceil(QUEST_SUPERBOX_FANOUT));

            for _ in 0..40 {
                let q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
                for sb in idx.superboxes() {
                    let sb_score = sb.score(&q);
                    for p in sb.page_range.clone() {
                        let page_score = idx.pages()[p].score(&q);
                        assert!(
                            sb_score >= page_score,
                            "Admissibility violation (dim={dim}, page={p}): sb_score={sb_score} < page_score={page_score}"
                        );
                        let page_k = &all_pages_k[p];
                        let tok_cnt = page_k.len() / dim;
                        for t in 0..tok_cnt {
                            let row = &page_k[t * dim..(t + 1) * dim];
                            let mut dot = 0.0f32;
                            for j in 0..dim {
                                dot += q[j] * row[j];
                            }
                            assert!(
                                page_score >= dot,
                                "Admissibility violation (dim={dim}, page={p}, tok={t}): page_score={page_score} < dot={dot}"
                            );
                            assert!(
                                sb_score >= dot,
                                "Admissibility violation (dim={dim}, page={p}, tok={t}): sb_score={sb_score} < dot={dot}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quest_l2_exact_topk_recall_parity_with_brute_force() {
        // 1. Coherent long-context fixture (1,024 pages = 64K ctx): verify 100% exact top-K parity
        //    AND high L1 page skip ratio (>= 80%).
        for dim in [128usize, 256] {
            let (mut idx, queries) = build_coherent_quest_fixture(1024, dim, 24, 0xE2AC_7000 + dim as u64);
            for q in &queries {
                let bf = idx.select_top_k_pages_brute_force(q, 16);
                let l2 = idx.select_top_k_pages_exact(q, 16);
                assert_eq!(
                    bf, l2,
                    "Exact branch-and-bound L2 search must match brute-force L1 scan 100% (dim={dim})"
                );
            }
            let st = idx.stats();
            assert_eq!(st.l2_superboxes_total, (24 * idx.num_superboxes()) as u64);
            assert_eq!(st.l1_pages_scored + st.l1_pages_skipped, (24 * idx.num_pages()) as u64);
            assert!(
                st.l1_skip_ratio() >= 0.80,
                "Expected >= 80% L1 page skip ratio on coherent 64K cache (dim={dim}), got {:.2}%",
                st.l1_skip_ratio() * 100.0
            );
        }

        // 2. Adversarial random i.i.d. + partial Super-Box + exact score ties:
        //    must STILL have 100% exact parity with brute-force L1 scan!
        let mut rng = SplitMix64(0xBAD5_EED0_1234_5678);
        let dim = 128usize;
        let mut idx = QuestL2Index::new(dim);
        for p in 0..135 {
            // Deliberately create duplicate identical pages to exercise tie-breaking.
            let seed_val = if p % 17 == 0 { 0.5f32 } else { rng.next_normal() };
            let k_min: Vec<f32> = (0..dim).map(|j| seed_val - 0.1 - 0.01 * (j % 4) as f32).collect();
            let k_max: Vec<f32> = (0..dim).map(|j| seed_val + 0.1 + 0.01 * (j % 4) as f32).collect();
            idx.push_page(&k_min, &k_max);
        }
        for _ in 0..32 {
            let q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
            for top_k in [1usize, 8, 16, 32] {
                let bf = idx.select_top_k_pages_brute_force(&q, top_k);
                let l2 = idx.select_top_k_pages_exact(&q, top_k);
                assert_eq!(bf, l2, "Exact tie-breaking mismatch at top_k={top_k}");
            }
        }

        // 3. Verify explicit top_k_superboxes cap honors superbox budget in stats.
        idx.reset_stats();
        let q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        let capped = idx.select_top_k_pages(&q, 3, 16);
        assert_eq!(capped.len(), 16);
        let st = idx.stats();
        assert!(st.l2_superboxes_total - st.l2_superboxes_pruned <= 3);
        assert!(st.l1_pages_scored <= 3 * QUEST_SUPERBOX_FANOUT as u64);
    }

    #[test]
    fn quest_stagger_scheduler_ri16_cadence_qsa_and_glimmer() {
        let (mut idx, queries) = build_coherent_quest_fixture(256, 128, 64, 0x57A6_6E20_0016);
        let ri = QUEST_DEFAULT_RI;
        assert_eq!(ri, 16);

        for &n_layers in &[10usize, 13] {
            let mut sched = QuestStaggerScheduler::new(ri);

            // Step 0: every layer must refresh on its first query.
            for l in 0..n_layers {
                let (pages, refreshed) =
                    sched.select_or_reuse(l, 0, 0, &mut idx, &queries[0], 0, 16, false);
                assert!(refreshed, "layer {l} must refresh on first query");
                assert_eq!(pages.len(), 16);
            }
            assert_eq!(sched.stats().stagger_refreshes, n_layers as u64);
            assert_eq!(sched.stats().stagger_cache_hits, 0);

            // Steady-state over 2 complete ri=16 cycles (steps 1..=32):
            // Each layer refreshes iff (step + layer) % 16 == 0, so:
            //   - at most 1 layer refreshes on any decode token (since n_layers <= 16),
            //   - every layer refreshes exactly twice across 32 steps -> 30/32 = 93.75% cache hits!
            let mut per_layer_refreshes = vec![0usize; n_layers];
            for step in 1..=32usize {
                let mut refreshed_this_step = 0usize;
                for l in 0..n_layers {
                    let expected = (step + l) % ri == 0;
                    assert_eq!(
                        sched.should_refresh(l, 0, step, idx.num_pages(), false),
                        expected
                    );
                    let (pages, refreshed) = sched.select_or_reuse(
                        l,
                        0,
                        step,
                        &mut idx,
                        &queries[step % queries.len()],
                        0,
                        16,
                        false,
                    );
                    assert_eq!(refreshed, expected);
                    assert_eq!(pages.len(), 16);
                    if refreshed {
                        refreshed_this_step += 1;
                        per_layer_refreshes[l] += 1;
                    }
                }
                assert!(
                    refreshed_this_step <= 1,
                    "With n_layers={n_layers} <= ri={ri}, at most 1 layer should refresh per token (got {refreshed_this_step})"
                );
            }

            for (l, &cnt) in per_layer_refreshes.iter().enumerate() {
                assert_eq!(cnt, 2, "layer {l} should refresh exactly twice in 32 steps");
            }
            let st = sched.stats();
            assert_eq!(st.stagger_refreshes, (n_layers * 3) as u64); // step 0 + 2 cycles
            assert_eq!(st.stagger_cache_hits, (n_layers * 30) as u64);

            // Forced refresh triggers immediately even off-cadence.
            let off_step = 33usize;
            let test_layer = 1usize; // (33 + 1) % 16 = 2 != 0
            assert!(!sched.should_refresh(test_layer, 0, off_step, idx.num_pages(), false));
            let (_, forced) = sched.select_or_reuse(
                test_layer,
                0,
                off_step,
                &mut idx,
                &queries[1],
                0,
                16,
                true,
            );
            assert!(forced, "force_refresh=true must trigger refresh");

            // Appending a new cold page triggers refresh automatically on next query!
            let k_min = vec![-0.5f32; 128];
            let k_max = vec![0.5f32; 128];
            idx.push_page(&k_min, &k_max);
            assert!(sched.should_refresh(test_layer, 0, off_step, idx.num_pages(), false));
            let (_, on_new_page) = sched.select_or_reuse(
                test_layer,
                0,
                off_step,
                &mut idx,
                &queries[1],
                0,
                16,
                false,
            );
            assert!(on_new_page, "appending a new cold page must trigger refresh");
        }
    }

    #[test]
    fn metal_quest_score_boxes_f16_cpu_gpu_parity() {
        let scorer = MetalQuestScorer::new().expect("Apple Metal GPU required for quest kernel test");

        // 1. Dense & indexed parity on head_dim=128 (Muse Glimmer), head_dim=256 (Pack-of-Pups QSA),
        //    and non-multiple-of-4 head_dim=130 (scalar tail path).
        for &(head_dim, n_pages) in &[(128usize, 1024usize), (256, 2048), (130, 128)] {
            let (mut idx, queries) = build_coherent_quest_fixture(
                n_pages,
                head_dim,
                2,
                0xAE7A_1000 ^ (head_dim as u64) ^ ((n_pages as u64) << 12),
            );
            let q = &queries[0];
            let cpu_l1 = idx.score_all_pages_flat(q);
            let cpu_l2 = idx.score_all_superboxes(q);
            let (l1_min, l1_max) = idx.l1_flat_f16_bits();
            let (l2_min, l2_max) = idx.l2_flat_f16_bits();

            let gpu_l1 = scorer
                .score_boxes_f16(q, l1_min, l1_max, 1, n_pages, head_dim)
                .unwrap();
            let gpu_l2 = scorer
                .score_boxes_f16(q, l2_min, l2_max, 1, idx.num_superboxes(), head_dim)
                .unwrap();

            assert_eq!(gpu_l1.len(), cpu_l1.len());
            assert_eq!(gpu_l2.len(), cpu_l2.len());

            let mut max_err_l1 = 0.0f32;
            for (&c, &g) in cpu_l1.iter().zip(gpu_l1.iter()) {
                max_err_l1 = max_err_l1.max((c - g).abs());
            }
            let mut max_err_l2 = 0.0f32;
            for (&c, &g) in cpu_l2.iter().zip(gpu_l2.iter()) {
                max_err_l2 = max_err_l2.max((c - g).abs());
            }
            assert!(
                max_err_l1 < 1e-3,
                "GPU vs CPU L1 max abs err {max_err_l1} >= 1e-3 (dim={head_dim}, pages={n_pages})"
            );
            assert!(
                max_err_l2 < 1e-3,
                "GPU vs CPU L2 max abs err {max_err_l2} >= 1e-3 (dim={head_dim}, pages={n_pages})"
            );

            // Stage-2 indexed gather mode (`use_indices = 1`) parity check.
            let subset: Vec<u32> = (0..n_pages as u32).step_by(7).collect();
            let gpu_sub = scorer
                .score_boxes_indexed_f16(q, l1_min, l1_max, &subset, 1, n_pages, subset.len(), head_dim)
                .unwrap();
            let mut max_err_sub = 0.0f32;
            for (&pid, &g) in subset.iter().zip(gpu_sub.iter()) {
                max_err_sub = max_err_sub.max((cpu_l1[pid as usize] - g).abs());
            }
            assert!(
                max_err_sub < 1e-3,
                "GPU vs CPU indexed L1 max abs err {max_err_sub} >= 1e-3 (dim={head_dim})"
            );

            // End-to-end two-stage GPU hierarchical top-K selection.
            let gpu_topk = idx.select_top_k_pages_metal(&scorer, q, 16, 16).unwrap();
            assert_eq!(gpu_topk.len(), 16);
        }

        // 2. Multi-head batch dispatch (`n_heads = 4`, `head_dim = 256`, `n_boxes = 256`).
        let n_heads = 4usize;
        let head_dim = 256usize;
        let n_boxes = 256usize;
        let mut rng = SplitMix64(0x4EAD_BA7C_0000_0256);
        let q: Vec<f32> = (0..n_heads * head_dim).map(|_| rng.next_normal() * 0.1).collect();
        let mut k_min_bits = Vec::with_capacity(n_heads * n_boxes * head_dim);
        let mut k_max_bits = Vec::with_capacity(n_heads * n_boxes * head_dim);
        let mut cpu_scores = Vec::with_capacity(n_heads * n_boxes);

        for h in 0..n_heads {
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            for _ in 0..n_boxes {
                let mut lo_v = Vec::with_capacity(head_dim);
                let mut hi_v = Vec::with_capacity(head_dim);
                for _ in 0..head_dim {
                    let c = rng.next_normal() * 2.0;
                    let w = 0.2 + 0.3 * rng.next_f32_unit();
                    let lo = f16_floor(c - w);
                    let hi = f16_ceil(c + w);
                    lo_v.push(lo);
                    hi_v.push(hi);
                    k_min_bits.push(lo.to_bits());
                    k_max_bits.push(hi.to_bits());
                }
                cpu_scores.push(quest_score_box_f16(qh, &lo_v, &hi_v));
            }
        }

        let gpu_scores = scorer
            .score_boxes_f16(&q, &k_min_bits, &k_max_bits, n_heads, n_boxes, head_dim)
            .unwrap();
        let mut max_err = 0.0f32;
        for (&c, &g) in cpu_scores.iter().zip(gpu_scores.iter()) {
            max_err = max_err.max((c - g).abs());
        }
        assert!(
            max_err < 1e-3,
            "Multi-head GPU vs CPU max abs err {max_err} >= 1e-3"
        );
    }

    #[test]
    fn nvme_dual_fd_pool_coalesced_batch_and_parallel_noncontiguous_reads() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("hkv_io_v08_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let dim = 64usize;
        let n_blocks = 12usize;
        let mut rng = SplitMix64(0xBADC_0FFE_E000_0008);
        let mut ks = Vec::with_capacity(n_blocks);
        let mut vs = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            ks.push((0..HKV_BLOCK_TOKENS * dim).map(|_| rng.next_normal()).collect::<Vec<_>>());
            vs.push((0..HKV_BLOCK_TOKENS * dim).map(|_| rng.next_normal()).collect::<Vec<_>>());
        }

        // Test both plaintext and AES-256-GCM encrypted coalesced batch spills + parallel reads.
        for &encrypt in &[false, true] {
            let hits_before = ALIGNED_4K_POOL_HITS.load(Ordering::Relaxed);
            let mut store = HorizonKvStore::new(HorizonKvConfig {
                head_dim: dim,
                quant: ColdQuant::Wht4,
                ram_budget_bytes: 0, // pure NVMe L4
                nvme_dir: Some(dir.clone()),
                encrypt,
                gpu_kv_bytes: 0,
            })
            .unwrap();

            // Verify dedicated O_RDONLY read fd != O_RDWR write fd on the same backing file.
            assert_ne!(
                store.shared.nvme.read_file.as_raw_fd(),
                store.shared.nvme.write_file.as_raw_fd(),
                "O_RDONLY read fd must be distinct from O_RDWR write fd"
            );

            let batch: Vec<(u16, u16, u32, &[f32], &[f32], usize)> = (0..n_blocks)
                .map(|b| (0u16, 0u16, b as u32, ks[b].as_slice(), vs[b].as_slice(), HKV_BLOCK_TOKENS))
                .collect();
            store.spill_blocks_batch(&batch).unwrap();
            assert_eq!(store.stats().total_cold_blocks, n_blocks);
            assert!(store.stats().nvme_bytes >= n_blocks * NVME_SECTOR_BYTES);

            // 1. Contiguous coalesced read batch
            let keys_contig: Vec<ColdBlockKey> = (0..n_blocks).map(|b| (0, 0, b as u32)).collect();
            let got_contig = store.fetch_blocks_batch(&keys_contig).unwrap();
            assert_eq!(got_contig.len(), n_blocks);

            // 2. Non-contiguous multi-page batch (>= 8 blocks, reversed/strided order) via rayon
            let keys_noncontig: Vec<ColdBlockKey> = (0..n_blocks)
                .rev()
                .map(|b| (0, 0, b as u32))
                .collect();
            let got_noncontig = store.fetch_blocks_batch(&keys_noncontig).unwrap();
            assert_eq!(got_noncontig.len(), n_blocks);

            // Verify bit-exact parity between coalesced contiguous read, parallel non-contiguous
            // read, and single-block fetch_block().
            for b in 0..n_blocks {
                let mut k_ref = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                let mut v_ref = vec![0.0f32; HKV_BLOCK_TOKENS * dim];
                let nt = store.fetch_block(0, 0, b as u32, &mut k_ref, &mut v_ref).unwrap();
                assert_eq!(nt, HKV_BLOCK_TOKENS);
                assert_eq!(got_contig[b].0, HKV_BLOCK_TOKENS);
                assert_eq!(got_contig[b].1, k_ref);
                assert_eq!(got_contig[b].2, v_ref);
                let rev_idx = n_blocks - 1 - b;
                assert_eq!(got_noncontig[rev_idx].1, k_ref);
                assert_eq!(got_noncontig[rev_idx].2, v_ref);
            }

            let hits_after = ALIGNED_4K_POOL_HITS.load(Ordering::Relaxed);
            assert!(
                hits_after > hits_before,
                "expected thread-local 4 KiB direct-I/O buffer pool reuse (hits {hits_before} -> {hits_after})"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mbox_sidecar_spilling_bit_exact_roundtrip_plain_and_encrypted() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("hkv_mbox_spill_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let dim = 128usize;
        let n_blocks = 10usize;
        let mut rng = SplitMix64(0xABCD_EF01_2345_6789);
        let mut ks = Vec::with_capacity(n_blocks);
        let mut vs = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            ks.push((0..HKV_BLOCK_TOKENS * dim).map(|_| rng.next_normal() * 1.7).collect::<Vec<_>>());
            vs.push((0..HKV_BLOCK_TOKENS * dim).map(|_| rng.next_normal() * 0.9).collect::<Vec<_>>());
        }

        for &encrypt in &[false, true] {
            let mut store = HorizonKvStore::new(HorizonKvConfig {
                head_dim: dim,
                quant: ColdQuant::Wht4,
                ram_budget_bytes: 0,
                nvme_dir: Some(dir.clone()),
                encrypt,
                gpu_kv_bytes: 0,
            })
            .unwrap();

            for b in 0..n_blocks {
                store
                    .spill_block(1, 2, b as u32, &ks[b], &vs[b], HKV_BLOCK_TOKENS)
                    .unwrap();
            }
            let expected_boxes: Vec<MomentBox> = (0..n_blocks)
                .map(|b| store.moment_box(1, 2, b as u32).unwrap().clone())
                .collect();
            assert!(store.stats().moment_box_bytes > 0);
            assert_eq!(store.mbox_nvme_bytes(), 0);

            // Spill all MomentBoxes to the `.mbox` sidecar file and verify host RAM drops to 0.
            let spilled_n = store.spill_moment_boxes_to_disk().unwrap();
            assert_eq!(spilled_n, n_blocks);
            assert_eq!(store.stats().moment_box_bytes, 0);
            assert!(store.mbox_nvme_bytes() >= n_blocks * NVME_SECTOR_BYTES);
            assert!(store.moment_box(1, 2, 0).is_none());

            // Verify bit-exact roundtrip from disk-backed `.mbox` sidecar!
            for b in 0..n_blocks {
                let loaded = store.load_moment_box(1, 2, b as u32).unwrap().unwrap();
                let exp = &expected_boxes[b];
                assert_eq!(loaded.dim, exp.dim);
                assert_eq!(loaded.n_tok, exp.n_tok);
                assert_eq!(loaded.k_min, exp.k_min);
                assert_eq!(loaded.k_max, exp.k_max);
                assert_eq!(loaded.k_mu, exp.k_mu);
                assert_eq!(loaded.v_bar, exp.v_bar);
                assert_eq!(loaded.k_scale.to_bits(), exp.k_scale.to_bits());
                assert_eq!(loaded.v_scale.to_bits(), exp.v_scale.to_bits());
                assert_eq!(loaded.r_k.to_bits(), exp.r_k.to_bits());
                assert_eq!(loaded.rho_v.to_bits(), exp.rho_v.to_bits());
            }

            // Rehydrate back into RAM and confirm resident APIs are bit-exact too.
            let restored_n = store.restore_moment_boxes_from_disk().unwrap();
            assert_eq!(restored_n, n_blocks);
            assert!(store.stats().moment_box_bytes > 0);
            assert_eq!(store.mbox_nvme_bytes(), 0);
            for b in 0..n_blocks {
                let res = store.moment_box(1, 2, b as u32).unwrap();
                assert_eq!(res.k_min, expected_boxes[b].k_min);
                assert_eq!(res.k_max, expected_boxes[b].k_max);
                assert_eq!(res.r_k.to_bits(), expected_boxes[b].r_k.to_bits());
            }

            // Also verify direct `with_mbox_spill(true)` mode on `spill_blocks_batch`.
            let mut auto_store = HorizonKvStore::new(HorizonKvConfig {
                head_dim: dim,
                quant: ColdQuant::Int8,
                ram_budget_bytes: 0,
                nvme_dir: Some(dir.clone()),
                encrypt,
                gpu_kv_bytes: 0,
            })
            .unwrap()
            .with_mbox_spill(true);
            let batch: Vec<(u16, u16, u32, &[f32], &[f32], usize)> = (0..4)
                .map(|b| (0u16, 0u16, b as u32, ks[b].as_slice(), vs[b].as_slice(), HKV_BLOCK_TOKENS))
                .collect();
            auto_store.spill_blocks_batch(&batch).unwrap();
            assert_eq!(auto_store.stats().moment_box_bytes, 0);
            assert!(auto_store.mbox_nvme_bytes() >= 4 * NVME_SECTOR_BYTES);
            for b in 0..4 {
                let loaded = auto_store.load_moment_box(0, 0, b as u32).unwrap().unwrap();
                assert_eq!(loaded.k_min, expected_boxes[b].k_min);
                assert_eq!(loaded.rho_v.to_bits(), expected_boxes[b].rho_v.to_bits());
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hkv_two_point_shallow_and_deep_prefix_index_matches_and_evicts_fairly() {
        let mut idx = HkvPrefixCheckpointIndex::new(3, 1024);

        let sess_a: Vec<u32> = (0u32..6000).collect();
        assert_eq!(
            idx.shallow_checkpoint_target(&sess_a, 0, 2048),
            Some(2048)
        );
        assert!(idx.insert(&sess_a[..2048], true, 256));
        assert!(idx.insert(&sess_a, false, 512));
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.shallow_count(), 1);
        assert!(idx.has_exact(&sess_a[..2048]));
        // Duplicate shallow target is suppressed once present.
        assert_eq!(idx.shallow_checkpoint_target(&sess_a, 0, 2048), None);

        // Session B shares first 3,200 tokens -> hits 2,048 shallow checkpoint!
        let mut sess_b: Vec<u32> = (0u32..3200).collect();
        sess_b.extend(50_000u32..51_800);
        let hit_b = idx.match_longest_prefix(&sess_b).expect("shallow hit");
        assert_eq!(hit_b.tokens.len(), 2048);
        assert!(hit_b.is_shallow);
        assert_eq!(idx.shallow_hits(), 1);

        // Session C extends full Session A -> hits 6,000 deep checkpoint!
        let mut sess_c = sess_a.clone();
        sess_c.extend(90_000u32..90_100);
        let hit_c = idx.match_longest_prefix(&sess_c).expect("deep hit");
        assert_eq!(hit_c.tokens.len(), 6000);
        assert!(!hit_c.is_shallow);

        // Byte-budget / LRU pressure evicts oldest entries including shallow checkpoints cleanly.
        assert!(idx.insert(&sess_b, false, 400));
        assert!(idx.total_bytes() <= 1024);
        assert!(idx.insert(&(70_000u32..75_000).collect::<Vec<_>>(), false, 600));
        assert!(idx.total_bytes() <= 1024);
        assert!(!idx.has_exact(&sess_a[..2048]));
    }

    #[test]
    fn hkv_4worker_parallel_scattered_pread_bit_exact_vs_sequential() {
        assert!(parse_hkv_parallel_pread_env("1"));
        assert!(parse_hkv_parallel_pread_env("true"));
        assert!(!parse_hkv_parallel_pread_env("0"));
        assert!(!parse_hkv_parallel_pread_env("false"));
        assert!(!parse_hkv_parallel_pread_env("off"));

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("hkv_par4_gather_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let nvme = NvmeBackingFile::create(&dir).unwrap();
        let n_blocks = 20usize;
        let mut payloads = Vec::with_capacity(n_blocks);
        let mut metas = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            // Mix payload sizes across 4 KiB and 16 KiB boundaries.
            let len = 3_111 + (b * 1_777) % 19_000;
            let data: Vec<u8> = (0..len)
                .map(|i| ((b * 53 + i * 29 + 7) & 0xFF) as u8)
                .collect();
            let (off, alen) = nvme.write_aligned(&data).unwrap();
            metas.push((off, len, alen));
            payloads.push(data);
        }

        // Exercise >= 4 scattered non-contiguous batches: 4 blocks, 7 blocks, and 17 blocks
        // (including reversed, strided, and duplicate block indices).
        let patterns: &[&[usize]] = &[
            &[19, 2, 11, 0],
            &[17, 1, 14, 6, 3, 18, 9],
            &[15, 0, 19, 4, 12, 7, 15, 2, 18, 5, 9, 1, 16, 8, 3, 13, 10],
        ];
        for &pat in patterns {
            let reqs: Vec<(u64, usize, usize)> = pat.iter().map(|&i| metas[i]).collect();
            let seq = nvme.read_aligned_batch_with_parallel(&reqs, false).unwrap();
            let par = nvme.read_aligned_batch_with_parallel(&reqs, true).unwrap();
            assert_eq!(par.len(), pat.len());
            assert_eq!(
                par, seq,
                "4-worker parallel gather diverged from sequential for len={}",
                pat.len()
            );
            for (pos, &blk_idx) in pat.iter().enumerate() {
                assert_eq!(
                    par[pos], payloads[blk_idx],
                    "order/data mismatch at pos={pos} blk={blk_idx}"
                );
            }
        }

        drop(nvme);
        let _ = fs::remove_dir_all(&dir);
    }
}
