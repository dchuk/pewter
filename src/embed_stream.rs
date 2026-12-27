//! On-demand token embedding table (`EmbedTable`) for `LoyalAI/Pack-of-Pups`.
//!
//! Supports two backing modes:
//! - `EmbedMode::SsdStream`: opens the `.pupbin` file with `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD=0`
//!   and decodes Q8 (`embed.q` + `embed.s`) or Q6_0 (`embed.ql` + `embed.qh` + `embed.s`) token rows
//!   directly into `[T, 8192]` 4-stream BF16 (`h_4stream`) or `[T, 2048]` 1-stream BF16 (DFlash2),
//!   saving ~516 MB (Q8) / ~394 MB (Q6) of unified RAM with `< 0.03 ms` latency per decode token.
//! - `EmbedMode::MetalResident`: holds a zero-copy `MtlBuffer` (separate v2 `embed` section or v1
//!   `shared_buf` with offsets) for GPU-side gather kernels and/or direct unified-memory CPU gather.

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use rayon::prelude::*;

use crate::format::PupBinFile;
use crate::metal::MtlBuffer;
use crate::pack::f32_to_bf16_rne;

#[cfg(target_os = "macos")]
const F_NOCACHE: libc::c_int = 48;
#[cfg(target_os = "macos")]
const F_RDAHEAD: libc::c_int = 45;

/// Maximum bytes per single `libc::pread` syscall (`1 GiB`) to avoid Darwin's `> INT_MAX` `EINVAL`.
const MAX_PREAD_CHUNK_BYTES: usize = 1024 * 1024 * 1024;

/// Backing storage mode for the `[vocab_size, hidden_size]` token embedding table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedMode {
    /// Direct uncached `pread` via `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD=0` (0 GPU/page-cache RAM).
    SsdStream,
    /// Resident zero-copy Metal buffer (`embed_buf` for `.pupbin` v2, or `shared_buf` for v1).
    MetalResident,
}

impl EmbedMode {
    /// Parse `"ssd"`, `"ssd_stream"`, `"metal"`, `"metal_resident"`, `"resident"`, or `"auto"`.
    pub fn resolve(mode: &str) -> Result<Self> {
        match mode.trim().to_ascii_lowercase().as_str() {
            "ssd" | "ssd_stream" => Ok(Self::SsdStream),
            "metal" | "metal_resident" | "resident" => Ok(Self::MetalResident),
            "auto" => Ok(Self::SsdStream),
            other => bail!(
                "Unsupported embed mode '{other}'; expected 'ssd', 'ssd_stream', 'metal', 'metal_resident', or 'auto'"
            ),
        }
    }
}

struct SsdFd {
    fd: libc::c_int,
}

impl Drop for SsdFd {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

enum EmbedBacking {
    SsdStream {
        fd: SsdFd,
        /// Absolute byte offset in `.pupbin` of `embed.q` (Q8) or `embed.ql` (Q6_0).
        q_or_ql_file_off: u64,
        /// Absolute byte offset in `.pupbin` of `embed.qh` (Q6_0 only; `0` for Q8).
        qh_file_off: u64,
        /// Absolute byte offset in `.pupbin` of `embed.s`.
        s_file_off: u64,
    },
    MetalResident {
        buf: MtlBuffer,
        /// Byte offset inside `buf` of `embed.q` (Q8) or `embed.ql` (Q6_0).
        q_or_ql_off: usize,
        /// Byte offset inside `buf` of `embed.qh` (Q6_0 only; `0` for Q8).
        qh_off: usize,
        /// Byte offset inside `buf` of `embed.s`.
        s_off: usize,
        /// Total embedding tensor bytes (for memory reporting).
        byte_len: usize,
    },
}

/// Token embedding table supporting both uncached SSD streaming and resident Metal buffers,
/// for both Q8 (`embed_bits == 8`) and Q6_0 (`embed_bits == 6`) layouts.
pub struct EmbedTable {
    pub mode: EmbedMode,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub embed_bits: u8,
    backing: EmbedBacking,
}

impl EmbedTable {
    /// Open `EmbedTable` from a `.pupbin` file in the requested `EmbedMode`.
    pub fn open(
        pupbin: &PupBinFile,
        shared_buf: &MtlBuffer,
        mode: EmbedMode,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        match mode {
            EmbedMode::SsdStream => Self::open_ssd(pupbin),
            EmbedMode::MetalResident => Self::open_metal(pupbin, shared_buf, device),
        }
    }

    /// Open `EmbedTable` in `EmbedMode::SsdStream` using an `F_NOCACHE` + `F_RDAHEAD=0` fd
    /// directly on `pupbin.path()`. Works with both `.pupbin` v1 (`embed_size == 0`) and v2
    /// (`embed_size > 0`), and both `embed_bits == 8` and `embed_bits == 6`.
    pub fn open_ssd(pupbin: &PupBinFile) -> Result<Self> {
        let m = &pupbin.manifest;
        let section_base = if m.embed_size > 0 {
            m.embed_offset
        } else {
            m.shared_section_offset
        };
        let (q_or_ql_rel, qh_rel, s_rel) = Self::resolve_offsets(pupbin)?;
        Self::open_ssd_from_parts(
            pupbin.path(),
            m.vocab_size,
            m.hidden_size,
            m.embed_bits,
            section_base + q_or_ql_rel as u64,
            if m.embed_bits == 6 {
                section_base + qh_rel as u64
            } else {
                0
            },
            section_base + s_rel as u64,
        )
    }

    /// Low-level constructor opening `path` directly with `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD=0`.
    pub fn open_ssd_from_parts(
        path: &Path,
        vocab_size: usize,
        hidden_size: usize,
        embed_bits: u8,
        q_or_ql_file_off: u64,
        qh_file_off: u64,
        s_file_off: u64,
    ) -> Result<Self> {
        if !matches!(embed_bits, 6 | 8) {
            bail!("Unsupported embed_bits={embed_bits} (expected 6 or 8)");
        }
        if hidden_size == 0 || !hidden_size.is_multiple_of(128) {
            bail!("EmbedTable requires hidden_size % 128 == 0, got {hidden_size}");
        }
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("Invalid embed path '{}'", path.display()))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            bail!(
                "Failed to open '{}' for F_NOCACHE embed streaming: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
        #[cfg(target_os = "macos")]
        unsafe {
            let _ = libc::fcntl(fd, F_NOCACHE, 1);
            let _ = libc::fcntl(fd, F_RDAHEAD, 0);
        }
        Ok(Self {
            mode: EmbedMode::SsdStream,
            vocab_size,
            hidden_size,
            embed_bits,
            backing: EmbedBacking::SsdStream {
                fd: SsdFd { fd },
                q_or_ql_file_off,
                qh_file_off,
                s_file_off,
            },
        })
    }

    /// Open `EmbedTable` in `EmbedMode::MetalResident`: maps the separate v2 `embed` section
    /// zero-copy when `embed_size > 0`, or reuses `shared_buf` with offsets for v1 files.
    pub fn open_metal(
        pupbin: &PupBinFile,
        shared_buf: &MtlBuffer,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        let m = &pupbin.manifest;
        if !matches!(m.embed_bits, 6 | 8) {
            bail!("Unsupported embed_bits={} (expected 6 or 8)", m.embed_bits);
        }
        if m.hidden_size == 0 || !m.hidden_size.is_multiple_of(128) {
            bail!("EmbedTable requires hidden_size % 128 == 0, got {}", m.hidden_size);
        }
        let (q_or_ql_off, qh_off, s_off) = Self::resolve_offsets(pupbin)?;
        let (buf, byte_len) = if m.embed_size > 0 {
            let eb = pupbin
                .embed_metal_buf(device)?
                .ok_or_else(|| anyhow!("embed_size > 0 but embed_metal_buf returned None"))?;
            let len = eb.len();
            (eb, len)
        } else {
            let mut total = pupbin.tensor("embed.s")?.bytes as usize;
            if m.embed_bits == 6 {
                total += pupbin.tensor("embed.ql")?.bytes as usize;
                total += pupbin.tensor("embed.qh")?.bytes as usize;
            } else {
                total += pupbin.tensor("embed.q")?.bytes as usize;
            }
            (shared_buf.clone(), total)
        };
        Ok(Self {
            mode: EmbedMode::MetalResident,
            vocab_size: m.vocab_size,
            hidden_size: m.hidden_size,
            embed_bits: m.embed_bits,
            backing: EmbedBacking::MetalResident {
                buf,
                q_or_ql_off,
                qh_off,
                s_off,
                byte_len,
            },
        })
    }

    fn resolve_offsets(pupbin: &PupBinFile) -> Result<(usize, usize, usize)> {
        let bits = pupbin.manifest.embed_bits;
        let s_off = pupbin.tensor("embed.s")?.offset as usize;
        if bits == 6 {
            let ql_off = pupbin.tensor("embed.ql")?.offset as usize;
            let qh_off = pupbin.tensor("embed.qh")?.offset as usize;
            Ok((ql_off, qh_off, s_off))
        } else if bits == 8 {
            let q_off = pupbin.tensor("embed.q")?.offset as usize;
            Ok((q_off, 0, s_off))
        } else {
            bail!("Unsupported embed_bits={bits} (expected 6 or 8)");
        }
    }

    /// Underlying `MtlBuffer` when in `EmbedMode::MetalResident` (`None` in `SsdStream` mode).
    pub fn metal_buf(&self) -> Option<&MtlBuffer> {
        match &self.backing {
            EmbedBacking::MetalResident { buf, .. } => Some(buf),
            EmbedBacking::SsdStream { .. } => None,
        }
    }

    /// Byte offset inside `metal_buf()` for `embed.q` (Q8) or `embed.ql` (Q6_0).
    pub fn q_or_ql_offset(&self) -> usize {
        match &self.backing {
            EmbedBacking::MetalResident { q_or_ql_off, .. } => *q_or_ql_off,
            EmbedBacking::SsdStream { .. } => 0,
        }
    }

    /// Byte offset inside `metal_buf()` for `embed.qh` (Q6_0 only).
    pub fn qh_offset(&self) -> usize {
        match &self.backing {
            EmbedBacking::MetalResident { qh_off, .. } => *qh_off,
            EmbedBacking::SsdStream { .. } => 0,
        }
    }

    /// Byte offset inside `metal_buf()` for `embed.s`.
    pub fn s_offset(&self) -> usize {
        match &self.backing {
            EmbedBacking::MetalResident { s_off, .. } => *s_off,
            EmbedBacking::SsdStream { .. } => 0,
        }
    }

    /// Unified memory bytes resident for embeddings (`0` in `SsdStream` mode).
    pub fn resident_bytes(&self) -> usize {
        match &self.backing {
            EmbedBacking::MetalResident { byte_len, .. } => *byte_len,
            EmbedBacking::SsdStream { .. } => 0,
        }
    }

    /// Gather embeddings for `tokens` into `[T, 4 * hidden_size]` (`[T, 8192]` for H=2048) BF16,
    /// writing 4 identical streams `[t, s=0..4, c=0..hidden_size]` directly into `out_bf16`
    /// (e.g. `state.scratch.h_4stream`).
    pub fn gather_tile4_bf16(&self, tokens: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        let stride = self.hidden_size * 4;
        let needed = tokens.len() * stride;
        if out_bf16.len() < needed {
            bail!(
                "gather_tile4_bf16 out_bf16 too small: len {} < required {needed}",
                out_bf16.len()
            );
        }
        if tokens.is_empty() {
            return Ok(());
        }
        self.gather_impl(tokens, &mut out_bf16[..needed], true)
    }

    /// Gather embeddings for `tokens` into `[T, hidden_size]` (`[T, 2048]` for H=2048) BF16
    /// directly into `out_bf16` (e.g. DFlash2 `ring.hidden`).
    pub fn gather_1stream_bf16(&self, tokens: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        let needed = tokens.len() * self.hidden_size;
        if out_bf16.len() < needed {
            bail!(
                "gather_1stream_bf16 out_bf16 too small: len {} < required {needed}",
                out_bf16.len()
            );
        }
        if tokens.is_empty() {
            return Ok(());
        }
        self.gather_impl(tokens, &mut out_bf16[..needed], false)
    }

    fn gather_impl(&self, tokens: &[u32], out_bf16: &mut [u16], tile4: bool) -> Result<()> {
        let d = self.hidden_size;
        let n_groups = d / 128;
        let vocab = self.vocab_size;
        let bits = self.embed_bits;
        let out_stride = if tile4 { d * 4 } else { d };

        match &self.backing {
            EmbedBacking::SsdStream {
                fd,
                q_or_ql_file_off,
                qh_file_off,
                s_file_off,
            } => {
                let raw_fd = fd.fd;
                let q_base = *q_or_ql_file_off;
                let qh_base = *qh_file_off;
                let s_base = *s_file_off;

                let read_and_decode = |safe_tok: usize, dst_1stream: &mut [u16]| -> Result<()> {
                    if bits == 8 {
                        let mut q_stack = [0u8; 2048];
                        let mut q_heap;
                        let q_buf: &mut [u8] = if d <= q_stack.len() {
                            &mut q_stack[..d]
                        } else {
                            q_heap = vec![0u8; d];
                            &mut q_heap
                        };
                        let mut s_stack = [0u8; 64];
                        let mut s_heap;
                        let s_len = n_groups * 2;
                        let s_buf: &mut [u8] = if s_len <= s_stack.len() {
                            &mut s_stack[..s_len]
                        } else {
                            s_heap = vec![0u8; s_len];
                            &mut s_heap
                        };
                        pread_exact(
                            raw_fd,
                            q_buf,
                            (q_base + (safe_tok as u64) * (d as u64)) as libc::off_t,
                        )?;
                        pread_exact(
                            raw_fd,
                            s_buf,
                            (s_base + (safe_tok as u64) * (s_len as u64)) as libc::off_t,
                        )?;
                        decode_q8_row_bf16(q_buf, s_buf, d, dst_1stream);
                    } else {
                        let ql_len = d / 2;
                        let qh_len = d / 4;
                        let s_len = n_groups * 2;
                        let mut ql_stack = [0u8; 1024];
                        let mut ql_heap;
                        let ql_buf: &mut [u8] = if ql_len <= ql_stack.len() {
                            &mut ql_stack[..ql_len]
                        } else {
                            ql_heap = vec![0u8; ql_len];
                            &mut ql_heap
                        };
                        let mut qh_stack = [0u8; 512];
                        let mut qh_heap;
                        let qh_buf: &mut [u8] = if qh_len <= qh_stack.len() {
                            &mut qh_stack[..qh_len]
                        } else {
                            qh_heap = vec![0u8; qh_len];
                            &mut qh_heap
                        };
                        let mut s_stack = [0u8; 64];
                        let mut s_heap;
                        let s_buf: &mut [u8] = if s_len <= s_stack.len() {
                            &mut s_stack[..s_len]
                        } else {
                            s_heap = vec![0u8; s_len];
                            &mut s_heap
                        };
                        pread_exact(
                            raw_fd,
                            ql_buf,
                            (q_base + (safe_tok as u64) * (ql_len as u64)) as libc::off_t,
                        )?;
                        pread_exact(
                            raw_fd,
                            qh_buf,
                            (qh_base + (safe_tok as u64) * (qh_len as u64)) as libc::off_t,
                        )?;
                        pread_exact(
                            raw_fd,
                            s_buf,
                            (s_base + (safe_tok as u64) * (s_len as u64)) as libc::off_t,
                        )?;
                        decode_q6_row_bf16(ql_buf, qh_buf, s_buf, d, dst_1stream);
                    }
                    Ok(())
                };

                if tokens.len() >= 16 {
                    // Deduplicate + sort by token ID for NVMe locality and parallel rayon pread.
                    let mut uniq: Vec<usize> = tokens
                        .iter()
                        .map(|&tok| {
                            let idx = tok as usize;
                            if idx < vocab { idx } else { 0 }
                        })
                        .collect();
                    uniq.sort_unstable();
                    uniq.dedup();

                    let mut uniq_decoded = vec![0u16; uniq.len() * d];
                    uniq_decoded
                        .par_chunks_exact_mut(d)
                        .zip(uniq.par_iter())
                        .try_for_each(|(dst, &safe_tok)| read_and_decode(safe_tok, dst))?;

                    out_bf16
                        .par_chunks_exact_mut(out_stride)
                        .zip(tokens.par_iter())
                        .for_each(|(dst_row, &tok)| {
                            let safe_tok = if (tok as usize) < vocab {
                                tok as usize
                            } else {
                                0
                            };
                            let u_pos = uniq
                                .binary_search(&safe_tok)
                                .expect("deduped token missing");
                            let src = &uniq_decoded[u_pos * d..(u_pos + 1) * d];
                            if tile4 {
                                dst_row[0..d].copy_from_slice(src);
                                dst_row[d..2 * d].copy_from_slice(src);
                                dst_row[2 * d..3 * d].copy_from_slice(src);
                                dst_row[3 * d..4 * d].copy_from_slice(src);
                            } else {
                                dst_row.copy_from_slice(src);
                            }
                        });
                } else {
                    // Single-thread fast path for decode (T=1) and DFlash2 verify (T<=8).
                    for (t, &tok) in tokens.iter().enumerate() {
                        let safe_tok = if (tok as usize) < vocab {
                            tok as usize
                        } else {
                            0
                        };
                        let row = &mut out_bf16[t * out_stride..(t + 1) * out_stride];
                        read_and_decode(safe_tok, &mut row[..d])?;
                        if tile4 {
                            row.copy_within(0..d, d);
                            row.copy_within(0..d, 2 * d);
                            row.copy_within(0..d, 3 * d);
                        }
                    }
                }
            }
            EmbedBacking::MetalResident {
                buf,
                q_or_ql_off,
                qh_off,
                s_off,
                ..
            } => {
                let raw = buf.as_slice::<u8>(buf.len());
                let q_base = *q_or_ql_off;
                let qh_base = *qh_off;
                let s_base = *s_off;
                let s_len = n_groups * 2;

                let decode_mem = |tok: u32, dst_row: &mut [u16]| {
                    let safe_tok = if (tok as usize) < vocab {
                        tok as usize
                    } else {
                        0
                    };
                    let s_off_row = s_base + safe_tok * s_len;
                    let s_slice = &raw[s_off_row..s_off_row + s_len];
                    if bits == 8 {
                        let q_off_row = q_base + safe_tok * d;
                        let q_slice = &raw[q_off_row..q_off_row + d];
                        decode_q8_row_bf16(q_slice, s_slice, d, &mut dst_row[..d]);
                    } else {
                        let ql_len = d / 2;
                        let qh_len = d / 4;
                        let ql_off_row = q_base + safe_tok * ql_len;
                        let qh_off_row = qh_base + safe_tok * qh_len;
                        let ql_slice = &raw[ql_off_row..ql_off_row + ql_len];
                        let qh_slice = &raw[qh_off_row..qh_off_row + qh_len];
                        decode_q6_row_bf16(ql_slice, qh_slice, s_slice, d, &mut dst_row[..d]);
                    }
                    if tile4 {
                        dst_row.copy_within(0..d, d);
                        dst_row.copy_within(0..d, 2 * d);
                        dst_row.copy_within(0..d, 3 * d);
                    }
                };

                if tokens.len() >= 16 {
                    out_bf16
                        .par_chunks_exact_mut(out_stride)
                        .zip(tokens.par_iter())
                        .for_each(|(dst_row, &tok)| decode_mem(tok, dst_row));
                } else {
                    for (t, &tok) in tokens.iter().enumerate() {
                        decode_mem(tok, &mut out_bf16[t * out_stride..(t + 1) * out_stride]);
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn decode_q8_row_bf16(q_row: &[u8], s_row: &[u8], hidden_size: usize, dst: &mut [u16]) {
    let n_groups = hidden_size / 128;
    for g in 0..n_groups {
        let sc = f16::from_le_bytes([s_row[2 * g], s_row[2 * g + 1]]).to_f32();
        let qg = &q_row[g * 128..(g + 1) * 128];
        let dg = &mut dst[g * 128..(g + 1) * 128];
        for k in 0..128 {
            let val = ((qg[k] as i32 - 127) as f32) * sc;
            dg[k] = f32_to_bf16_rne(val);
        }
    }
}

#[inline]
fn decode_q6_row_bf16(
    ql_row: &[u8],
    qh_row: &[u8],
    s_row: &[u8],
    hidden_size: usize,
    dst: &mut [u16],
) {
    let n_groups = hidden_size / 128;
    for g in 0..n_groups {
        let sc = f16::from_le_bytes([s_row[2 * g], s_row[2 * g + 1]]).to_f32();
        let qlg = &ql_row[g * 64..(g + 1) * 64];
        let qhg = &qh_row[g * 32..(g + 1) * 32];
        let dg = &mut dst[g * 128..(g + 1) * 128];
        for k in 0..128 {
            let lo4 = (qlg[k >> 1] >> ((k & 1) * 4)) & 0xF;
            let hi2 = (qhg[k >> 2] >> ((k & 3) * 2)) & 0x3;
            let q6 = (((hi2 << 4) | lo4) as i32) - 32;
            dg[k] = f32_to_bf16_rne((q6 as f32) * sc);
        }
    }
}

#[inline]
fn pread_chunk_len(remaining: usize) -> usize {
    remaining.min(MAX_PREAD_CHUNK_BYTES)
}

fn pread_exact(fd: libc::c_int, mut buf: &mut [u8], mut offset: libc::off_t) -> Result<()> {
    while !buf.is_empty() {
        let to_read = pread_chunk_len(buf.len());
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                to_read,
                offset,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pread failed on embed fd {fd} at offset {offset}: {err}");
        }
        if n == 0 {
            bail!("Unexpected EOF on embed pread fd {fd} at offset {offset}");
        }
        let nu = n as usize;
        buf = &mut buf[nu..];
        offset += n as libc::off_t;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{bf16_to_f32, quantize_f32_to_q6_g128};
    use std::io::Write;

    #[test]
    fn ssd_stream_q8_tile4_and_1stream_match_reference() {
        let vocab = 32usize;
        let hidden = 256usize;
        let n_groups = hidden / 128;
        let mut q_bytes = vec![0u8; vocab * hidden];
        let mut s_bytes = vec![0u8; vocab * n_groups * 2];
        for v in 0..vocab {
            for g in 0..n_groups {
                let sc = f16::from_f32(0.01 * ((v + 1) as f32) + 0.002 * (g as f32));
                let sb = sc.to_le_bytes();
                s_bytes[(v * n_groups + g) * 2] = sb[0];
                s_bytes[(v * n_groups + g) * 2 + 1] = sb[1];
                for k in 0..128 {
                    q_bytes[v * hidden + g * 128 + k] = ((v * 7 + g * 19 + k * 3) % 255) as u8;
                }
            }
        }

        let tmp_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bench_tmp");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let tmp = tmp_dir.join(format!("pups_embed_q8_test_{}.bin", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&q_bytes).unwrap();
            f.write_all(&s_bytes).unwrap();
            f.flush().unwrap();
        }

        let tbl = EmbedTable::open_ssd_from_parts(
            &tmp,
            vocab,
            hidden,
            8,
            0,
            0,
            q_bytes.len() as u64,
        )
        .unwrap();

        // Test < 16 tokens (single-thread path) and >= 16 tokens (rayon dedup path) + out-of-vocab clamp.
        let toks_small = [3u32, 0, 999, 17];
        let mut out_tile4 = vec![0u16; toks_small.len() * hidden * 4];
        tbl.gather_tile4_bf16(&toks_small, &mut out_tile4).unwrap();

        for (t, &tok) in toks_small.iter().enumerate() {
            let safe = if (tok as usize) < vocab { tok as usize } else { 0 };
            for s in 0..4 {
                for c in 0..hidden {
                    let g = c / 128;
                    let sc = f16::from_le_bytes([
                        s_bytes[(safe * n_groups + g) * 2],
                        s_bytes[(safe * n_groups + g) * 2 + 1],
                    ])
                    .to_f32();
                    let expected = f32_to_bf16_rne(
                        ((q_bytes[safe * hidden + c] as i32 - 127) as f32) * sc,
                    );
                    assert_eq!(out_tile4[t * hidden * 4 + s * hidden + c], expected);
                }
            }
        }

        let toks_large: Vec<u32> = (0..24).map(|i| (i * 5) % 32).collect();
        let mut out_1s = vec![0u16; toks_large.len() * hidden];
        tbl.gather_1stream_bf16(&toks_large, &mut out_1s).unwrap();
        for (t, &tok) in toks_large.iter().enumerate() {
            let safe = tok as usize;
            for c in 0..hidden {
                let g = c / 128;
                let sc = f16::from_le_bytes([
                    s_bytes[(safe * n_groups + g) * 2],
                    s_bytes[(safe * n_groups + g) * 2 + 1],
                ])
                .to_f32();
                let expected = f32_to_bf16_rne(
                    ((q_bytes[safe * hidden + c] as i32 - 127) as f32) * sc,
                );
                assert_eq!(out_1s[t * hidden + c], expected);
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn ssd_stream_q6_tile4_and_1stream_match_reference() {
        let vocab = 24usize;
        let hidden = 256usize;
        let mut weights = vec![0.0f32; vocab * hidden];
        for v in 0..vocab {
            for c in 0..hidden {
                weights[v * hidden + c] = (((v * 41 + c * 11) as f32) * 0.17).sin() * 0.6;
            }
        }
        let (ql, qh, s) = quantize_f32_to_q6_g128(&weights, vocab, hidden).unwrap();

        let tmp_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bench_tmp");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let tmp = tmp_dir.join(format!("pups_embed_q6_test_{}.bin", std::process::id()));
        let qh_off = ql.len() as u64;
        let s_off = qh_off + qh.len() as u64;
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&ql).unwrap();
            f.write_all(&qh).unwrap();
            f.write_all(&s).unwrap();
            f.flush().unwrap();
        }

        let tbl = EmbedTable::open_ssd_from_parts(
            &tmp, vocab, hidden, 6, 0, qh_off, s_off,
        )
        .unwrap();

        let toks: Vec<u32> = (0..20).map(|i| (i * 3) % (vocab as u32)).collect();
        let mut out_tile4 = vec![0u16; toks.len() * hidden * 4];
        tbl.gather_tile4_bf16(&toks, &mut out_tile4).unwrap();

        let mut out_1s = vec![0u16; toks.len() * hidden];
        tbl.gather_1stream_bf16(&toks, &mut out_1s).unwrap();

        for (t, &tok) in toks.iter().enumerate() {
            let safe = tok as usize;
            for c in 0..hidden {
                let got_1s = out_1s[t * hidden + c];
                for st in 0..4 {
                    assert_eq!(out_tile4[t * hidden * 4 + st * hidden + c], got_1s);
                }
                let err = (bf16_to_f32(got_1s) - weights[safe * hidden + c]).abs();
                assert!(err < 0.02, "Q6 embed decode error {err} too large");
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn pread_chunk_len_caps_at_1gib() {
        let gib = 1024 * 1024 * 1024usize;
        assert_eq!(pread_chunk_len(0), 0);
        assert_eq!(pread_chunk_len(2048), 2048);
        assert_eq!(pread_chunk_len(gib), gib);
        assert_eq!(pread_chunk_len(gib + 64), gib);
        assert_eq!(pread_chunk_len(4 * gib), gib);
    }
}
