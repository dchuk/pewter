//! Zero-copy GGUF v2/v3 reader, `F_NOCACHE` row/layer SSD streamer, exact `Q4_K`
//! CPU row dequantizer, and Muse Glimmer 1.5 tokenizer + Jinja2 chat-template helper.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CString, c_void};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use memmap2::{Mmap, MmapOptions};
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value, context};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use rayon::prelude::*;
use serde_json::Value as JsonValue;
use tokenizers::Tokenizer;

use crate::metal::MtlBuffer;
use crate::pack::{bf16_to_f32, f32_to_bf16_rne};

#[cfg(target_os = "macos")]
const F_NOCACHE: libc::c_int = 48;
#[cfg(target_os = "macos")]
const F_RDAHEAD: libc::c_int = 45;

/// GGUF file magic bytes (`"GGUF"`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Default GGUF tensor data alignment in bytes when `general.alignment` is absent.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Array length threshold above which GGUF metadata arrays (such as `tokenizer.ggml.tokens`
/// and `tokenizer.ggml.merges`) are skipped via fast seek instead of materialized.
pub const GGUF_SKIP_ARRAY_THRESHOLD: u64 = 256;

/// Number of weights per GGML K-quant superblock (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`).
pub const QK_K: usize = 256;

/// Serialized byte size of one `Q4_K` superblock (`d: f16`, `dmin: f16`, `scales[12]`, `qs[128]`).
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Default Muse Glimmer 1.5 special token IDs.
pub const DEFAULT_GLIMMER_BOS_ID: u32 = 200_000;
pub const DEFAULT_GLIMMER_EOS_ID: u32 = 200_001;
pub const DEFAULT_GLIMMER_EOM_ID: u32 = 200_007;
pub const DEFAULT_GLIMMER_EOT_ID: u32 = 200_008;
pub const DEFAULT_GLIMMER_MASK_ID: u32 = 201_818;

const PREAD_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const PREAD_LARGE_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Apple Silicon VM page size (`16 KiB`) used for page-aligned `F_NOCACHE` staging reads
/// (`jundot/omlx` `2029f5ed`, `DeeStiz/quench` `241ad13d`).
pub const ALIGNED_NOCACHE_PAGE_BYTES: usize = 16_384;

/// Maximum per-call chunk size (`4 MiB`, exact multiple of 16 KiB) read through the thread-local
/// 16 KiB-aligned staging buffer so large spans never pin unbounded per-thread host memory.
const ALIGNED_NOCACHE_STAGE_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Maximum thread-local 16 KiB staging buffer capacity retained across calls (`8 MiB`).
const MAX_POOLED_ALIGNED_16K_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn parse_aligned_nocache_env(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Whether 16 KiB page-aligned `F_NOCACHE` host-staging reads are enabled for per-expert /
/// tensor `pread` streaming (`PEWTER_ALIGNED_NOCACHE`, opt-in default `false` on Apple7 M1 Pro
/// after `-3.54%` decode / `-7.40%` prefill A/B from extra host->Metal `memcpy`; set `=1` on
/// 8–16 GB Macs fighting OS buffer-cache bloat). Note: `.pupcp` disk checkpoint restore keeps
/// `AlignedNoCacheReader` default-ON in `src/checkpoint.rs`.
pub fn aligned_nocache_enabled() -> bool {
    std::env::var("PEWTER_ALIGNED_NOCACHE")
        .ok()
        .map(|v| parse_aligned_nocache_env(&v))
        .unwrap_or(false)
}

/// Reusable 16 KiB page-aligned host staging buffer for `F_NOCACHE` `pread`.
struct Aligned16kBuf {
    ptr: *mut u8,
    cap: usize,
    layout: Layout,
}

impl Aligned16kBuf {
    fn new(min_len: usize) -> std::io::Result<Self> {
        let aligned_cap = min_len
            .max(ALIGNED_NOCACHE_PAGE_BYTES)
            .checked_add(ALIGNED_NOCACHE_PAGE_BYTES - 1)
            .map(|v| v & !(ALIGNED_NOCACHE_PAGE_BYTES - 1))
            .ok_or_else(|| std::io::Error::other("16 KiB staging buffer size overflow"))?;
        let layout = Layout::from_size_align(aligned_cap, ALIGNED_NOCACHE_PAGE_BYTES)
            .map_err(|e| std::io::Error::other(format!("invalid 16 KiB layout: {e}")))?;
        // SAFETY: `aligned_cap >= 16384 > 0` and alignment is a power of two.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(std::io::Error::other(format!(
                "failed to allocate {aligned_cap}-byte 16 KiB-aligned staging buffer"
            )));
        }
        Ok(Self {
            ptr,
            cap: aligned_cap,
            layout,
        })
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.cap);
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.cap` bytes; caller reads into
        // `..read_total` before inspecting those bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for Aligned16kBuf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `Aligned16kBuf::new`.
        unsafe {
            dealloc(self.ptr, self.layout);
        }
    }
}

thread_local! {
    static ALIGNED_16K_STAGE: RefCell<Option<Aligned16kBuf>> = const { RefCell::new(None) };
}

fn with_aligned_16k_stage<R>(
    min_len: usize,
    f: impl FnOnce(&mut Aligned16kBuf) -> std::io::Result<R>,
) -> std::io::Result<R> {
    let mut buf = ALIGNED_16K_STAGE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(existing) = slot.take() {
            if existing.cap >= min_len {
                return Ok(existing);
            }
        }
        Aligned16kBuf::new(min_len)
    })?;
    let res = f(&mut buf);
    if buf.cap <= MAX_POOLED_ALIGNED_16K_BYTES {
        ALIGNED_16K_STAGE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let keep_new = slot.as_ref().is_none_or(|cur| buf.cap >= cur.cap);
            if keep_new {
                *slot = Some(buf);
            }
        });
    }
    res
}

/// Read exact bytes `[offset .. offset + dst.len())` from `fd` using a reusable thread-local
/// 16 KiB-aligned host staging buffer (`jundot/omlx` `2029f5ed`, `DeeStiz/quench` `241ad13d`).
///
/// Rounds `start` down and `end` up to `16,384`-byte Apple Silicon VM page boundaries so XNU
/// `F_NOCACHE` never falls back to page-cache allocation on unaligned `> 1 MiB` reads and never
/// issues direct `pread` syscalls into `StorageModeShared` Metal memory.
pub fn pread_aligned_nocache(
    fd: libc::c_int,
    offset: u64,
    dst: &mut [u8],
) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    const PAGE: usize = ALIGNED_NOCACHE_PAGE_BYTES;
    const PAGE_MASK_U64: u64 = (PAGE as u64) - 1;
    const STAGE_CHUNK: usize = ALIGNED_NOCACHE_STAGE_CHUNK_BYTES;

    let mut cur_off = offset;
    let mut rem = dst;

    while !rem.is_empty() {
        let skip = (cur_off & PAGE_MASK_U64) as usize;
        let max_take = STAGE_CHUNK - skip;
        let take = rem.len().min(max_take);
        let aligned_start = cur_off & !PAGE_MASK_U64;
        let needed_end = skip + take;
        let aligned_len = (needed_end + PAGE - 1) & !(PAGE - 1);

        with_aligned_16k_stage(aligned_len, |stage| {
            let stage_buf = stage.as_mut_slice(aligned_len);
            let mut read_total = 0usize;
            while read_total < aligned_len {
                let n = unsafe {
                    libc::pread(
                        fd,
                        stage_buf.as_mut_ptr().add(read_total) as *mut libc::c_void,
                        aligned_len - read_total,
                        (aligned_start + read_total as u64) as libc::off_t,
                    )
                };
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err);
                }
                if n == 0 {
                    if read_total >= needed_end {
                        break;
                    }
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "unexpected EOF on aligned pread fd={fd} at offset {}",
                            aligned_start + read_total as u64
                        ),
                    ));
                }
                read_total += n as usize;
            }
            rem[..take].copy_from_slice(&stage_buf[skip..needed_end]);
            Ok(())
        })?;

        cur_off = cur_off
            .checked_add(take as u64)
            .ok_or_else(|| std::io::Error::other("pread_aligned_nocache offset overflow"))?;
        rem = &mut rem[take..];
    }

    Ok(())
}

/// Compute the page-aligned `(aligned_addr, aligned_len)` covering `[addr .. addr + len)` for a
/// power-of-two `page_size` (16 KiB on Apple Silicon).
#[inline]
pub fn page_align_range(addr: usize, len: usize, page_size: usize) -> Option<(usize, usize)> {
    if addr == 0 || len == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let mask = page_size - 1;
    let aligned_start = addr & !mask;
    let end = addr.checked_add(len)?;
    let aligned_end = end.checked_add(mask)? & !mask;
    Some((aligned_start, aligned_end - aligned_start))
}

/// Evict clean `MAP_SHARED` file-backed pages covering `[ptr .. ptr + len)` from the OS page
/// cache via `msync(aligned, aligned_len, MS_SYNC | MS_INVALIDATE)` (`Niko1221/Strata` `1e934fc`).
///
/// Safe to call with any pointer/length: returns `false` on null/zero-length/overflow or if the
/// kernel rejects the range; returns `true` when `msync` succeeds.
pub fn evict_mapped_slice_pages(ptr: *mut c_void, len: usize) -> bool {
    #[cfg(unix)]
    {
        if ptr.is_null() || len == 0 {
            return false;
        }
        let page_size = os_page_size();
        let Some((aligned_start, aligned_len)) = page_align_range(ptr as usize, len, page_size)
        else {
            return false;
        };
        let rc = unsafe {
            libc::msync(
                aligned_start as *mut c_void,
                aligned_len,
                libc::MS_SYNC | libc::MS_INVALIDATE,
            )
        };
        rc == 0
    }
    #[cfg(not(unix))]
    {
        let _ = (ptr, len);
        false
    }
}

#[inline]
fn os_page_size() -> usize {
    #[cfg(unix)]
    {
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 {
            (sz as usize).max(4096)
        } else {
            4096
        }
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> Result<u64> {
    if align == 0 {
        bail!("Invalid zero alignment");
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| anyhow!("Alignment overflow for {val} (align={align})"))
    }
}

// ============================================================================
// 1. GGUF v2/v3 Types & Parser
// ============================================================================

/// GGML tensor quantization / numeric data types supported by GGUF v2/v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    Q2_0 = 42,
    PhaseQ3 = 44,
}

impl GgmlType {
    /// Convert a raw GGUF `ggml_type` `u32` tag into [`GgmlType`].
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            42 => Ok(Self::Q2_0),
            44 => Ok(Self::PhaseQ3),
            other => bail!("Unsupported GGML tensor type ID {other}"),
        }
    }

    /// Canonical GGML type name string.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::Q2_0 => "Q2_0",
            Self::PhaseQ3 => "PHASE_Q3",
        }
    }

    /// Number of scalar elements encoded per block (`1`, `32`, `64`, or `256`).
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_0 | Self::PhaseQ3 => 64,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS
            | Self::IQ1_M => 256,
        }
    }

    /// Alias for [`Self::block_elems`] (GGML `blck_size`).
    #[inline]
    pub const fn block_size(self) -> usize {
        self.block_elems()
    }

    /// Serialized byte size of one block of [`Self::block_elems`] elements.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::IQ4_NL | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::PhaseQ3 => 26,
            Self::Q8_0 => 34,
            Self::IQ1_S => 50,
            Self::IQ1_M => 56,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ2_S => 82,
            Self::Q2_K => 84,
            Self::IQ3_XXS => 98,
            Self::Q3_K | Self::IQ3_S => 110,
            Self::IQ4_XS => 136,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    /// Alias for [`Self::block_bytes`] (GGML `type_size`).
    #[inline]
    pub const fn type_size(self) -> usize {
        self.block_bytes()
    }

    /// Returns `true` if [`dequant_row_f32`] / [`dequant_row_bf16`] support this type.
    #[inline]
    pub const fn supports_row_dequant(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::Q8_0
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::IQ4_NL
                | Self::IQ4_XS
                | Self::IQ3_S
                | Self::IQ3_XXS
                | Self::IQ2_S
                | Self::IQ2_XS
                | Self::IQ2_XXS
                | Self::IQ1_S
                | Self::IQ1_M
                | Self::Q2_0
                | Self::PhaseQ3
        )
    }

    /// Returns `true` if native Metal GEMV/GEMM kernels support this weight quantization type.
    #[inline]
    pub const fn is_glimmer_quant(self) -> bool {
        matches!(
            self,
            Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::IQ4_XS
                | Self::IQ3_S
                | Self::IQ3_XXS
                | Self::IQ2_S
                | Self::IQ2_XS
                | Self::IQ2_XXS
                | Self::IQ1_M
                | Self::PhaseQ3
        )
    }

    /// Checked byte length of one contiguous row of `n_cols` elements (`dims[0]`).
    pub fn checked_row_bytes(self, n_cols: usize) -> Result<usize> {
        let be = self.block_elems();
        if !n_cols.is_multiple_of(be) {
            bail!(
                "GGML type {self:?} requires n_cols ({n_cols}) to be a multiple of block_elems ({be})"
            );
        }
        (n_cols / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| anyhow!("GGML row_bytes overflow for {self:?} n_cols={n_cols}"))
    }

    /// Byte length of one contiguous row of `n_cols` elements (`dims[0]`).
    #[inline]
    pub fn row_bytes(self, n_cols: usize) -> usize {
        let be = self.block_elems();
        assert!(
            n_cols.is_multiple_of(be),
            "GGML type {self:?} requires n_cols ({n_cols}) % block_elems ({be}) == 0"
        );
        (n_cols / be) * self.block_bytes()
    }

    /// Checked total serialized byte size of a tensor with GGML dimensions `dims` (`dims[0] = n_cols`).
    pub fn checked_tensor_bytes(self, dims: &[u64]) -> Result<u64> {
        if dims.is_empty() {
            return Ok(0);
        }
        let n_cols = usize::try_from(dims[0])
            .map_err(|_| anyhow!("Tensor dim[0]={} overflows usize", dims[0]))?;
        let row_b = self.checked_row_bytes(n_cols)? as u64;
        let n_rows = dims[1..].iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| anyhow!("Tensor row count overflow for dims {dims:?}"))
        })?;
        row_b
            .checked_mul(n_rows)
            .ok_or_else(|| anyhow!("Tensor byte size overflow for dims {dims:?}"))
    }

    /// Total serialized byte size of a tensor with GGML dimensions `dims` (`dims[0] = n_cols`).
    #[inline]
    pub fn tensor_bytes(self, dims: &[u64]) -> u64 {
        if dims.is_empty() {
            return 0;
        }
        let row_b = self.row_bytes(dims[0] as usize) as u64;
        let n_rows: u64 = dims[1..].iter().copied().product();
        row_b * n_rows
    }
}

/// Typed metadata value stored in a GGUF header KV table.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
    /// Large array (`len > 256`, e.g. `tokenizer.ggml.tokens` / `merges`) skipped without allocation.
    SkippedArray {
        elem_type: u32,
        len: u64,
        file_offset: u64,
    },
}

/// Metadata entry for a single tensor in a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Normalized GGML dimensions (`dims[0]` is the innermost contiguous column count;
    /// trailing padded `1`s are stripped while preserving at least 1D).
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Byte offset relative to [`GgufFile::data_start`].
    pub offset: u64,
    /// Serialized byte length of this tensor payload.
    pub n_bytes: u64,
}

impl GgufTensorInfo {
    /// Innermost contiguous row dimension (`dims[0]`).
    #[inline]
    pub fn n_cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }

    /// Product of outer dimensions (`dims[1..]`, or `1` for 1D tensors).
    #[inline]
    pub fn n_rows(&self) -> usize {
        if self.dims.is_empty() {
            0
        } else {
            self.dims[1..].iter().copied().product::<u64>() as usize
        }
    }

    /// Serialized byte stride of one row (`dims[0]` elements).
    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.dtype.row_bytes(self.n_cols())
    }

    /// Total number of scalar elements in the tensor.
    #[inline]
    pub fn n_elems(&self) -> u64 {
        if self.dims.is_empty() {
            0
        } else {
            self.dims.iter().copied().product()
        }
    }
}

/// Page-aligned zero-copy Metal buffer view into a byte range of a GGUF file.
pub struct MappedMetalSlice {
    /// Zero-copy Metal buffer covering the page-aligned `mmap` window.
    ///
    /// Declared BEFORE `_mmap` so Rust drops the `MTLBuffer` before unmapping the backing pages.
    pub buf: MtlBuffer,
    /// Byte offset inside `buf` where the requested `file_offset` starts.
    pub inner_offset: usize,
    /// Requested logical byte length starting at `inner_offset`.
    pub byte_len: usize,
    _mmap: Mmap,
}

impl MappedMetalSlice {
    /// Direct read-only CPU view of the logical `[inner_offset .. inner_offset + byte_len]` slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self._mmap[self.inner_offset..self.inner_offset + self.byte_len]
    }

    /// Evict the clean `MAP_SHARED` file-backed pages underlying this slice via
    /// `msync(aligned, aligned_len, MS_SYNC | MS_INVALIDATE)` after copying/repacking tensors out.
    #[inline]
    pub fn evict_pages(&self) -> bool {
        evict_mapped_slice_pages(self._mmap.as_ptr() as *mut c_void, self._mmap.len())
    }
}

/// Parsed GGUF v2/v3 header index supporting fast KV lookup, zero-copy Metal range mapping,
/// and direct small-tensor reads.
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub data_start: u64,
    pub file_size: u64,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
}

/// Zero-copy slice cursor over a temporary header `Mmap` (with `MADV_SEQUENTIAL`) so
/// opening a 15 GB GGUF with 640k+ skipped tokenizer strings requires zero heap copy.
struct GgufSliceReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GgufSliceReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("GGUF cursor overflow at offset {}", self.pos))?;
        if end > self.data.len() {
            bail!(
                "Unexpected EOF reading {n} bytes at offset {} (file len {})",
                self.pos,
                self.data.len()
            );
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn skip_bytes(&mut self, n: u64) -> Result<()> {
        let n_usize = usize::try_from(n)
            .map_err(|_| anyhow!("GGUF skip length {n} overflows usize"))?;
        let end = self
            .pos
            .checked_add(n_usize)
            .ok_or_else(|| anyhow!("GGUF skip overflow at offset {}", self.pos))?;
        if end > self.data.len() {
            bail!(
                "Unexpected EOF skipping {n} bytes at offset {} (file len {})",
                self.pos,
                self.data.len()
            );
        }
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        let len_usize =
            usize::try_from(len).map_err(|_| anyhow!("GGUF string length {len} overflows usize"))?;
        if len_usize > 64 * 1024 * 1024 {
            bail!("GGUF string length {len_usize} exceeds 64 MiB safety cap");
        }
        let bytes = self.take(len_usize)?;
        std::str::from_utf8(bytes)
            .context("Invalid UTF-8 in GGUF string")
            .map(str::to_owned)
    }

    #[inline]
    fn scalar_byte_size(val_type: u32) -> Option<u64> {
        match val_type {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        }
    }

    fn skip_value(&mut self, val_type: u32) -> Result<()> {
        if let Some(sz) = Self::scalar_byte_size(val_type) {
            return self.skip_bytes(sz);
        }
        match val_type {
            8 => {
                let len = self.read_u64()?;
                self.skip_bytes(len)
            }
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()?;
                self.skip_array_elements(elem_type, len)
            }
            other => bail!("Unsupported GGUF metadata value type {other}"),
        }
    }

    fn skip_string_array(&mut self, len: u64) -> Result<()> {
        let data = self.data;
        let total = data.len();
        let mut cursor = self.pos;
        for _ in 0..len {
            if cursor + 8 > total {
                bail!("Unexpected EOF in skipped GGUF string array at offset {cursor}");
            }
            let s_len = u64::from_le_bytes([
                data[cursor],
                data[cursor + 1],
                data[cursor + 2],
                data[cursor + 3],
                data[cursor + 4],
                data[cursor + 5],
                data[cursor + 6],
                data[cursor + 7],
            ]);
            let after_len = cursor + 8;
            let s_len_usize = usize::try_from(s_len)
                .map_err(|_| anyhow!("GGUF string length {s_len} overflows usize"))?;
            let next = after_len
                .checked_add(s_len_usize)
                .ok_or_else(|| anyhow!("GGUF string array offset overflow"))?;
            if next > total {
                bail!("Unexpected EOF in skipped GGUF string array at offset {cursor}");
            }
            cursor = next;
        }
        self.pos = cursor;
        Ok(())
    }

    fn skip_array_elements(&mut self, elem_type: u32, len: u64) -> Result<()> {
        if let Some(sz) = Self::scalar_byte_size(elem_type) {
            let total = sz
                .checked_mul(len)
                .ok_or_else(|| anyhow!("GGUF skipped array byte size overflow"))?;
            return self.skip_bytes(total);
        }
        match elem_type {
            8 => self.skip_string_array(len),
            9 => {
                for _ in 0..len {
                    self.skip_value(9)?;
                }
                Ok(())
            }
            other => bail!("Unsupported GGUF array element type {other}"),
        }
    }

    fn read_value(&mut self, val_type: u32) -> Result<GgufValue> {
        match val_type {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()?;
                if len > GGUF_SKIP_ARRAY_THRESHOLD {
                    let file_offset = self.pos as u64;
                    self.skip_array_elements(elem_type, len)?;
                    Ok(GgufValue::SkippedArray {
                        elem_type,
                        len,
                        file_offset,
                    })
                } else {
                    let mut elems = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        elems.push(self.read_value(elem_type)?);
                    }
                    Ok(GgufValue::Array(elems))
                }
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => bail!("Unsupported GGUF metadata value type {other}"),
        }
    }
}

/// Strip trailing `1`s from padded 4D GGML tensor dimensions while preserving at least 1D
/// (and preserving 2D matrices when the raw tensor is already 2D).
fn normalize_gguf_dims(mut dims: Vec<u64>) -> Vec<u64> {
    if dims.len() <= 1 {
        return dims;
    }
    while dims.len() > 1 && dims.last() == Some(&1) {
        dims.pop();
    }
    dims
}

impl GgufFile {
    /// Open and parse a GGUF v2/v3 file header without retaining any mmap or loading tensor payloads.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open GGUF file '{}'", path.display()))?;
        let file_size = file
            .metadata()
            .with_context(|| format!("Failed to stat GGUF file '{}'", path.display()))?
            .len();
        if file_size < 24 {
            bail!(
                "GGUF file '{}' is too small ({file_size} bytes)",
                path.display()
            );
        }

        // Temporarily map the file for zero-copy header scanning; dropped immediately when `open` returns.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed to mmap GGUF header '{}'", path.display()))?;
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);
        let mut reader = GgufSliceReader::new(&mmap);

        let magic = reader
            .take(4)
            .with_context(|| format!("Failed to read GGUF magic from '{}'", path.display()))?;
        if magic != GGUF_MAGIC {
            bail!(
                "Invalid GGUF magic {:?} in '{}' (expected {:?})",
                magic,
                path.display(),
                GGUF_MAGIC
            );
        }

        let version = reader.read_u32()?;
        if version != 2 && version != 3 {
            bail!(
                "Unsupported GGUF version {version} in '{}' (supported: 2, 3)",
                path.display()
            );
        }

        let n_tensors = reader.read_u64()?;
        let n_kv = reader.read_u64()?;

        let mut kv = HashMap::with_capacity(n_kv as usize);
        for i in 0..n_kv {
            let key = reader
                .read_string()
                .with_context(|| format!("Failed reading GGUF KV key #{i}"))?;
            let val_type = reader
                .read_u32()
                .with_context(|| format!("Failed reading GGUF KV type for '{key}'"))?;
            let val = reader
                .read_value(val_type)
                .with_context(|| format!("Failed reading GGUF KV value for '{key}'"))?;
            kv.insert(key, val);
        }

        let alignment = match kv.get("general.alignment") {
            Some(GgufValue::U32(a)) if *a > 0 => *a as u64,
            Some(GgufValue::U64(a)) if *a > 0 => *a,
            Some(GgufValue::I32(a)) if *a > 0 => *a as u64,
            Some(GgufValue::I64(a)) if *a > 0 => *a as u64,
            None => GGUF_DEFAULT_ALIGNMENT,
            Some(other) => bail!("Invalid general.alignment value {other:?}"),
        };

        let mut tensors = HashMap::with_capacity(n_tensors as usize);
        let mut tensor_order = Vec::with_capacity(n_tensors as usize);
        for i in 0..n_tensors {
            let name = reader
                .read_string()
                .with_context(|| format!("Failed reading GGUF tensor name #{i}"))?;
            let n_dims = reader.read_u32()?;
            if n_dims == 0 || n_dims > 8 {
                bail!("Invalid n_dims={n_dims} for GGUF tensor '{name}'");
            }
            let mut raw_dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                raw_dims.push(reader.read_u64()?);
            }
            let dims = normalize_gguf_dims(raw_dims);
            let dtype_raw = reader.read_u32()?;
            let dtype = GgmlType::from_u32(dtype_raw)
                .with_context(|| format!("Unsupported dtype {dtype_raw} for tensor '{name}'"))?;
            let offset = reader.read_u64()?;
            let n_bytes = dtype
                .checked_tensor_bytes(&dims)
                .with_context(|| format!("Invalid dimensions {dims:?} for tensor '{name}'"))?;

            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    dtype,
                    offset,
                    n_bytes,
                },
            );
        }

        let data_start = align_up_u64(reader.pos as u64, alignment)?;
        if data_start > file_size {
            bail!(
                "GGUF data_start ({data_start}) exceeds file size ({file_size}) in '{}'",
                path.display()
            );
        }

        for info in tensors.values() {
            let start = data_start
                .checked_add(info.offset)
                .ok_or_else(|| anyhow!("Offset overflow for tensor '{}'", info.name))?;
            let end = start
                .checked_add(info.n_bytes)
                .ok_or_else(|| anyhow!("Size overflow for tensor '{}'", info.name))?;
            if end > file_size {
                bail!(
                    "GGUF tensor '{}' [{start}..{end}] exceeds file size ({file_size})",
                    info.name
                );
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            version,
            alignment,
            data_start,
            file_size,
            kv,
            tensors,
            tensor_order,
        })
    }

    /// Filesystem path of this GGUF file.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Look up a KV entry as `u32` (widening `U8`/`U16` and accepting non-negative `I32`/`U64`).
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.kv.get(key)? {
            GgufValue::U32(v) => Some(*v),
            GgufValue::U16(v) => Some(*v as u32),
            GgufValue::U8(v) => Some(*v as u32),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u32),
            GgufValue::U64(v) => u32::try_from(*v).ok(),
            GgufValue::I64(v) if *v >= 0 => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Look up a KV entry as `u64` (widening smaller unsigned / non-negative integer types).
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.kv.get(key)? {
            GgufValue::U64(v) => Some(*v),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::I64(v) if *v >= 0 => Some(*v as u64),
            GgufValue::I32(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// Look up a KV entry as `f32` (also narrowing `F64` if stored as double).
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.kv.get(key)? {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// Look up a KV entry as `bool`.
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.kv.get(key)? {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Look up a KV entry as `&str`.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key)? {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Look up a KV array entry as `Vec<u32>`.
    pub fn get_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        let GgufValue::Array(items) = self.kv.get(key)? else {
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let v = match item {
                GgufValue::U32(x) => *x,
                GgufValue::U16(x) => *x as u32,
                GgufValue::U8(x) => *x as u32,
                GgufValue::I32(x) if *x >= 0 => *x as u32,
                GgufValue::U64(x) => u32::try_from(*x).ok()?,
                GgufValue::I64(x) if *x >= 0 => u32::try_from(*x).ok()?,
                _ => return None,
            };
            out.push(v);
        }
        Some(out)
    }

    /// Look up a KV array entry as `Vec<bool>`.
    pub fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let GgufValue::Array(items) = self.kv.get(key)? else {
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                GgufValue::Bool(b) => out.push(*b),
                _ => return None,
            }
        }
        Some(out)
    }

    /// Read a string array KV entry (including large `SkippedArray` entries such as
    /// `tokenizer.ggml.tokens` or `tokenizer.ggml.merges`) on demand from the GGUF file.
    pub fn read_string_array(&self, key: &str) -> Result<Vec<String>> {
        match self.kv.get(key) {
            Some(GgufValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        GgufValue::String(s) => out.push(s.clone()),
                        other => bail!("GGUF key '{key}' expected string element, found {other:?}"),
                    }
                }
                Ok(out)
            }
            Some(GgufValue::SkippedArray {
                elem_type,
                len,
                file_offset,
            }) => {
                if *elem_type != 8 {
                    bail!(
                        "GGUF key '{key}' has elem_type={elem_type}, expected 8 (string)"
                    );
                }
                let file = File::open(&self.path).with_context(|| {
                    format!(
                        "Failed to open GGUF '{}' to read string array '{key}'",
                        self.path.display()
                    )
                })?;
                let mmap = unsafe { Mmap::map(&file) }.with_context(|| {
                    format!(
                        "Failed to mmap GGUF '{}' to read string array '{key}'",
                        self.path.display()
                    )
                })?;
                let start = usize::try_from(*file_offset)
                    .map_err(|_| anyhow!("file_offset overflow for '{key}'"))?;
                if start > mmap.len() {
                    bail!("file_offset {start} exceeds file size for '{key}'");
                }
                let mut reader = GgufSliceReader::new(&mmap[start..]);
                let mut out = Vec::with_capacity(*len as usize);
                for _ in 0..*len {
                    out.push(reader.read_string()?);
                }
                Ok(out)
            }
            Some(other) => bail!("GGUF key '{key}' is not a string array: {other:?}"),
            None => bail!("GGUF key '{key}' not found in '{}'", self.path.display()),
        }
    }

    /// Read an `i32` array KV entry (including large `SkippedArray` entries such as
    /// `tokenizer.ggml.token_type`) on demand from the GGUF file.
    pub fn read_i32_array(&self, key: &str) -> Result<Vec<i32>> {
        match self.kv.get(key) {
            Some(GgufValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        GgufValue::I32(v) => out.push(*v),
                        GgufValue::U32(v) => out.push(*v as i32),
                        other => bail!("GGUF key '{key}' expected i32 element, found {other:?}"),
                    }
                }
                Ok(out)
            }
            Some(GgufValue::SkippedArray {
                elem_type,
                len,
                file_offset,
            }) => {
                if *elem_type != 5 && *elem_type != 4 {
                    bail!(
                        "GGUF key '{key}' has elem_type={elem_type}, expected 4/5 (u32/i32)"
                    );
                }
                let file = File::open(&self.path).with_context(|| {
                    format!(
                        "Failed to open GGUF '{}' to read i32 array '{key}'",
                        self.path.display()
                    )
                })?;
                let mmap = unsafe { Mmap::map(&file) }.with_context(|| {
                    format!(
                        "Failed to mmap GGUF '{}' to read i32 array '{key}'",
                        self.path.display()
                    )
                })?;
                let start = usize::try_from(*file_offset)
                    .map_err(|_| anyhow!("file_offset overflow for '{key}'"))?;
                let byte_len = (*len as usize)
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("i32 array byte length overflow for '{key}'"))?;
                let end = start
                    .checked_add(byte_len)
                    .ok_or_else(|| anyhow!("i32 array end offset overflow for '{key}'"))?;
                if end > mmap.len() {
                    bail!("i32 array '{key}' exceeds file size");
                }
                let slice = &mmap[start..end];
                let mut out = Vec::with_capacity(*len as usize);
                for c in slice.chunks_exact(4) {
                    out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            Some(other) => bail!("GGUF key '{key}' is not an i32 array: {other:?}"),
            None => bail!("GGUF key '{key}' not found in '{}'", self.path.display()),
        }
    }

    /// Look up a tensor metadata entry by name.
    pub fn tensor(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{name}' not found in GGUF '{}'", self.path.display()))
    }

    /// True if a tensor with `name` exists in this GGUF file.
    #[inline]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Absolute byte offset in the GGUF file of `tensor`'s payload (`data_start + tensor.offset`).
    #[inline]
    pub fn abs_offset(&self, tensor: &GgufTensorInfo) -> u64 {
        self.data_start + tensor.offset
    }

    // ========================================================================
    // 2. Page-Aligned Zero-Copy Metal Range Mapping & Small Tensor Reads
    // ========================================================================

    /// Zero-copy map `[file_offset .. file_offset + byte_len]` into a Metal buffer.
    ///
    /// Rounds `file_offset` down to the OS virtual-memory page boundary (a multiple of 4096 bytes;
    /// 16384 bytes on Apple Silicon so both `mmap` and `newBufferWithBytesNoCopy` satisfy strict
    /// page alignment), maps only `[page_start .. page_end]`, and records `inner_offset`.
    pub fn map_range_metal(
        &self,
        file_offset: u64,
        byte_len: usize,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<MappedMetalSlice> {
        if byte_len == 0 {
            bail!("map_range_metal requires non-zero byte_len");
        }
        let raw_end = file_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| anyhow!("map_range_metal range overflow"))?;
        if raw_end > self.file_size {
            bail!(
                "map_range_metal [{file_offset}..{raw_end}] exceeds file size ({})",
                self.file_size
            );
        }

        let page_size = os_page_size() as u64;
        let page_start = file_offset & !(page_size - 1);
        let inner_offset = (file_offset - page_start) as usize;
        let unaligned_map_len = (raw_end - page_start) as usize;
        let aligned_metal_len =
            unaligned_map_len.div_ceil(page_size as usize) * (page_size as usize);

        let file = File::open(&self.path)
            .with_context(|| format!("Failed to open '{}' for mmap", self.path.display()))?;
        let mmap = unsafe {
            MmapOptions::new()
                .offset(page_start)
                .len(unaligned_map_len)
                .map(&file)
        }
        .with_context(|| {
            format!(
                "Failed to mmap '{}' range [{page_start}..{}] (requested [{file_offset}..{raw_end}])",
                self.path.display(),
                page_start + unaligned_map_len as u64
            )
        })?;

        let ptr = mmap.as_ptr() as *mut c_void;
        let buf = unsafe { MtlBuffer::from_mmap_nocopy(device, ptr, aligned_metal_len) }?;

        Ok(MappedMetalSlice {
            buf,
            inner_offset,
            byte_len,
            _mmap: mmap,
        })
    }

    /// Convenience wrapper to zero-copy map a single named tensor into a [`MappedMetalSlice`].
    pub fn map_tensor_metal(
        &self,
        name: &str,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<MappedMetalSlice> {
        let t = self.tensor(name)?;
        let len = usize::try_from(t.n_bytes)
            .map_err(|_| anyhow!("Tensor '{name}' byte length {} overflows usize", t.n_bytes))?;
        self.map_range_metal(self.abs_offset(t), len, device)
    }

    /// Evict clean `MAP_SHARED` file-backed pages covering `[ptr .. ptr + len)` via
    /// `msync(aligned, aligned_len, MS_SYNC | MS_INVALIDATE)` after copying/repacking GGUF tensors.
    #[inline]
    pub fn evict_mapped_slice_pages(ptr: *mut c_void, len: usize) -> bool {
        evict_mapped_slice_pages(ptr, len)
    }

    /// Read raw serialized bytes of a named tensor from disk.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        let len = usize::try_from(t.n_bytes)
            .map_err(|_| anyhow!("Tensor '{name}' byte length {} overflows usize", t.n_bytes))?;
        let mut file = File::open(&self.path)
            .with_context(|| format!("Failed to open '{}' to read '{name}'", self.path.display()))?;
        file.seek(SeekFrom::Start(self.abs_offset(t)))?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Read a small tensor (typically `F32` norm weights, also supporting `F16` and `BF16`) as `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let raw = self.read_tensor_bytes(name)?;
        match t.dtype {
            GgmlType::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            GgmlType::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            GgmlType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => bail!(
                "read_tensor_f32 does not directly convert dtype {other:?} for tensor '{name}'"
            ),
        }
    }
}

// ============================================================================
// 3. Exact Q4_K Dequantizer & F_NOCACHE Row / Layer SSD Streamer
// ============================================================================

/// Unpack the 6-bit `(scale, min)` pair for sub-block `j` (`0..8`) from GGML's 12-byte
/// `Q4_K` `scales` array (exact match to `ggml-quants.c:get_scale_min_k4`).
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    debug_assert!(j < 8 && q.len() >= 12);
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Exact GGML `dequantize_row_q4_K` into `f32`.
///
/// Requires `dst.len() % 256 == 0` and `src.len() == (dst.len() / 256) * 144`.
pub fn dequant_q4k_row_f32(src: &[u8], dst: &mut [f32]) {
    assert!(
        dst.len().is_multiple_of(QK_K),
        "dequant_q4k_row_f32 requires dst.len() ({}) % 256 == 0",
        dst.len()
    );
    let n_blocks = dst.len() / QK_K;
    assert_eq!(
        src.len(),
        n_blocks * Q4_K_BLOCK_BYTES,
        "dequant_q4k_row_f32 src len {} != {} * 144",
        src.len(),
        n_blocks
    );

    for b in 0..n_blocks {
        let blk = &src[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        for j in 0..4usize {
            let (sc0, m0) = get_scale_min_k4(2 * j, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m1_u) = get_scale_min_k4(2 * j + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m1_u as f32);

            let q = &qs[j * 32..(j + 1) * 32];
            let base = j * 64;
            for l in 0..32usize {
                out[base + l] = d1 * ((q[l] & 0x0F) as f32) - m1;
            }
            for l in 0..32usize {
                out[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
            }
        }
    }
}

/// Exact GGML `dequantize_row_q4_K` directly into round-to-nearest-even `bf16` (`u16`).
///
/// Requires `dst.len() % 256 == 0` and `src.len() == (dst.len() / 256) * 144`.
pub fn dequant_q4k_row_bf16(src: &[u8], dst: &mut [u16]) {
    assert!(
        dst.len().is_multiple_of(QK_K),
        "dequant_q4k_row_bf16 requires dst.len() ({}) % 256 == 0",
        dst.len()
    );
    let n_blocks = dst.len() / QK_K;
    assert_eq!(
        src.len(),
        n_blocks * Q4_K_BLOCK_BYTES,
        "dequant_q4k_row_bf16 src len {} != {} * 144",
        src.len(),
        n_blocks
    );

    for b in 0..n_blocks {
        let blk = &src[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * QK_K..(b + 1) * QK_K];

        for j in 0..4usize {
            let (sc0, m0) = get_scale_min_k4(2 * j, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m1_u) = get_scale_min_k4(2 * j + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m1_u as f32);

            let q = &qs[j * 32..(j + 1) * 32];
            let base = j * 64;
            for l in 0..32usize {
                out[base + l] = f32_to_bf16_rne(d1 * ((q[l] & 0x0F) as f32) - m1);
            }
            for l in 0..32usize {
                out[base + 32 + l] = f32_to_bf16_rne(d2 * ((q[l] >> 4) as f32) - m2);
            }
        }
    }
}

/// Exact GGML `IQ1_S` / `IQ1_M` grid shift magnitude (`0.125f`).
pub const IQ1S_DELTA: f32 = 0.125;

/// Bit masks for extracting 8 individual sign bits from a sign byte (`ggml-common.h:kmask_iq2xs`).
pub const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

/// Even-parity 7-bit-to-8-bit sign codebook (`ggml-common.h:ksigns_iq2xs`).
pub const KSIGNS_IQ2XS: [u8; 128] = [
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

pub const IQ2XS_GRID: [u64; 512] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
];

pub const IQ2S_GRID: [u64; 1024] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919,
    0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908,
    0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908,
    0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19,
    0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919,
    0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908,
    0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b,
    0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b,
    0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908,
    0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b,
    0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b,
    0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808,
    0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b,
    0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08,
    0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808,
    0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819,
    0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908,
    0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b,
    0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808,
    0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919,
    0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808,
    0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b,
    0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b,
    0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919,
    0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919,
    0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819,
    0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908,
    0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908,
    0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908,
    0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908,
    0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819,
    0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08,
    0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819,
    0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819,
    0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808,
    0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08,
    0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908,
    0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819,
    0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808,
    0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908,
    0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819,
    0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19,
    0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919,
    0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808,
    0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908,
    0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08,
    0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908,
    0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808,
    0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908,
    0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819,
    0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808,
    0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808,
    0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b,
    0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808,
    0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808,
    0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19,
    0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08,
    0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908,
    0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b,
    0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808,
    0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908,
    0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08,
    0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919,
    0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b,
    0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b,
    0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08,
    0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808,
    0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919,
    0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808,
    0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819,
    0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808,
    0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919,
    0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b,
    0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808,
    0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b,
    0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b,
    0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b,
    0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08,
    0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b,
    0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08,
    0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919,
    0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19,
    0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919,
    0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819,
    0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919,
    0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808,
    0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919,
    0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b,
    0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919,
    0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08,
    0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808,
    0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908,
    0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808,
    0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908,
    0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808,
    0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908,
    0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808,
    0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b,
    0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08,
    0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919,
    0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908,
    0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808,
    0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908,
    0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808,
    0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808,
    0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908,
    0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08,
    0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b,
    0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819,
    0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819,
    0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808,
    0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908,
    0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908,
    0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819,
    0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b,
    0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819,
    0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b,
    0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819,
    0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819,
    0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808,
    0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
];

pub const IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

pub const IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

pub const IQ1S_GRID: [u64; 2048] = [
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff,
    0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000,
    0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101,
    0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00,
    0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100,
    0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000,
    0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
    0xffffff01ffffffff, 0xffffff01ffffff01, 0xffffff01ffff01ff, 0xffffff01ffff0101,
    0xffffff01ff000000, 0xffffff01ff01ffff, 0xffffff01ff01ff01, 0xffffff01ff0101ff,
    0xffffff01ff010101, 0xffffff0100ff0000, 0xffffff010000ff00, 0xffffff0100000100,
    0xffffff01000100ff, 0xffffff0100010100, 0xffffff0101ffffff, 0xffffff0101ffff01,
    0xffffff0101ff01ff, 0xffffff0101ff0101, 0xffffff010100ff00, 0xffffff0101000000,
    0xffffff0101000100, 0xffffff010101ffff, 0xffffff010101ff01, 0xffffff01010101ff,
    0xffffff0101010101, 0xffff00ffff00ff00, 0xffff00ffff0000ff, 0xffff00ffff000001,
    0xffff00ffff010000, 0xffff00ff00ffff00, 0xffff00ff00ff0100, 0xffff00ff00000000,
    0xffff00ff00000101, 0xffff00ff000100ff, 0xffff00ff00010000, 0xffff00ff0100ff00,
    0xffff00ff01000100, 0xffff00ff01010000, 0xffff0000ffffff00, 0xffff0000ffff00ff,
    0xffff0000ffff0000, 0xffff0000ffff0001, 0xffff0000ff000000, 0xffff0000ff0001ff,
    0xffff0000ff000101, 0xffff0000ff010100, 0xffff000000ffffff, 0xffff000000ff0000,
    0xffff000000ff0101, 0xffff00000000ffff, 0xffff00000000ff00, 0xffff0000000000ff,
    0xffff000000000000, 0xffff000000000001, 0xffff000000000100, 0xffff00000001ffff,
    0xffff00000001ff01, 0xffff000000010000, 0xffff0000000101ff, 0xffff000000010101,
    0xffff000001ffff00, 0xffff00000100ff00, 0xffff000001000000, 0xffff0000010001ff,
    0xffff000001000101, 0xffff00000101ff00, 0xffff0000010100ff, 0xffff000001010000,
    0xffff000001010001, 0xffff000001010100, 0xffff0001ff0000ff, 0xffff0001ff000100,
    0xffff000100ffff00, 0xffff000100ff00ff, 0xffff00010000ffff, 0xffff00010000ff01,
    0xffff000100000000, 0xffff0001000001ff, 0xffff00010001ffff, 0xffff00010001ff00,
    0xffff000100010001, 0xffff000100010100, 0xffff000101ff0000, 0xffff00010100ff00,
    0xffff0001010000ff, 0xffff000101000100, 0xffff01ffffffffff, 0xffff01ffffffff01,
    0xffff01ffffff01ff, 0xffff01ffffff0101, 0xffff01ffff000000, 0xffff01ffff01ffff,
    0xffff01ffff01ff01, 0xffff01ffff0101ff, 0xffff01ffff010101, 0xffff01ff00ff0000,
    0xffff01ff0000ff00, 0xffff01ff00000001, 0xffff01ff00010000, 0xffff01ff01ffffff,
    0xffff01ff01ffff01, 0xffff01ff01ff01ff, 0xffff01ff01ff0101, 0xffff01ff01000000,
    0xffff01ff0101ffff, 0xffff01ff0101ff01, 0xffff01ff010101ff, 0xffff01ff01010101,
    0xffff0100ffff0000, 0xffff0100ff00ff00, 0xffff0100ff0000ff, 0xffff0100ff000100,
    0xffff0100ff0100ff, 0xffff0100ff010000, 0xffff010000ffff00, 0xffff01000000ffff,
    0xffff01000000ff00, 0xffff010000000000, 0xffff01000001ff00, 0xffff0100000100ff,
    0xffff010000010100, 0xffff01000100ff00, 0xffff0100010000ff, 0xffff010001000001,
    0xffff010001000100, 0xffff010001010000, 0xffff0101ffffffff, 0xffff0101ffffff01,
    0xffff0101ffff01ff, 0xffff0101ffff0101, 0xffff0101ff000000, 0xffff0101ff01ffff,
    0xffff0101ff01ff01, 0xffff0101ff0101ff, 0xffff0101ff010101, 0xffff010100ff0000,
    0xffff01010000ff00, 0xffff010100000100, 0xffff01010001ff00, 0xffff010100010000,
    0xffff010101ffffff, 0xffff010101ffff01, 0xffff010101ff0000, 0xffff010101ff01ff,
    0xffff010101ff0101, 0xffff010101000000, 0xffff01010101ffff, 0xffff01010101ff01,
    0xffff0101010101ff, 0xffff010101010101, 0xff00ffffff00ffff, 0xff00ffffff00ff00,
    0xff00ffffff0000ff, 0xff00ffffff000100, 0xff00ffffff0100ff, 0xff00ffffff010000,
    0xff00ffff00ffff00, 0xff00ffff00ff00ff, 0xff00ffff0000ffff, 0xff00ffff00000000,
    0xff00ffff000001ff, 0xff00ffff0001ff00, 0xff00ffff000100ff, 0xff00ffff00010000,
    0xff00ffff00010100, 0xff00ffff0100ff00, 0xff00ffff010000ff, 0xff00ffff01000001,
    0xff00ffff0101ff00, 0xff00ffff01010000, 0xff00ff00ffffff00, 0xff00ff00ffff00ff,
    0xff00ff00ffff0001, 0xff00ff00ffff0100, 0xff00ff00ff00ffff, 0xff00ff00ff00ff01,
    0xff00ff00ff000000, 0xff00ff00ff0001ff, 0xff00ff00ff01ff00, 0xff00ff00ff0100ff,
    0xff00ff00ff010100, 0xff00ff0000ff0000, 0xff00ff0000ff0101, 0xff00ff000000ffff,
    0xff00ff000000ff00, 0xff00ff000000ff01, 0xff00ff00000000ff, 0xff00ff0000000000,
    0xff00ff0000000001, 0xff00ff0000000100, 0xff00ff000001ffff, 0xff00ff0000010000,
    0xff00ff0001ff00ff, 0xff00ff000100ff01, 0xff00ff0001000000, 0xff00ff000101ff00,
    0xff00ff00010100ff, 0xff00ff01ff00ff00, 0xff00ff01ff0000ff, 0xff00ff01ff000001,
    0xff00ff01ff010000, 0xff00ff0100ffffff, 0xff00ff0100ff0001, 0xff00ff0100ff0100,
    0xff00ff010000ff01, 0xff00ff0100000000, 0xff00ff01000001ff, 0xff00ff0100000101,
    0xff00ff01000100ff, 0xff00ff0100010001, 0xff00ff0101ff0000, 0xff00ff010100ff00,
    0xff00ff01010000ff, 0xff00ff0101000001, 0xff00ff0101010000, 0xff0000ffffffff00,
    0xff0000ffffff0001, 0xff0000ffffff0100, 0xff0000ffff0000ff, 0xff0000ffff000000,
    0xff0000ffff0001ff, 0xff0000ffff000100, 0xff0000ffff01ff00, 0xff0000ffff010001,
    0xff0000ff00ffff00, 0xff0000ff00ff0000, 0xff0000ff00ff0001, 0xff0000ff00ff01ff,
    0xff0000ff00ff0101, 0xff0000ff0000ff00, 0xff0000ff000000ff, 0xff0000ff00000000,
    0xff0000ff00000001, 0xff0000ff00000100, 0xff0000ff0001ff01, 0xff0000ff00010000,
    0xff0000ff000101ff, 0xff0000ff01ff00ff, 0xff0000ff01ff0100, 0xff0000ff0100ffff,
    0xff0000ff010000ff, 0xff0000ff01000000, 0xff0000ff010001ff, 0xff0000ff01000100,
    0xff0000ff01000101, 0xff0000ff0101ff00, 0xff0000ff010100ff, 0xff0000ff01010000,
    0xff0000ff01010100, 0xff000000ffffff01, 0xff000000ffff0000, 0xff000000ffff0101,
    0xff000000ff00ff00, 0xff000000ff0000ff, 0xff000000ff000000, 0xff000000ff000001,
    0xff000000ff000100, 0xff000000ff01ffff, 0xff000000ff01ff01, 0xff000000ff010000,
    0xff000000ff0101ff, 0xff000000ff010101, 0xff00000000ffff00, 0xff00000000ff00ff,
    0xff00000000ff0000, 0xff00000000ff0001, 0xff0000000000ff00, 0xff0000000000ff01,
    0xff000000000000ff, 0xff00000000000000, 0xff00000000000001, 0xff00000000000100,
    0xff00000000000101, 0xff0000000001ff00, 0xff000000000100ff, 0xff00000000010000,
    0xff00000000010001, 0xff00000000010100, 0xff00000001ffffff, 0xff00000001ffff01,
    0xff00000001ff00ff, 0xff00000001ff0000, 0xff00000001ff01ff, 0xff00000001ff0101,
    0xff0000000100ffff, 0xff0000000100ff00, 0xff000000010000ff, 0xff00000001000000,
    0xff00000001000001, 0xff00000001000100, 0xff00000001000101, 0xff0000000101ffff,
    0xff0000000101ff01, 0xff00000001010000, 0xff000001ffffff00, 0xff000001ffff00ff,
    0xff000001ffff0000, 0xff000001ffff0001, 0xff000001ff000000, 0xff000001ff000001,
    0xff000001ff0001ff, 0xff000001ff000101, 0xff000001ff01ff00, 0xff000001ff010001,
    0xff00000100ffffff, 0xff00000100ffff01, 0xff00000100ff00ff, 0xff00000100ff0000,
    0xff00000100ff01ff, 0xff00000100ff0101, 0xff0000010000ff00, 0xff00000100000000,
    0xff00000100000001, 0xff000001000001ff, 0xff00000100000100, 0xff0000010001ff00,
    0xff000001000100ff, 0xff00000100010000, 0xff000001000101ff, 0xff00000100010100,
    0xff00000100010101, 0xff00000101ff0001, 0xff00000101ff0101, 0xff0000010100ff01,
    0xff00000101000000, 0xff000001010100ff, 0xff00000101010100, 0xff0001ffff00ff00,
    0xff0001ffff000001, 0xff0001ffff010000, 0xff0001ff00ffff00, 0xff0001ff00ff00ff,
    0xff0001ff00ff0001, 0xff0001ff00ff0100, 0xff0001ff0000ffff, 0xff0001ff00000000,
    0xff0001ff000001ff, 0xff0001ff00000101, 0xff0001ff0001ffff, 0xff0001ff0001ff00,
    0xff0001ff000100ff, 0xff0001ff00010001, 0xff0001ff00010100, 0xff0001ff01ff0000,
    0xff0001ff0100ff00, 0xff0001ff010000ff, 0xff0001ff01010000, 0xff000100ff00ffff,
    0xff000100ff00ff01, 0xff000100ff000000, 0xff000100ff000101, 0xff000100ff01ff00,
    0xff000100ff010000, 0xff00010000ffff01, 0xff00010000ff00ff, 0xff00010000ff0000,
    0xff00010000ff01ff, 0xff0001000000ff00, 0xff000100000000ff, 0xff00010000000000,
    0xff00010000000001, 0xff00010000000100, 0xff00010000000101, 0xff0001000001ffff,
    0xff00010000010000, 0xff00010000010101, 0xff00010001ff0100, 0xff0001000100ff00,
    0xff0001000100ff01, 0xff00010001000000, 0xff000100010001ff, 0xff0001000101ff00,
    0xff00010001010001, 0xff00010001010100, 0xff000101ffff0100, 0xff000101ff000001,
    0xff000101ff0100ff, 0xff000101ff010001, 0xff00010100ff00ff, 0xff00010100ff0001,
    0xff00010100ff0100, 0xff0001010000ffff, 0xff0001010000ff01, 0xff00010100000000,
    0xff000101000001ff, 0xff0001010001ff00, 0xff00010100010001, 0xff00010100010100,
    0xff00010101ff0000, 0xff0001010100ff00, 0xff00010101000001, 0xff00010101000101,
    0xff01ffffffffffff, 0xff01ffffffffff01, 0xff01ffffffff01ff, 0xff01ffffffff0101,
    0xff01ffffff000000, 0xff01ffffff01ffff, 0xff01ffffff01ff01, 0xff01ffffff010000,
    0xff01ffffff0101ff, 0xff01ffffff010101, 0xff01ffff00ff0000, 0xff01ffff0000ff00,
    0xff01ffff00000100, 0xff01ffff0001ff00, 0xff01ffff00010000, 0xff01ffff01ffffff,
    0xff01ffff01ffff01, 0xff01ffff01ff01ff, 0xff01ffff01ff0101, 0xff01ffff01000000,
    0xff01ffff0101ffff, 0xff01ffff0101ff01, 0xff01ffff01010000, 0xff01ffff010101ff,
    0xff01ffff01010101, 0xff01ff00ffff0000, 0xff01ff00ff00ff00, 0xff01ff00ff0000ff,
    0xff01ff00ff000100, 0xff01ff00ff010000, 0xff01ff0000ffff01, 0xff01ff0000ff00ff,
    0xff01ff0000ff0100, 0xff01ff0000000000, 0xff01ff00000001ff, 0xff01ff0000000101,
    0xff01ff000001ff00, 0xff01ff00000100ff, 0xff01ff0000010000, 0xff01ff0000010001,
    0xff01ff0001ff0000, 0xff01ff000100ffff, 0xff01ff0001000001, 0xff01ff0001000100,
    0xff01ff0001010000, 0xff01ff01ffffff00, 0xff01ff01ffff01ff, 0xff01ff01ffff0101,
    0xff01ff01ff00ff00, 0xff01ff01ff000000, 0xff01ff01ff01ffff, 0xff01ff01ff01ff01,
    0xff01ff01ff0101ff, 0xff01ff01ff010101, 0xff01ff0100ff0000, 0xff01ff010000ff00,
    0xff01ff0100000001, 0xff01ff0100000100, 0xff01ff0100010000, 0xff01ff0101ffff00,
    0xff01ff0101ff01ff, 0xff01ff0101ff0101, 0xff01ff010100ff00, 0xff01ff0101000000,
    0xff01ff010101ffff, 0xff01ff010101ff01, 0xff01ff01010101ff, 0xff01ff0101010101,
    0xff0100ffffff0000, 0xff0100ffff0000ff, 0xff0100ffff000001, 0xff0100ffff000100,
    0xff0100ffff010000, 0xff0100ff00ff00ff, 0xff0100ff00ff0000, 0xff0100ff00ff0001,
    0xff0100ff00ff0100, 0xff0100ff0000ff01, 0xff0100ff00000000, 0xff0100ff000001ff,
    0xff0100ff00000101, 0xff0100ff00010001, 0xff0100ff01ff0000, 0xff0100ff0100ff00,
    0xff0100ff010000ff, 0xff0100ff01000100, 0xff0100ff0101ff00, 0xff0100ff01010000,
    0xff010000ffff0100, 0xff010000ff000000, 0xff010000ff01ff00, 0xff010000ff010100,
    0xff01000000ffffff, 0xff01000000ff0000, 0xff01000000ff01ff, 0xff0100000000ff00,
    0xff010000000000ff, 0xff01000000000000, 0xff01000000000100, 0xff0100000001ff01,
    0xff01000000010000, 0xff010000000101ff, 0xff01000001ff0100, 0xff0100000100ffff,
    0xff010000010000ff, 0xff01000001000000, 0xff010000010001ff, 0xff01000001000101,
    0xff0100000101ff00, 0xff010000010100ff, 0xff01000001010001, 0xff01000001010100,
    0xff010001ffff0000, 0xff010001ff00ffff, 0xff010001ff00ff01, 0xff010001ff000100,
    0xff010001ff010000, 0xff01000100ffff00, 0xff01000100ff0100, 0xff01000100000000,
    0xff0100010001ffff, 0xff0100010001ff00, 0xff01000100010100, 0xff01000101ff00ff,
    0xff01000101ff0001, 0xff0100010100ffff, 0xff01000101000101, 0xff0101ffffffffff,
    0xff0101ffffffff01, 0xff0101ffffff01ff, 0xff0101ffffff0101, 0xff0101ffff000000,
    0xff0101ffff01ffff, 0xff0101ffff01ff01, 0xff0101ffff0101ff, 0xff0101ffff010101,
    0xff0101ff00ff0000, 0xff0101ff0000ff00, 0xff0101ff000000ff, 0xff0101ff00010000,
    0xff0101ff01ffffff, 0xff0101ff01ffff01, 0xff0101ff01ff01ff, 0xff0101ff01ff0101,
    0xff0101ff0101ffff, 0xff0101ff0101ff01, 0xff0101ff010101ff, 0xff0101ff01010101,
    0xff010100ffff0100, 0xff010100ff00ff00, 0xff010100ff0000ff, 0xff010100ff000100,
    0xff010100ff010000, 0xff01010000ff0001, 0xff01010000ff0100, 0xff0101000000ff01,
    0xff01010000000000, 0xff0101000001ff00, 0xff010100000100ff, 0xff01010000010001,
    0xff01010000010100, 0xff01010001ff0000, 0xff0101000100ffff, 0xff01010001000001,
    0xff01010001000100, 0xff010100010100ff, 0xff01010001010000, 0xff010101ffffffff,
    0xff010101ffffff01, 0xff010101ffff01ff, 0xff010101ffff0101, 0xff010101ff01ffff,
    0xff010101ff01ff01, 0xff010101ff0101ff, 0xff010101ff010101, 0xff01010100ff0000,
    0xff0101010000ff00, 0xff01010100000001, 0xff01010100000100, 0xff01010100010000,
    0xff01010101ffffff, 0xff01010101ffff01, 0xff01010101ff01ff, 0xff01010101ff0101,
    0xff01010101000000, 0xff0101010101ffff, 0xff0101010101ff01, 0xff010101010101ff,
    0xff01010101010101, 0x00ffffffffff0000, 0x00ffffffff00ff00, 0x00ffffffff000001,
    0x00ffffffff010000, 0x00ffffff00ff0100, 0x00ffffff0000ff01, 0x00ffffff00000000,
    0x00ffffff000001ff, 0x00ffffff00000101, 0x00ffffff0001ff00, 0x00ffffff000100ff,
    0x00ffffff00010001, 0x00ffffff010000ff, 0x00ffffff01000100, 0x00ffffff0101ff00,
    0x00ffffff01010001, 0x00ffff00ffffffff, 0x00ffff00ffffff00, 0x00ffff00ffff00ff,
    0x00ffff00ffff0001, 0x00ffff00ffff0100, 0x00ffff00ff00ff01, 0x00ffff00ff000000,
    0x00ffff00ff000001, 0x00ffff00ff0001ff, 0x00ffff00ff000101, 0x00ffff00ff01ff00,
    0x00ffff00ff010001, 0x00ffff00ff010100, 0x00ffff0000ff0000, 0x00ffff0000ff01ff,
    0x00ffff0000ff0101, 0x00ffff000000ff00, 0x00ffff00000000ff, 0x00ffff0000000000,
    0x00ffff0000000001, 0x00ffff0000000100, 0x00ffff0000000101, 0x00ffff0000010000,
    0x00ffff00000101ff, 0x00ffff0000010101, 0x00ffff0001ffff00, 0x00ffff0001ff00ff,
    0x00ffff0001ff0001, 0x00ffff000100ffff, 0x00ffff000100ff01, 0x00ffff0001000000,
    0x00ffff000101ffff, 0x00ffff000101ff00, 0x00ffff000101ff01, 0x00ffff01ffff0000,
    0x00ffff01ff00ff00, 0x00ffff01ff0000ff, 0x00ffff01ff000001, 0x00ffff01ff010000,
    0x00ffff0100ffff00, 0x00ffff010000ff01, 0x00ffff0100000000, 0x00ffff0100000101,
    0x00ffff01000100ff, 0x00ffff0100010100, 0x00ffff0101ff0100, 0x00ffff01010000ff,
    0x00ffff0101010000, 0x00ff00ffffffff00, 0x00ff00ffff000000, 0x00ff00ffff000100,
    0x00ff00ffff010100, 0x00ff00ff00ff0000, 0x00ff00ff00ff01ff, 0x00ff00ff00ff0101,
    0x00ff00ff0000ff00, 0x00ff00ff000000ff, 0x00ff00ff00000000, 0x00ff00ff00000001,
    0x00ff00ff0001ff00, 0x00ff00ff0001ff01, 0x00ff00ff00010000, 0x00ff00ff000101ff,
    0x00ff00ff00010101, 0x00ff00ff01ffff00, 0x00ff00ff01ff0001, 0x00ff00ff01ff0100,
    0x00ff00ff0100ffff, 0x00ff00ff0100ff01, 0x00ff00ff01000000, 0x00ff00ff0101ffff,
    0x00ff00ff0101ff00, 0x00ff00ff01010100, 0x00ff0000ffffff00, 0x00ff0000ffffff01,
    0x00ff0000ffff0000, 0x00ff0000ffff0101, 0x00ff0000ff00ff00, 0x00ff0000ff0000ff,
    0x00ff0000ff000000, 0x00ff0000ff000001, 0x00ff0000ff000100, 0x00ff0000ff01ffff,
    0x00ff0000ff010000, 0x00ff0000ff010101, 0x00ff000000ffff00, 0x00ff000000ff00ff,
    0x00ff000000ff0000, 0x00ff000000ff0001, 0x00ff000000ff0100, 0x00ff00000000ffff,
    0x00ff00000000ff00, 0x00ff0000000000ff, 0x00ff000000000000, 0x00ff000000000001,
    0x00ff0000000001ff, 0x00ff000000000100, 0x00ff00000001ff00, 0x00ff0000000100ff,
    0x00ff000000010000, 0x00ff000000010001, 0x00ff000000010100, 0x00ff000001ffff01,
    0x00ff000001ff00ff, 0x00ff000001ff0000, 0x00ff000001ff01ff, 0x00ff00000100ff00,
    0x00ff0000010000ff, 0x00ff000001000000, 0x00ff000001000001, 0x00ff000001000100,
    0x00ff000001000101, 0x00ff000001010000, 0x00ff0000010101ff, 0x00ff000001010101,
    0x00ff0001ffffff00, 0x00ff0001ffff0000, 0x00ff0001ffff0100, 0x00ff0001ff0000ff,
    0x00ff0001ff000000, 0x00ff0001ff0001ff, 0x00ff0001ff000101, 0x00ff0001ff01ff00,
    0x00ff0001ff0100ff, 0x00ff0001ff010100, 0x00ff000100ffffff, 0x00ff000100ffff01,
    0x00ff000100ff0000, 0x00ff000100ff01ff, 0x00ff00010000ffff, 0x00ff00010000ff00,
    0x00ff00010000ff01, 0x00ff000100000000, 0x00ff000100000001, 0x00ff000100000100,
    0x00ff00010001ff01, 0x00ff000100010000, 0x00ff0001000101ff, 0x00ff000101ffff00,
    0x00ff000101ff0000, 0x00ff000101ff0101, 0x00ff0001010000ff, 0x00ff000101000000,
    0x00ff00010101ff00, 0x00ff0001010100ff, 0x00ff000101010001, 0x00ff01ffffff0000,
    0x00ff01ffff00ff00, 0x00ff01ffff000000, 0x00ff01ffff000101, 0x00ff01ffff010000,
    0x00ff01ff00ffff01, 0x00ff01ff00ff0100, 0x00ff01ff0000ffff, 0x00ff01ff00000000,
    0x00ff01ff000001ff, 0x00ff01ff0001ff00, 0x00ff01ff000100ff, 0x00ff01ff00010001,
    0x00ff01ff00010100, 0x00ff01ff01ff0000, 0x00ff01ff0100ff00, 0x00ff01ff010000ff,
    0x00ff01ff01000001, 0x00ff01ff01000100, 0x00ff01ff01010000, 0x00ff0100ffffff00,
    0x00ff0100ffff0000, 0x00ff0100ffff0001, 0x00ff0100ffff0101, 0x00ff0100ff00ffff,
    0x00ff0100ff0000ff, 0x00ff0100ff000000, 0x00ff0100ff0001ff, 0x00ff0100ff01ff00,
    0x00ff0100ff0100ff, 0x00ff0100ff010001, 0x00ff010000ffffff, 0x00ff010000ff0000,
    0x00ff010000ff0101, 0x00ff01000000ff00, 0x00ff01000000ff01, 0x00ff0100000000ff,
    0x00ff010000000000, 0x00ff010000000001, 0x00ff010000000100, 0x00ff01000001ffff,
    0x00ff01000001ff01, 0x00ff010000010000, 0x00ff010000010001, 0x00ff010000010101,
    0x00ff010001ff0001, 0x00ff010001ff0100, 0x00ff01000100ff01, 0x00ff010001000000,
    0x00ff010001000001, 0x00ff0100010001ff, 0x00ff01000101ff00, 0x00ff0100010100ff,
    0x00ff010001010001, 0x00ff010001010100, 0x00ff0101ff000001, 0x00ff010100ff00ff,
    0x00ff010100ff0001, 0x00ff010100ff0100, 0x00ff010100000000, 0x00ff0101000001ff,
    0x00ff010100000101, 0x00ff0101000100ff, 0x00ff010100010100, 0x00ff0101010000ff,
    0x00ff010101010000, 0x0000ffffffffff00, 0x0000ffffffff00ff, 0x0000ffffffff0000,
    0x0000ffffffff0001, 0x0000ffffffff0100, 0x0000ffffff00ff01, 0x0000ffffff000000,
    0x0000ffffff000101, 0x0000ffffff01ff00, 0x0000ffffff0100ff, 0x0000ffffff010100,
    0x0000ffff00ffffff, 0x0000ffff00ff0000, 0x0000ffff00ff01ff, 0x0000ffff0000ff00,
    0x0000ffff000000ff, 0x0000ffff00000000, 0x0000ffff00000001, 0x0000ffff00000100,
    0x0000ffff00010000, 0x0000ffff000101ff, 0x0000ffff01ff0001, 0x0000ffff01ff0100,
    0x0000ffff01000000, 0x0000ffff010001ff, 0x0000ffff0101ffff, 0x0000ffff0101ff00,
    0x0000ffff01010001, 0x0000ffff01010100, 0x0000ff00ffff0000, 0x0000ff00ffff01ff,
    0x0000ff00ffff0100, 0x0000ff00ffff0101, 0x0000ff00ff00ff00, 0x0000ff00ff0000ff,
    0x0000ff00ff000000, 0x0000ff00ff000001, 0x0000ff00ff0001ff, 0x0000ff00ff000100,
    0x0000ff00ff01ffff, 0x0000ff00ff010000, 0x0000ff00ff010001, 0x0000ff00ff0101ff,
    0x0000ff00ff010101, 0x0000ff0000ffff00, 0x0000ff0000ff00ff, 0x0000ff0000ff0000,
    0x0000ff0000ff0001, 0x0000ff0000ff0100, 0x0000ff000000ffff, 0x0000ff000000ff00,
    0x0000ff000000ff01, 0x0000ff00000000ff, 0x0000ff0000000000, 0x0000ff0000000001,
    0x0000ff00000001ff, 0x0000ff0000000100, 0x0000ff0000000101, 0x0000ff000001ff00,
    0x0000ff00000100ff, 0x0000ff0000010000, 0x0000ff0000010001, 0x0000ff0000010100,
    0x0000ff0001ffff01, 0x0000ff0001ff0000, 0x0000ff000100ff00, 0x0000ff00010000ff,
    0x0000ff0001000000, 0x0000ff0001000001, 0x0000ff0001000100, 0x0000ff000101ffff,
    0x0000ff0001010000, 0x0000ff0001010101, 0x0000ff01ffffff00, 0x0000ff01ffff0001,
    0x0000ff01ff00ff01, 0x0000ff01ff000000, 0x0000ff01ff000101, 0x0000ff01ff01ff00,
    0x0000ff01ff0100ff, 0x0000ff0100ffff01, 0x0000ff0100ff0000, 0x0000ff0100ff0101,
    0x0000ff010000ff00, 0x0000ff01000000ff, 0x0000ff0100000000, 0x0000ff0100000001,
    0x0000ff0100000100, 0x0000ff010001ff01, 0x0000ff0100010000, 0x0000ff0101ff0000,
    0x0000ff010100ffff, 0x0000ff010100ff01, 0x0000ff0101000000, 0x0000ff0101000100,
    0x0000ff0101000101, 0x0000ff01010100ff, 0x000000ffffff00ff, 0x000000ffffff0000,
    0x000000ffff00ff00, 0x000000ffff0000ff, 0x000000ffff000000, 0x000000ffff000001,
    0x000000ffff0001ff, 0x000000ffff000100, 0x000000ffff01ff00, 0x000000ffff010000,
    0x000000ffff0101ff, 0x000000ffff010101, 0x000000ff00ffff00, 0x000000ff00ff00ff,
    0x000000ff00ff0000, 0x000000ff00ff0001, 0x000000ff00ff0100, 0x000000ff00ff0101,
    0x000000ff0000ffff, 0x000000ff0000ff00, 0x000000ff000000ff, 0x000000ff00000000,
    0x000000ff00000001, 0x000000ff000001ff, 0x000000ff00000100, 0x000000ff00000101,
    0x000000ff0001ff00, 0x000000ff0001ff01, 0x000000ff000100ff, 0x000000ff00010000,
    0x000000ff00010001, 0x000000ff00010100, 0x000000ff01ffffff, 0x000000ff01ff01ff,
    0x000000ff01ff0101, 0x000000ff0100ff00, 0x000000ff010000ff, 0x000000ff01000000,
    0x000000ff01000001, 0x000000ff01000100, 0x000000ff0101ff00, 0x000000ff010100ff,
    0x000000ff01010000, 0x000000ff01010101, 0x00000000ffffff00, 0x00000000ffffff01,
    0x00000000ffff00ff, 0x00000000ffff0000, 0x00000000ffff0001, 0x00000000ffff0100,
    0x00000000ff00ffff, 0x00000000ff00ff00, 0x00000000ff00ff01, 0x00000000ff0000ff,
    0x00000000ff000000, 0x00000000ff000001, 0x00000000ff000100, 0x00000000ff000101,
    0x00000000ff01ff00, 0x00000000ff0100ff, 0x00000000ff010000, 0x00000000ff010001,
    0x00000000ff010100, 0x0000000000ffffff, 0x0000000000ffff00, 0x0000000000ffff01,
    0x0000000000ff00ff, 0x0000000000ff0000, 0x0000000000ff0001, 0x0000000000ff01ff,
    0x0000000000ff0100, 0x000000000000ffff, 0x000000000000ff00, 0x000000000000ff01,
    0x00000000000000ff, 0x0000000000000000, 0x0000000000000001, 0x00000000000001ff,
    0x0000000000000100, 0x0000000000000101, 0x000000000001ffff, 0x000000000001ff00,
    0x00000000000100ff, 0x0000000000010000, 0x0000000000010001, 0x00000000000101ff,
    0x0000000000010100, 0x0000000000010101, 0x0000000001ffff00, 0x0000000001ff00ff,
    0x0000000001ff0000, 0x0000000001ff0100, 0x0000000001ff0101, 0x000000000100ffff,
    0x000000000100ff00, 0x00000000010000ff, 0x0000000001000000, 0x0000000001000001,
    0x00000000010001ff, 0x0000000001000100, 0x000000000101ff00, 0x00000000010100ff,
    0x0000000001010000, 0x0000000001010001, 0x0000000001010100, 0x00000001ffffffff,
    0x00000001ffffff00, 0x00000001ffffff01, 0x00000001ffff00ff, 0x00000001ffff0001,
    0x00000001ffff01ff, 0x00000001ffff0100, 0x00000001ff00ff00, 0x00000001ff0000ff,
    0x00000001ff000000, 0x00000001ff0001ff, 0x00000001ff000100, 0x00000001ff01ffff,
    0x00000001ff01ff00, 0x00000001ff01ff01, 0x00000001ff0100ff, 0x00000001ff010000,
    0x00000001ff010001, 0x00000001ff0101ff, 0x00000001ff010100, 0x0000000100ffff00,
    0x0000000100ff0000, 0x0000000100ff0001, 0x0000000100ff01ff, 0x0000000100ff0100,
    0x0000000100ff0101, 0x000000010000ffff, 0x000000010000ff00, 0x000000010000ff01,
    0x00000001000000ff, 0x0000000100000000, 0x0000000100000001, 0x00000001000001ff,
    0x0000000100000100, 0x0000000100000101, 0x000000010001ff00, 0x00000001000100ff,
    0x0000000100010000, 0x0000000100010100, 0x0000000101ffff01, 0x0000000101ff0000,
    0x0000000101ff0001, 0x0000000101ff01ff, 0x0000000101ff0100, 0x0000000101ff0101,
    0x000000010100ff00, 0x0000000101000000, 0x0000000101000101, 0x000000010101ff01,
    0x0000000101010000, 0x0000000101010001, 0x00000001010101ff, 0x0000000101010100,
    0x000001ffffff00ff, 0x000001ffffff0000, 0x000001ffffff0001, 0x000001ffffff0100,
    0x000001ffff00ffff, 0x000001ffff000000, 0x000001ffff0001ff, 0x000001ffff01ff00,
    0x000001ffff010101, 0x000001ff00ff0000, 0x000001ff00ff01ff, 0x000001ff00ff0101,
    0x000001ff0000ff00, 0x000001ff000000ff, 0x000001ff00000000, 0x000001ff00000001,
    0x000001ff000001ff, 0x000001ff00000100, 0x000001ff0001ffff, 0x000001ff0001ff01,
    0x000001ff000100ff, 0x000001ff00010000, 0x000001ff01ffff01, 0x000001ff01ff0100,
    0x000001ff0100ffff, 0x000001ff0100ff01, 0x000001ff01000000, 0x000001ff010001ff,
    0x000001ff0101ff00, 0x000001ff01010100, 0x00000100ffffff00, 0x00000100ffffff01,
    0x00000100ffff0000, 0x00000100ffff0101, 0x00000100ff00ff00, 0x00000100ff0000ff,
    0x00000100ff000000, 0x00000100ff000001, 0x00000100ff000100, 0x00000100ff010000,
    0x0000010000ffff00, 0x0000010000ff00ff, 0x0000010000ff0000, 0x0000010000ff0001,
    0x0000010000ff0100, 0x000001000000ffff, 0x000001000000ff00, 0x000001000000ff01,
    0x00000100000000ff, 0x0000010000000000, 0x0000010000000001, 0x00000100000001ff,
    0x0000010000000100, 0x0000010000000101, 0x000001000001ff00, 0x00000100000100ff,
    0x0000010000010000, 0x0000010000010001, 0x0000010000010100, 0x0000010001ffff00,
    0x0000010001ff0000, 0x0000010001ff0100, 0x000001000100ff00, 0x00000100010000ff,
    0x0000010001000000, 0x0000010001000001, 0x00000100010001ff, 0x0000010001000100,
    0x0000010001010000, 0x00000101ffff00ff, 0x00000101ffff01ff, 0x00000101ff000000,
    0x00000101ff000101, 0x00000101ff01ffff, 0x00000101ff010000, 0x00000101ff010001,
    0x00000101ff010100, 0x0000010100ff0000, 0x0000010100ff01ff, 0x0000010100ff0100,
    0x000001010000ff00, 0x0000010100000000, 0x0000010100000001, 0x00000101000001ff,
    0x0000010100000100, 0x000001010001ff01, 0x0000010100010000, 0x00000101000101ff,
    0x0000010100010101, 0x0000010101ffff00, 0x0000010101ff0101, 0x000001010100ff01,
    0x0000010101000000, 0x0000010101000001, 0x00000101010001ff, 0x0000010101000101,
    0x000001010101ff00, 0x0001ffffffff0000, 0x0001ffffff0000ff, 0x0001ffffff000001,
    0x0001ffffff000100, 0x0001ffffff010000, 0x0001ffff00ff00ff, 0x0001ffff0000ffff,
    0x0001ffff00000000, 0x0001ffff00000001, 0x0001ffff000001ff, 0x0001ffff00000101,
    0x0001ffff0001ff00, 0x0001ffff000100ff, 0x0001ffff00010001, 0x0001ffff00010100,
    0x0001ffff01ffff00, 0x0001ffff01000001, 0x0001ffff01010000, 0x0001ff00ffffff00,
    0x0001ff00ffff00ff, 0x0001ff00ffff0001, 0x0001ff00ffff0100, 0x0001ff00ff00ff01,
    0x0001ff00ff000000, 0x0001ff00ff01ff00, 0x0001ff00ff01ff01, 0x0001ff00ff010001,
    0x0001ff00ff010100, 0x0001ff0000ff0000, 0x0001ff0000ff0100, 0x0001ff000000ff00,
    0x0001ff0000000000, 0x0001ff0000000001, 0x0001ff0000000100, 0x0001ff0000010000,
    0x0001ff0000010001, 0x0001ff0000010101, 0x0001ff0001ff00ff, 0x0001ff0001ff0101,
    0x0001ff000100ff01, 0x0001ff0001000000, 0x0001ff000101ff00, 0x0001ff0001010001,
    0x0001ff0001010100, 0x0001ff01ff00ff00, 0x0001ff01ff000001, 0x0001ff01ff000100,
    0x0001ff0100ffffff, 0x0001ff0100ffff00, 0x0001ff0100ff0001, 0x0001ff0100000000,
    0x0001ff0100000001, 0x0001ff01000001ff, 0x0001ff010001ffff, 0x0001ff0101ff0000,
    0x0001ff010100ff00, 0x0001ff0101000001, 0x0001ff0101010000, 0x000100ffff00ff00,
    0x000100ffff00ff01, 0x000100ffff000000, 0x000100ffff000001, 0x000100ffff000101,
    0x000100ffff01ff00, 0x000100ffff010001, 0x000100ffff010100, 0x000100ff00ffffff,
    0x000100ff00ffff01, 0x000100ff00ff0000, 0x000100ff00ff01ff, 0x000100ff00ff0101,
    0x000100ff0000ff00, 0x000100ff000000ff, 0x000100ff00000000, 0x000100ff00000001,
    0x000100ff00000100, 0x000100ff00000101, 0x000100ff0001ffff, 0x000100ff0001ff01,
    0x000100ff00010000, 0x000100ff01ff00ff, 0x000100ff01ff0000, 0x000100ff01ff0100,
    0x000100ff0100ffff, 0x000100ff0100ff01, 0x000100ff010000ff, 0x000100ff01000000,
    0x000100ff01000001, 0x000100ff010001ff, 0x000100ff01000101, 0x000100ff0101ff00,
    0x000100ff010100ff, 0x000100ff01010100, 0x00010000ffff0000, 0x00010000ffff01ff,
    0x00010000ffff0101, 0x00010000ff00ff00, 0x00010000ff000000, 0x00010000ff000001,
    0x00010000ff000100, 0x0001000000ff00ff, 0x0001000000ff0000, 0x0001000000ff0001,
    0x0001000000ff0100, 0x000100000000ffff, 0x000100000000ff00, 0x00010000000000ff,
    0x0001000000000000, 0x0001000000000001, 0x0001000000000100, 0x000100000001ff00,
    0x00010000000100ff, 0x0001000000010000, 0x0001000000010001, 0x0001000000010100,
    0x0001000001ff0001, 0x0001000001ff0100, 0x0001000001ff0101, 0x000100000100ff00,
    0x0001000001000000, 0x0001000001000001, 0x0001000001000100, 0x0001000001000101,
    0x000100000101ff01, 0x0001000001010000, 0x0001000001010001, 0x00010000010101ff,
    0x00010001ffffff01, 0x00010001ffff0100, 0x00010001ff000000, 0x00010001ff01ffff,
    0x00010001ff010001, 0x00010001ff0101ff, 0x00010001ff010100, 0x0001000100ffffff,
    0x0001000100ff0000, 0x0001000100ff01ff, 0x0001000100ff0101, 0x000100010000ff00,
    0x00010001000000ff, 0x0001000100000000, 0x0001000100000001, 0x00010001000001ff,
    0x0001000100000101, 0x000100010001ffff, 0x0001000100010000, 0x00010001000101ff,
    0x0001000101ffffff, 0x0001000101ffff01, 0x0001000101ff0000, 0x0001000101ff0101,
    0x00010001010000ff, 0x0001000101000001, 0x00010001010001ff, 0x0001000101000100,
    0x000100010101ffff, 0x00010001010100ff, 0x0001000101010001, 0x0001000101010101,
    0x000101ffff000001, 0x000101ffff000100, 0x000101ffff010000, 0x000101ff00ffff00,
    0x000101ff0000ff01, 0x000101ff00000000, 0x000101ff00000101, 0x000101ff0001ff00,
    0x000101ff00010100, 0x000101ff01ff0000, 0x000101ff0100ff00, 0x000101ff010001ff,
    0x000101ff01010001, 0x00010100ffffff00, 0x00010100ffff00ff, 0x00010100ff00ffff,
    0x00010100ff000000, 0x00010100ff01ff00, 0x00010100ff0100ff, 0x00010100ff010001,
    0x00010100ff010100, 0x0001010000ffffff, 0x0001010000ffff00, 0x0001010000ff0000,
    0x0001010000ff0001, 0x0001010000ff01ff, 0x000101000000ff00, 0x00010100000000ff,
    0x0001010000000000, 0x0001010000000001, 0x0001010000000100, 0x000101000001ffff,
    0x0001010000010000, 0x0001010000010101, 0x0001010001ffff01, 0x0001010001ff00ff,
    0x0001010001ff0101, 0x0001010001000000, 0x000101000101ff00, 0x00010100010100ff,
    0x0001010001010000, 0x0001010001010100, 0x00010101ff00ff00, 0x00010101ff000001,
    0x00010101ff0001ff, 0x0001010100ffff00, 0x0001010100ff00ff, 0x0001010100ff0100,
    0x000101010000ffff, 0x0001010100000000, 0x00010101000001ff, 0x0001010100000101,
    0x00010101000100ff, 0x0001010100010000, 0x0001010100010100, 0x0001010101ff0001,
    0x00010101010000ff, 0x00010101010001ff, 0x0001010101000101, 0x0001010101010001,
    0x01ffffffffffffff, 0x01ffffffffffff01, 0x01ffffffffff01ff, 0x01ffffffffff0101,
    0x01ffffffff01ffff, 0x01ffffffff01ff01, 0x01ffffffff0101ff, 0x01ffffffff010101,
    0x01ffffff00ff0000, 0x01ffffff0000ffff, 0x01ffffff0000ff00, 0x01ffffff000000ff,
    0x01ffffff00000001, 0x01ffffff00000100, 0x01ffffff00010000, 0x01ffffff01ffffff,
    0x01ffffff01ffff01, 0x01ffffff01ff01ff, 0x01ffffff01ff0101, 0x01ffffff01000000,
    0x01ffffff0101ffff, 0x01ffffff0101ff01, 0x01ffffff010101ff, 0x01ffffff01010101,
    0x01ffff00ffff0000, 0x01ffff00ff00ff00, 0x01ffff00ff0000ff, 0x01ffff00ff000001,
    0x01ffff00ff000100, 0x01ffff00ff010000, 0x01ffff0000ffff00, 0x01ffff0000ff00ff,
    0x01ffff0000ff0100, 0x01ffff000000ffff, 0x01ffff000000ff01, 0x01ffff0000000000,
    0x01ffff0000000001, 0x01ffff00000001ff, 0x01ffff0000000100, 0x01ffff00000100ff,
    0x01ffff0000010001, 0x01ffff0000010100, 0x01ffff0001ff0000, 0x01ffff0001ff0100,
    0x01ffff00010000ff, 0x01ffff0001000001, 0x01ffff0001000100, 0x01ffff0001010000,
    0x01ffff01ffffffff, 0x01ffff01ffffff01, 0x01ffff01ffff01ff, 0x01ffff01ffff0101,
    0x01ffff01ff000000, 0x01ffff01ff01ffff, 0x01ffff01ff01ff01, 0x01ffff01ff0101ff,
    0x01ffff01ff010101, 0x01ffff010000ff00, 0x01ffff01000000ff, 0x01ffff0100000100,
    0x01ffff0100010000, 0x01ffff0101ffffff, 0x01ffff0101ffff01, 0x01ffff0101ff01ff,
    0x01ffff0101ff0101, 0x01ffff0101000000, 0x01ffff010101ffff, 0x01ffff010101ff01,
    0x01ffff01010101ff, 0x01ffff0101010101, 0x01ff00ffff0000ff, 0x01ff00ffff000100,
    0x01ff00ff00ffff00, 0x01ff00ff00ff00ff, 0x01ff00ff0000ff00, 0x01ff00ff00000000,
    0x01ff00ff00000101, 0x01ff00ff0001ff00, 0x01ff00ff000100ff, 0x01ff00ff00010100,
    0x01ff00ff010000ff, 0x01ff00ff01000100, 0x01ff0000ffffff00, 0x01ff0000ffff0100,
    0x01ff0000ff00ff01, 0x01ff0000ff000000, 0x01ff0000ff000101, 0x01ff0000ff010001,
    0x01ff0000ff010100, 0x01ff000000ffffff, 0x01ff000000ffff00, 0x01ff000000ff0000,
    0x01ff000000ff01ff, 0x01ff00000000ff00, 0x01ff0000000000ff, 0x01ff000000000000,
    0x01ff000000000001, 0x01ff000000000100, 0x01ff000000000101, 0x01ff000000010000,
    0x01ff000000010001, 0x01ff0000000101ff, 0x01ff000000010101, 0x01ff000001ffff00,
    0x01ff000001ff00ff, 0x01ff000001ff0001, 0x01ff000001ff0100, 0x01ff00000100ffff,
    0x01ff00000100ff01, 0x01ff000001000000, 0x01ff0000010001ff, 0x01ff000001010001,
    0x01ff0001ff00ff00, 0x01ff0001ff000001, 0x01ff0001ff000100, 0x01ff0001ff010000,
    0x01ff000100ffff00, 0x01ff000100ff00ff, 0x01ff000100ff0100, 0x01ff000100ff0101,
    0x01ff00010000ffff, 0x01ff000100000000, 0x01ff000100000100, 0x01ff000100000101,
    0x01ff00010001ff00, 0x01ff000100010001, 0x01ff000100010101, 0x01ff000101ff0000,
    0x01ff00010100ff00, 0x01ff000101000101, 0x01ff0001010100ff, 0x01ff01ffffffffff,
    0x01ff01ffffffff01, 0x01ff01ffffff01ff, 0x01ff01ffffff0101, 0x01ff01ffff000000,
    0x01ff01ffff01ffff, 0x01ff01ffff01ff01, 0x01ff01ffff0101ff, 0x01ff01ffff010101,
    0x01ff01ff00ffff00, 0x01ff01ff00ff0000, 0x01ff01ff0000ff00, 0x01ff01ff000000ff,
    0x01ff01ff00000100, 0x01ff01ff00010000, 0x01ff01ff00010100, 0x01ff01ff01ffffff,
    0x01ff01ff01ffff01, 0x01ff01ff01ff01ff, 0x01ff01ff01ff0101, 0x01ff01ff01000000,
    0x01ff01ff0101ffff, 0x01ff01ff0101ff01, 0x01ff01ff010101ff, 0x01ff01ff01010101,
    0x01ff0100ffff0000, 0x01ff0100ffff0001, 0x01ff0100ff00ff00, 0x01ff0100ff0000ff,
    0x01ff0100ff000001, 0x01ff0100ff010000, 0x01ff010000ffff00, 0x01ff010000ff00ff,
    0x01ff010000ff0001, 0x01ff010000ff0100, 0x01ff01000000ffff, 0x01ff01000000ff01,
    0x01ff010000000000, 0x01ff010000000101, 0x01ff01000001ff00, 0x01ff0100000100ff,
    0x01ff010001ff0000, 0x01ff010001000001, 0x01ff010001000100, 0x01ff010001010000,
    0x01ff0101ffffffff, 0x01ff0101ffffff01, 0x01ff0101ffff01ff, 0x01ff0101ffff0101,
    0x01ff0101ff000000, 0x01ff0101ff01ffff, 0x01ff0101ff01ff01, 0x01ff0101ff0101ff,
    0x01ff0101ff010101, 0x01ff010100ff0000, 0x01ff01010000ff00, 0x01ff0101000000ff,
    0x01ff010100000001, 0x01ff010101ffffff, 0x01ff010101ffff01, 0x01ff010101ff01ff,
    0x01ff010101ff0101, 0x01ff010101000000, 0x01ff01010101ffff, 0x01ff01010101ff01,
    0x01ff0101010101ff, 0x01ff010101010101, 0x0100ffffffff0000, 0x0100ffffff00ff00,
    0x0100ffffff000001, 0x0100ffffff0001ff, 0x0100ffffff000100, 0x0100ffffff010000,
    0x0100ffff00ffff00, 0x0100ffff00ff0001, 0x0100ffff00ff0100, 0x0100ffff00000000,
    0x0100ffff000001ff, 0x0100ffff00000101, 0x0100ffff00010100, 0x0100ffff00010101,
    0x0100ffff01ff0000, 0x0100ffff0100ff00, 0x0100ffff010000ff, 0x0100ffff01000001,
    0x0100ffff01000100, 0x0100ffff01010000, 0x0100ff00ffffff00, 0x0100ff00ffff00ff,
    0x0100ff00ffff0001, 0x0100ff00ffff0100, 0x0100ff00ff00ffff, 0x0100ff00ff000000,
    0x0100ff00ff0001ff, 0x0100ff00ff000101, 0x0100ff00ff01ff00, 0x0100ff00ff0100ff,
    0x0100ff00ff010001, 0x0100ff00ff010100, 0x0100ff0000ffffff, 0x0100ff0000ff0000,
    0x0100ff000000ffff, 0x0100ff000000ff00, 0x0100ff00000000ff, 0x0100ff0000000000,
    0x0100ff0000000001, 0x0100ff0000000100, 0x0100ff000001ff01, 0x0100ff0000010000,
    0x0100ff0001ff00ff, 0x0100ff0001ff0001, 0x0100ff000100ff01, 0x0100ff0001000000,
    0x0100ff00010001ff, 0x0100ff000101ff00, 0x0100ff00010100ff, 0x0100ff0001010001,
    0x0100ff0001010100, 0x0100ff01ffff0000, 0x0100ff01ff00ff00, 0x0100ff01ff0000ff,
    0x0100ff01ff000100, 0x0100ff01ff010000, 0x0100ff0100ff00ff, 0x0100ff0100ff0001,
    0x0100ff0100ff0100, 0x0100ff010000ffff, 0x0100ff010000ff01, 0x0100ff0100000000,
    0x0100ff01000001ff, 0x0100ff0100010001, 0x0100ff0100010100, 0x0100ff0101ff0000,
    0x0100ff01010000ff, 0x0100ff0101000001, 0x0100ff0101010100, 0x010000ffffffff00,
    0x010000ffffff00ff, 0x010000ffffff0001, 0x010000ffff00ffff, 0x010000ffff000000,
    0x010000ffff0001ff, 0x010000ffff010001, 0x010000ff00ffffff, 0x010000ff00ff0101,
    0x010000ff0000ff00, 0x010000ff000000ff, 0x010000ff00000000, 0x010000ff00000001,
    0x010000ff000001ff, 0x010000ff00000100, 0x010000ff0001ffff, 0x010000ff0001ff00,
    0x010000ff0001ff01, 0x010000ff00010000, 0x010000ff01ff00ff, 0x010000ff01ff0001,
    0x010000ff0100ff01, 0x010000ff010000ff, 0x010000ff01000000, 0x010000ff010001ff,
    0x010000ff0101ff00, 0x010000ff01010100, 0x01000000ffffffff, 0x01000000ffff0000,
    0x01000000ffff01ff, 0x01000000ffff0101, 0x01000000ff00ffff, 0x01000000ff00ff00,
    0x01000000ff0000ff, 0x01000000ff000000, 0x01000000ff000001, 0x01000000ff000100,
    0x01000000ff01ff00, 0x01000000ff010000, 0x01000000ff010100, 0x01000000ff010101,
    0x0100000000ffff00, 0x0100000000ff00ff, 0x0100000000ff0000, 0x0100000000ff0001,
    0x0100000000ff0100, 0x010000000000ffff, 0x010000000000ff00, 0x010000000000ff01,
    0x01000000000000ff, 0x0100000000000000, 0x0100000000000001, 0x01000000000001ff,
    0x0100000000000100, 0x0100000000000101, 0x010000000001ff00, 0x01000000000100ff,
    0x0100000000010000, 0x0100000000010001, 0x0100000000010100, 0x0100000001ffff00,
    0x0100000001ff0000, 0x0100000001ff01ff, 0x010000000100ff00, 0x010000000100ff01,
    0x01000000010000ff, 0x0100000001000000, 0x0100000001000001, 0x0100000001000100,
    0x0100000001000101, 0x010000000101ffff, 0x010000000101ff01, 0x0100000001010000,
    0x01000000010101ff, 0x0100000001010101, 0x01000001ffffff00, 0x01000001ffff00ff,
    0x01000001ff00ffff, 0x01000001ff000000, 0x01000001ff000100, 0x01000001ff01ffff,
    0x01000001ff010001, 0x01000001ff010100, 0x0100000100ff0000, 0x0100000100ff01ff,
    0x0100000100ff0100, 0x010000010000ff00, 0x010000010000ff01, 0x0100000100000000,
    0x0100000100000001, 0x0100000100000100, 0x0100000100010000, 0x01000001000101ff,
    0x0100000101ffff01, 0x0100000101ff00ff, 0x0100000101ff0100, 0x0100000101ff0101,
    0x010000010100ff01, 0x01000001010000ff, 0x0100000101000000, 0x01000001010100ff,
    0x0100000101010001, 0x0100000101010100, 0x010001ffffff0000, 0x010001ffff000001,
    0x010001ffff000100, 0x010001ffff010000, 0x010001ff00ffff00, 0x010001ff00ff0001,
    0x010001ff0000ffff, 0x010001ff0000ff01, 0x010001ff00000000, 0x010001ff00000001,
    0x010001ff00000101, 0x010001ff000100ff, 0x010001ff00010000, 0x010001ff01ff0000,
    0x010001ff0100ff00, 0x010001ff01000001, 0x010001ff01000100, 0x010001ff01010000,
    0x01000100ffff00ff, 0x01000100ffff0001, 0x01000100ffff0100, 0x01000100ff00ffff,
    0x01000100ff00ff01, 0x01000100ff000000, 0x01000100ff0001ff, 0x01000100ff000101,
    0x01000100ff01ffff, 0x01000100ff01ff00, 0x01000100ff0100ff, 0x01000100ff010001,
    0x0100010000ffffff, 0x0100010000ffff01, 0x0100010000ff0000, 0x0100010000ff01ff,
    0x0100010000ff0101, 0x010001000000ff00, 0x01000100000000ff, 0x0100010000000000,
    0x0100010000000001, 0x0100010000000100, 0x010001000001ff01, 0x0100010000010000,
    0x0100010000010001, 0x0100010000010101, 0x0100010001ffff00, 0x0100010001ff00ff,
    0x010001000100ffff, 0x010001000100ff01, 0x0100010001000000, 0x0100010001000101,
    0x010001000101ff00, 0x0100010001010001, 0x01000101ffff0000, 0x01000101ff000000,
    0x01000101ff010000, 0x0100010100ff00ff, 0x0100010100ff0001, 0x0100010100ff0100,
    0x010001010000ffff, 0x0100010100000000, 0x01000101000001ff, 0x010001010001ff00,
    0x0100010101ff0000, 0x010001010100ff00, 0x01000101010000ff, 0x0100010101000000,
    0x0100010101000001, 0x0101ffffffffffff, 0x0101ffffffffff01, 0x0101ffffffff01ff,
    0x0101ffffffff0101, 0x0101ffffff000000, 0x0101ffffff01ffff, 0x0101ffffff01ff01,
    0x0101ffffff0101ff, 0x0101ffffff010101, 0x0101ffff00ff0000, 0x0101ffff0000ff00,
    0x0101ffff000000ff, 0x0101ffff00000001, 0x0101ffff00000100, 0x0101ffff01ffffff,
    0x0101ffff01ffff01, 0x0101ffff01ff01ff, 0x0101ffff01ff0101, 0x0101ffff01000000,
    0x0101ffff0101ffff, 0x0101ffff0101ff01, 0x0101ffff010101ff, 0x0101ffff01010101,
    0x0101ff00ffff0000, 0x0101ff00ffff0100, 0x0101ff00ff00ff00, 0x0101ff00ff0000ff,
    0x0101ff00ff000001, 0x0101ff00ff000100, 0x0101ff00ff000101, 0x0101ff0000ff0001,
    0x0101ff0000ff0100, 0x0101ff000000ff00, 0x0101ff0000000000, 0x0101ff00000001ff,
    0x0101ff0000000101, 0x0101ff000001ff00, 0x0101ff00000100ff, 0x0101ff0001ff0000,
    0x0101ff000100ffff, 0x0101ff000100ff01, 0x0101ff0001000001, 0x0101ff0001000100,
    0x0101ff01ffffff01, 0x0101ff01ffff01ff, 0x0101ff01ffff0101, 0x0101ff01ff00ffff,
    0x0101ff01ff000100, 0x0101ff01ff01ff01, 0x0101ff01ff0101ff, 0x0101ff01ff010101,
    0x0101ff0100ff0000, 0x0101ff010000ff00, 0x0101ff0100000001, 0x0101ff0100000100,
    0x0101ff0100010000, 0x0101ff0101ffffff, 0x0101ff0101ffff01, 0x0101ff0101ff01ff,
    0x0101ff0101ff0101, 0x0101ff0101000000, 0x0101ff010101ffff, 0x0101ff010101ff01,
    0x0101ff01010101ff, 0x0101ff0101010101, 0x010100ffff000100, 0x010100ffff010000,
    0x010100ff00ffff00, 0x010100ff00ff00ff, 0x010100ff0000ffff, 0x010100ff000000ff,
    0x010100ff00000000, 0x010100ff000001ff, 0x010100ff00000101, 0x010100ff0001ff00,
    0x010100ff00010000, 0x010100ff00010001, 0x010100ff000101ff, 0x010100ff00010100,
    0x010100ff01ff0000, 0x01010000ffff0001, 0x01010000ffff0100, 0x01010000ff00ffff,
    0x01010000ff00ff01, 0x01010000ff000000, 0x01010000ff0001ff, 0x01010000ff010001,
    0x01010000ff010100, 0x0101000000ffff01, 0x0101000000ff0000, 0x010100000000ff00,
    0x01010000000000ff, 0x0101000000000000, 0x0101000000000001, 0x0101000000000100,
    0x0101000000010000, 0x0101000000010101, 0x0101000001ffff00, 0x0101000001ff00ff,
    0x0101000001ff0000, 0x0101000001ff0001, 0x0101000001ff0100, 0x010100000100ff01,
    0x0101000001000000, 0x01010000010001ff, 0x01010001ffff0000, 0x01010001ff00ff00,
    0x01010001ff000001, 0x01010001ff000101, 0x01010001ff01ff00, 0x01010001ff010000,
    0x0101000100ff00ff, 0x0101000100ff0001, 0x0101000100ff0101, 0x010100010000ff01,
    0x0101000100000000, 0x0101000100000001, 0x01010001000001ff, 0x010100010001ffff,
    0x010100010001ff01, 0x0101000101ff0001, 0x010100010100ffff, 0x0101000101000000,
    0x0101000101000001, 0x0101000101000100, 0x010100010101ff00, 0x01010001010100ff,
    0x0101000101010001, 0x010101ffffffffff, 0x010101ffffffff01, 0x010101ffffff01ff,
    0x010101ffffff0101, 0x010101ffff01ffff, 0x010101ffff01ff01, 0x010101ffff0101ff,
    0x010101ffff010101, 0x010101ff0000ff00, 0x010101ff000000ff, 0x010101ff00000001,
    0x010101ff00000100, 0x010101ff01ffffff, 0x010101ff01ffff01, 0x010101ff01ff01ff,
    0x010101ff01ff0101, 0x010101ff01000000, 0x010101ff0101ffff, 0x010101ff0101ff01,
    0x010101ff010101ff, 0x010101ff01010101, 0x01010100ffff0000, 0x01010100ff0000ff,
    0x01010100ff000100, 0x01010100ff01ff00, 0x01010100ff010000, 0x0101010000ffff00,
    0x010101000000ffff, 0x0101010000000000, 0x0101010000000101, 0x010101000001ff00,
    0x0101010000010001, 0x0101010000010100, 0x010101000100ffff, 0x0101010001000001,
    0x01010101ffffffff, 0x01010101ffffff01, 0x01010101ffff01ff, 0x01010101ffff0101,
    0x01010101ff01ffff, 0x01010101ff01ff01, 0x01010101ff0101ff, 0x01010101ff010101,
    0x010101010000ff00, 0x01010101000000ff, 0x0101010100000001, 0x0101010101ffffff,
    0x0101010101ffff01, 0x0101010101ff01ff, 0x0101010101ff0101, 0x0101010101000000,
    0x010101010101ffff, 0x010101010101ff01, 0x01010101010101ff, 0x0101010101010101,
];

/// Compact GPU lookup buffer size (`IqTables` in `shaders/iq_gemv.metal`):
/// `256*8 + 512*8 + 1024*8 + 256*4 + 512*4 + 2048*2 = 21,504` bytes (`21.0 KB`).
pub const IQ_TABLES_GPU_BYTES: usize = 256 * 8 + 512 * 8 + 1024 * 8 + 256 * 4 + 512 * 4 + 2048 * 2;

/// Build the packed 21.0 KB GPU `IqTables` buffer matching `struct IqTables` in `shaders/iq_gemv.metal`:
/// - `[0..2048)`:      `iq2xxs_grid[256]` (`u64` / `uint2`)
/// - `[2048..6144)`:   `iq2xs_grid[512]`  (`u64` / `uint2`)
/// - `[6144..14336)`:  `iq2s_grid[1024]`  (`u64` / `uint2`)
/// - `[14336..15360)`: `iq3xxs_grid[256]` (`u32`)
/// - `[15360..17408)`: `iq3s_grid[512]`   (`u32`)
/// - `[17408..21504)`: `iq1s_grid[2048]`  (`u16`, 8 × 2-bit codes `(elem + 1) in {0, 1, 2}`)
pub fn build_iq_tables_gpu_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(IQ_TABLES_GPU_BYTES);
    for &v in &IQ2XXS_GRID {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &IQ2XS_GRID {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &IQ2S_GRID {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &IQ3XXS_GRID {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &IQ3S_GRID {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &g64 in &IQ1S_GRID {
        let mut packed = 0u16;
        for j in 0..8usize {
            let elem = ((g64 >> (8 * j)) as u8) as i8;
            debug_assert!((-1..=1).contains(&elem));
            packed |= ((elem + 1) as u16) << (2 * j);
        }
        out.extend_from_slice(&packed.to_le_bytes());
    }
    debug_assert_eq!(out.len(), IQ_TABLES_GPU_BYTES);
    out
}

/// Exact GGML row dequantizer into `f32` covering `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`,
/// `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, and `IQ1_M`.
pub fn dequant_row_f32(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let cols = out.len();
    let expected_bytes = ty.checked_row_bytes(cols)?;
    if src.len() != expected_bytes {
        bail!(
            "dequant_row_f32({ty:?}) src len {} != expected {expected_bytes} for {cols} cols",
            src.len()
        );
    }
    match ty {
        GgmlType::F32 => {
            for (dst_v, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                *dst_v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst_v, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst_v = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (dst_v, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst_v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dst = &mut out[b * 32..(b + 1) * 32];
                for l in 0..32usize {
                    dst[l] = d * ((blk[2 + l] as i8) as f32);
                }
            }
        }
        GgmlType::Q4_K => {
            dequant_q4k_row_f32(src, out);
        }
        GgmlType::Q5_K => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 176..(b + 1) * 176];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for j in 0..4usize {
                    let (sc0, m0) = get_scale_min_k4(2 * j, scales);
                    let d1 = d * (sc0 as f32);
                    let m1 = dmin * (m0 as f32);
                    let (sc1, m1_u) = get_scale_min_k4(2 * j + 1, scales);
                    let d2 = d * (sc1 as f32);
                    let m2 = dmin * (m1_u as f32);

                    let u1 = 1u8 << (2 * j);
                    let u2 = 2u8 << (2 * j);
                    let ql = &qs[j * 32..(j + 1) * 32];
                    let base = j * 64;
                    for l in 0..32usize {
                        let q_lo = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q_hi = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[base + l] = d1 * (q_lo as f32) - m1;
                        dst[base + 32 + l] = d2 * (q_hi as f32) - m2;
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 210..(b + 1) * 210];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];
                for half_idx in 0..2usize {
                    let ql = &ql_all[half_idx * 64..(half_idx + 1) * 64];
                    let qh = &qh_all[half_idx * 32..(half_idx + 1) * 32];
                    let sc = &sc_all[half_idx * 8..(half_idx + 1) * 8];
                    let y = &mut dst[half_idx * 128..(half_idx + 1) * 128];
                    for l in 0..32usize {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                        y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                        y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                        y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                        y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            let n_blocks = cols / 32;
            for b in 0..n_blocks {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..18];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16usize {
                    dst[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                    dst[16 + j] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::IQ4_XS => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 136..(b + 1) * 136];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib in 0..8usize {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let y = &mut dst[ib * 32..(ib + 1) * 32];
                    for j in 0..16usize {
                        y[j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                        y[16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
                    }
                }
            }
        }
        GgmlType::IQ3_S => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 110..(b + 1) * 110];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib32 in 0..8usize {
                    let sc_nib = (scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0F;
                    let db = d * (1 + 2 * (sc_nib as i32)) as f32;
                    let qh_b = qh[ib32] as usize;
                    let qs_sub = &qs[ib32 * 8..(ib32 + 1) * 8];
                    let sg_sub = &signs[ib32 * 4..(ib32 + 1) * 4];
                    let y = &mut dst[ib32 * 32..(ib32 + 1) * 32];
                    for l in 0..4usize {
                        let idx1 = (qs_sub[2 * l] as usize) | (((qh_b >> (2 * l)) & 1) << 8);
                        let idx2 =
                            (qs_sub[2 * l + 1] as usize) | (((qh_b >> (2 * l + 1)) & 1) << 8);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let s = sg_sub[l];
                        for j in 0..4usize {
                            let s1 = if (s & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (s & KMASK_IQ2XS[4 + j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            y[l * 8 + j] = db * (g1[j] as f32) * s1;
                            y[l * 8 + 4 + j] = db * (g2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        GgmlType::IQ3_XXS => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 98..(b + 1) * 98];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let sc_sg = &blk[66..98];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib32 in 0..8usize {
                    let aux32 = u32::from_le_bytes([
                        sc_sg[4 * ib32],
                        sc_sg[4 * ib32 + 1],
                        sc_sg[4 * ib32 + 2],
                        sc_sg[4 * ib32 + 3],
                    ]);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    let qs_sub = &qs[ib32 * 8..(ib32 + 1) * 8];
                    let y = &mut dst[ib32 * 32..(ib32 + 1) * 32];
                    for l in 0..4usize {
                        let s = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs_sub[2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs_sub[2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4usize {
                            let s1 = if (s & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (s & KMASK_IQ2XS[4 + j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            y[l * 8 + j] = db * (g1[j] as f32) * s1;
                            y[l * 8 + 4 + j] = db * (g2[j] as f32) * s2;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_S => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 82..(b + 1) * 82];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let signs = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib32 in 0..8usize {
                    let db0 = d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25;
                    let db1 = d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25;
                    let qh_b = qh[ib32] as usize;
                    let qs_sub = &qs[ib32 * 4..(ib32 + 1) * 4];
                    let sg_sub = &signs[ib32 * 4..(ib32 + 1) * 4];
                    let y = &mut dst[ib32 * 32..(ib32 + 1) * 32];
                    for l in 0..4usize {
                        let dl = if l < 2 { db0 } else { db1 };
                        let idx = (qs_sub[l] as usize) | (((qh_b >> (2 * l)) & 3) << 8);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let s = sg_sub[l];
                        for j in 0..8usize {
                            let sgn = if (s & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            y[l * 8 + j] = dl * (grid[j] as f32) * sgn;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_XS => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 74..(b + 1) * 74];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let scales = &blk[66..74];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib32 in 0..8usize {
                    let db0 = d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25;
                    let db1 = d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25;
                    let y = &mut dst[ib32 * 32..(ib32 + 1) * 32];
                    for l in 0..4usize {
                        let dl = if l < 2 { db0 } else { db1 };
                        let off = (ib32 * 4 + l) * 2;
                        let q16 = u16::from_le_bytes([qs[off], qs[off + 1]]);
                        let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                        let s = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                        for j in 0..8usize {
                            let sgn = if (s & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            y[l * 8 + j] = dl * (grid[j] as f32) * sgn;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_XXS => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 66..(b + 1) * 66];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib32 in 0..8usize {
                    let p8 = &qs[ib32 * 8..(ib32 + 1) * 8];
                    let aux1 = u32::from_le_bytes([p8[4], p8[5], p8[6], p8[7]]);
                    let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
                    let y = &mut dst[ib32 * 32..(ib32 + 1) * 32];
                    for l in 0..4usize {
                        let grid = IQ2XXS_GRID[p8[l] as usize].to_le_bytes();
                        let s = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8usize {
                            let sgn = if (s & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            y[l * 8 + j] = db * (grid[j] as f32) * sgn;
                        }
                    }
                }
            }
        }
        GgmlType::IQ1_S => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 50..(b + 1) * 50];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let qh = &blk[34..50];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib in 0..8usize {
                    let qh_w = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
                    let dl = d * (2 * (((qh_w >> 12) & 7) as i32) + 1) as f32;
                    let delta = if (qh_w & 0x8000) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    };
                    let y = &mut dst[ib * 32..(ib + 1) * 32];
                    for l in 0..4usize {
                        let idx = (qs[ib * 4 + l] as usize) | ((((qh_w >> (3 * l)) & 7) as usize) << 8);
                        let grid = IQ1S_GRID[idx].to_le_bytes();
                        for j in 0..8usize {
                            y[l * 8 + j] = dl * ((grid[j] as i8) as f32 + delta);
                        }
                    }
                }
            }
        }
        GgmlType::IQ1_M => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                let blk = &src[b * 56..(b + 1) * 56];
                let qs = &blk[0..32];
                let qh = &blk[32..48];
                let sc = [
                    u16::from_le_bytes([blk[48], blk[49]]),
                    u16::from_le_bytes([blk[50], blk[51]]),
                    u16::from_le_bytes([blk[52], blk[53]]),
                    u16::from_le_bytes([blk[54], blk[55]]),
                ];
                let d_bits = (sc[0] >> 12)
                    | ((sc[1] >> 8) & 0x00F0)
                    | ((sc[2] >> 4) & 0x0F00)
                    | (sc[3] & 0xF000);
                let d = f16::from_bits(d_bits).to_f32();
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];

                for ib in 0..8usize {
                    let sc_w = sc[ib / 2];
                    let sh = 6 * (ib % 2);
                    let dl1 = d * (2 * (((sc_w >> sh) & 7) as i32) + 1) as f32;
                    let dl2 = d * (2 * (((sc_w >> (sh + 3)) & 7) as i32) + 1) as f32;
                    let qh0 = qh[2 * ib] as usize;
                    let qh1 = qh[2 * ib + 1] as usize;
                    let idxs = [
                        (qs[4 * ib] as usize) | ((qh0 << 8) & 0x700),
                        (qs[4 * ib + 1] as usize) | ((qh0 << 4) & 0x700),
                        (qs[4 * ib + 2] as usize) | ((qh1 << 8) & 0x700),
                        (qs[4 * ib + 3] as usize) | ((qh1 << 4) & 0x700),
                    ];
                    let deltas = [
                        if (qh0 & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                        if (qh0 & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                        if (qh1 & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                        if (qh1 & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    ];
                    let y = &mut dst[ib * 32..(ib + 1) * 32];
                    for l in 0..4usize {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let grid = IQ1S_GRID[idxs[l]].to_le_bytes();
                        let delta = deltas[l];
                        for j in 0..8usize {
                            y[l * 8 + j] = dl * ((grid[j] as i8) as f32 + delta);
                        }
                    }
                }
            }
        }
        GgmlType::Q2_0 => {
            let n_blocks = cols / 64;
            for b in 0..n_blocks {
                let blk = &src[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..18];
                let dst = &mut out[b * 64..(b + 1) * 64];
                for j in 0..64usize {
                    let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                    // 00=-1, 01=0, 10=+1, 11=+2
                    dst[j] = ((q as i32) - 1) as f32 * d;
                }
            }
        }
        GgmlType::PhaseQ3 => {
            let n_blocks = cols / 64;
            for b in 0..n_blocks {
                let blk = &src[b * 26..(b + 1) * 26];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let ql = &blk[2..18];
                let qh = &blk[18..26];
                let dst = &mut out[b * 64..(b + 1) * 64];
                for j in 0..64usize {
                    let lo = (ql[j >> 2] >> ((j & 3) << 1)) & 3;
                    let hi = (qh[j >> 3] >> (j & 7)) & 1;
                    dst[j] = d * PHASE_Q3_LEVELS[(lo | (hi << 2)) as usize];
                }
            }
        }
        other => bail!("dequant_row_f32 does not support GGML type {other:?}"),
    }
    Ok(())
}

/// Optimal 3-bit Gaussian Lloyd-Max reconstruction levels for `PhaseWeight H64+Stein`
/// (`GGML_TYPE_PHASE_Q3 = 44`, 26 bytes / 64 weights = 3.25 bpw).
pub const PHASE_Q3_LEVELS: [f32; 8] = [
    -2.1519457, -1.3439092, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439092, 2.1519457,
];

/// In-place pure Sylvester 64-element Walsh-Hadamard transform scaled by `1/8 = 0.125`
/// (no sign flips, involutory `H64^2 = I`), applied to each 64-element block of `x`.
pub fn fwht_64_cpu(x: &mut [f32]) {
    assert!(
        x.len().is_multiple_of(64),
        "fwht_64_cpu requires slice length ({}) to be a multiple of 64",
        x.len()
    );
    for chunk in x.chunks_exact_mut(64) {
        let mut step = 1usize;
        while step < 64 {
            for i in (0..64).step_by(step * 2) {
                for j in 0..step {
                    let a = chunk[i + j];
                    let b = chunk[i + j + step];
                    chunk[i + j] = a + b;
                    chunk[i + j + step] = a - b;
                }
            }
            step *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= 0.125;
        }
    }
}

/// Exact GGML row dequantizer into round-to-nearest-even `bf16` (`u16`) covering all types
/// supported by [`dequant_row_f32`].
pub fn dequant_row_bf16(ty: GgmlType, src: &[u8], out: &mut [u16]) -> Result<()> {
    match ty {
        GgmlType::Q4_K => {
            let expected = ty.checked_row_bytes(out.len())?;
            if src.len() != expected {
                bail!(
                    "dequant_row_bf16(Q4_K) src len {} != expected {expected}",
                    src.len()
                );
            }
            dequant_q4k_row_bf16(src, out);
            Ok(())
        }
        GgmlType::BF16 => {
            let expected = ty.checked_row_bytes(out.len())?;
            if src.len() != expected {
                bail!(
                    "dequant_row_bf16(BF16) src len {} != expected {expected}",
                    src.len()
                );
            }
            for (dst_v, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *dst_v = u16::from_le_bytes([c[0], c[1]]);
            }
            Ok(())
        }
        other => {
            let cols = out.len();
            let mut stack_f32 = [0.0f32; 8192];
            let mut heap_f32;
            let tmp: &mut [f32] = if cols <= stack_f32.len() {
                &mut stack_f32[..cols]
            } else {
                heap_f32 = vec![0.0f32; cols];
                &mut heap_f32
            };
            dequant_row_f32(other, src, tmp)?;
            for (dst_v, &v) in out.iter_mut().zip(tmp.iter()) {
                *dst_v = f32_to_bf16_rne(v);
            }
            Ok(())
        }
    }
}

/// Direct uncached SSD reader (`O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD=0`) for row-level embedding /
/// selector lookups and parallel `QD=4` layer streaming directly into Metal staging buffers.
pub struct GgufSsdReader {
    fd: libc::c_int,
    data_start: u64,
    file_size: u64,
}

impl Drop for GgufSsdReader {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

impl GgufSsdReader {
    /// Open an uncached `F_NOCACHE` reader for a parsed [`GgufFile`].
    pub fn open(gguf: &GgufFile) -> Result<Self> {
        Self::open_path(gguf.path(), gguf.data_start)
    }

    /// Open `path` directly with `O_RDONLY`, `F_NOCACHE=1`, and `F_RDAHEAD=0`.
    pub fn open_path(path: impl AsRef<Path>, data_start: u64) -> Result<Self> {
        let path = path.as_ref();
        let file_size = fs::metadata(path)
            .with_context(|| format!("Failed to stat '{}' for SSD streaming", path.display()))?
            .len();
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("Invalid path '{}'", path.display()))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            bail!(
                "Failed to open '{}' for F_NOCACHE GGUF streaming: {}",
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
            fd,
            data_start,
            file_size,
        })
    }

    /// Byte offset of the GGUF tensor data section.
    #[inline]
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// Total file size in bytes.
    #[inline]
    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Read exact bytes at absolute `file_offset` via uncached `pread`.
    #[inline]
    pub fn pread_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        pread_exact(self.fd, dst, file_offset as libc::off_t)
    }

    /// Read and dequantize rows (`row_ids`) of ANY supported [`GgmlType`] (e.g. `IQ3_XXS`, `Q4_K`,
    /// `Q5_K`, `Q6_K`, `IQ2_*`, `IQ3_*`, `IQ4_*`, `IQ1_*`, `Q8_0`, `BF16`, `F16`, `F32`) from
    /// `tensor` directly into `dst_bf16` (`[row_ids.len(), n_cols]`).
    ///
    /// Uses stack scratch (`<= 8192` B raw, zero heap allocation for `hidden=6656`) and
    /// parallelizes across deduplicated sorted rows with Rayon when `row_ids.len() >= 16`.
    pub fn read_rows_bf16(
        &self,
        tensor: &GgufTensorInfo,
        row_ids: &[u32],
        dst_bf16: &mut [u16],
    ) -> Result<()> {
        if !tensor.dtype.supports_row_dequant() {
            bail!(
                "read_rows_bf16 does not support dtype {:?} for tensor '{}'",
                tensor.dtype,
                tensor.name
            );
        }
        let n_cols = tensor.n_cols();
        let n_rows = tensor.n_rows();
        let row_bytes = tensor.row_bytes();
        let dtype = tensor.dtype;
        let needed = row_ids
            .len()
            .checked_mul(n_cols)
            .ok_or_else(|| anyhow!("read_rows_bf16 output size overflow"))?;
        if dst_bf16.len() < needed {
            bail!(
                "read_rows_bf16 dst_bf16 len {} < required {needed}",
                dst_bf16.len()
            );
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        for &rid in row_ids {
            if (rid as usize) >= n_rows {
                bail!(
                    "Row ID {rid} out of range for tensor '{}' (n_rows={n_rows})",
                    tensor.name
                );
            }
        }

        let raw_fd = self.fd;
        let base_off = self.data_start + tensor.offset;

        let read_and_decode = |row_id: usize, dst_row: &mut [u16]| -> Result<()> {
            let mut stack_buf = [0u8; 8192];
            let mut heap_buf;
            let raw_buf: &mut [u8] = if row_bytes <= stack_buf.len() {
                &mut stack_buf[..row_bytes]
            } else {
                heap_buf = vec![0u8; row_bytes];
                &mut heap_buf
            };
            let off = base_off + (row_id as u64) * (row_bytes as u64);
            pread_exact(raw_fd, raw_buf, off as libc::off_t)?;
            dequant_row_bf16(dtype, raw_buf, dst_row)
        };

        if row_ids.len() >= 16 {
            let mut uniq: Vec<usize> = row_ids.iter().map(|&r| r as usize).collect();
            uniq.sort_unstable();
            uniq.dedup();

            let mut uniq_decoded = vec![0u16; uniq.len() * n_cols];
            uniq_decoded
                .par_chunks_exact_mut(n_cols)
                .zip(uniq.par_iter())
                .try_for_each(|(dst_row, &rid)| read_and_decode(rid, dst_row))?;

            dst_bf16[..needed]
                .par_chunks_exact_mut(n_cols)
                .zip(row_ids.par_iter())
                .for_each(|(dst_row, &rid)| {
                    let pos = uniq
                        .binary_search(&(rid as usize))
                        .expect("deduplicated row_id missing");
                    dst_row.copy_from_slice(&uniq_decoded[pos * n_cols..(pos + 1) * n_cols]);
                });
        } else {
            for (i, &rid) in row_ids.iter().enumerate() {
                read_and_decode(rid as usize, &mut dst_bf16[i * n_cols..(i + 1) * n_cols])?;
            }
        }
        Ok(())
    }

    /// Read and dequantize `Q4_K` rows (`row_ids`) from `tensor` directly into `dst_bf16`
    /// (`[row_ids.len(), n_cols]`).
    pub fn read_q4k_rows_bf16(
        &self,
        tensor: &GgufTensorInfo,
        row_ids: &[u32],
        dst_bf16: &mut [u16],
    ) -> Result<()> {
        if tensor.dtype != GgmlType::Q4_K {
            bail!(
                "read_q4k_rows_bf16 expected Q4_K tensor '{}', got {:?}",
                tensor.name,
                tensor.dtype
            );
        }
        self.read_rows_bf16(tensor, row_ids, dst_bf16)
    }

    /// Read and convert `BF16` rows (`row_ids`) from `tensor` directly into `dst_f32`
    /// (`[row_ids.len(), n_cols]`), used e.g. for SSD-streamed DFlash-2
    /// `selector_predecessor` / `selector_successor` lookups.
    pub fn read_bf16_rows_f32(
        &self,
        tensor: &GgufTensorInfo,
        row_ids: &[u32],
        dst_f32: &mut [f32],
    ) -> Result<()> {
        if tensor.dtype != GgmlType::BF16 {
            bail!(
                "read_bf16_rows_f32 expected BF16 tensor '{}', got {:?}",
                tensor.name,
                tensor.dtype
            );
        }
        let n_cols = tensor.n_cols();
        let n_rows = tensor.n_rows();
        let row_bytes = tensor.row_bytes();
        let needed = row_ids
            .len()
            .checked_mul(n_cols)
            .ok_or_else(|| anyhow!("read_bf16_rows_f32 output size overflow"))?;
        if dst_f32.len() < needed {
            bail!(
                "read_bf16_rows_f32 dst_f32 len {} < required {needed}",
                dst_f32.len()
            );
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        for &rid in row_ids {
            if (rid as usize) >= n_rows {
                bail!(
                    "Row ID {rid} out of range for tensor '{}' (n_rows={n_rows})",
                    tensor.name
                );
            }
        }

        let raw_fd = self.fd;
        let base_off = self.data_start + tensor.offset;

        let read_and_decode = |row_id: usize, dst_row: &mut [f32]| -> Result<()> {
            let mut stack_buf = [0u8; 4096];
            let mut heap_buf;
            let raw_buf: &mut [u8] = if row_bytes <= stack_buf.len() {
                &mut stack_buf[..row_bytes]
            } else {
                heap_buf = vec![0u8; row_bytes];
                &mut heap_buf
            };
            let off = base_off + (row_id as u64) * (row_bytes as u64);
            pread_exact(raw_fd, raw_buf, off as libc::off_t)?;
            for (dst_v, bytes) in dst_row.iter_mut().zip(raw_buf.chunks_exact(2)) {
                *dst_v = bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            }
            Ok(())
        };

        if row_ids.len() >= 16 {
            let mut uniq: Vec<usize> = row_ids.iter().map(|&r| r as usize).collect();
            uniq.sort_unstable();
            uniq.dedup();

            let mut uniq_decoded = vec![0.0f32; uniq.len() * n_cols];
            uniq_decoded
                .par_chunks_exact_mut(n_cols)
                .zip(uniq.par_iter())
                .try_for_each(|(dst_row, &rid)| read_and_decode(rid, dst_row))?;

            dst_f32[..needed]
                .par_chunks_exact_mut(n_cols)
                .zip(row_ids.par_iter())
                .for_each(|(dst_row, &rid)| {
                    let pos = uniq
                        .binary_search(&(rid as usize))
                        .expect("deduplicated row_id missing");
                    dst_row.copy_from_slice(&uniq_decoded[pos * n_cols..(pos + 1) * n_cols]);
                });
        } else {
            for (i, &rid) in row_ids.iter().enumerate() {
                read_and_decode(rid as usize, &mut dst_f32[i * n_cols..(i + 1) * n_cols])?;
            }
        }
        Ok(())
    }

    /// Stream a contiguous file span `[file_offset .. file_offset + dst.len()]` directly into `dst`
    /// (such as a double-buffered Metal staging buffer) using 4–8 MiB chunks and parallel `pread`s
    /// on `pool` (e.g. a `QD=4` Rayon pool).
    pub fn pread_span_parallel(
        &self,
        file_offset: u64,
        dst: &mut [u8],
        pool: &rayon::ThreadPool,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = file_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| anyhow!("pread_span_parallel range overflow"))?;
        if end > self.file_size {
            bail!(
                "pread_span_parallel [{file_offset}..{end}] exceeds file size ({})",
                self.file_size
            );
        }

        let raw_fd = self.fd;
        let use_aligned = aligned_nocache_enabled();
        let read_chunk = |off: u64, chunk: &mut [u8]| -> Result<()> {
            if use_aligned {
                pread_aligned_nocache(raw_fd, off, chunk).with_context(|| {
                    format!(
                        "pread_aligned_nocache failed on GGUF fd {raw_fd} at offset {off} (len={})",
                        chunk.len()
                    )
                })
            } else {
                pread_exact(raw_fd, chunk, off as libc::off_t)
            }
        };

        if dst.len() <= PREAD_CHUNK_BYTES {
            return read_chunk(file_offset, dst);
        }

        let chunk_bytes = if dst.len() >= 32 * 1024 * 1024 {
            PREAD_LARGE_CHUNK_BYTES
        } else {
            PREAD_CHUNK_BYTES
        };

        pool.install(|| {
            dst.par_chunks_mut(chunk_bytes)
                .enumerate()
                .try_for_each(|(idx, chunk)| {
                    let chunk_off = file_offset + (idx as u64) * (chunk_bytes as u64);
                    read_chunk(chunk_off, chunk)
                })
        })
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
            bail!("pread failed on GGUF fd {fd} at offset {offset}: {err}");
        }
        if n == 0 {
            bail!("Unexpected EOF on GGUF pread fd {fd} at offset {offset}");
        }
        let nu = n as usize;
        buf = &mut buf[nu..];
        offset += n as libc::off_t;
    }
    Ok(())
}

// ============================================================================
// 4. Muse Glimmer 1.5 Tokenizer & Jinja2 Chat Template Helper
// ============================================================================

/// Auto-discover `tokenizer.json` for `meta-models/Muse-Glimmer-1.5-30B` inside the local
/// HuggingFace hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`).
pub fn discover_glimmer_tokenizer_json() -> Option<PathBuf> {
    let mut hub_roots = Vec::new();
    if let Some(hub) = std::env::var_os("HF_HUB_CACHE") {
        hub_roots.push(PathBuf::from(hub));
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME") {
        hub_roots.push(PathBuf::from(hf_home).join("hub"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        hub_roots.push(PathBuf::from(home).join(".cache/huggingface/hub"));
    }

    for root in hub_roots {
        let snapshots = root
            .join("models--meta-models--Muse-Glimmer-1.5-30B")
            .join("snapshots");
        let Ok(rd) = fs::read_dir(&snapshots) else {
            continue;
        };
        let mut candidates: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path().join("tokenizer.json")))
            .filter(|p| p.is_file())
            .collect();
        candidates.sort();
        if let Some(found) = candidates.pop() {
            return Some(found);
        }
    }
    None
}

/// Strip HuggingFace-specific `{% generation %}` / `{% endgeneration %}` Jinja2 extension tags
/// (including whitespace-control variants `{%- ... -%}`) so standard `minijinja` compiles the
/// official Muse Glimmer chat template without errors.
fn strip_hf_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(open_idx) = rest.find("{%") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 2..];
        let Some(close_rel) = after_open.find("%}") else {
            out.push_str(&rest[open_idx..]);
            return out;
        };
        let inner = after_open[..close_rel].trim();
        let inner = inner.strip_prefix('-').unwrap_or(inner);
        let inner = inner.strip_suffix('-').unwrap_or(inner).trim();
        if inner == "generation" || inner == "endgeneration" {
            rest = &after_open[close_rel + 2..];
        } else {
            out.push_str(&rest[open_idx..open_idx + 2 + close_rel + 2]);
            rest = &after_open[close_rel + 2..];
        }
    }
    out.push_str(rest);
    out
}

/// Format the current local wall-clock time via POSIX `strftime` for Jinja's `strftime_now(fmt)`.
fn strftime_now(fmt: String) -> std::result::Result<String, Error> {
    let c_fmt = CString::new(fmt)
        .map_err(|_| Error::new(ErrorKind::InvalidOperation, "strftime_now format contains NUL"))?;
    let mut now: libc::time_t = 0;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let mut buf = [0u8; 256];
    let n = unsafe {
        libc::time(&mut now);
        if libc::localtime_r(&now, &mut tm).is_null() {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "localtime_r failed in strftime_now",
            ));
        }
        libc::strftime(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            c_fmt.as_ptr(),
            &tm,
        )
    };
    if n == 0 {
        return Ok(String::new());
    }
    Ok(String::from_utf8_lossy(&buf[..n]).into_owned())
}

/// Serialize a `serde_json::Value` using Python `json.dumps` default separators (`", "`, `": "`).
fn to_python_json(v: &JsonValue) -> String {
    fn write_py(v: &JsonValue, out: &mut String) {
        match v {
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_py(item, out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, val)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if let Ok(ks) = serde_json::to_string(k) {
                        out.push_str(&ks);
                    }
                    out.push_str(": ");
                    write_py(val, out);
                }
                out.push('}');
            }
            other => {
                if let Ok(s) = serde_json::to_string(other) {
                    out.push_str(&s);
                }
            }
        }
    }
    let mut out = String::new();
    write_py(v, &mut out);
    out
}

/// Python-compatible method shim for HuggingFace Jinja2 templates (`dict.get`, `dict.items`,
/// `str.strip`, etc.) in `minijinja`.
fn glimmer_pycompat_unknown_method(
    _state: &minijinja::State<'_, '_>,
    value: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, Error> {
    match (value.kind(), method) {
        (ValueKind::Map, "get") => {
            if args.is_empty() || args.len() > 2 {
                return Err(Error::new(
                    ErrorKind::TooManyArguments,
                    "dict.get() takes 1 or 2 arguments",
                ));
            }
            let default = args.get(1).cloned().unwrap_or_else(|| Value::from(()));
            match value.get_item(&args[0]) {
                Ok(v) if !v.is_undefined() => Ok(v),
                _ => Ok(default),
            }
        }
        (ValueKind::Map, "items") => {
            if !args.is_empty() {
                return Err(Error::new(
                    ErrorKind::TooManyArguments,
                    "dict.items() takes no arguments",
                ));
            }
            let mut out = Vec::new();
            if let Ok(iter) = value.try_iter() {
                for k in iter {
                    let v = value.get_item(&k).unwrap_or_else(|_| Value::from(()));
                    out.push(Value::from(vec![k, v]));
                }
            }
            Ok(Value::from(out))
        }
        (ValueKind::Map, "keys") => {
            let keys: Vec<Value> = value
                .try_iter()
                .map(|it| it.collect())
                .unwrap_or_default();
            Ok(Value::from(keys))
        }
        (ValueKind::Map, "values") => {
            let mut vals = Vec::new();
            if let Ok(iter) = value.try_iter() {
                for k in iter {
                    vals.push(value.get_item(&k).unwrap_or_else(|_| Value::from(())));
                }
            }
            Ok(Value::from(vals))
        }
        (ValueKind::String, "strip") => {
            let s = value.as_str().unwrap_or("");
            if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                let pat: Vec<char> = chars.chars().collect();
                Ok(Value::from(s.trim_matches(pat.as_slice())))
            } else {
                Ok(Value::from(s.trim()))
            }
        }
        (ValueKind::String, "lstrip") => {
            let s = value.as_str().unwrap_or("");
            if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                let pat: Vec<char> = chars.chars().collect();
                Ok(Value::from(s.trim_start_matches(pat.as_slice())))
            } else {
                Ok(Value::from(s.trim_start()))
            }
        }
        (ValueKind::String, "rstrip") => {
            let s = value.as_str().unwrap_or("");
            if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                let pat: Vec<char> = chars.chars().collect();
                Ok(Value::from(s.trim_end_matches(pat.as_slice())))
            } else {
                Ok(Value::from(s.trim_end()))
            }
        }
        (ValueKind::String, "startswith") => {
            let s = value.as_str().unwrap_or("");
            let pat = args.first().and_then(|v| v.as_str()).unwrap_or("");
            Ok(Value::from(s.starts_with(pat)))
        }
        (ValueKind::String, "endswith") => {
            let s = value.as_str().unwrap_or("");
            let pat = args.first().and_then(|v| v.as_str()).unwrap_or("");
            Ok(Value::from(s.ends_with(pat)))
        }
        (ValueKind::String, "lower") => {
            Ok(Value::from(value.as_str().unwrap_or("").to_lowercase()))
        }
        (ValueKind::String, "upper") => {
            Ok(Value::from(value.as_str().unwrap_or("").to_uppercase()))
        }
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

/// HuggingFace BPE tokenizer + official Jinja2 chat template engine for Muse Glimmer 1.5.
pub struct GlimmerTokenizer {
    tokenizer: Tokenizer,
    chat_template: Option<String>,
    bos_token: String,
    eos_token: String,
    pub bos_id: u32,
    pub eos_id: u32,
    pub eot_id: u32,
}

impl GlimmerTokenizer {
    /// Load `GlimmerTokenizer` using metadata from `gguf` (`tokenizer.chat_template` and
    /// `bos`/`eos`/`eot` IDs) and either an explicit `tokenizer.json` path or auto-discovery.
    pub fn from_gguf(gguf: &GgufFile, tokenizer_json: Option<&Path>) -> Result<Self> {
        let tok_path = match tokenizer_json {
            Some(p) => p.to_path_buf(),
            None => discover_glimmer_tokenizer_json().ok_or_else(|| {
                anyhow!(
                    "Could not auto-discover Muse Glimmer tokenizer.json in HuggingFace cache; pass an explicit path"
                )
            })?,
        };
        let chat_template = gguf.get_str("tokenizer.chat_template").map(str::to_string);
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id");
        let eot_id = gguf.get_u32("tokenizer.ggml.eot_token_id");
        Self::from_file(tok_path, chat_template, bos_id, eos_id, eot_id)
    }

    /// Load `GlimmerTokenizer` from an explicit `tokenizer.json` path and optional GGUF chat template
    /// and special token ID overrides.
    pub fn from_file(
        tokenizer_json: impl AsRef<Path>,
        chat_template: Option<String>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        eot_id: Option<u32>,
    ) -> Result<Self> {
        let tok_path = tokenizer_json.as_ref();
        let tokenizer = Tokenizer::from_file(tok_path)
            .map_err(|e| anyhow!("Failed to load '{}': {e}", tok_path.display()))?;

        // Fallback to sibling `tokenizer_config.json` chat_template if none was supplied from GGUF.
        let chat_template = chat_template.or_else(|| {
            let cfg_path = tok_path.parent()?.join("tokenizer_config.json");
            let raw = fs::read_to_string(cfg_path).ok()?;
            let v: JsonValue = serde_json::from_str(&raw).ok()?;
            v.get("chat_template")
                .and_then(|t| t.as_str())
                .map(str::to_string)
        });

        let bos_id = bos_id
            .or_else(|| tokenizer.token_to_id("<|begin_of_text|>"))
            .unwrap_or(DEFAULT_GLIMMER_BOS_ID);
        let eos_id = eos_id
            .or_else(|| tokenizer.token_to_id("<|end_of_text|>"))
            .unwrap_or(DEFAULT_GLIMMER_EOS_ID);
        let eot_id = eot_id
            .or_else(|| tokenizer.token_to_id("<|eot|>"))
            .unwrap_or(DEFAULT_GLIMMER_EOT_ID);

        let bos_token = tokenizer
            .id_to_token(bos_id)
            .unwrap_or_else(|| "<|begin_of_text|>".to_string());
        let eos_token = tokenizer
            .id_to_token(eos_id)
            .unwrap_or_else(|| "<|end_of_text|>".to_string());

        Ok(Self {
            tokenizer,
            chat_template,
            bos_token,
            eos_token,
            bos_id,
            eos_id,
            eot_id,
        })
    }

    /// Build a `minijinja::Environment` configured with all helpers required by the official
    /// Muse Glimmer 1.5 Jinja2 chat template (`strftime_now`, `raise_exception`, `tojson`,
    /// `unique`, `sort`, `sameas`, `string`, `strip`/`lstrip`/`rstrip`, and Python dict/str methods).
    fn build_jinja_env(tmpl_src: &str) -> Result<Environment<'static>> {
        let cleaned = strip_hf_generation_tags(tmpl_src);
        let mut env = Environment::new();
        env.set_unknown_method_callback(glimmer_pycompat_unknown_method);

        env.add_function("strftime_now", strftime_now);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, msg))
            },
        );

        env.add_filter("strip", |s: String| s.trim().to_string());
        env.add_filter("lstrip", |s: String| s.trim_start().to_string());
        env.add_filter("rstrip", |s: String| s.trim_end().to_string());
        env.add_filter("string", |v: Value| v.to_string());
        env.add_filter("tojson", |v: Value| -> std::result::Result<String, Error> {
            let jv = serde_json::to_value(&v)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(to_python_json(&jv))
        });

        // Jinja2 `unique(case_sensitive=true)` filter used in `render_valid_recipients`.
        env.add_filter(
            "unique",
            |v: Value, kwargs: Kwargs| -> std::result::Result<Vec<Value>, Error> {
                let case_sensitive: bool = kwargs.get("case_sensitive").unwrap_or(false);
                kwargs.assert_all_used()?;
                let mut seen: HashSet<String> = HashSet::new();
                let mut out = Vec::new();
                for item in v.try_iter()? {
                    let key = if case_sensitive {
                        item.to_string()
                    } else {
                        item.to_string().to_lowercase()
                    };
                    if seen.insert(key) {
                        out.push(item);
                    }
                }
                Ok(out)
            },
        );

        // Jinja2 `sort(case_sensitive=true, reverse=false)` filter used in `render_valid_recipients`.
        env.add_filter(
            "sort",
            |v: Value, kwargs: Kwargs| -> std::result::Result<Vec<Value>, Error> {
                let case_sensitive: bool = kwargs.get("case_sensitive").unwrap_or(false);
                let reverse: bool = kwargs.get("reverse").unwrap_or(false);
                kwargs.assert_all_used()?;
                let mut items: Vec<Value> = v.try_iter()?.collect();
                items.sort_by(|a, b| {
                    let ord = if case_sensitive {
                        a.to_string().cmp(&b.to_string())
                    } else {
                        a.to_string().to_lowercase().cmp(&b.to_string().to_lowercase())
                    };
                    if reverse { ord.reverse() } else { ord }
                });
                Ok(items)
            },
        );

        // Jinja2 `is sameas` test (strict type+value identity, e.g. `d is sameas false`).
        env.add_test("sameas", |a: Value, b: Value| -> bool {
            a.kind() == b.kind() && a == b
        });

        env.add_template_owned("chat".to_string(), cleaned)
            .map_err(|e| anyhow!("Muse Glimmer Jinja template compile error: {e}"))?;
        Ok(env)
    }

    /// Render a Jinja2 chat template from raw source (also exposed for deterministic unit tests).
    ///
    /// When `response_format` is `Some(rf)` (e.g., OpenAI `{"type": "json_schema", ...}`), it is
    /// exposed to the `minijinja` context as `response_format`; when `None`, it is passed as Jinja
    /// `none` so templates without or ignoring `response_format` behave identically.
    pub fn render_chat_template_src(
        tmpl_src: &str,
        messages: &[JsonValue],
        reasoning_effort: &str,
        tools: Option<&[JsonValue]>,
        response_format: Option<&JsonValue>,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String> {
        let env = Self::build_jinja_env(tmpl_src)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| anyhow!("Jinja template lookup error: {e}"))?;

        let msg_vals = Value::from_serialize(messages);
        let tools_val = match tools {
            Some(ts) if !ts.is_empty() => Value::from_serialize(ts),
            _ => Value::from(()),
        };
        let response_format_val = match response_format {
            Some(rf) if !rf.is_null() => Value::from_serialize(rf),
            _ => Value::from(()),
        };
        let effort_val = if reasoning_effort.is_empty() {
            Value::from("")
        } else {
            Value::from(reasoning_effort)
        };

        let rendered = tmpl
            .render(context! {
                messages => msg_vals,
                tools => tools_val,
                response_format => response_format_val,
                add_generation_prompt => true,
                reasoning_effort => effort_val,
                bos_token => bos_token,
                eos_token => eos_token,
            })
            .map_err(|e| anyhow!("Muse Glimmer Jinja template render error: {e}"))?;
        Ok(rendered)
    }

    /// Direct Muse Glimmer chat-template fallback (`<|begin_of_text|><|start|>...<|eot|><|start|>assistant`).
    pub fn fallback_chat_template(
        messages: &[(String, String)],
        reasoning_effort: &str,
        bos_token: &str,
    ) -> String {
        let mut out = String::from(bos_token);
        let has_system = messages
            .first()
            .is_some_and(|(r, _)| r == "system" || r == "developer");
        if !has_system && !reasoning_effort.is_empty() {
            if let Some(strength) = match reasoning_effort {
                "low" => Some(8),
                "medium" => Some(32),
                "high" => Some(256),
                "xhigh" => Some(512),
                _ => None,
            } {
                out.push_str(&format!(
                    "<|start|>system<|message|>Reasoning strength: {strength}.<|eot|>"
                ));
            }
        }
        for (role, content) in messages {
            match role.as_str() {
                "assistant" => {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(content);
                    out.push_str("<|eot|>");
                }
                other => {
                    out.push_str("<|start|>");
                    out.push_str(other);
                    out.push_str("<|message|>");
                    out.push_str(content);
                    out.push_str("<|eot|>");
                }
            }
        }
        out.push_str("<|start|>assistant");
        out
    }

    /// Format `(role, content)` chat messages using the Muse Glimmer Jinja2 `chat_template`
    /// (with `reasoning_effort` in `{"low", "medium", "high", "xhigh"}` and optional OpenAI `tools`),
    /// falling back cleanly to the direct `<|begin_of_text|><|start|>...<|eot|><|start|>assistant`
    /// format when no template is loaded or Jinja rendering fails.
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        reasoning_effort: &str,
        tools: Option<&[JsonValue]>,
    ) -> Result<String> {
        self.apply_chat_template_with_response_format(messages, reasoning_effort, tools, None)
    }

    /// Variant of [`Self::apply_chat_template`] that also forwards an optional OpenAI
    /// `response_format` JSON schema into the Jinja2 `chat_template` context.
    pub fn apply_chat_template_with_response_format(
        &self,
        messages: &[(String, String)],
        reasoning_effort: &str,
        tools: Option<&[JsonValue]>,
        response_format: Option<&JsonValue>,
    ) -> Result<String> {
        if let Some(ref tmpl_src) = self.chat_template {
            let json_msgs: Vec<JsonValue> = messages
                .iter()
                .map(|(role, content)| {
                    serde_json::json!({
                        "role": role,
                        "content": content,
                    })
                })
                .collect();
            if let Ok(rendered) = Self::render_chat_template_src(
                tmpl_src,
                &json_msgs,
                reasoning_effort,
                tools,
                response_format,
                &self.bos_token,
                &self.eos_token,
            ) {
                return Ok(rendered);
            }
        }
        Ok(Self::fallback_chat_template(
            messages,
            reasoning_effort,
            &self.bos_token,
        ))
    }

    /// Format rich OpenAI-schema JSON chat messages (supporting `tool_calls`, `role: "tool"`,
    /// `reasoning_content`, and multimodal parts) using the official Muse Glimmer Jinja2 template.
    pub fn apply_chat_template_json(
        &self,
        messages: &[JsonValue],
        reasoning_effort: &str,
        tools: Option<&[JsonValue]>,
    ) -> Result<String> {
        self.apply_chat_template_json_with_response_format(messages, reasoning_effort, tools, None)
    }

    /// Variant of [`Self::apply_chat_template_json`] that also forwards an optional OpenAI
    /// `response_format` JSON schema into the Jinja2 `chat_template` context.
    pub fn apply_chat_template_json_with_response_format(
        &self,
        messages: &[JsonValue],
        reasoning_effort: &str,
        tools: Option<&[JsonValue]>,
        response_format: Option<&JsonValue>,
    ) -> Result<String> {
        if let Some(ref tmpl_src) = self.chat_template {
            if let Ok(rendered) = Self::render_chat_template_src(
                tmpl_src,
                messages,
                reasoning_effort,
                tools,
                response_format,
                &self.bos_token,
                &self.eos_token,
            ) {
                return Ok(rendered);
            }
        }
        let pairs: Vec<(String, String)> = messages
            .iter()
            .map(|m| {
                let role = m
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = m
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                (role, content)
            })
            .collect();
        Ok(Self::fallback_chat_template(
            &pairs,
            reasoning_effort,
            &self.bos_token,
        ))
    }

    /// Encode UTF-8 text into token IDs (recognizing inline special tokens like `<|start|>`,
    /// `<|message|>`, `<|eot|>`, and optionally prepending `bos_id` without duplicating it).
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("GlimmerTokenizer encode failed: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if add_bos && ids.first().copied() != Some(self.bos_id) {
            ids.insert(0, self.bos_id);
        }
        Ok(ids)
    }

    /// Decode token IDs back to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special)
            .map_err(|e| anyhow!("GlimmerTokenizer decode failed: {e}"))
    }

    /// Decode a single token ID into its raw text piece.
    pub fn decode_token_piece(&self, id: u32) -> Option<String> {
        self.tokenizer.decode(&[id], false).ok()
    }

    /// True when `id` terminates generation (`eos_id` or `eot_id`).
    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_id || id == self.eot_id
    }

    /// Total vocabulary size including added special tokens.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Raw Jinja2 chat template string, if present.
    #[inline]
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct ScratchFileGuard(PathBuf);

    impl Drop for ScratchFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn make_scratch_path(tag: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch");
        fs::create_dir_all(&dir).expect("create target/scratch");
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        dir.join(format!("gguf_test_{tag}_{}_{seq}.gguf", std::process::id()))
    }

    /// Pack 8 6-bit `(scale, min)` pairs into GGML's 12-byte `Q4_K` `scales` format.
    fn pack_scale_min_k4(scales: &[u8; 8], mins: &[u8; 8]) -> [u8; 12] {
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] = (scales[j] & 63) | ((scales[j + 4] >> 4) << 6);
            q[j + 4] = (mins[j] & 63) | ((mins[j + 4] >> 4) << 6);
            q[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4);
        }
        q
    }

    /// Build one synthetic 144-byte `Q4_K` superblock and its exact reference `256` `f32` outputs.
    fn build_synthetic_q4k_block(
        d_val: f32,
        dmin_val: f32,
        sc: [u8; 8],
        mn: [u8; 8],
        qs: [u8; 128],
    ) -> ([u8; 144], [f32; 256]) {
        let d_h = f16::from_f32(d_val);
        let dmin_h = f16::from_f32(dmin_val);
        let d = d_h.to_f32();
        let dmin = dmin_h.to_f32();
        let scales = pack_scale_min_k4(&sc, &mn);

        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_h.to_le_bytes());
        blk[4..16].copy_from_slice(&scales);
        blk[16..144].copy_from_slice(&qs);

        let mut expected = [0.0f32; 256];
        for j in 0..4 {
            let d1 = d * (sc[2 * j] as f32);
            let m1 = dmin * (mn[2 * j] as f32);
            let d2 = d * (sc[2 * j + 1] as f32);
            let m2 = dmin * (mn[2 * j + 1] as f32);
            for l in 0..32 {
                let byte = qs[j * 32 + l];
                expected[j * 64 + l] = d1 * ((byte & 0x0F) as f32) - m1;
                expected[j * 64 + 32 + l] = d2 * ((byte >> 4) as f32) - m2;
            }
        }
        (blk, expected)
    }

    #[test]
    fn get_scale_min_k4_and_dequant_q4k_all_8_subblocks() {
        // Exercise both j < 4 (low 6 bits) and j >= 4 (split 4+2 bit) unpacking with distinct values in 0..=63.
        let sc = [5u8, 17, 42, 63, 0, 19, 37, 61];
        let mn = [3u8, 29, 48, 62, 7, 23, 55, 63];
        let packed = pack_scale_min_k4(&sc, &mn);

        for j in 0..8 {
            assert_eq!(
                get_scale_min_k4(j, &packed),
                (sc[j], mn[j]),
                "scale/min mismatch at sub-block j={j}"
            );
        }

        let mut qs0 = [0u8; 128];
        let mut qs1 = [0u8; 128];
        for i in 0..128 {
            let lo = ((i * 5 + 1) & 0x0F) as u8;
            let hi = ((i * 7 + 3) & 0x0F) as u8;
            qs0[i] = lo | (hi << 4);
            qs1[i] = hi | (lo << 4);
        }
        let (blk0, exp0) = build_synthetic_q4k_block(0.125, 0.0625, sc, mn, qs0);
        let sc1 = [60u8, 12, 33, 7, 51, 28, 44, 15];
        let mn1 = [11u8, 52, 9, 41, 63, 18, 2, 39];
        let (blk1, exp1) = build_synthetic_q4k_block(0.25, 0.03125, sc1, mn1, qs1);

        let mut row_src = Vec::with_capacity(2 * Q4_K_BLOCK_BYTES);
        row_src.extend_from_slice(&blk0);
        row_src.extend_from_slice(&blk1);

        let mut got_f32 = vec![0.0f32; 512];
        dequant_q4k_row_f32(&row_src, &mut got_f32);

        let mut got_bf16 = vec![0u16; 512];
        dequant_q4k_row_bf16(&row_src, &mut got_bf16);

        for i in 0..256 {
            assert_eq!(got_f32[i], exp0[i], "f32 mismatch at block 0 idx {i}");
            assert_eq!(
                got_bf16[i],
                f32_to_bf16_rne(exp0[i]),
                "bf16 mismatch at block 0 idx {i}"
            );
            assert_eq!(got_f32[256 + i], exp1[i], "f32 mismatch at block 1 idx {i}");
            assert_eq!(
                got_bf16[256 + i],
                f32_to_bf16_rne(exp1[i]),
                "bf16 mismatch at block 1 idx {i}"
            );
        }
    }

    #[test]
    fn ggml_type_block_sizes_and_row_bytes() {
        assert_eq!((GgmlType::F32.block_elems(), GgmlType::F32.block_bytes()), (1, 4));
        assert_eq!((GgmlType::F16.block_elems(), GgmlType::F16.block_bytes()), (1, 2));
        assert_eq!((GgmlType::BF16.block_elems(), GgmlType::BF16.block_bytes()), (1, 2));
        assert_eq!((GgmlType::Q8_0.block_elems(), GgmlType::Q8_0.block_bytes()), (32, 34));
        assert_eq!((GgmlType::Q4_K.block_elems(), GgmlType::Q4_K.block_bytes()), (256, 144));
        assert_eq!((GgmlType::Q6_K.block_elems(), GgmlType::Q6_K.block_bytes()), (256, 210));
        // Muse Glimmer token_embd.weight: [6656, 202048] Q4_K
        assert_eq!(GgmlType::Q4_K.row_bytes(6656), 3744);
        assert_eq!(
            GgmlType::Q4_K.tensor_bytes(&[6656, 202_048]),
            756_467_712
        );
    }

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn synthetic_gguf_v3_parse_and_ssd_readers() {
        let path = make_scratch_path("synthetic_v3");
        let _guard = ScratchFileGuard(path.clone());

        // Tensors:
        // 1. "norm.weight": F32, padded 4D [8, 1, 1, 1] -> normalized [8]
        // 2. "embed.weight": Q4_K, padded 4D [256, 20, 1, 1] -> normalized [256, 20]
        // 3. "selector.weight": BF16, [16, 20]
        let norm_vals: Vec<f32> = (0..8).map(|i| 0.5 + i as f32 * 0.25).collect();
        let mut norm_bytes = Vec::new();
        for &v in &norm_vals {
            norm_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let n_rows = 20usize;
        let mut q4k_bytes = Vec::with_capacity(n_rows * Q4_K_BLOCK_BYTES);
        let mut q4k_expected = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for j in 0..8 {
                sc[j] = ((r * 3 + j * 7 + 1) % 64) as u8;
                mn[j] = ((r * 5 + j * 11 + 2) % 64) as u8;
            }
            let mut qs = [0u8; 128];
            for k in 0..128 {
                qs[k] = (((r + k) & 0x0F) as u8) | ((((r * 3 + k * 5) & 0x0F) as u8) << 4);
            }
            let (blk, exp) = build_synthetic_q4k_block(0.0625, 0.03125, sc, mn, qs);
            q4k_bytes.extend_from_slice(&blk);
            q4k_expected.push(exp);
        }

        let sel_cols = 16usize;
        let mut bf16_bytes = Vec::with_capacity(n_rows * sel_cols * 2);
        let mut bf16_expected = vec![0.0f32; n_rows * sel_cols];
        for r in 0..n_rows {
            for c in 0..sel_cols {
                let raw = ((r as f32) * 0.125) - ((c as f32) * 0.0625);
                let b = f32_to_bf16_rne(raw);
                bf16_expected[r * sel_cols + c] = bf16_to_f32(b);
                bf16_bytes.extend_from_slice(&b.to_le_bytes());
            }
        }

        let align = 32usize;
        let off_norm = 0u64;
        let off_embed = align_up_u64(norm_bytes.len() as u64, align as u64).unwrap();
        let off_sel = align_up_u64(off_embed + q4k_bytes.len() as u64, align as u64).unwrap();

        let mut hdr = Vec::new();
        hdr.extend_from_slice(GGUF_MAGIC);
        hdr.extend_from_slice(&3u32.to_le_bytes()); // v3
        hdr.extend_from_slice(&3u64.to_le_bytes()); // n_tensors = 3
        hdr.extend_from_slice(&7u64.to_le_bytes()); // n_kv = 7

        // KV 1: general.architecture (String)
        write_gguf_str(&mut hdr, "general.architecture");
        hdr.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut hdr, "muse-glimmer");

        // KV 2: muse-glimmer.block_count (U32)
        write_gguf_str(&mut hdr, "muse-glimmer.block_count");
        hdr.extend_from_slice(&4u32.to_le_bytes());
        hdr.extend_from_slice(&52u32.to_le_bytes());

        // KV 3: muse-glimmer.logit_scale (F32)
        write_gguf_str(&mut hdr, "muse-glimmer.logit_scale");
        hdr.extend_from_slice(&6u32.to_le_bytes());
        hdr.extend_from_slice(&0.25f32.to_le_bytes());

        // KV 4: tokenizer.ggml.add_bos_token (Bool)
        write_gguf_str(&mut hdr, "tokenizer.ggml.add_bos_token");
        hdr.extend_from_slice(&7u32.to_le_bytes());
        hdr.push(1u8);

        // KV 5: dflash.target_layers (Array<U32>, len=5)
        write_gguf_str(&mut hdr, "dflash.target_layers");
        hdr.extend_from_slice(&9u32.to_le_bytes());
        hdr.extend_from_slice(&4u32.to_le_bytes()); // U32
        hdr.extend_from_slice(&5u64.to_le_bytes());
        for &l in &[2u32, 14, 26, 38, 50] {
            hdr.extend_from_slice(&l.to_le_bytes());
        }

        // KV 6: sliding_window_pattern (Array<Bool>, len=4)
        write_gguf_str(&mut hdr, "muse-glimmer.attention.sliding_window_pattern");
        hdr.extend_from_slice(&9u32.to_le_bytes());
        hdr.extend_from_slice(&7u32.to_le_bytes()); // Bool
        hdr.extend_from_slice(&4u64.to_le_bytes());
        hdr.extend_from_slice(&[1u8, 1, 1, 0]);

        // KV 7: Huge string array (> 256 elements) to exercise SkippedArray fast-seek
        write_gguf_str(&mut hdr, "tokenizer.ggml.tokens");
        hdr.extend_from_slice(&9u32.to_le_bytes());
        hdr.extend_from_slice(&8u32.to_le_bytes()); // String
        hdr.extend_from_slice(&300u64.to_le_bytes());
        for i in 0..300 {
            write_gguf_str(&mut hdr, &format!("tok_{i}"));
        }

        // Tensor 0: norm.weight [8, 1, 1, 1] F32
        write_gguf_str(&mut hdr, "norm.weight");
        hdr.extend_from_slice(&4u32.to_le_bytes());
        for &d in &[8u64, 1, 1, 1] {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        hdr.extend_from_slice(&off_norm.to_le_bytes());

        // Tensor 1: embed.weight [256, 20, 1, 1] Q4_K
        write_gguf_str(&mut hdr, "embed.weight");
        hdr.extend_from_slice(&4u32.to_le_bytes());
        for &d in &[256u64, n_rows as u64, 1, 1] {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(GgmlType::Q4_K as u32).to_le_bytes());
        hdr.extend_from_slice(&off_embed.to_le_bytes());

        // Tensor 2: selector.weight [16, 20] BF16
        write_gguf_str(&mut hdr, "selector.weight");
        hdr.extend_from_slice(&2u32.to_le_bytes());
        for &d in &[sel_cols as u64, n_rows as u64] {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(GgmlType::BF16 as u32).to_le_bytes());
        hdr.extend_from_slice(&off_sel.to_le_bytes());

        let data_start = align_up_u64(hdr.len() as u64, align as u64).unwrap() as usize;
        hdr.resize(data_start, 0);

        let total_data = off_sel as usize + bf16_bytes.len();
        let mut data = vec![0u8; total_data];
        data[off_norm as usize..off_norm as usize + norm_bytes.len()].copy_from_slice(&norm_bytes);
        data[off_embed as usize..off_embed as usize + q4k_bytes.len()].copy_from_slice(&q4k_bytes);
        data[off_sel as usize..off_sel as usize + bf16_bytes.len()].copy_from_slice(&bf16_bytes);

        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&hdr).unwrap();
            f.write_all(&data).unwrap();
            f.flush().unwrap();
        }

        // Parse & validate GgufFile
        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(gguf.data_start, data_start as u64);
        assert_eq!(gguf.get_str("general.architecture"), Some("muse-glimmer"));
        assert_eq!(gguf.get_u32("muse-glimmer.block_count"), Some(52));
        assert_eq!(gguf.get_u64("muse-glimmer.block_count"), Some(52));
        assert_eq!(gguf.get_f32("muse-glimmer.logit_scale"), Some(0.25));
        assert_eq!(gguf.get_bool("tokenizer.ggml.add_bos_token"), Some(true));
        assert_eq!(
            gguf.get_u32_array("dflash.target_layers"),
            Some(vec![2, 14, 26, 38, 50])
        );
        assert_eq!(
            gguf.get_bool_array("muse-glimmer.attention.sliding_window_pattern"),
            Some(vec![true, true, true, false])
        );
        assert!(matches!(
            gguf.kv.get("tokenizer.ggml.tokens"),
            Some(&GgufValue::SkippedArray {
                elem_type: 8,
                len: 300,
                ..
            })
        ));

        let t_norm = gguf.tensor("norm.weight").unwrap();
        assert_eq!(t_norm.dims, vec![8]);
        assert_eq!(gguf.read_tensor_f32("norm.weight").unwrap(), norm_vals);

        let t_embed = gguf.tensor("embed.weight").unwrap();
        assert_eq!(t_embed.dims, vec![256, 20]);
        assert_eq!(gguf.abs_offset(t_embed), data_start as u64 + off_embed);

        let t_sel = gguf.tensor("selector.weight").unwrap();
        assert_eq!(t_sel.dims, vec![16, 20]);

        // Test GgufSsdReader: small batch (<16, single-thread) and large batch (>=16, rayon dedup)
        let ssd = GgufSsdReader::open(&gguf).unwrap();

        let small_ids = [19u32, 0, 7, 3];
        let mut out_q4k = vec![0u16; small_ids.len() * 256];
        ssd.read_q4k_rows_bf16(t_embed, &small_ids, &mut out_q4k)
            .unwrap();
        for (i, &rid) in small_ids.iter().enumerate() {
            for c in 0..256 {
                assert_eq!(
                    out_q4k[i * 256 + c],
                    f32_to_bf16_rne(q4k_expected[rid as usize][c])
                );
            }
        }

        let large_ids: Vec<u32> = (0..24).map(|i| (i * 7) % (n_rows as u32)).collect();
        let mut out_q4k_big = vec![0u16; large_ids.len() * 256];
        ssd.read_q4k_rows_bf16(t_embed, &large_ids, &mut out_q4k_big)
            .unwrap();
        for (i, &rid) in large_ids.iter().enumerate() {
            for c in 0..256 {
                assert_eq!(
                    out_q4k_big[i * 256 + c],
                    f32_to_bf16_rne(q4k_expected[rid as usize][c])
                );
            }
        }

        let mut out_bf16_small = vec![0.0f32; small_ids.len() * sel_cols];
        ssd.read_bf16_rows_f32(t_sel, &small_ids, &mut out_bf16_small)
            .unwrap();
        for (i, &rid) in small_ids.iter().enumerate() {
            for c in 0..sel_cols {
                assert_eq!(
                    out_bf16_small[i * sel_cols + c],
                    bf16_expected[rid as usize * sel_cols + c]
                );
            }
        }

        let mut out_bf16_big = vec![0.0f32; large_ids.len() * sel_cols];
        ssd.read_bf16_rows_f32(t_sel, &large_ids, &mut out_bf16_big)
            .unwrap();
        for (i, &rid) in large_ids.iter().enumerate() {
            for c in 0..sel_cols {
                assert_eq!(
                    out_bf16_big[i * sel_cols + c],
                    bf16_expected[rid as usize * sel_cols + c]
                );
            }
        }

        // Test pread_span_parallel across a >8 MiB span (multi-chunk QD=4)
        let big_path = make_scratch_path("parallel_span");
        let _big_guard = ScratchFileGuard(big_path.clone());
        let span_len = 9 * 1024 * 1024 + 137;
        let payload: Vec<u8> = (0..span_len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        fs::write(&big_path, &payload).unwrap();

        let big_ssd = GgufSsdReader::open_path(&big_path, 0).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut read_back = vec![0u8; span_len - 512];
        big_ssd
            .pread_span_parallel(512, &mut read_back, &pool)
            .unwrap();
        assert_eq!(&read_back[..], &payload[512..]);
    }

    #[test]
    fn glimmer_chat_template_fallback_and_jinja_helpers() {
        let msgs = vec![("user".to_string(), "Hello Glimmer!".to_string())];

        let plain_fb = GlimmerTokenizer::fallback_chat_template(&msgs, "", "<|begin_of_text|>");
        assert_eq!(
            plain_fb,
            "<|begin_of_text|><|start|>user<|message|>Hello Glimmer!<|eot|><|start|>assistant"
        );

        let effort_fb =
            GlimmerTokenizer::fallback_chat_template(&msgs, "medium", "<|begin_of_text|>");
        assert_eq!(
            effort_fb,
            "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 32.<|eot|><|start|>user<|message|>Hello Glimmer!<|eot|><|start|>assistant"
        );

        // Exercise minijinja compilation/rendering with generation tags, strftime_now, tojson,
        // unique(case_sensitive=true), sort(case_sensitive=true), and reasoning_effort mapping.
        let mini_glimmer_tmpl = r#"
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if reasoning_effort not in effort_map -%}
    {{- raise_exception('bad effort') -}}
{%- endif -%}
{%- set today = strftime_now('%Y-%m-%d') -%}
{{- bos_token -}}
{{- '<|start|>system<|message|>Date: ' ~ today ~ ' | Reasoning strength: ' ~ effort_map[reasoning_effort] ~ '.' -}}
{%- if tools -%}
    {%- set ns = namespace(names=[]) -%}
    {%- for t in tools -%}
        {%- set ns.names = ns.names + [t.function.name] -%}
    {%- endfor -%}
    {{- ' | Tools: ' ~ (ns.names | unique(case_sensitive=true) | sort(case_sensitive=true) | tojson) -}}
{%- endif -%}
{{- '<|eot|>' -}}
{%- for m in messages -%}
    {%- if m['role'] == 'user' -%}
        {{- '<|start|>user<|message|>' ~ m['content'] ~ '<|eot|>' -}}
    {%- elif m['role'] == 'assistant' -%}
        {%- generation %}
        {{- '<|start|>assistant to=user<|message|>' ~ m.get('content', '') ~ '<|eot|>' -}}
        {%- endgeneration %}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
"#;
        let json_msgs = vec![
            serde_json::json!({"role": "user", "content": "Hi"}),
            serde_json::json!({"role": "assistant", "content": "Hello!"}),
            serde_json::json!({"role": "user", "content": "2+2?"}),
        ];
        let tools = vec![
            serde_json::json!({"type": "function", "function": {"name": "zeta"}}),
            serde_json::json!({"type": "function", "function": {"name": "alpha"}}),
            serde_json::json!({"type": "function", "function": {"name": "alpha"}}),
        ];

        let rendered = GlimmerTokenizer::render_chat_template_src(
            mini_glimmer_tmpl,
            &json_msgs,
            "high",
            Some(&tools),
            None,
            "<|begin_of_text|>",
            "<|end_of_text|>",
        )
        .unwrap();

        assert!(rendered.starts_with("<|begin_of_text|><|start|>system<|message|>Date: "));
        assert!(rendered.contains("Reasoning strength: 256."));
        assert!(rendered.contains(r#"Tools: ["alpha", "zeta"]"#));
        assert!(rendered.contains("<|start|>assistant to=user<|message|>Hello!<|eot|>"));
        assert!(rendered.ends_with("<|start|>user<|message|>2+2?<|eot|><|start|>assistant"));
    }

    #[test]
    fn glimmer_chat_template_renders_response_format_schema_and_noop_when_absent() {
        let tmpl = r#"
{{- bos_token -}}
{{- '<|start|>system<|message|>You are helpful.' -}}
{%- if response_format is defined and response_format -%}
    {{- '\nRespond strictly matching schema: ' ~ (response_format | tojson) -}}
{%- endif -%}
{{- '<|eot|>' -}}
{%- for m in messages -%}
    {{- '<|start|>' ~ m['role'] ~ '<|message|>' ~ m['content'] ~ '<|eot|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
"#;
        let msgs = vec![serde_json::json!({"role": "user", "content": "Return weather JSON."})];
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "weather_report",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "temp_c": {"type": "number"}
                    },
                    "required": ["city", "temp_c"]
                }
            }
        });

        let with_rf = GlimmerTokenizer::render_chat_template_src(
            tmpl,
            &msgs,
            "medium",
            None,
            Some(&rf),
            "<|begin_of_text|>",
            "<|end_of_text|>",
        )
        .unwrap();
        assert!(
            with_rf.contains("Respond strictly matching schema:"),
            "expected response_format block in rendered prompt: {with_rf}"
        );
        assert!(with_rf.contains("\"weather_report\""));
        assert!(with_rf.contains("\"temp_c\""));

        let without_rf = GlimmerTokenizer::render_chat_template_src(
            tmpl,
            &msgs,
            "medium",
            None,
            None,
            "<|begin_of_text|>",
            "<|end_of_text|>",
        )
        .unwrap();
        assert!(
            !without_rf.contains("Respond strictly matching schema:"),
            "response_format=None must be a no-op: {without_rf}"
        );
        assert_eq!(
            without_rf,
            "<|begin_of_text|><|start|>system<|message|>You are helpful.<|eot|><|start|>user<|message|>Return weather JSON.<|eot|><|start|>assistant"
        );
    }

    #[test]
    fn iq_and_q5k_types_tables_and_cpu_dequant() {
        // 1. Verify exact GGML type IDs, block sizes, and byte sizes
        let specs = [
            (13u32, GgmlType::Q5_K, 256usize, 176usize),
            (16, GgmlType::IQ2_XXS, 256, 66),
            (17, GgmlType::IQ2_XS, 256, 74),
            (18, GgmlType::IQ3_XXS, 256, 98),
            (19, GgmlType::IQ1_S, 256, 50),
            (20, GgmlType::IQ4_NL, 32, 18),
            (21, GgmlType::IQ3_S, 256, 110),
            (22, GgmlType::IQ2_S, 256, 82),
            (23, GgmlType::IQ4_XS, 256, 136),
            (29, GgmlType::IQ1_M, 256, 56),
        ];
        for (id, ty, bs, tb) in specs {
            assert_eq!(GgmlType::from_u32(id).unwrap(), ty);
            assert_eq!(ty.block_size(), bs);
            assert_eq!(ty.type_size(), tb);
            assert!(ty.supports_row_dequant());
        }
        assert_eq!(GgmlType::IQ3_XXS.row_bytes(6656), 26 * 98);
        assert_eq!(GgmlType::IQ1_M.row_bytes(6656), 26 * 56);

        // 2. Verify KSIGNS_IQ2XS even-parity invariant (relied on by Metal iq_parity_signs)
        for i in 0u8..128 {
            let expected = i | (((i.count_ones() as u8) & 1) << 7);
            assert_eq!(KSIGNS_IQ2XS[i as usize], expected);
        }

        // 3. Verify packed GPU lookup table buffer size and IQ1S 2-bit round-trip
        let gpu_tbl = build_iq_tables_gpu_bytes();
        assert_eq!(gpu_tbl.len(), IQ_TABLES_GPU_BYTES);
        let iq1_off = 256 * 8 + 512 * 8 + 1024 * 8 + 256 * 4 + 512 * 4;
        for (idx, &g64) in IQ1S_GRID.iter().enumerate() {
            let p16 = u16::from_le_bytes([gpu_tbl[iq1_off + idx * 2], gpu_tbl[iq1_off + idx * 2 + 1]]);
            for j in 0..8usize {
                let want = ((g64 >> (8 * j)) as u8) as i8;
                let got = (((p16 >> (2 * j)) & 3) as i8) - 1;
                assert_eq!(got, want, "IQ1S GPU pack mismatch at idx={idx} j={j}");
            }
        }

        // 4. Verify CPU dequant_row_f32 and dequant_row_bf16 across all 10 new types
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };

        for &ty in &[
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
        ] {
            let n_cols = 256usize;
            let row_b = ty.row_bytes(n_cols);
            let mut raw = vec![0u8; row_b];
            for b in &mut raw {
                *b = next_u8();
            }
            // Write valid finite f16 scales so outputs are strictly finite
            let d_bytes = f16::from_f32(0.03125).to_le_bytes();
            let dmin_bytes = f16::from_f32(0.015625).to_le_bytes();
            match ty {
                GgmlType::Q5_K => {
                    raw[0..2].copy_from_slice(&d_bytes);
                    raw[2..4].copy_from_slice(&dmin_bytes);
                }
                GgmlType::Q6_K => {
                    raw[208..210].copy_from_slice(&d_bytes);
                }
                GgmlType::IQ4_NL => {
                    for blk in 0..8 {
                        raw[blk * 18..blk * 18 + 2].copy_from_slice(&d_bytes);
                    }
                }
                GgmlType::IQ1_M => {
                    let db = f16::from_f32(0.03125).to_bits();
                    for s in 0..4usize {
                        let base = (u16::from_le_bytes([raw[48 + 2 * s], raw[49 + 2 * s]])) & 0x0FFF;
                        let nib = (db >> (4 * s)) & 0x000F;
                        let w = base | (nib << 12);
                        raw[48 + 2 * s..50 + 2 * s].copy_from_slice(&w.to_le_bytes());
                    }
                }
                _ => {
                    raw[0..2].copy_from_slice(&d_bytes);
                }
            }

            let mut out_f32 = vec![0.0f32; n_cols];
            dequant_row_f32(ty, &raw, &mut out_f32).unwrap();
            assert!(
                out_f32.iter().all(|v| v.is_finite()),
                "Non-finite CPU dequant for {ty:?}"
            );
            assert!(
                out_f32.iter().any(|&v| v != 0.0),
                "All-zero CPU dequant for {ty:?}"
            );

            let mut out_bf16 = vec![0u16; n_cols];
            dequant_row_bf16(ty, &raw, &mut out_bf16).unwrap();
            for i in 0..n_cols {
                assert_eq!(out_bf16[i], f32_to_bf16_rne(out_f32[i]));
            }
        }

        // 5. Verify SSD-streamed IQ3_XXS token_embd.weight row reads (`read_rows_bf16`)
        let path = make_scratch_path("iq3xxs_embed");
        let _guard = ScratchFileGuard(path.clone());
        let n_rows = 20usize;
        let n_cols = 256usize;
        let rb = GgmlType::IQ3_XXS.row_bytes(n_cols);
        let mut emb_bytes = vec![0u8; n_rows * rb];
        let mut expected_rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let row_slice = &mut emb_bytes[r * rb..(r + 1) * rb];
            for b in row_slice.iter_mut() {
                *b = next_u8();
            }
            row_slice[0..2].copy_from_slice(&f16::from_f32(0.02 + r as f32 * 0.001).to_le_bytes());
            let mut ref_bf16 = vec![0u16; n_cols];
            dequant_row_bf16(GgmlType::IQ3_XXS, row_slice, &mut ref_bf16).unwrap();
            expected_rows.push(ref_bf16);
        }
        fs::write(&path, &emb_bytes).unwrap();

        let ssd = GgufSsdReader::open_path(&path, 0).unwrap();
        let t_info = GgufTensorInfo {
            name: "token_embd.weight".to_string(),
            dims: vec![n_cols as u64, n_rows as u64],
            dtype: GgmlType::IQ3_XXS,
            offset: 0,
            n_bytes: emb_bytes.len() as u64,
        };
        let ids: Vec<u32> = (0..18).map(|i| (i * 5) % n_rows as u32).collect();
        let mut got = vec![0u16; ids.len() * n_cols];
        ssd.read_rows_bf16(&t_info, &ids, &mut got).unwrap();
        for (i, &rid) in ids.iter().enumerate() {
            assert_eq!(
                &got[i * n_cols..(i + 1) * n_cols],
                expected_rows[rid as usize].as_slice()
            );
        }
    }

    #[test]
    fn test_inkling_quant_dequant_exact_q2_0_iq1_s_iq4_nl_q8_0() {
        // 1. Q2_0 (type 42, QK2_0 = 64, 18 bytes/block): 00=-1, 01=0, 10=+1, 11=+2
        assert_eq!(GgmlType::from_u32(42).unwrap(), GgmlType::Q2_0);
        assert_eq!(GgmlType::Q2_0.block_elems(), 64);
        assert_eq!(GgmlType::Q2_0.block_bytes(), 18);
        assert!(GgmlType::Q2_0.supports_row_dequant());

        let d_q2 = f16::from_f32(0.5);
        let mut blk_q2 = [0u8; 18];
        blk_q2[0..2].copy_from_slice(&d_q2.to_le_bytes());
        // Byte 0: j=0 -> 00 (-1), j=1 -> 01 (0), j=2 -> 10 (+1), j=3 -> 11 (+2) => 0b11_10_01_00 = 0xE4
        for byte_idx in 0..16usize {
            blk_q2[2 + byte_idx] = if byte_idx % 2 == 0 { 0xE4 } else { 0x1B };
        }
        let mut out_q2 = vec![0.0f32; 64];
        dequant_row_f32(GgmlType::Q2_0, &blk_q2, &mut out_q2).unwrap();
        let d_f = d_q2.to_f32();
        for j in 0..64usize {
            let expected_q = ((blk_q2[2 + j / 4] >> ((j % 4) * 2)) & 3) as i32 - 1;
            assert!(
                (out_q2[j] - expected_q as f32 * d_f).abs() < 1e-7,
                "Q2_0 mismatch at j={j}"
            );
        }
        assert_eq!(out_q2[0], -0.5);
        assert_eq!(out_q2[1], 0.0);
        assert_eq!(out_q2[2], 0.5);
        assert_eq!(out_q2[3], 1.0);

        // 2. Q8_0 (type 8, QK8_0 = 32, 34 bytes/block)
        let d_q8 = f16::from_f32(0.25);
        let mut blk_q8 = [0u8; 34];
        blk_q8[0..2].copy_from_slice(&d_q8.to_le_bytes());
        for j in 0..32usize {
            blk_q8[2 + j] = (j as i8 - 16) as u8;
        }
        let mut out_q8 = vec![0.0f32; 32];
        dequant_row_f32(GgmlType::Q8_0, &blk_q8, &mut out_q8).unwrap();
        for j in 0..32usize {
            assert!((out_q8[j] - (j as i32 - 16) as f32 * 0.25).abs() < 1e-7);
        }

        // 3. IQ4_NL (type 20, QK4_NL = 32, 18 bytes/block)
        let d_nl = f16::from_f32(0.125);
        let mut blk_nl = [0u8; 18];
        blk_nl[0..2].copy_from_slice(&d_nl.to_le_bytes());
        for j in 0..16usize {
            blk_nl[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut out_nl = vec![0.0f32; 32];
        dequant_row_f32(GgmlType::IQ4_NL, &blk_nl, &mut out_nl).unwrap();
        for j in 0..16usize {
            assert!((out_nl[j] - KVALUES_IQ4NL[j] as f32 * 0.125).abs() < 1e-7);
            assert!((out_nl[16 + j] - KVALUES_IQ4NL[15 - j] as f32 * 0.125).abs() < 1e-7);
        }

        // 4. IQ1_S (type 19, QK_K = 256, 50 bytes/block)
        let d_iq1 = f16::from_f32(0.0625);
        let mut blk_iq1 = [0u8; 50];
        blk_iq1[0..2].copy_from_slice(&d_iq1.to_le_bytes());
        for i in 0..32usize {
            blk_iq1[2 + i] = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        for ib in 0..8usize {
            let qh_w: u16 = ((ib as u16) << 12) | if ib % 2 == 1 { 0x8000 } else { 0 } | ((ib as u16 * 173) & 0x0FFF);
            blk_iq1[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qh_w.to_le_bytes());
        }
        let mut out_iq1 = vec![0.0f32; 256];
        dequant_row_f32(GgmlType::IQ1_S, &blk_iq1, &mut out_iq1).unwrap();
        let d_iq1_f = d_iq1.to_f32();
        for ib in 0..8usize {
            let qh_w = u16::from_le_bytes([blk_iq1[34 + 2 * ib], blk_iq1[35 + 2 * ib]]);
            let dl = d_iq1_f * (2 * (((qh_w >> 12) & 7) as i32) + 1) as f32;
            let delta = if (qh_w & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4usize {
                let idx = (blk_iq1[2 + ib * 4 + l] as usize) | ((((qh_w >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8usize {
                    let expected = dl * ((grid[j] as i8) as f32 + delta);
                    assert!(
                        (out_iq1[ib * 32 + l * 8 + j] - expected).abs() < 1e-7,
                        "IQ1_S mismatch at ib={ib} l={l} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn aligned_nocache_pread_handles_unaligned_cross_page_eof_and_multichunk() {
        assert!(parse_aligned_nocache_env("1"));
        assert!(parse_aligned_nocache_env("true"));
        assert!(!parse_aligned_nocache_env("0"));
        assert!(!parse_aligned_nocache_env("false"));
        assert!(!parse_aligned_nocache_env("off"));

        // Non-16K-aligned file spanning > 4 MiB (exercises both EOF tail and multi-chunk staging).
        let path = make_scratch_path("aligned_nocache_stage");
        let _guard = ScratchFileGuard(path.clone());
        let file_len = 5 * 1024 * 1024 + 3_333usize;
        let payload: Vec<u8> = (0usize..file_len)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        fs::write(&path, &payload).unwrap();

        let reader = GgufSsdReader::open_path(&path, 0).unwrap();

        // 1. Small unaligned read straddling a 16 KiB boundary.
        let mut buf_small = vec![0u8; 4_099];
        pread_aligned_nocache(reader.fd, 16_384 - 137, &mut buf_small).unwrap();
        assert_eq!(&buf_small[..], &payload[16_384 - 137..16_384 - 137 + 4_099]);

        // 2. Unaligned read ending at exact non-page-aligned EOF.
        let tail_len = 9_111usize;
        let tail_off = file_len - tail_len;
        let mut buf_tail = vec![0u8; tail_len];
        pread_aligned_nocache(reader.fd, tail_off as u64, &mut buf_tail).unwrap();
        assert_eq!(&buf_tail[..], &payload[tail_off..]);

        // 3. Large unaligned multi-chunk (> 4 MiB) read up to EOF.
        let big_off = 12_345usize;
        let mut buf_big = vec![0u8; file_len - big_off];
        pread_aligned_nocache(reader.fd, big_off as u64, &mut buf_big).unwrap();
        assert_eq!(&buf_big[..], &payload[big_off..]);

        // 4. Read past EOF must return UnexpectedEof.
        let mut past_eof = vec![0u8; 64];
        let err = pread_aligned_nocache(reader.fd, (file_len - 16) as u64, &mut past_eof)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn evict_mapped_slice_pages_aligns_and_safely_invalidates_map_shared() {
        // 1. Pure page-alignment boundary checks.
        assert_eq!(page_align_range(0, 100, 16_384), None);
        assert_eq!(page_align_range(16_384, 0, 16_384), None);
        assert_eq!(page_align_range(16_384, 100, 12_000), None);
        assert_eq!(
            page_align_range(16_384 + 37, 100, 16_384),
            Some((16_384, 16_384))
        );
        assert_eq!(
            page_align_range(16_384 + 16_000, 1_000, 16_384),
            Some((16_384, 32_768))
        );

        // 2. Null / zero-length guard returns false safely.
        assert!(!evict_mapped_slice_pages(std::ptr::null_mut(), 4096));
        assert!(!GgufFile::evict_mapped_slice_pages(
            16_384 as *mut c_void,
            0
        ));

        // 3. Real MAP_SHARED mmap eviction on aligned and unaligned interior slices.
        let path = make_scratch_path("evict_msync");
        let _guard = ScratchFileGuard(path.clone());
        let data: Vec<u8> = (0..65_536usize).map(|i| ((i * 19 + 3) & 0xFF) as u8).collect();
        fs::write(&path, &data).unwrap();

        let file = File::open(&path).unwrap();
        let mmap = unsafe { Mmap::map(&file).unwrap() };
        assert!(evict_mapped_slice_pages(
            mmap.as_ptr() as *mut c_void,
            mmap.len()
        ));
        let unaligned_ptr = unsafe { mmap.as_ptr().add(333) as *mut c_void };
        assert!(GgufFile::evict_mapped_slice_pages(unaligned_ptr, 20_000));
        // Backing file contents remain 100% intact after page-cache invalidation.
        assert_eq!(&mmap[..], &data[..]);
    }
}
