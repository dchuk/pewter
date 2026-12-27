//! Zero-copy GGUF v2/v3 reader, `F_NOCACHE` row/layer SSD streamer, exact `Q4_K`
//! CPU row dequantizer, and Muse Glimmer 1.5 tokenizer + Jinja2 chat-template helper.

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
    BF16 = 30,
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
            30 => Ok(Self::BF16),
            other => bail!("Unsupported GGML tensor type ID {other}"),
        }
    }

    /// Number of scalar elements encoded per block (`1`, `32`, or `256`).
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Serialized byte size of one block of [`Self::block_elems`] elements.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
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
    SkippedArray { elem_type: u32, len: u64 },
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
                    self.skip_array_elements(elem_type, len)?;
                    Ok(GgufValue::SkippedArray { elem_type, len })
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

    /// Read and dequantize `Q4_K` rows (`row_ids`) from `tensor` directly into `dst_bf16`
    /// (`[row_ids.len(), n_cols]`).
    ///
    /// Uses stack scratch (`<= 4096` B, zero heap allocation for `hidden=6656` where `row_bytes=3744`)
    /// and parallelizes across deduplicated sorted rows with Rayon when `row_ids.len() >= 16`.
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
        let n_cols = tensor.n_cols();
        let n_rows = tensor.n_rows();
        let row_bytes = tensor.row_bytes();
        let needed = row_ids
            .len()
            .checked_mul(n_cols)
            .ok_or_else(|| anyhow!("read_q4k_rows_bf16 output size overflow"))?;
        if dst_bf16.len() < needed {
            bail!(
                "read_q4k_rows_bf16 dst_bf16 len {} < required {needed}",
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
            dequant_q4k_row_bf16(raw_buf, dst_row);
            Ok(())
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
        if dst.len() <= PREAD_CHUNK_BYTES {
            return pread_exact(raw_fd, dst, file_offset as libc::off_t);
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
                    pread_exact(raw_fd, chunk, chunk_off as libc::off_t)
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
    pub fn render_chat_template_src(
        tmpl_src: &str,
        messages: &[JsonValue],
        reasoning_effort: &str,
        tools: Option<&[JsonValue]>,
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
        let effort_val = if reasoning_effort.is_empty() {
            Value::from("")
        } else {
            Value::from(reasoning_effort)
        };

        let rendered = tmpl
            .render(context! {
                messages => msg_vals,
                tools => tools_val,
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
        if let Some(ref tmpl_src) = self.chat_template {
            if let Ok(rendered) = Self::render_chat_template_src(
                tmpl_src,
                messages,
                reasoning_effort,
                tools,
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
        assert_eq!(
            gguf.kv.get("tokenizer.ggml.tokens"),
            Some(&GgufValue::SkippedArray {
                elem_type: 8,
                len: 300
            })
        );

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
}
