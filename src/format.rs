use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use serde::{Deserialize, Serialize};

use crate::metal::MtlBuffer;

/// Magic header bytes for `.pupbin` files (v1 and v2).
pub const PUPBIN_MAGIC: &[u8; 8] = b"PUPBIN01";

/// Legacy `.pupbin` v1 format version (all dense/embed/lm_head/dflash weights Q8, embed inside shared).
pub const PUPBIN_VERSION: u32 = 1;

/// `.pupbin` v2 format version (multi-precision dense/lm_head/embed/dflash + optional separate embed section).
pub const PUPBIN_VERSION_V2: u32 = 2;

/// Required page alignment for zero-copy Metal `bytesNoCopy` sections.
pub const PAGE_ALIGN: u64 = 4096;

/// Per-expert `gate_up` and `down` 9-bit LUT SoA sub-buffer offsets inside one `ExpertPacked` slab.
pub const EXPERT_GU_LO_OFF: usize = 0; // 524_288 B
pub const EXPERT_GU_HI_OFF: usize = 524_288; //  65_536 B
pub const EXPERT_GU_SC_OFF: usize = 589_824; //  16_384 B
pub const EXPERT_DN_LO_OFF: usize = 606_208; // 262_144 B
pub const EXPERT_DN_HI_OFF: usize = 868_352; //  32_768 B
pub const EXPERT_DN_SC_OFF: usize = 901_120; //   8_192 B

/// Total byte stride of one routed expert (`222 * 4096` B — exact 4KB page multiple!).
pub const EXPERT_STRIDE_BYTES: usize = 909_312;

/// Total bytes for all 256 routed experts in one transformer layer (`232,783,872` B).
pub const LAYER_EXPERTS_BYTES: usize = 256 * EXPERT_STRIDE_BYTES;

/// Location and metadata of a single tensor inside the `shared` or `dflash` section.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorLoc {
    /// Byte offset relative to `shared_section_offset` (or `dflash_section_offset` for `dflash.*`).
    pub offset: u64,
    pub bytes: u64,
    pub shape: Vec<usize>,
    pub dtype: String,
}

fn default_bits_8() -> u8 {
    8
}

/// JSON manifest stored immediately after the 16-byte `.pupbin` file header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PupBinManifest {
    pub version: u32,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub valid_vocab: usize,
    pub levels: [f32; 4],
    pub shared_section_offset: u64,
    pub shared_section_len: u64,
    pub experts_section_offset: u64,
    pub experts_section_len: u64,
    pub dflash_section_offset: u64,
    pub dflash_section_len: u64,
    pub tensors: BTreeMap<String, TensorLoc>,
    pub engram_rows_per_shard: usize,
    pub engram_width: usize,
    pub engram_dir: String,
    /// Bit-width for dense target Q-projections (GDN, QSA, HC, PLE, MoE shared expert): `8`, `6`, or `4`.
    #[serde(default = "default_bits_8")]
    pub dense_bits: u8,
    /// Bit-width for `lm_head`: `8` or `6`.
    #[serde(default = "default_bits_8")]
    pub lm_head_bits: u8,
    /// Bit-width for `embed`: `8` or `6`.
    #[serde(default = "default_bits_8")]
    pub embed_bits: u8,
    /// Bit-width for DFlash2 projections (`fc`, `qkv`, `o`, `gate_up`, `down`): `8` or `4`.
    #[serde(default = "default_bits_8")]
    pub dflash_bits: u8,
    /// When true (`dense_bits == 4`), dense Q4 weights are pre-rotated along input dim `N` by
    /// `H_128 * diag(signs_128)` with `[128]` `f16` tensor `"signs_128"` stored in `shared_buf`.
    #[serde(default)]
    pub hadamard_q4: bool,
    /// 4 KB-aligned byte offset of the separate `embed` section in `.pupbin` v2 (`0` when inside `shared`).
    #[serde(default)]
    pub embed_offset: u64,
    /// 4 KB-aligned byte length of the separate `embed` section (`0` when inside `shared`).
    /// When `embed_size > 0`, `embed.*` tensor offsets are relative to `embed_offset`.
    #[serde(default)]
    pub embed_size: u64,
}

/// Memory-mapped `.pupbin` file exposing zero-copy Metal buffers for shared, embed, expert, and DFlash2 sections.
pub struct PupBinFile {
    pub manifest: PupBinManifest,
    pub file_path: PathBuf,
    mmap: Mmap,
    _file: File,
}

impl PupBinFile {
    /// Open and validate a `.pupbin` v1 or v2 archive via read-only `mmap`.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open .pupbin file '{}'", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed to mmap '{}'", path.display()))?;

        if mmap.len() < 16 {
            bail!(
                ".pupbin file '{}' is too small ({} bytes)",
                path.display(),
                mmap.len()
            );
        }
        if &mmap[0..8] != PUPBIN_MAGIC {
            bail!(
                "Invalid .pupbin magic in '{}': expected {:?}",
                path.display(),
                PUPBIN_MAGIC
            );
        }
        let manifest_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let manifest_end = 16usize
            .checked_add(manifest_len)
            .ok_or_else(|| anyhow!("Manifest length overflow"))?;
        if manifest_end > mmap.len() {
            bail!(
                "Truncated .pupbin manifest: need {manifest_end} bytes, file is {} bytes",
                mmap.len()
            );
        }

        let manifest: PupBinManifest = serde_json::from_slice(&mmap[16..manifest_end])
            .context("Failed to deserialize PupBinManifest JSON")?;

        if manifest.version != PUPBIN_VERSION && manifest.version != PUPBIN_VERSION_V2 {
            bail!(
                "Unsupported .pupbin version {} in '{}' (supported: {PUPBIN_VERSION}, {PUPBIN_VERSION_V2})",
                manifest.version,
                path.display()
            );
        }

        // Validate section bounds and 4KB page alignment.
        Self::check_section(
            "shared",
            manifest.shared_section_offset,
            manifest.shared_section_len,
            mmap.len() as u64,
        )?;
        if manifest.embed_size > 0 {
            Self::check_section(
                "embed",
                manifest.embed_offset,
                manifest.embed_size,
                mmap.len() as u64,
            )?;
        }
        Self::check_section(
            "experts",
            manifest.experts_section_offset,
            manifest.experts_section_len,
            mmap.len() as u64,
        )?;
        if manifest.dflash_section_len > 0 {
            Self::check_section(
                "dflash",
                manifest.dflash_section_offset,
                manifest.dflash_section_len,
                mmap.len() as u64,
            )?;
        }

        Ok(Self {
            manifest,
            file_path: path.to_path_buf(),
            mmap,
            _file: file,
        })
    }

    /// Filesystem path of the opened `.pupbin` file (for `F_NOCACHE` on-demand streaming).
    pub fn path(&self) -> &Path {
        &self.file_path
    }

    fn check_section(name: &str, off: u64, len: u64, file_len: u64) -> Result<()> {
        if !off.is_multiple_of(PAGE_ALIGN) {
            bail!("{name} section offset {off} is not {PAGE_ALIGN}-byte aligned");
        }
        if !len.is_multiple_of(PAGE_ALIGN) {
            bail!("{name} section length {len} is not {PAGE_ALIGN}-byte aligned");
        }
        let end = off
            .checked_add(len)
            .ok_or_else(|| anyhow!("{name} section bounds overflow"))?;
        if end > file_len {
            bail!("{name} section [{off}..{end}] exceeds file length {file_len}");
        }
        Ok(())
    }

    /// Zero-copy Metal buffer covering the entire `shared` section.
    ///
    /// Caller must keep `self` (`PupBinFile`) alive as long as the returned buffer is in use.
    pub fn shared_metal_buf(&self, device: &ProtocolObject<dyn MTLDevice>) -> Result<MtlBuffer> {
        let off = self.manifest.shared_section_offset as usize;
        let len = self.manifest.shared_section_len as usize;
        let ptr = unsafe { self.mmap.as_ptr().add(off) as *mut c_void };
        unsafe { MtlBuffer::from_mmap_nocopy(device, ptr, len) }
    }

    /// Zero-copy Metal buffer covering layer `layer`'s 256 routed experts (`232,783,872` B).
    ///
    /// Caller must keep `self` (`PupBinFile`) alive as long as the returned buffer is in use.
    pub fn layer_experts_metal_buf(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        layer: usize,
    ) -> Result<MtlBuffer> {
        if layer >= self.manifest.num_layers {
            bail!(
                "Requested layer {layer} out of range (num_layers={})",
                self.manifest.num_layers
            );
        }
        let rel = (layer as u64)
            .checked_mul(LAYER_EXPERTS_BYTES as u64)
            .ok_or_else(|| anyhow!("Expert layer offset overflow"))?;
        if rel + (LAYER_EXPERTS_BYTES as u64) > self.manifest.experts_section_len {
            bail!("Layer {layer} experts exceed experts_section_len");
        }
        let off = (self.manifest.experts_section_offset + rel) as usize;
        let ptr = unsafe { self.mmap.as_ptr().add(off) as *mut c_void };
        unsafe { MtlBuffer::from_mmap_nocopy(device, ptr, LAYER_EXPERTS_BYTES) }
    }

    /// Zero-copy Metal buffer covering the separate `embed` section if present (`embed_size > 0`).
    ///
    /// Caller must keep `self` (`PupBinFile`) alive as long as the returned buffer is in use.
    pub fn embed_metal_buf(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Option<MtlBuffer>> {
        if self.manifest.embed_size == 0 {
            return Ok(None);
        }
        let off = self.manifest.embed_offset as usize;
        let len = self.manifest.embed_size as usize;
        let ptr = unsafe { self.mmap.as_ptr().add(off) as *mut c_void };
        let buf = unsafe { MtlBuffer::from_mmap_nocopy(device, ptr, len) }?;
        Ok(Some(buf))
    }

    /// Zero-copy Metal buffer covering the `dflash` section if DFlash2 weights were packed.
    ///
    /// Caller must keep `self` (`PupBinFile`) alive as long as the returned buffer is in use.
    pub fn dflash_metal_buf(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Option<MtlBuffer>> {
        if self.manifest.dflash_section_len == 0 {
            return Ok(None);
        }
        let off = self.manifest.dflash_section_offset as usize;
        let len = self.manifest.dflash_section_len as usize;
        let ptr = unsafe { self.mmap.as_ptr().add(off) as *mut c_void };
        let buf = unsafe { MtlBuffer::from_mmap_nocopy(device, ptr, len) }?;
        Ok(Some(buf))
    }

    /// Look up tensor location metadata by canonical `.pupbin` tensor name.
    pub fn tensor(&self, name: &str) -> Result<&TensorLoc> {
        self.manifest
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Tensor '{name}' not found in .pupbin manifest"))
    }

    /// Direct CPU read-only byte slice of any tensor (`dflash.*` from `dflash` section,
    /// `embed.*` from `embed` section when `embed_size > 0`, else `shared`).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let loc = self.tensor(name)?;
        let base = if name.starts_with("dflash.") {
            self.manifest.dflash_section_offset
        } else if name.starts_with("embed.") && self.manifest.embed_size > 0 {
            self.manifest.embed_offset
        } else {
            self.manifest.shared_section_offset
        };
        let start = (base + loc.offset) as usize;
        let end = start + loc.bytes as usize;
        if end > self.mmap.len() {
            bail!("Tensor '{name}' [{start}..{end}] exceeds file length");
        }
        Ok(&self.mmap[start..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_manifest_json_deserializes_with_v2_defaults() {
        let v1_json = r#"{
            "version": 1,
            "num_layers": 40,
            "hidden_size": 2048,
            "vocab_size": 248320,
            "valid_vocab": 248077,
            "levels": [-0.47871518, -0.10835797, 0.31025597, 0.8389428],
            "shared_section_offset": 524288,
            "shared_section_len": 4096,
            "experts_section_offset": 528384,
            "experts_section_len": 0,
            "dflash_section_offset": 0,
            "dflash_section_len": 0,
            "tensors": {},
            "engram_rows_per_shard": 1250028,
            "engram_width": 128,
            "engram_dir": "/tmp"
        }"#;
        let m: PupBinManifest = serde_json::from_str(v1_json).unwrap();
        assert_eq!(m.version, 1);
        assert_eq!(m.dense_bits, 8);
        assert_eq!(m.lm_head_bits, 8);
        assert_eq!(m.embed_bits, 8);
        assert_eq!(m.dflash_bits, 8);
        assert!(!m.hadamard_q4);
        assert_eq!(m.embed_offset, 0);
        assert_eq!(m.embed_size, 0);
    }

    #[test]
    fn v2_manifest_roundtrip_preserves_fields() {
        let m = PupBinManifest {
            version: PUPBIN_VERSION_V2,
            num_layers: 40,
            hidden_size: 2048,
            vocab_size: 248_320,
            valid_vocab: 248_077,
            levels: [-0.47, -0.10, 0.31, 0.83],
            shared_section_offset: 524_288,
            shared_section_len: 8192,
            experts_section_offset: 540_672,
            experts_section_len: 0,
            dflash_section_offset: 540_672,
            dflash_section_len: 4096,
            tensors: BTreeMap::new(),
            engram_rows_per_shard: 1_250_028,
            engram_width: 128,
            engram_dir: "/tmp".to_string(),
            dense_bits: 4,
            lm_head_bits: 6,
            embed_bits: 6,
            dflash_bits: 4,
            hadamard_q4: true,
            embed_offset: 532_480,
            embed_size: 8192,
        };
        let s = serde_json::to_string(&m).unwrap();
        let m2: PupBinManifest = serde_json::from_str(&s).unwrap();
        assert_eq!(m2.version, 2);
        assert_eq!(m2.dense_bits, 4);
        assert_eq!(m2.lm_head_bits, 6);
        assert_eq!(m2.embed_bits, 6);
        assert_eq!(m2.dflash_bits, 4);
        assert!(m2.hadamard_q4);
        assert_eq!(m2.embed_offset, 532_480);
        assert_eq!(m2.embed_size, 8192);
    }
}
