//! Apple Neural Engine (ANE) dynamic-weight FP16 prefill engine and zero-copy
//! Metal <-> IOSurface bridge for Pewter.
//!
//! Architecture:
//! - Dynamically loads `AppleNeuralEngine.framework` via `dlopen` and resolves private
//!   Objective-C classes (`_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`, `_ANERequest`,
//!   `_ANEIOSurfaceObject`). Any failure returns `Err(...)` cleanly so callers silently fall
//!   back to 100% Metal.
//! - Allocates 16 KiB-aligned `IOSurface`s (`AneSurface`) wrapped zero-copy into
//!   `StorageModeShared` `MtlBuffer`s (dropping `MTLBuffer` strictly before `CFRelease`).
//! - Compiles ONE weight-free MIL v1.3 program per `(B, K_t, N_t)` tile shape
//!   (`matmul(transpose_x = false, transpose_y = true)`) and executes N pre-bound
//!   `_ANERequest`s back-to-back with zero context-switch overhead.
//! - Provides `AneBridgePipelines` for GPU BF16->FP16 activation slicing, symmetric Q8 /
//!   Q4_K / Ora-2.5bpw (`Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`,
//!   `IQ2_XXS`, `IQ1_M`) weight tile dequantization directly into `AneSurface`s, and
//!   pure-FP32 multi-K-tile reduction back into BF16 outputs.

use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use objc2::encode::{Encoding, RefEncode};
use objc2::msg_send;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2_foundation::{NSData, NSError, NSString};
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSharedEvent};

use crate::gguf::GgmlType;
use crate::metal::{MetalContext, MtlBuffer};

/// Embedded Metal shader source for the zero-copy Metal <-> ANE IOSurface bridge.
pub const ANE_BRIDGE_SHADER_SOURCE: &str = include_str!("../shaders/ane_bridge.metal");

/// Apple Silicon page alignment (16 KiB) used for zero-copy `IOSurface` <-> `MTLBuffer` sharing.
pub const ANE_SURFACE_ALIGN: usize = 16 * 1024;

/// Default ANE QoS class (`QOS_CLASS_USER_INITIATED = 21`).
pub const ANE_DEFAULT_QOS: u32 = 21;

/// Default percentage of output rows offloaded to ANE during hybrid GPU || ANE prefill.
pub const DEFAULT_ANE_SPLIT_PCT: usize = 37;

/// Minimum allowed ANE row-split percentage (`PEWTER_ANE_SPLIT_PCT`).
pub const MIN_ANE_SPLIT_PCT: usize = 10;

/// Maximum allowed ANE row-split percentage (`PEWTER_ANE_SPLIT_PCT`).
pub const MAX_ANE_SPLIT_PCT: usize = 75;

/// Default minimum prompt token/row floor (`PEWTER_ANE_MIN_ROWS`) below which prefill stays 100%
/// on GPU without paying Apple7/8 ANE compile/IPC floor overhead (`paperniuk/splash` PR #221).
pub const DEFAULT_ANE_MIN_ROWS: usize = 128;

/// Hard lower clamp for `PEWTER_ANE_MIN_ROWS` (`>= 16` rows).
pub const MIN_ANE_MIN_ROWS_CLAMP: usize = 16;

/// Default periodic re-raise watchdog interval in milliseconds (`PEWTER_ANE_WATCHDOG_MS`, `0`
/// disables) guarding against the rare M1 Pro `MTLSharedEvent` / ANE signal race without
/// busy-spinning (`paperniuk/splash` PR #221).
pub const DEFAULT_ANE_WATCHDOG_MS: u64 = 10;

const ANE_FRAMEWORK_PATH: &str =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

const K_CF_NUMBER_SINT64_TYPE: isize = 4;
const IOSURFACE_LOCK_READ_ONLY: u32 = 1;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFAllocatorDefault: *const c_void;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
    fn CFDictionaryCreateMutable(
        allocator: *const c_void,
        capacity: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> *mut c_void;
    fn CFDictionarySetValue(dict: *mut c_void, key: *const c_void, value: *const c_void);
    fn CFNumberCreate(
        allocator: *const c_void,
        the_type: isize,
        value_ptr: *const c_void,
    ) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    static kIOSurfaceWidth: *const c_void;
    static kIOSurfaceHeight: *const c_void;
    static kIOSurfaceBytesPerElement: *const c_void;
    static kIOSurfaceBytesPerRow: *const c_void;
    static kIOSurfaceAllocSize: *const c_void;
    static kIOSurfacePixelFormat: *const c_void;
    fn IOSurfaceCreate(properties: *const c_void) -> *mut c_void;
    fn IOSurfaceGetBaseAddress(buffer: *mut c_void) -> *mut c_void;
    fn IOSurfaceGetAllocSize(buffer: *mut c_void) -> usize;
    fn IOSurfaceLock(buffer: *mut c_void, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(buffer: *mut c_void, options: u32, seed: *mut u32) -> i32;
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {
    fn NSTemporaryDirectory() -> *mut NSString;
}

// =============================================================================
// 1. Environment Controls
// =============================================================================

fn parse_ane_prefill_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

fn parse_ane_split_pct(raw: &str, default_pct: usize) -> usize {
    raw.trim()
        .parse::<usize>()
        .unwrap_or(default_pct)
        .clamp(MIN_ANE_SPLIT_PCT, MAX_ANE_SPLIT_PCT)
}

fn parse_ane_min_rows(raw: &str, default_min_rows: usize) -> usize {
    raw.trim()
        .parse::<usize>()
        .unwrap_or(default_min_rows)
        .max(MIN_ANE_MIN_ROWS_CLAMP)
}

fn parse_ane_watchdog_ms(raw: &str, default_ms: u64) -> u64 {
    let trimmed = raw.trim();
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    ) {
        return 0;
    }
    trimmed.parse::<u64>().unwrap_or(default_ms)
}

/// Returns whether hybrid GPU || ANE prefill is enabled via `PEWTER_ANE_PREFILL`
/// (defaults to `true` on Apple Silicon; set `PEWTER_ANE_PREFILL=0|false|off|no` to disable).
pub fn ane_prefill_enabled_from_env() -> bool {
    std::env::var("PEWTER_ANE_PREFILL")
        .map(|v| parse_ane_prefill_flag(&v))
        .unwrap_or(true)
}

/// Returns whether the lock-free 4 KiB atomic seqlock + double-buffered `IOSurface` ping-pong
/// bridge is enabled via `PEWTER_ANE_SEQLOCK` (defaults to `false` for clean A/B testing).
pub fn ane_seqlock_enabled_from_env() -> bool {
    std::env::var("PEWTER_ANE_SEQLOCK")
        .map(|v| parse_ane_prefill_flag(&v))
        .unwrap_or(false)
}

/// Returns whether the 100%-ANE chunk-16 Euler-product Gated DeltaNet kernel is enabled via
/// `PUPS_ANE_GDN` (defaults to `false` for clean A/B testing).
pub fn ane_gdn_enabled_from_env() -> bool {
    std::env::var("PUPS_ANE_GDN")
        .map(|v| parse_ane_prefill_flag(&v))
        .unwrap_or(false)
}

/// Parse `PEWTER_ANE_CHUNK_PIPE` (`1` / `true` / `on` / `yes` enables; default `false` opt-in).
#[inline]
pub fn parse_ane_chunk_pipe_env(raw: Option<&str>) -> bool {
    raw.map(parse_ane_prefill_flag).unwrap_or(false)
}

/// Returns whether the opt-in Causal Chunk-Pair ANE/GPU Pipeline (`PEWTER_ANE_CHUNK_PIPE=1`,
/// `jundot/omlx` `2b73d25a` / PR #6808) is enabled (default `false` opt-in for clean A/B on
/// `pp1024`/`pp2048`).
pub fn ane_chunk_pipe_enabled_from_env() -> bool {
    let raw = std::env::var("PEWTER_ANE_CHUNK_PIPE").ok();
    parse_ane_chunk_pipe_env(raw.as_deref())
}

/// One causal chunk pair `(chunk_0, chunk_1)` of equal ANE-bucketed length `chunk_len`.
///
/// While Metal GPU runs attention/GDN/MoE for `chunk_0`, ANE asynchronously overlaps the fused
/// attention-input projections (`in_proj_qkv + z` on GDN; `q + k + v` on QSA) for `chunk_1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CausalChunkPair {
    pub chunk0_start: usize,
    pub chunk0_len: usize,
    pub chunk1_start: usize,
    pub chunk1_len: usize,
}

/// Complete causal chunk-pair execution plan for a prefill prompt of `prompt_len` tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalChunkPipePlan {
    pub chunk_len: usize,
    pub pairs: Vec<CausalChunkPair>,
    pub tail_start: usize,
    pub tail_len: usize,
}

impl CausalChunkPipePlan {
    /// Returns `true` when at least one causal `(chunk_0, chunk_1)` pair is scheduled.
    #[inline]
    pub fn has_pairs(&self) -> bool {
        !self.pairs.is_empty()
    }
}

/// Plan causal `(chunk_0, chunk_1)` pairs for `prompt_len` given `max_chunk` and `enabled`.
///
/// Picks the largest fixed ANE bucket (`1024`, `512`, or `256`) `<= max_chunk` satisfying
/// `prompt_len >= 2 * chunk_len`. Any leftover tokens (`tail_start..prompt_len`) execute via
/// standard chunked prefill.
pub fn plan_causal_chunk_pairs(
    prompt_len: usize,
    max_chunk: usize,
    enabled: bool,
) -> CausalChunkPipePlan {
    if !enabled || prompt_len < 512 {
        return CausalChunkPipePlan {
            chunk_len: 0,
            pairs: Vec::new(),
            tail_start: 0,
            tail_len: prompt_len,
        };
    }

    let mut chosen = 0usize;
    for &bucket in &[1024usize, 512, 256] {
        if bucket <= max_chunk && prompt_len >= bucket * 2 {
            chosen = bucket;
            break;
        }
    }
    if chosen == 0 {
        return CausalChunkPipePlan {
            chunk_len: 0,
            pairs: Vec::new(),
            tail_start: 0,
            tail_len: prompt_len,
        };
    }

    let pair_span = chosen * 2;
    let n_pairs = prompt_len / pair_span;
    let mut pairs = Vec::with_capacity(n_pairs);
    for p in 0..n_pairs {
        let c0 = p * pair_span;
        pairs.push(CausalChunkPair {
            chunk0_start: c0,
            chunk0_len: chosen,
            chunk1_start: c0 + chosen,
            chunk1_len: chosen,
        });
    }
    let tail_start = n_pairs * pair_span;
    CausalChunkPipePlan {
        chunk_len: chosen,
        pairs,
        tail_start,
        tail_len: prompt_len - tail_start,
    }
}

/// Returns the ANE row-split percentage from `PEWTER_ANE_SPLIT_PCT` (clamped to `10..=75`),
/// falling back to `default_pct.clamp(10, 75)`.
pub fn ane_split_pct_from_env(default_pct: usize) -> usize {
    match std::env::var("PEWTER_ANE_SPLIT_PCT") {
        Ok(raw) => parse_ane_split_pct(&raw, default_pct),
        Err(_) => default_pct.clamp(MIN_ANE_SPLIT_PCT, MAX_ANE_SPLIT_PCT),
    }
}

/// Returns the Apple7/8 ANE minimum prompt-row floor from `PEWTER_ANE_MIN_ROWS` (default `128`,
/// clamped `>= 16`). Prompts with `T < min_rows` stay 100% on GPU without paying ANE compile/IPC
/// floor overhead (`paperniuk/splash` PR #221).
pub fn ane_min_rows_from_env() -> usize {
    ane_min_rows_with_default(DEFAULT_ANE_MIN_ROWS)
}

/// Returns the ANE minimum prompt-row floor from `PEWTER_ANE_MIN_ROWS` (clamped `>= 16`),
/// falling back to `default_min_rows.max(16)`.
pub fn ane_min_rows_with_default(default_min_rows: usize) -> usize {
    let fallback = default_min_rows.max(MIN_ANE_MIN_ROWS_CLAMP);
    match std::env::var("PEWTER_ANE_MIN_ROWS") {
        Ok(raw) => parse_ane_min_rows(&raw, fallback),
        Err(_) => fallback,
    }
}

/// Returns `true` when `rows` meets or exceeds the Apple7/8 ANE minimum-row floor
/// (`min_rows.max(16)`). Short prompts (`rows < min_rows`) return `false` so they stay 100% on GPU.
#[inline]
pub fn should_use_ane_for_rows(rows: usize, min_rows: usize) -> bool {
    rows >= min_rows.max(MIN_ANE_MIN_ROWS_CLAMP)
}

/// Convenience check applying [`ane_min_rows_from_env`] to `rows`.
#[inline]
pub fn should_use_ane_for_rows_from_env(rows: usize) -> bool {
    should_use_ane_for_rows(rows, ane_min_rows_from_env())
}

/// Compute the number of output/batch rows assigned to ANE given `total_rows`, a sweepable
/// `split_pct` (`10..=75`), the Apple7/8 min-row floor `min_rows` (`>= 16`), and a tile alignment
/// `tile_align`. Returns `0` (100% GPU) whenever `total_rows < min_rows.max(16)`.
#[inline]
pub fn compute_ane_row_split(
    total_rows: usize,
    split_pct: usize,
    min_rows: usize,
    tile_align: usize,
) -> usize {
    if !should_use_ane_for_rows(total_rows, min_rows) {
        return 0;
    }
    let pct = split_pct.clamp(MIN_ANE_SPLIT_PCT, MAX_ANE_SPLIT_PCT);
    let align = tile_align.max(1);
    let raw = (total_rows.saturating_mul(pct)) / 100;
    ((raw / align) * align).min(total_rows)
}

/// Returns the `MTLSharedEvent` / ANE evaluation periodic re-raise watchdog interval in
/// milliseconds from `PEWTER_ANE_WATCHDOG_MS` (default `10`; `0` disables).
pub fn ane_watchdog_ms_from_env() -> u64 {
    match std::env::var("PEWTER_ANE_WATCHDOG_MS") {
        Ok(raw) => parse_ane_watchdog_ms(&raw, DEFAULT_ANE_WATCHDOG_MS),
        Err(_) => DEFAULT_ANE_WATCHDOG_MS,
    }
}

/// Returns `Some(Duration)` when the ANE shared-event watchdog is enabled (`PEWTER_ANE_WATCHDOG_MS > 0`),
/// or `None` when disabled (`PEWTER_ANE_WATCHDOG_MS=0`).
pub fn ane_watchdog_interval_from_env() -> Option<Duration> {
    let ms = ane_watchdog_ms_from_env();
    if ms == 0 {
        None
    } else {
        Some(Duration::from_millis(ms))
    }
}

/// Relative GPU probe drift threshold (`10%`) beyond which a saved ANE split calibration
/// is considered stale (e.g., saved while the Mac was busy or thermal-throttled) and must
/// be recalibrated (`incoai/splash` `#1531`).
pub const ANE_PROBE_RECALIBRATE_DRIFT: f64 = 0.10;

/// Returns `true` when the live GPU probe time (`live_ms`) diverges by more than 10% from
/// the saved calibration baseline (`saved_ms`) in either direction (`live_ms > saved_ms * 1.10`
/// or `saved_ms > live_ms * 1.10`), or when either measurement is non-finite / non-positive.
///
/// Prevents a calibration captured on a busy/throttled Mac from locking in a suboptimal
/// `ane_split_pct` once the machine becomes idle (or vice versa).
#[inline]
pub fn should_recalibrate_ane_probe(saved_ms: f64, live_ms: f64) -> bool {
    if !saved_ms.is_finite() || !live_ms.is_finite() || saved_ms <= 0.0 || live_ms <= 0.0 {
        return true;
    }
    let threshold = 1.0 + ANE_PROBE_RECALIBRATE_DRIFT;
    live_ms > saved_ms * threshold || saved_ms > live_ms * threshold
}

// =============================================================================
// 2. Dynamic `AppleNeuralEngine.framework` Runtime
// =============================================================================

/// Resolved private Objective-C classes from `AppleNeuralEngine.framework`.
///
/// Fails cleanly if the private framework or any required class is unavailable on
/// the current macOS version, allowing callers to fall back to 100% Metal.
#[derive(Clone, Copy, Debug)]
pub struct AneRuntime {
    cls_descriptor: &'static AnyClass,
    cls_model: &'static AnyClass,
    cls_request: &'static AnyClass,
    cls_io_surf: &'static AnyClass,
}

unsafe impl Send for AneRuntime {}
unsafe impl Sync for AneRuntime {}

fn load_ane_classes_once() -> std::result::Result<AneRuntime, String> {
    static CACHE: OnceLock<std::result::Result<AneRuntime, String>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let c_path = CString::new(ANE_FRAMEWORK_PATH)
                .map_err(|e| format!("Invalid ANE framework path: {e}"))?;
            let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW) };
            if handle.is_null() {
                let err_msg = unsafe {
                    let err_p = libc::dlerror();
                    if err_p.is_null() {
                        "dlopen returned null".to_string()
                    } else {
                        std::ffi::CStr::from_ptr(err_p)
                            .to_string_lossy()
                            .into_owned()
                    }
                };
                return Err(format!(
                    "Failed to load {ANE_FRAMEWORK_PATH}: {err_msg}"
                ));
            }

            let cls_descriptor = AnyClass::get(c"_ANEInMemoryModelDescriptor")
                .ok_or_else(|| "ObjC class _ANEInMemoryModelDescriptor not found".to_string())?;
            let cls_model = AnyClass::get(c"_ANEInMemoryModel")
                .ok_or_else(|| "ObjC class _ANEInMemoryModel not found".to_string())?;
            let cls_request = AnyClass::get(c"_ANERequest")
                .ok_or_else(|| "ObjC class _ANERequest not found".to_string())?;
            let cls_io_surf = AnyClass::get(c"_ANEIOSurfaceObject")
                .ok_or_else(|| "ObjC class _ANEIOSurfaceObject not found".to_string())?;

            Ok(AneRuntime {
                cls_descriptor,
                cls_model,
                cls_request,
                cls_io_surf,
            })
        })
        .clone()
}

impl AneRuntime {
    /// Dynamically load `AppleNeuralEngine.framework` and resolve its private classes.
    pub fn new() -> Result<Self> {
        load_ane_classes_once().map_err(|msg| anyhow!("{msg}"))
    }

    /// Returns `true` if the private ANE runtime classes are available on this host.
    pub fn is_available() -> bool {
        Self::new().is_ok()
    }
}

fn ns_empty_dictionary() -> Result<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSDictionary")
        .ok_or_else(|| anyhow!("ObjC class NSDictionary not found"))?;
    let dict: Option<Retained<AnyObject>> = unsafe { msg_send![cls, dictionary] };
    dict.ok_or_else(|| anyhow!("+[NSDictionary dictionary] returned nil"))
}

fn ns_number_usize(val: usize) -> Result<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSNumber").ok_or_else(|| anyhow!("ObjC class NSNumber not found"))?;
    let num: Option<Retained<AnyObject>> =
        unsafe { msg_send![cls, numberWithUnsignedInteger: val] };
    num.ok_or_else(|| anyhow!("+[NSNumber numberWithUnsignedInteger:{val}] returned nil"))
}

fn ns_array_from_objects(objs: &[&AnyObject]) -> Result<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSArray").ok_or_else(|| anyhow!("ObjC class NSArray not found"))?;
    let ptrs: Vec<*const AnyObject> = objs.iter().map(|&o| o as *const AnyObject).collect();
    let arr: Option<Retained<AnyObject>> =
        unsafe { msg_send![cls, arrayWithObjects: ptrs.as_ptr(), count: ptrs.len()] };
    arr.ok_or_else(|| anyhow!("+[NSArray arrayWithObjects:count:] returned nil"))
}

fn ns_temp_directory() -> Result<PathBuf> {
    autoreleasepool(|_| {
        let ptr = unsafe { NSTemporaryDirectory() };
        if ptr.is_null() {
            bail!("NSTemporaryDirectory() returned null");
        }
        let ns_str: &NSString = unsafe { &*ptr };
        Ok(PathBuf::from(ns_str.to_string()))
    })
}

fn format_ns_error(err_ptr: *mut NSError) -> String {
    if err_ptr.is_null() {
        return "unknown ANE error (NSError was nil)".to_string();
    }
    unsafe { (&*err_ptr).localizedDescription().to_string() }
}

// =============================================================================
// 3. Zero-Copy `AneSurface` (`IOSurface` <-> `MtlBuffer`)
// =============================================================================

#[repr(C)]
struct __IOSurface {
    _private: [u8; 0],
}

unsafe impl RefEncode for __IOSurface {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("__IOSurface", &[]));
}

struct OwnedIoSurface(*mut c_void);

unsafe impl Send for OwnedIoSurface {}
unsafe impl Sync for OwnedIoSurface {}

impl Drop for OwnedIoSurface {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                CFRelease(self.0 as *const c_void);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

/// 16 KiB-aligned `IOSurface` wrapped zero-copy into a `StorageModeShared` Metal buffer.
///
/// The backing `IOSurface` stays alive for the full lifetime of `AneSurface`, and `mtl_buf`
/// is guaranteed by Rust field drop order to be released strictly before `CFRelease(iosurface)`.
pub struct AneSurface {
    // Field order is load-bearing: `mtl_buf` MUST drop BEFORE `_iosurface`!
    mtl_buf: MtlBuffer,
    _iosurface: OwnedIoSurface,
    logical_bytes: usize,
    aligned_bytes: usize,
}

unsafe impl Send for AneSurface {}
unsafe impl Sync for AneSurface {}

impl AneSurface {
    /// Allocate a 16 KiB-aligned 1D byte `IOSurface` and wrap it zero-copy as an `MtlBuffer`.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, byte_len: usize) -> Result<Self> {
        let aligned_bytes = byte_len.max(1).div_ceil(ANE_SURFACE_ALIGN) * ANE_SURFACE_ALIGN;

        let iosurface = unsafe {
            let dict = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                6,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            );
            if dict.is_null() {
                bail!("CFDictionaryCreateMutable failed while creating IOSurface");
            }

            let set_i64 = |key: *const c_void, val: i64| -> Result<()> {
                let num = CFNumberCreate(
                    kCFAllocatorDefault,
                    K_CF_NUMBER_SINT64_TYPE,
                    (&raw const val).cast::<c_void>(),
                );
                if num.is_null() {
                    bail!("CFNumberCreate failed for IOSurface property");
                }
                CFDictionarySetValue(dict, key, num);
                CFRelease(num);
                Ok(())
            };

            let props_res = (|| -> Result<()> {
                set_i64(kIOSurfaceWidth, aligned_bytes as i64)?;
                set_i64(kIOSurfaceHeight, 1)?;
                set_i64(kIOSurfaceBytesPerElement, 1)?;
                set_i64(kIOSurfaceBytesPerRow, aligned_bytes as i64)?;
                set_i64(kIOSurfaceAllocSize, aligned_bytes as i64)?;
                set_i64(kIOSurfacePixelFormat, 0)?;
                Ok(())
            })();

            if let Err(e) = props_res {
                CFRelease(dict as *const c_void);
                return Err(e);
            }

            let surf = IOSurfaceCreate(dict as *const c_void);
            CFRelease(dict as *const c_void);
            if surf.is_null() {
                bail!("IOSurfaceCreate failed for {aligned_bytes} bytes");
            }
            OwnedIoSurface(surf)
        };

        let alloc_size = unsafe { IOSurfaceGetAllocSize(iosurface.0) };
        if alloc_size < aligned_bytes {
            bail!(
                "IOSurface alloc size ({alloc_size}) < requested aligned bytes ({aligned_bytes})"
            );
        }

        let base_ptr = unsafe { IOSurfaceGetBaseAddress(iosurface.0) };
        if base_ptr.is_null() {
            bail!("IOSurfaceGetBaseAddress returned null");
        }
        if !(base_ptr as usize).is_multiple_of(4096) {
            bail!(
                "IOSurface base address {:p} is not page-aligned",
                base_ptr
            );
        }

        let mtl_buf = unsafe { MtlBuffer::from_mmap_nocopy(device, base_ptr, aligned_bytes) }
            .with_context(|| {
                format!(
                    "Failed to wrap IOSurface ({aligned_bytes} bytes, ptr={base_ptr:p}) zero-copy into MTLBuffer"
                )
            })?;

        Ok(Self {
            mtl_buf,
            _iosurface: iosurface,
            logical_bytes: byte_len,
            aligned_bytes,
        })
    }

    /// Underlying zero-copy `MtlBuffer` sharing the same unified memory pages as the `IOSurface`.
    #[inline]
    pub fn mtl_buf(&self) -> &MtlBuffer {
        &self.mtl_buf
    }

    /// Raw `IOSurfaceRef` pointer (`*mut c_void`).
    #[inline]
    pub fn iosurface_raw(&self) -> *mut c_void {
        self._iosurface.0
    }

    /// Logical byte length requested when creating this surface.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.logical_bytes
    }

    /// Actual 16 KiB-aligned backing byte length.
    #[inline]
    pub fn aligned_bytes(&self) -> usize {
        self.aligned_bytes
    }

    /// Read-only typed view of the first `count` elements in unified shared memory.
    #[inline]
    pub fn as_slice<T: Pod>(&self, count: usize) -> &[T] {
        self.mtl_buf.as_slice(count)
    }

    /// Mutable typed view of the first `count` elements in unified shared memory.
    #[inline]
    pub fn as_mut_slice<T: Pod>(&self, count: usize) -> &mut [T] {
        self.mtl_buf.as_mut_slice(count)
    }

    /// Acquire an optional read-only `IOSurfaceLock` around host reads.
    #[inline]
    pub fn lock_read(&self) {
        unsafe {
            let _ = IOSurfaceLock(self._iosurface.0, IOSURFACE_LOCK_READ_ONLY, std::ptr::null_mut());
        }
    }

    /// Release a read-only `IOSurfaceLock`.
    #[inline]
    pub fn unlock_read(&self) {
        unsafe {
            let _ = IOSurfaceUnlock(
                self._iosurface.0,
                IOSURFACE_LOCK_READ_ONLY,
                std::ptr::null_mut(),
            );
        }
    }

    /// Acquire an optional read-write `IOSurfaceLock` around host writes.
    #[inline]
    pub fn lock_write(&self) {
        unsafe {
            let _ = IOSurfaceLock(self._iosurface.0, 0, std::ptr::null_mut());
        }
    }

    /// Release a read-write `IOSurfaceLock`.
    #[inline]
    pub fn unlock_write(&self) {
        unsafe {
            let _ = IOSurfaceUnlock(self._iosurface.0, 0, std::ptr::null_mut());
        }
    }
}

// =============================================================================
// 4. Pre-Bound `_ANERequest` & Compiled Dynamic-Weight `AneMatmulProgram`
// =============================================================================

/// Pre-bound `_ANERequest` pairing input surfaces with output surfaces.
///
/// The caller must keep the referenced `AneSurface`s alive for as long as this
/// `AneRequest` is evaluated or retained.
pub struct AneRequest {
    raw: Retained<AnyObject>,
    _io_objs: Vec<Retained<AnyObject>>,
}

unsafe impl Send for AneRequest {}
unsafe impl Sync for AneRequest {}

impl AneRequest {
    /// Build a reusable `_ANERequest` binding `(a, b) -> out` with zero per-eval ObjC allocations.
    pub fn new(
        rt: &AneRuntime,
        a: &AneSurface,
        b: &AneSurface,
        out: &AneSurface,
    ) -> Result<Self> {
        Self::new_multi(rt, &[a, b], &[out])
    }

    /// Build a reusable multi-input / multi-output `_ANERequest` with zero per-eval allocations.
    ///
    /// Note: Apple's `_ANEInMemoryModel` binds input and output indices in alphabetical order
    /// of the MIL `func main` parameter and return variable names.
    pub fn new_multi(
        rt: &AneRuntime,
        inputs: &[&AneSurface],
        outputs: &[&AneSurface],
    ) -> Result<Self> {
        if inputs.is_empty() || outputs.is_empty() {
            bail!(
                "AneRequest::new_multi requires non-empty inputs ({}) and outputs ({})",
                inputs.len(),
                outputs.len()
            );
        }
        autoreleasepool(|_| {
            let wrap_surf = |surf: &AneSurface, label: &str| -> Result<Retained<AnyObject>> {
                let surf_ptr: *mut __IOSurface = surf.iosurface_raw().cast::<__IOSurface>();
                let obj: Option<Retained<AnyObject>> = unsafe {
                    msg_send![rt.cls_io_surf, objectWithIOSurface: surf_ptr]
                };
                obj.ok_or_else(|| {
                    anyhow!(
                        "+[_ANEIOSurfaceObject objectWithIOSurface:] returned nil for {label}"
                    )
                })
            };

            let mut io_objs = Vec::with_capacity(inputs.len() + outputs.len());
            let mut in_idx_objs = Vec::with_capacity(inputs.len());
            for (i, surf) in inputs.iter().enumerate() {
                io_objs.push(wrap_surf(surf, &format!("input[{i}]"))?);
                in_idx_objs.push(ns_number_usize(i)?);
            }
            let n_in = inputs.len();
            let mut out_idx_objs = Vec::with_capacity(outputs.len());
            for (i, surf) in outputs.iter().enumerate() {
                io_objs.push(wrap_surf(surf, &format!("output[{i}]"))?);
                out_idx_objs.push(ns_number_usize(i)?);
            }

            let in_refs: Vec<&AnyObject> = io_objs[..n_in].iter().map(|o| &**o).collect();
            let in_idx_refs: Vec<&AnyObject> = in_idx_objs.iter().map(|o| &**o).collect();
            let out_refs: Vec<&AnyObject> = io_objs[n_in..].iter().map(|o| &**o).collect();
            let out_idx_refs: Vec<&AnyObject> = out_idx_objs.iter().map(|o| &**o).collect();

            let ns_inputs = ns_array_from_objects(&in_refs)?;
            let ns_in_indices = ns_array_from_objects(&in_idx_refs)?;
            let ns_outputs = ns_array_from_objects(&out_refs)?;
            let ns_out_indices = ns_array_from_objects(&out_idx_refs)?;
            let proc_idx = ns_number_usize(0)?;

            let nil_obj: *mut AnyObject = std::ptr::null_mut();
            let raw: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    rt.cls_request,
                    requestWithInputs: &*ns_inputs,
                    inputIndices: &*ns_in_indices,
                    outputs: &*ns_outputs,
                    outputIndices: &*ns_out_indices,
                    weightsBuffer: nil_obj,
                    perfStats: nil_obj,
                    procedureIndex: &*proc_idx
                ]
            };
            let raw = raw
                .ok_or_else(|| anyhow!("+[_ANERequest requestWithInputs:...] returned nil"))?;

            Ok(Self {
                raw,
                _io_objs: io_objs,
            })
        })
    }
}

/// Generate the weight-free MIL v1.3 program for dynamic FP16 matrix multiplication:
/// `out[1, 1, B, N] = matmul(a[1, 1, B, K], b[1, 1, N, K]^T)`.
pub fn build_dynamic_matmul_mil(b: usize, k: usize, n: usize) -> String {
    format!(
        "program(1.3)\n\
         [buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, \
         {{\"coremlc-version\", \"3505.4.1\"}}, \
         {{\"coremltools-component-milinternal\", \"\"}}, \
         {{\"coremltools-version\", \"9.0\"}}}})]\n\
         {{\n\
             func main<ios18>(tensor<fp16, [1, 1, {b}, {k}]> a, tensor<fp16, [1, 1, {n}, {k}]> b) {{\n\
                 bool tx = const()[name = string(\"tx\"), val = bool(false)];\n\
                 bool ty = const()[name = string(\"ty\"), val = bool(true)];\n\
                 tensor<fp16, [1, 1, {b}, {n}]> out = matmul(transpose_x = tx, transpose_y = ty, x = a, y = b)[name = string(\"out\")];\n\
             }} -> (out);\n\
         }}\n"
    )
}

/// Compiled, loaded weight-free ANE dynamic FP16 matmul program for a fixed `(B, K, N)` tile shape.
///
/// One loaded `_ANEInMemoryModel` can execute arbitrary pre-bound [`AneRequest`]s back-to-back
/// with zero ANE context-switch overhead. On `Drop`, unloads the model (`unloadWithQoS:21`)
/// and removes its temporary `<hexId>` compile directory under `NSTemporaryDirectory()`.
pub struct AneMatmulProgram {
    model: Retained<AnyObject>,
    compile_dir: PathBuf,
    b: usize,
    k: usize,
    n: usize,
    loaded: bool,
}

unsafe impl Send for AneMatmulProgram {}
unsafe impl Sync for AneMatmulProgram {}

impl AneMatmulProgram {
    /// Compile and load one weight-free MIL v1.3 FP16 matmul program for `(b, k, n)`.
    ///
    /// Both `k` and `n` must be multiples of 32 (`64`-byte row stride in FP16) so 1D
    /// `IOSurface` buffers map contiguously onto `[1, 1, B, K]`, `[1, 1, N, K]`, and `[1, 1, B, N]`
    /// with zero inter-row padding.
    pub fn compile(rt: &AneRuntime, b: usize, k: usize, n: usize) -> Result<Self> {
        if b == 0 || k == 0 || n == 0 {
            bail!("AneMatmulProgram dimensions must be non-zero, got ({b}, {k}, {n})");
        }
        if !k.is_multiple_of(32) || !n.is_multiple_of(32) {
            bail!(
                "AneMatmulProgram requires K ({k}) and N ({n}) to be multiples of 32 (64-byte FP16 row stride)"
            );
        }

        let mil_text = build_dynamic_matmul_mil(b, k, n);

        autoreleasepool(|_| {
            let mil_data = NSData::with_bytes(mil_text.as_bytes());
            let empty_dict = ns_empty_dictionary()?;
            let nil_plist: *mut AnyObject = std::ptr::null_mut();

            let desc: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    rt.cls_descriptor,
                    modelWithMILText: &*mil_data,
                    weights: &*empty_dict,
                    optionsPlist: nil_plist
                ]
            };
            let desc = desc.ok_or_else(|| {
                anyhow!("+[_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:] returned nil")
            })?;

            let model: Option<Retained<AnyObject>> =
                unsafe { msg_send![rt.cls_model, inMemoryModelWithDescriptor: &*desc] };
            let model = model.ok_or_else(|| {
                anyhow!("+[_ANEInMemoryModel inMemoryModelWithDescriptor:] returned nil")
            })?;

            let hex_id: Option<Retained<NSString>> =
                unsafe { msg_send![&*model, hexStringIdentifier] };
            let hex_id = hex_id
                .ok_or_else(|| anyhow!("-[_ANEInMemoryModel hexStringIdentifier] returned nil"))?;
            let hex_id_str = hex_id.to_string();
            if hex_id_str.is_empty() || hex_id_str.contains('/') || hex_id_str.contains("..") {
                bail!("Unexpected ANE hexStringIdentifier: {hex_id_str:?}");
            }

            let compile_dir = ns_temp_directory()?.join(&hex_id_str);
            std::fs::create_dir_all(&compile_dir).with_context(|| {
                format!(
                    "Failed to create ANE compile dir '{}'",
                    compile_dir.display()
                )
            })?;
            if let Err(e) = std::fs::write(compile_dir.join("model.mil"), mil_text.as_bytes()) {
                let _ = std::fs::remove_dir_all(&compile_dir);
                return Err(e).with_context(|| {
                    format!(
                        "Failed to write model.mil into '{}'",
                        compile_dir.display()
                    )
                });
            }

            let mut err_ptr: *mut NSError = std::ptr::null_mut();
            let compiled: bool = unsafe {
                msg_send![
                    &*model,
                    compileWithQoS: ANE_DEFAULT_QOS,
                    options: &*empty_dict,
                    error: &mut err_ptr
                ]
            };
            if !compiled {
                let detail = format_ns_error(err_ptr);
                let _ = std::fs::remove_dir_all(&compile_dir);
                bail!(
                    "ANE compileWithQoS failed for ({b}, {k}, {n}): {detail}"
                );
            }

            let mut load_err: *mut NSError = std::ptr::null_mut();
            let loaded: bool = unsafe {
                msg_send![
                    &*model,
                    loadWithQoS: ANE_DEFAULT_QOS,
                    options: &*empty_dict,
                    error: &mut load_err
                ]
            };
            if !loaded {
                let detail = format_ns_error(load_err);
                let _ = std::fs::remove_dir_all(&compile_dir);
                bail!("ANE loadWithQoS failed for ({b}, {k}, {n}): {detail}");
            }

            Ok(Self {
                model,
                compile_dir,
                b,
                k,
                n,
                loaded: true,
            })
        })
    }

    /// Execute a single pre-bound [`AneRequest`] synchronously on the Apple Neural Engine.
    pub fn eval(&self, req: &AneRequest) -> Result<()> {
        autoreleasepool(|_| {
            let empty_dict = ns_empty_dictionary()?;
            let mut err_ptr: *mut NSError = std::ptr::null_mut();
            let ok: bool = unsafe {
                msg_send![
                    &*self.model,
                    evaluateWithQoS: ANE_DEFAULT_QOS,
                    options: &*empty_dict,
                    request: &*req.raw,
                    error: &mut err_ptr
                ]
            };
            if !ok {
                let detail = format_ns_error(err_ptr);
                bail!(
                    "ANE evaluateWithQoS failed for ({}, {}, {}): {detail}",
                    self.b,
                    self.k,
                    self.n
                );
            }
            Ok(())
        })
    }

    /// Compiled tile shape `(B, K, N)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.b, self.k, self.n)
    }

    /// Required logical byte length for input A (`B * K * 2`).
    #[inline]
    pub fn a_bytes(&self) -> usize {
        self.b * self.k * 2
    }

    /// Required logical byte length for dynamic weight B (`N * K * 2`).
    #[inline]
    pub fn b_bytes(&self) -> usize {
        self.n * self.k * 2
    }

    /// Required logical byte length for output Y (`B * N * 2`).
    #[inline]
    pub fn y_bytes(&self) -> usize {
        self.b * self.n * 2
    }
}

impl Drop for AneMatmulProgram {
    fn drop(&mut self) {
        if self.loaded {
            autoreleasepool(|_| {
                let mut err_ptr: *mut NSError = std::ptr::null_mut();
                let _ok: bool = unsafe {
                    msg_send![
                        &*self.model,
                        unloadWithQoS: ANE_DEFAULT_QOS,
                        error: &mut err_ptr
                    ]
                };
            });
            self.loaded = false;
        }
        let _ = std::fs::remove_dir_all(&self.compile_dir);
    }
}

// =============================================================================
// 5. High-Level `AneTilePool` (`Send + Sync` for Concurrent GPU || ANE Prefill)
// =============================================================================

struct ActiveTileWorkspace {
    shape: (usize, usize, usize),
    n_k: usize,
    x_map: Vec<usize>,
    program: Arc<AneMatmulProgram>,
    // Field order is load-bearing: `requests` MUST drop BEFORE the `AneSurface` vectors!
    requests: Vec<AneRequest>,
    x_surfs: Vec<AneSurface>,
    w_surfs: Vec<AneSurface>,
    y_surfs: Vec<AneSurface>,
}

/// Reusable, `Send + Sync` ANE dynamic-weight tile pool.
///
/// Caches compiled [`AneMatmulProgram`]s across tile shapes `(B, K_t, N_t)` while keeping
/// ephemeral `IOSurface` weight/input/output pools reclaimable via [`Self::release_scratch`]
/// right after prefill.
///
/// Because [`Self::eval_tiles`] takes `&self`, callers can run ANE tiles on a dedicated OS
/// thread inside `std::thread::scope` concurrently with Metal GPU command-buffer execution.
pub struct AneTilePool {
    rt: AneRuntime,
    programs: HashMap<(usize, usize, usize), Arc<AneMatmulProgram>>,
    active: Option<ActiveTileWorkspace>,
}

unsafe impl Send for AneTilePool {}
unsafe impl Sync for AneTilePool {}

impl AneTilePool {
    /// Create a new empty tile pool backed by `rt`.
    pub fn new(rt: AneRuntime) -> Self {
        Self {
            rt,
            programs: HashMap::new(),
            active: None,
        }
    }

    /// Underlying resolved ANE runtime.
    #[inline]
    pub fn runtime(&self) -> &AneRuntime {
        &self.rt
    }

    /// Return a cached [`AneMatmulProgram`] for `(b, k_t, n_t)`, compiling it on first use.
    pub fn get_or_compile_program(
        &mut self,
        b: usize,
        k_t: usize,
        n_t: usize,
    ) -> Result<Arc<AneMatmulProgram>> {
        let key = (b, k_t, n_t);
        if let Some(prog) = self.programs.get(&key) {
            return Ok(Arc::clone(prog));
        }
        let prog = Arc::new(AneMatmulProgram::compile(&self.rt, b, k_t, n_t)?);
        self.programs.insert(key, Arc::clone(&prog));
        Ok(prog)
    }

    /// Insert a pre-compiled shared [`AneMatmulProgram`] for `(b, k_t, n_t)` so multiple
    /// ping-pong [`AneTilePool`] slots reuse one compiled `_ANEInMemoryModel` without extra compiles.
    pub fn insert_program(&mut self, b: usize, k_t: usize, n_t: usize, prog: Arc<AneMatmulProgram>) {
        self.programs.insert((b, k_t, n_t), prog);
    }

    /// Ensure the active tile workspace is ready for `(b, k_t, n_t)` with `n_k` activation
    /// surfaces and `n_tiles` weight/output surfaces where tile `t` reads `x_surfs[t % n_k]`.
    ///
    /// Reuses existing surfaces and pre-bound `_ANERequest`s with zero allocations whenever
    /// shape and wiring match and capacity is sufficient.
    pub fn prepare(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        b: usize,
        k_t: usize,
        n_t: usize,
        n_k: usize,
        n_tiles: usize,
    ) -> Result<()> {
        if n_k == 0 || n_tiles == 0 {
            bail!("AneTilePool::prepare requires n_k ({n_k}) > 0 and n_tiles ({n_tiles}) > 0");
        }
        let x_map: Vec<usize> = (0..n_tiles).map(|t| t % n_k).collect();
        self.prepare_with_x_map(device, b, k_t, n_t, n_k, &x_map)
    }

    /// Ensure the active tile workspace is ready for `(b, k_t, n_t)` with explicit per-tile
    /// activation surface indices `x_map[t] in 0..n_k` (`n_tiles = x_map.len()`).
    pub fn prepare_with_x_map(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        b: usize,
        k_t: usize,
        n_t: usize,
        n_k: usize,
        x_map: &[usize],
    ) -> Result<()> {
        let n_tiles = x_map.len();
        if n_k == 0 || n_tiles == 0 {
            bail!(
                "AneTilePool::prepare_with_x_map requires n_k ({n_k}) > 0 and non-empty x_map"
            );
        }
        for (t, &xi) in x_map.iter().enumerate() {
            if xi >= n_k {
                bail!("AneTilePool x_map[{t}]={xi} out of bounds for n_k={n_k}");
            }
        }

        let key = (b, k_t, n_t);
        if let Some(ref ws) = self.active
            && ws.shape == key
            && ws.n_k == n_k
            && ws.x_map.len() >= n_tiles
            && ws.x_map[..n_tiles] == *x_map
        {
            return Ok(());
        }

        // Drop previous scratch workspace before allocating the new one to avoid peak RSS 2x.
        self.active = None;

        let program = self.get_or_compile_program(b, k_t, n_t)?;
        let a_bytes = program.a_bytes();
        let b_bytes = program.b_bytes();
        let y_bytes = program.y_bytes();

        let mut x_surfs = Vec::with_capacity(n_k);
        for _ in 0..n_k {
            x_surfs.push(AneSurface::new(device, a_bytes)?);
        }

        let mut w_surfs = Vec::with_capacity(n_tiles);
        let mut y_surfs = Vec::with_capacity(n_tiles);
        for _ in 0..n_tiles {
            w_surfs.push(AneSurface::new(device, b_bytes)?);
            y_surfs.push(AneSurface::new(device, y_bytes)?);
        }

        let mut requests = Vec::with_capacity(n_tiles);
        for (t, &xi) in x_map.iter().enumerate() {
            requests.push(AneRequest::new(
                &self.rt,
                &x_surfs[xi],
                &w_surfs[t],
                &y_surfs[t],
            )?);
        }

        self.active = Some(ActiveTileWorkspace {
            shape: key,
            n_k,
            x_map: x_map.to_vec(),
            program,
            requests,
            x_surfs,
            w_surfs,
            y_surfs,
        });
        Ok(())
    }

    /// Execute tiles `0..n_tiles` sequentially on ANE using the active pre-bound requests.
    ///
    /// Thread-safe (`&self` is `Sync`) for concurrent execution inside `std::thread::scope`
    /// while the caller's thread runs Metal GPU work.
    pub fn eval_tiles(&self, n_tiles: usize) -> Result<()> {
        self.eval_tile_range(0, n_tiles)
    }

    /// Execute tiles `start..end` sequentially on ANE using the active pre-bound requests.
    pub fn eval_tile_range(&self, start: usize, end: usize) -> Result<()> {
        let ws = self
            .active
            .as_ref()
            .ok_or_else(|| anyhow!("AneTilePool has no active workspace; call prepare() first"))?;
        if start > end || end > ws.requests.len() {
            bail!(
                "AneTilePool::eval_tile_range({start}..{end}) out of bounds (allocated {} tiles)",
                ws.requests.len()
            );
        }
        for req in &ws.requests[start..end] {
            ws.program.eval(req)?;
        }
        Ok(())
    }

    /// Reclaim all ephemeral `IOSurface` input/weight/output buffers while keeping compiled
    /// `_ANEInMemoryModel` programs cached for `< 1 ms` reuse on the next prefill.
    pub fn release_scratch(&mut self) {
        self.active = None;
    }

    /// Reusable activation `IOSurface`s (`len == n_k`).
    #[inline]
    pub fn x_surfs(&self) -> &[AneSurface] {
        self.active
            .as_ref()
            .map(|ws| ws.x_surfs.as_slice())
            .unwrap_or(&[])
    }

    /// Reusable dynamic-weight `IOSurface`s (`len == n_tiles`).
    #[inline]
    pub fn w_surfs(&self) -> &[AneSurface] {
        self.active
            .as_ref()
            .map(|ws| ws.w_surfs.as_slice())
            .unwrap_or(&[])
    }

    /// Reusable output `IOSurface`s (`len == n_tiles`).
    #[inline]
    pub fn y_surfs(&self) -> &[AneSurface] {
        self.active
            .as_ref()
            .map(|ws| ws.y_surfs.as_slice())
            .unwrap_or(&[])
    }

    /// Active tile shape `(B, K_t, N_t)`, if scratch is allocated.
    #[inline]
    pub fn active_shape(&self) -> Option<(usize, usize, usize)> {
        self.active.as_ref().map(|ws| ws.shape)
    }

    /// Active `n_k` surface count (`0` if scratch is released).
    #[inline]
    pub fn active_n_k(&self) -> usize {
        self.active.as_ref().map(|ws| ws.n_k).unwrap_or(0)
    }

    /// Active allocated tile count (`0` if scratch is released).
    #[inline]
    pub fn active_n_tiles(&self) -> usize {
        self.active
            .as_ref()
            .map(|ws| ws.requests.len())
            .unwrap_or(0)
    }

    /// Number of compiled `_ANEInMemoryModel` programs currently cached.
    #[inline]
    pub fn cached_program_count(&self) -> usize {
        self.programs.len()
    }

    /// Total aligned bytes currently held by active `IOSurface` scratch buffers.
    pub fn scratch_bytes(&self) -> usize {
        let Some(ref ws) = self.active else {
            return 0;
        };
        let sum = |s: &[AneSurface]| -> usize { s.iter().map(AneSurface::aligned_bytes).sum() };
        sum(&ws.x_surfs) + sum(&ws.w_surfs) + sum(&ws.y_surfs)
    }
}

// =============================================================================
// 5b. 4 KiB Lock-Free Atomic Seqlock + Double-Buffered `IOSurface` Ping-Pong Pool
// =============================================================================

#[inline]
fn monotonic_now_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        let _ = libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64)
        .wrapping_mul(1_000_000_000)
        .wrapping_add(ts.tv_nsec as u64)
}

/// Consistent snapshot read atomically from [`AneSeqlockPage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AneSeqlockSnapshot {
    pub seq: u64,
    pub publish_timestamp_ns: u64,
    pub active_surface_slot: u32,
    pub tiles_completed: u32,
    pub eval_us: u64,
    pub frames_published: u64,
    pub error_code: u32,
}

/// Single-writer, multi-reader 4 KiB page-aligned lock-free seqlock status page
/// synchronizing the persistent ANE worker thread with the Metal GPU host thread.
///
/// Protocol (ARM64 acquire/release):
/// - `seq` is even when stable, odd while the writer is updating payload fields.
/// - Writer increments `seq` (odd) + `Release` fence, updates atomic payload fields, then
///   increments `seq` (even) with `Ordering::Release`.
/// - Reader loads `seq1` (`Acquire`), retries if odd, loads payload atomics (`Relaxed`),
///   executes `Acquire` fence, loads `seq2` (`Relaxed`), and retries if `seq1 != seq2`.
#[repr(C, align(4096))]
pub struct AneSeqlockPage {
    pub seq: AtomicU64,
    pub publish_timestamp_ns: AtomicU64,
    pub active_surface_slot: AtomicU32,
    pub tiles_completed: AtomicU32,
    pub eval_us: AtomicU64,
    pub frames_published: AtomicU64,
    pub error_code: AtomicU32,
}

impl Default for AneSeqlockPage {
    fn default() -> Self {
        Self::new()
    }
}

impl AneSeqlockPage {
    /// Create a zero-initialized 4 KiB seqlock page (`seq = 0`, `frames_published = 0`).
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            publish_timestamp_ns: AtomicU64::new(0),
            active_surface_slot: AtomicU32::new(0),
            tiles_completed: AtomicU32::new(0),
            eval_us: AtomicU64::new(0),
            frames_published: AtomicU64::new(0),
            error_code: AtomicU32::new(0),
        }
    }

    /// Begin a writer critical section: transitions `seq` from even -> odd and prevents
    /// subsequent payload stores from reordering before the odd `seq` store.
    #[inline]
    pub fn write_begin(&self) {
        let cur = self.seq.load(Ordering::Relaxed);
        debug_assert_eq!(cur & 1, 0, "AneSeqlockPage::write_begin called with odd seq");
        self.seq.store(cur.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
    }

    /// End a writer critical section: publishes all preceding payload stores before
    /// transitioning `seq` from odd -> even with `Ordering::Release`.
    #[inline]
    pub fn write_end(&self) {
        let cur = self.seq.load(Ordering::Relaxed);
        debug_assert_eq!(cur & 1, 1, "AneSeqlockPage::write_end called with even seq");
        self.seq.store(cur.wrapping_add(1), Ordering::Release);
    }

    /// Atomically publish a completed ANE frame into the seqlock page and return the new
    /// monotonic `frames_published` counter.
    #[inline]
    pub fn publish_frame(
        &self,
        active_surface_slot: u32,
        tiles_completed: u32,
        eval_us: u64,
        error_code: u32,
    ) -> u64 {
        let ts_ns = monotonic_now_ns();
        let next_frame = self.frames_published.load(Ordering::Relaxed).wrapping_add(1);
        self.write_begin();
        self.publish_timestamp_ns.store(ts_ns, Ordering::Relaxed);
        self.active_surface_slot
            .store(active_surface_slot, Ordering::Relaxed);
        self.tiles_completed
            .store(tiles_completed, Ordering::Relaxed);
        self.eval_us.store(eval_us, Ordering::Relaxed);
        self.frames_published.store(next_frame, Ordering::Relaxed);
        self.error_code.store(error_code, Ordering::Relaxed);
        self.write_end();
        next_frame
    }

    /// Lock-free torn-read-free snapshot of all fields in this seqlock page.
    #[inline]
    pub fn read_snapshot(&self) -> AneSeqlockSnapshot {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let publish_timestamp_ns = self.publish_timestamp_ns.load(Ordering::Relaxed);
            let active_surface_slot = self.active_surface_slot.load(Ordering::Relaxed);
            let tiles_completed = self.tiles_completed.load(Ordering::Relaxed);
            let eval_us = self.eval_us.load(Ordering::Relaxed);
            let frames_published = self.frames_published.load(Ordering::Relaxed);
            let error_code = self.error_code.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return AneSeqlockSnapshot {
                    seq: s1,
                    publish_timestamp_ns,
                    active_surface_slot,
                    tiles_completed,
                    eval_us,
                    frames_published,
                    error_code,
                };
            }
            std::hint::spin_loop();
        }
    }

    /// Wait lock-free until `frames_published >= target_frame` and return the consistent snapshot.
    #[inline]
    pub fn wait_for_frame(&self, target_frame: u64) -> AneSeqlockSnapshot {
        let mut spins = 0u32;
        loop {
            let snap = self.read_snapshot();
            if snap.frames_published >= target_frame {
                return snap;
            }
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

struct SlotCell(UnsafeCell<AneTilePool>);

// SAFETY: Slot `i` is only read by the single `pewter-ane-seqlock` worker thread while
// `slot_in_flight[i]` is active (synchronized via worker queue Mutex + seqlock Acquire/Release),
// and only mutated by the owning `AneDoubleBufPool` thread after `wait_eval` completes.
unsafe impl Send for SlotCell {}
unsafe impl Sync for SlotCell {}

enum SeqlockWorkerCmd {
    Eval { slot: usize, n_tiles: usize },
    Shutdown,
}

/// Telemetry snapshot for [`AneSharedEventWatchdog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AneWatchdogStats {
    pub watchdog_ms: u64,
    pub ticks: u64,
    pub reraises: u64,
    pub missed_signal_recoveries: u64,
}

/// `MTLSharedEvent` periodic re-raise watchdog (`PEWTER_ANE_WATCHDOG_MS`, default `10` ms, `0`
/// disables; per `paperniuk/splash` PR #221).
///
/// Protects GPU <-> ANE handoffs against the rare Apple7 / M1 Pro missed edge-notification race
/// without busy-spinning:
/// - [`Self::wait_until`] sleeps inside `MTLSharedEvent::waitUntilSignaledValue_timeoutMS` in
///   bounded `watchdog_ms` slices, re-checking `signaledValue()` and re-raising on slice expiry.
/// - [`Self::run_with_periodic_reraise`] runs a synchronous ANE evaluation while a sleeping
///   `Condvar::wait_timeout` helper re-raises the shared event every `watchdog_ms` ms until the
///   evaluation completes (waking immediately on completion with zero trailing delay).
pub struct AneSharedEventWatchdog {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    watchdog_ms: u64,
    host_signaled_value: AtomicU64,
    ticks: AtomicU64,
    reraises: AtomicU64,
    missed_signal_recoveries: AtomicU64,
}

impl AneSharedEventWatchdog {
    /// Allocate a new `MTLSharedEvent` watchdog using `PEWTER_ANE_WATCHDOG_MS` (default `10` ms).
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        Self::with_interval_ms(device, ane_watchdog_ms_from_env())
    }

    /// Allocate a new `MTLSharedEvent` watchdog with an explicit interval in milliseconds (`0` disables).
    pub fn with_interval_ms(
        device: &ProtocolObject<dyn MTLDevice>,
        watchdog_ms: u64,
    ) -> Result<Self> {
        let event = device
            .newSharedEvent()
            .ok_or_else(|| anyhow!("MTLDevice::newSharedEvent() returned nil"))?;
        Ok(Self {
            event,
            watchdog_ms,
            host_signaled_value: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            reraises: AtomicU64::new(0),
            missed_signal_recoveries: AtomicU64::new(0),
        })
    }

    /// Underlying `MTLSharedEvent` for encoding GPU/ANE signal or wait commands.
    #[inline]
    pub fn event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.event
    }

    /// Configured periodic re-raise interval in milliseconds (`0` means disabled).
    #[inline]
    pub fn watchdog_ms(&self) -> u64 {
        self.watchdog_ms
    }

    /// Returns `true` when periodic re-raise protection is enabled (`watchdog_ms > 0`).
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.watchdog_ms > 0
    }

    /// Current value reported by `MTLSharedEvent::signaledValue()`.
    #[inline]
    pub fn signaled_value(&self) -> u64 {
        self.event.signaledValue()
    }

    /// Snapshot of watchdog tick / re-raise / missed-signal recovery counters.
    #[inline]
    pub fn stats(&self) -> AneWatchdogStats {
        AneWatchdogStats {
            watchdog_ms: self.watchdog_ms,
            ticks: self.ticks.load(Ordering::Relaxed),
            reraises: self.reraises.load(Ordering::Relaxed),
            missed_signal_recoveries: self.missed_signal_recoveries.load(Ordering::Relaxed),
        }
    }

    /// Advance the shared event from the host side (monotonic max) and record `host_signaled_value`.
    #[inline]
    pub fn signal(&self, value: u64) {
        self.host_signaled_value.fetch_max(value, Ordering::Release);
        self.event.setSignaledValue(value);
    }

    /// Re-raise the shared event to `max(event.signaledValue(), host_signaled_value)` when `> 0`
    /// so any waiter caught in the M1 Pro missed-notification race wakes immediately.
    #[inline]
    pub fn re_raise(&self) -> u64 {
        let cur = self
            .event
            .signaledValue()
            .max(self.host_signaled_value.load(Ordering::Acquire));
        if cur > 0 {
            self.event.setSignaledValue(cur);
            self.reraises.fetch_add(1, Ordering::Relaxed);
        }
        cur
    }

    /// Wait without busy-spinning until `signaledValue() >= target` or `timeout` expires.
    ///
    /// When `watchdog_ms > 0` (default `10` ms), sleeps in bounded `watchdog_ms` slices inside
    /// `waitUntilSignaledValue_timeoutMS`, checking `signaledValue()` after every slice (catching
    /// missed edge notifications) and re-raising if the host has already published a value.
    /// When `watchdog_ms == 0`, issues a single blocking wait for the full `timeout`.
    pub fn wait_until(&self, target: u64, timeout: Duration) -> bool {
        if self.event.signaledValue() >= target {
            return true;
        }
        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                if self.event.signaledValue() >= target {
                    self.missed_signal_recoveries
                        .fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                return false;
            }
            let remaining_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .min(u64::MAX as u128) as u64;
            let slice_ms = if self.watchdog_ms > 0 {
                self.watchdog_ms.min(remaining_ms.max(1))
            } else {
                remaining_ms.max(1)
            };

            if self.event.waitUntilSignaledValue_timeoutMS(target, slice_ms) {
                return true;
            }

            if self.event.signaledValue() >= target {
                self.missed_signal_recoveries
                    .fetch_add(1, Ordering::Relaxed);
                return true;
            }

            if self.watchdog_ms > 0 {
                self.ticks.fetch_add(1, Ordering::Relaxed);
                let host_v = self.host_signaled_value.load(Ordering::Acquire);
                if host_v > 0 {
                    let _ = self.re_raise();
                    if self.event.signaledValue() >= target {
                        self.missed_signal_recoveries
                            .fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                }
            } else {
                return false;
            }
        }
    }

    /// Run a synchronous ANE evaluation closure `f` while a non-busy-spinning `Condvar` watchdog
    /// wakes every `watchdog_ms` ms (default `10` ms) to re-raise the shared event until `f`
    /// completes. When `watchdog_ms == 0`, executes `f` directly with zero overhead.
    pub fn run_with_periodic_reraise<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        if self.watchdog_ms == 0 {
            return f();
        }
        struct FinishGuard<'a>(&'a (Mutex<bool>, Condvar));
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                let (lock, cvar) = self.0;
                let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
                *finished = true;
                cvar.notify_all();
            }
        }

        let interval = Duration::from_millis(self.watchdog_ms);
        let done = (Mutex::new(false), Condvar::new());
        std::thread::scope(|s| {
            let done_ref = &done;
            let wd_handle = s.spawn(move || {
                let (lock, cvar) = done_ref;
                let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*finished {
                    let (guard, wait_res) = cvar
                        .wait_timeout(finished, interval)
                        .unwrap_or_else(|e| e.into_inner());
                    finished = guard;
                    if !*finished && wait_res.timed_out() {
                        self.ticks.fetch_add(1, Ordering::Relaxed);
                        let _ = self.re_raise();
                    }
                }
            });
            let result = {
                let _guard = FinishGuard(&done);
                f()
            };
            let _ = wd_handle.join();
            result
        })
    }
}

/// Double-buffered `IOSurface` ping-pong ANE tile pool backed by a persistent
/// `pewter-ane-seqlock` worker thread, a 4 KiB lock-free [`AneSeqlockPage`], and a non-spinning
/// `PEWTER_ANE_WATCHDOG_MS` (default `10` ms) completion watchdog.
pub struct AneDoubleBufPool {
    rt: AneRuntime,
    programs: HashMap<(usize, usize, usize), Arc<AneMatmulProgram>>,
    slots: Arc<[SlotCell; 2]>,
    seqlock: Arc<AneSeqlockPage>,
    cmd_queue: Arc<(Mutex<VecDeque<SeqlockWorkerCmd>>, Condvar)>,
    done_notify: Arc<(Mutex<u64>, Condvar)>,
    last_error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
    next_slot: usize,
    submitted_frames: u64,
    slot_in_flight: [Option<u64>; 2],
    watchdog_ms: u64,
    watchdog_ticks: AtomicU64,
    shared_watchdog: Option<Arc<AneSharedEventWatchdog>>,
}

unsafe impl Send for AneDoubleBufPool {}

impl AneDoubleBufPool {
    /// Create a double-buffered ping-pong pool using `PEWTER_ANE_WATCHDOG_MS` (default `10` ms)
    /// and spawn its persistent `pewter-ane-seqlock` worker thread.
    pub fn new(rt: AneRuntime) -> Self {
        Self::with_watchdog_ms(rt, ane_watchdog_ms_from_env())
    }

    /// Create a double-buffered ping-pong pool with an explicit watchdog interval in milliseconds
    /// (`0` disables periodic re-raise ticks).
    pub fn with_watchdog_ms(rt: AneRuntime, watchdog_ms: u64) -> Self {
        let slots = Arc::new([
            SlotCell(UnsafeCell::new(AneTilePool::new(rt))),
            SlotCell(UnsafeCell::new(AneTilePool::new(rt))),
        ]);
        let seqlock = Arc::new(AneSeqlockPage::new());
        let cmd_queue = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let done_notify = Arc::new((Mutex::new(0u64), Condvar::new()));
        let last_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let w_slots = Arc::clone(&slots);
        let w_seqlock = Arc::clone(&seqlock);
        let w_queue = Arc::clone(&cmd_queue);
        let w_done = Arc::clone(&done_notify);
        let w_err = Arc::clone(&last_error);

        let worker = std::thread::Builder::new()
            .name("pewter-ane-seqlock".to_string())
            .spawn(move || {
                loop {
                    let cmd = {
                        let (lock, cvar) = &*w_queue;
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while q.is_empty() {
                            q = cvar.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front().unwrap()
                    };
                    match cmd {
                        SeqlockWorkerCmd::Shutdown => break,
                        SeqlockWorkerCmd::Eval { slot, n_tiles } => {
                            let t0 = Instant::now();
                            // SAFETY: Caller guarantees `slot` is not mutated while in flight.
                            let res = unsafe { (&*w_slots[slot].0.get()).eval_tiles(n_tiles) };
                            let elapsed_us = (t0.elapsed().as_nanos() / 1000).max(1) as u64;
                            let published = match res {
                                Ok(()) => w_seqlock.publish_frame(
                                    slot as u32,
                                    n_tiles as u32,
                                    elapsed_us,
                                    0,
                                ),
                                Err(e) => {
                                    if let Ok(mut guard) = w_err.lock() {
                                        *guard = Some(e.to_string());
                                    }
                                    w_seqlock.publish_frame(slot as u32, 0, elapsed_us, 1)
                                }
                            };
                            let (lock, cvar) = &*w_done;
                            let mut cur = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if published > *cur {
                                *cur = published;
                            }
                            cvar.notify_all();
                        }
                    }
                }
            })
            .expect("failed to spawn pewter-ane-seqlock worker thread");

        Self {
            rt,
            programs: HashMap::new(),
            slots,
            seqlock,
            cmd_queue,
            done_notify,
            last_error,
            worker: Some(worker),
            next_slot: 0,
            submitted_frames: 0,
            slot_in_flight: [None, None],
            watchdog_ms,
            watchdog_ticks: AtomicU64::new(0),
            shared_watchdog: None,
        }
    }

    /// Attach an [`AneSharedEventWatchdog`] to be re-raised on periodic watchdog wakeups.
    pub fn attach_shared_watchdog(&mut self, watchdog: Arc<AneSharedEventWatchdog>) {
        self.watchdog_ms = watchdog.watchdog_ms();
        self.shared_watchdog = Some(watchdog);
    }

    /// Configured periodic watchdog interval in milliseconds (`0` means disabled).
    #[inline]
    pub fn watchdog_ms(&self) -> u64 {
        self.watchdog_ms
    }

    /// Update the periodic watchdog interval in milliseconds (`0` disables).
    #[inline]
    pub fn set_watchdog_ms(&mut self, watchdog_ms: u64) {
        self.watchdog_ms = watchdog_ms;
    }

    /// Number of periodic watchdog ticks observed while waiting for ANE evaluations.
    #[inline]
    pub fn watchdog_ticks(&self) -> u64 {
        self.watchdog_ticks.load(Ordering::Relaxed)
    }

    /// Most recently published ANE surface slot (`0` or `1`) from the lock-free seqlock page.
    #[inline]
    pub fn active_slot(&self) -> usize {
        self.seqlock.active_surface_slot.load(Ordering::Acquire) as usize
    }

    /// Borrow the underlying [`AneSeqlockPage`].
    #[inline]
    pub fn seqlock(&self) -> &AneSeqlockPage {
        &self.seqlock
    }

    /// Borrow a specific ping-pong slot (`0` or `1`) for reading output surfaces after [`Self::wait_eval`].
    #[inline]
    pub fn slot(&self, slot: usize) -> &AneTilePool {
        debug_assert!(slot < 2);
        // SAFETY: Caller only reads `y_surfs()` after `wait_eval` has completed for `slot`.
        unsafe { &*self.slots[slot].0.get() }
    }

    /// Compile and cache one shared [`AneMatmulProgram`] for `(b, k_t, n_t)` across both slots.
    pub fn get_or_compile_program(
        &mut self,
        b: usize,
        k_t: usize,
        n_t: usize,
    ) -> Result<Arc<AneMatmulProgram>> {
        let key = (b, k_t, n_t);
        if let Some(prog) = self.programs.get(&key) {
            return Ok(Arc::clone(prog));
        }
        let prog = Arc::new(AneMatmulProgram::compile(&self.rt, b, k_t, n_t)?);
        self.programs.insert(key, Arc::clone(&prog));
        Ok(prog)
    }

    /// Select the next ping-pong slot (`0` <-> `1`), wait if that slot still has an in-flight
    /// ANE evaluation, prepare its `IOSurface`s for `(b, k_t, n_t, n_k_tiles, n_n_tiles)`, and
    /// return `(slot_index, &AneTilePool)`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_next_slot(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        b: usize,
        k_t: usize,
        n_t: usize,
        n_k_tiles: usize,
        n_n_tiles: usize,
    ) -> Result<(usize, &AneTilePool)> {
        if n_k_tiles == 0 || n_n_tiles == 0 {
            bail!(
                "AneDoubleBufPool::prepare_next_slot requires n_k_tiles ({n_k_tiles}) > 0 and n_n_tiles ({n_n_tiles}) > 0"
            );
        }
        let slot = self.next_slot;
        self.next_slot = 1 - slot;

        if let Some(frame) = self.slot_in_flight[slot].take() {
            self.wait_eval(frame)?;
        }

        let prog = self.get_or_compile_program(b, k_t, n_t)?;
        let n_tiles = n_k_tiles * n_n_tiles;

        // SAFETY: `slot` is confirmed idle (`slot_in_flight[slot]` was waited on and cleared).
        let pool_mut = unsafe { &mut *self.slots[slot].0.get() };
        pool_mut.insert_program(b, k_t, n_t, prog);
        pool_mut.prepare(device, b, k_t, n_t, n_k_tiles, n_tiles)?;
        Ok((slot, &*pool_mut))
    }

    /// Submit `n_tiles` on `slot` asynchronously to the persistent `pewter-ane-seqlock` worker
    /// thread and return the target monotonic frame number to pass to [`Self::wait_eval`].
    pub fn submit_eval_async(&mut self, slot: usize, n_tiles: usize) -> u64 {
        debug_assert!(slot < 2);
        self.submitted_frames = self.submitted_frames.wrapping_add(1);
        let target_frame = self.submitted_frames;
        self.slot_in_flight[slot] = Some(target_frame);

        let (lock, cvar) = &*self.cmd_queue;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SeqlockWorkerCmd::Eval { slot, n_tiles });
        cvar.notify_one();
        target_frame
    }

    /// Wait until `target_frame` is published by the worker without busy-spinning, guarded by the
    /// periodic `PEWTER_ANE_WATCHDOG_MS` (default `10` ms) re-check / shared-event re-raise watchdog.
    pub fn wait_eval(&self, target_frame: u64) -> Result<AneSeqlockSnapshot> {
        // Fast-path lock-free check for already-completed frames.
        for _ in 0..64 {
            let snap = self.seqlock.read_snapshot();
            if snap.frames_published >= target_frame {
                return self.check_eval_snapshot(target_frame, snap);
            }
            std::hint::spin_loop();
        }

        // Sleep on Condvar with periodic watchdog timeout (no busy-spinning).
        let (lock, cvar) = &*self.done_notify;
        let mut published = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let snap = self.seqlock.read_snapshot();
            if snap.frames_published >= target_frame {
                drop(published);
                return self.check_eval_snapshot(target_frame, snap);
            }
            if *published >= target_frame {
                drop(published);
                let final_snap = self.seqlock.wait_for_frame(target_frame);
                return self.check_eval_snapshot(target_frame, final_snap);
            }
            if self.watchdog_ms > 0 {
                let (guard, wait_res) = cvar
                    .wait_timeout(published, Duration::from_millis(self.watchdog_ms))
                    .unwrap_or_else(|e| e.into_inner());
                published = guard;
                if wait_res.timed_out() {
                    self.watchdog_ticks.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref wd) = self.shared_watchdog {
                        let _ = wd.re_raise();
                    }
                }
            } else {
                published = cvar.wait(published).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    fn check_eval_snapshot(
        &self,
        target_frame: u64,
        snap: AneSeqlockSnapshot,
    ) -> Result<AneSeqlockSnapshot> {
        if snap.error_code != 0 {
            let detail = self
                .last_error
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| format!("ANE seqlock error_code={}", snap.error_code));
            bail!("ANE seqlock worker failed (frame {target_frame}): {detail}");
        }
        Ok(snap)
    }

    /// Wait for any in-flight evaluations on both slots and reclaim all ephemeral `IOSurface`s
    /// while preserving compiled `_ANEInMemoryModel` programs.
    pub fn reclaim(&mut self) {
        for slot in 0..2 {
            if let Some(frame) = self.slot_in_flight[slot].take() {
                let _ = self.wait_eval(frame);
            }
            // SAFETY: Both slots are idle after waiting on any in-flight frame.
            unsafe {
                (&mut *self.slots[slot].0.get()).release_scratch();
            }
        }
    }

    /// Total aligned bytes currently held across both ping-pong slots.
    pub fn scratch_bytes(&self) -> usize {
        // SAFETY: `scratch_bytes` only inspects slice metadata on idle or active workspaces;
        // caller calls this between prefill/decode steps when no mutation is in progress.
        unsafe {
            (&*self.slots[0].0.get()).scratch_bytes() + (&*self.slots[1].0.get()).scratch_bytes()
        }
    }
}

impl Drop for AneDoubleBufPool {
    fn drop(&mut self) {
        // Drain any pending frames before sending shutdown so the worker finishes cleanly.
        for slot in 0..2 {
            if let Some(frame) = self.slot_in_flight[slot].take() {
                let _ = self.wait_eval(frame);
            }
        }
        {
            let (lock, cvar) = &*self.cmd_queue;
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back(SeqlockWorkerCmd::Shutdown);
            cvar.notify_one();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

// =============================================================================
// 5c. Pure-Rust 100%-ANE Exact Chunk-16 Euler-Product Gated DeltaNet MIL Kernel
// =============================================================================

/// Generate a 100% static 4D FP16 MIL v1.3 program for exact chunk-16 Gated DeltaNet
/// recurrence using the closed-form Euler product `(I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)`
/// with `P^2 = matmul(P, I + P) - P` (zero loops, zero `cumsum`, zero `matmul(X, X)`).
///
/// Alphabetical input/output naming guarantees exact `_ANERequest` index binding:
/// - `in0_q`:     `[1, H, 16, D]` (already L2-normalized and scaled by `1/sqrt(D)`)
/// - `in1_k`:     `[1, H, 16, D]` (already L2-normalized)
/// - `in2_v`:     `[1, H, 16, D]`
/// - `in3_gb`:    `[1, H, 1, 32]` (`[0..16]` = `g_log`, `[16..32]` = `beta`; 64-byte row stride)
/// - `in4_state`: `[1, H, D, D]`  (`S_0^T` laid out `[h, dk, dv]`)
/// - `in5_masks`: `[1, 1, 32, 32]` static 2 KiB constant table (`cumsum_mat`, `tril_inc`,
///                `tril_strict`, `eye_16` packed in 2x2 `16x16` quadrants)
/// - `out0_y`:    `[1, H, 16, D]`
/// - `out1_state`:`[1, H, D, D]`  (`S_16^T` laid out `[h, dk, dv]`)
pub fn build_gdn_chunk16_mil(heads: usize, head_dim: usize) -> String {
    let h = heads;
    let d = head_dim;
    format!(
        "program(1.3)\n\
         [buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, \
         {{\"coremlc-version\", \"3505.4.1\"}}, \
         {{\"coremltools-component-milinternal\", \"\"}}, \
         {{\"coremltools-version\", \"9.0\"}}}})]\n\
         {{\n\
             func main<ios18>(\n\
                 tensor<fp16, [1, {h}, 16, {d}]> in0_q,\n\
                 tensor<fp16, [1, {h}, 16, {d}]> in1_k,\n\
                 tensor<fp16, [1, {h}, 16, {d}]> in2_v,\n\
                 tensor<fp16, [1, {h}, 1, 32]> in3_gb,\n\
                 tensor<fp16, [1, {h}, {d}, {d}]> in4_state,\n\
                 tensor<fp16, [1, 1, 32, 32]> in5_masks\n\
             ) {{\n\
                 bool f_false = const()[name = string(\"f_false\"), val = bool(false)];\n\
                 bool f_true = const()[name = string(\"f_true\"), val = bool(true)];\n\
                 fp16 c_min = const()[name = string(\"c_min\"), val = fp16(-30.0)];\n\
                 fp16 c_max = const()[name = string(\"c_max\"), val = fp16(0.0)];\n\
                 tensor<int32, [4]> perm0132 = const()[name = string(\"perm0132\"), val = tensor<int32, [4]>([0, 1, 3, 2])];\n\
                 tensor<int32, [4]> b_0000 = const()[name = string(\"b_0000\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n\
                 tensor<int32, [4]> b_00016 = const()[name = string(\"b_00016\"), val = tensor<int32, [4]>([0, 0, 0, 16])];\n\
                 tensor<int32, [4]> b_00160 = const()[name = string(\"b_00160\"), val = tensor<int32, [4]>([0, 0, 16, 0])];\n\
                 tensor<int32, [4]> b_001616 = const()[name = string(\"b_001616\"), val = tensor<int32, [4]>([0, 0, 16, 16])];\n\
                 tensor<int32, [4]> b_00150 = const()[name = string(\"b_00150\"), val = tensor<int32, [4]>([0, 0, 15, 0])];\n\
                 tensor<int32, [4]> s_111616 = const()[name = string(\"s_111616\"), val = tensor<int32, [4]>([1, 1, 16, 16])];\n\
                 tensor<int32, [4]> s_1h116 = const()[name = string(\"s_1h116\"), val = tensor<int32, [4]>([1, {h}, 1, 16])];\n\
                 tensor<int32, [4]> s_1h11 = const()[name = string(\"s_1h11\"), val = tensor<int32, [4]>([1, {h}, 1, 1])];\n\
                 tensor<fp16, [1, 1, 16, 16]> cumsum_mat = slice_by_size(begin = b_0000, size = s_111616, x = in5_masks)[name = string(\"cumsum_mat\")];\n\
                 tensor<fp16, [1, 1, 16, 16]> tril_inc = slice_by_size(begin = b_00016, size = s_111616, x = in5_masks)[name = string(\"tril_inc\")];\n\
                 tensor<fp16, [1, 1, 16, 16]> tril_strict = slice_by_size(begin = b_00160, size = s_111616, x = in5_masks)[name = string(\"tril_strict\")];\n\
                 tensor<fp16, [1, 1, 16, 16]> eye_16 = slice_by_size(begin = b_001616, size = s_111616, x = in5_masks)[name = string(\"eye_16\")];\n\
                 tensor<fp16, [1, {h}, 1, 16]> g_log_row = slice_by_size(begin = b_0000, size = s_1h116, x = in3_gb)[name = string(\"g_log_row\")];\n\
                 tensor<fp16, [1, {h}, 1, 16]> beta_row = slice_by_size(begin = b_00016, size = s_1h116, x = in3_gb)[name = string(\"beta_row\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> beta = transpose(perm = perm0132, x = beta_row)[name = string(\"beta\")];\n\
                 tensor<fp16, [1, {h}, 1, 16]> g_row = matmul(transpose_x = f_false, transpose_y = f_false, x = g_log_row, y = cumsum_mat)[name = string(\"g_row\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> gi = transpose(perm = perm0132, x = g_row)[name = string(\"gi\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> g_diff = sub(x = gi, y = g_row)[name = string(\"g_diff\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> g_diff_m = mul(x = g_diff, y = tril_inc)[name = string(\"g_diff_m\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> g_diff_c = clip(alpha = c_min, beta = c_max, x = g_diff_m)[name = string(\"g_diff_c\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> dmi_raw = exp(x = g_diff_c)[name = string(\"dmi_raw\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> dmi = mul(x = dmi_raw, y = tril_inc)[name = string(\"dmi\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> kbi = mul(x = in1_k, y = beta)[name = string(\"kbi\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> vbi = mul(x = in2_v, y = beta)[name = string(\"vbi\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> kk = matmul(transpose_x = f_false, transpose_y = f_true, x = kbi, y = in1_k)[name = string(\"kk\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> m_d = mul(x = kk, y = dmi)[name = string(\"m_d\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> m_mat = mul(x = m_d, y = tril_strict)[name = string(\"m_mat\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> a0 = sub(x = eye_16, y = m_mat)[name = string(\"a0\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> ipm = add(x = eye_16, y = m_mat)[name = string(\"ipm\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> p1_raw = matmul(transpose_x = f_false, transpose_y = f_false, x = m_mat, y = ipm)[name = string(\"p1_raw\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> p1 = sub(x = p1_raw, y = m_mat)[name = string(\"p1\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> q1 = add(x = eye_16, y = p1)[name = string(\"q1\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> a1 = matmul(transpose_x = f_false, transpose_y = f_false, x = a0, y = q1)[name = string(\"a1\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> p2_raw = matmul(transpose_x = f_false, transpose_y = f_false, x = p1, y = q1)[name = string(\"p2_raw\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> p2 = sub(x = p2_raw, y = p1)[name = string(\"p2\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> q2 = add(x = eye_16, y = p2)[name = string(\"q2\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> a2 = matmul(transpose_x = f_false, transpose_y = f_false, x = a1, y = q2)[name = string(\"a2\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> p3_raw = matmul(transpose_x = f_false, transpose_y = f_false, x = p2, y = q2)[name = string(\"p3_raw\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> p3 = sub(x = p3_raw, y = p2)[name = string(\"p3\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> q3 = add(x = eye_16, y = p3)[name = string(\"q3\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> a_inv = matmul(transpose_x = f_false, transpose_y = f_false, x = a2, y = q3)[name = string(\"a_inv\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> gi_c = clip(alpha = c_min, beta = c_max, x = gi)[name = string(\"gi_c\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> gei = exp(x = gi_c)[name = string(\"gei\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> u_mat = matmul(transpose_x = f_false, transpose_y = f_false, x = a_inv, y = vbi)[name = string(\"u_mat\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> kbi_gei = mul(x = kbi, y = gei)[name = string(\"kbi_gei\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> w_mat = matmul(transpose_x = f_false, transpose_y = f_false, x = a_inv, y = kbi_gei)[name = string(\"w_mat\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> qk = matmul(transpose_x = f_false, transpose_y = f_true, x = in0_q, y = in1_k)[name = string(\"qk\")];\n\
                 tensor<fp16, [1, {h}, 16, 16]> attn = mul(x = qk, y = dmi)[name = string(\"attn\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> ws = matmul(transpose_x = f_false, transpose_y = f_false, x = w_mat, y = in4_state)[name = string(\"ws\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> v_new = sub(x = u_mat, y = ws)[name = string(\"v_new\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> q_gei = mul(x = in0_q, y = gei)[name = string(\"q_gei\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> y_state = matmul(transpose_x = f_false, transpose_y = f_false, x = q_gei, y = in4_state)[name = string(\"y_state\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> y_intra = matmul(transpose_x = f_false, transpose_y = f_false, x = attn, y = v_new)[name = string(\"y_intra\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> out0_y = add(x = y_state, y = y_intra)[name = string(\"out0_y\")];\n\
                 tensor<fp16, [1, {h}, 1, 1]> g_last = slice_by_size(begin = b_00150, size = s_1h11, x = gi)[name = string(\"g_last\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> kd_diff = sub(x = g_last, y = gi)[name = string(\"kd_diff\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> kd_c = clip(alpha = c_min, beta = c_max, x = kd_diff)[name = string(\"kd_c\")];\n\
                 tensor<fp16, [1, {h}, 16, 1]> kd = exp(x = kd_c)[name = string(\"kd\")];\n\
                 tensor<fp16, [1, {h}, 16, {d}]> k_kd = mul(x = in1_k, y = kd)[name = string(\"k_kd\")];\n\
                 tensor<fp16, [1, {h}, 1, 1]> g_last_c = clip(alpha = c_min, beta = c_max, x = g_last)[name = string(\"g_last_c\")];\n\
                 tensor<fp16, [1, {h}, 1, 1]> g_last_e = exp(x = g_last_c)[name = string(\"g_last_e\")];\n\
                 tensor<fp16, [1, {h}, {d}, {d}]> s_dec = mul(x = in4_state, y = g_last_e)[name = string(\"s_dec\")];\n\
                 tensor<fp16, [1, {h}, {d}, {d}]> s_upd = matmul(transpose_x = f_true, transpose_y = f_false, x = k_kd, y = v_new)[name = string(\"s_upd\")];\n\
                 tensor<fp16, [1, {h}, {d}, {d}]> out1_state = add(x = s_dec, y = s_upd)[name = string(\"out1_state\")];\n\
             }} -> (out0_y, out1_state);\n\
         }}\n"
    )
}

fn fill_gdn_chunk16_masks(dst: &mut [u16]) {
    assert!(dst.len() >= 32 * 32);
    dst[..32 * 32].fill(0);
    let one = f16::from_f32(1.0).to_bits();
    for r in 0..16usize {
        for c in 0..16usize {
            // Top-left [0..16, 0..16]: cumsum_mat[m, j] = 1 iff m <= j (upper triangular)
            if r <= c {
                dst[r * 32 + c] = one;
            }
            // Top-right [0..16, 16..32]: tril_inc[i, j] = 1 iff i >= j
            if r >= c {
                dst[r * 32 + (16 + c)] = one;
            }
            // Bottom-left [16..32, 0..16]: tril_strict[i, j] = 1 iff i > j
            if r > c {
                dst[(16 + r) * 32 + c] = one;
            }
            // Bottom-right [16..32, 16..32]: eye_16[i, j] = 1 iff i == j
            if r == c {
                dst[(16 + r) * 32 + (16 + c)] = one;
            }
        }
    }
}

struct GdnChunkWorkspace {
    // Field order is load-bearing: `requests` MUST drop BEFORE the `AneSurface` buffers!
    requests: Vec<AneRequest>,
    q_surfs: Vec<AneSurface>,
    k_surfs: Vec<AneSurface>,
    v_surfs: Vec<AneSurface>,
    gb_surfs: Vec<AneSurface>,
    y_surfs: Vec<AneSurface>,
    state_a: AneSurface,
    state_b: AneSurface,
    masks_surf: AneSurface,
}

/// Compiled 100%-ANE chunk-16 Euler-product Gated DeltaNet program with zero-copy ping-pong
/// `state_a`/`state_b` `IOSurface`s so multi-chunk sequences (`T = 64..1024`) execute back-to-back
/// on ANE with zero mid-sequence state copies or Metal syncs.
pub struct AneGdnChunk16Program {
    rt: AneRuntime,
    model: Retained<AnyObject>,
    compile_dir: PathBuf,
    heads: usize,
    head_dim: usize,
    loaded: bool,
    workspace: Option<GdnChunkWorkspace>,
}

unsafe impl Send for AneGdnChunk16Program {}
unsafe impl Sync for AneGdnChunk16Program {}

impl AneGdnChunk16Program {
    /// Compile and load the chunk-16 Euler-product GDN MIL v1.3 program for `(heads, head_dim)`.
    pub fn compile(rt: &AneRuntime, heads: usize, head_dim: usize) -> Result<Self> {
        if heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(32) {
            bail!(
                "AneGdnChunk16Program requires heads ({heads}) > 0 and head_dim ({head_dim}) multiple of 32"
            );
        }
        let mil_text = build_gdn_chunk16_mil(heads, head_dim);

        autoreleasepool(|_| {
            let mil_data = NSData::with_bytes(mil_text.as_bytes());
            let empty_dict = ns_empty_dictionary()?;
            let nil_plist: *mut AnyObject = std::ptr::null_mut();

            let desc: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    rt.cls_descriptor,
                    modelWithMILText: &*mil_data,
                    weights: &*empty_dict,
                    optionsPlist: nil_plist
                ]
            };
            let desc = desc.ok_or_else(|| {
                anyhow!(
                    "+[_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:] returned nil for GDN chunk16"
                )
            })?;

            let model: Option<Retained<AnyObject>> =
                unsafe { msg_send![rt.cls_model, inMemoryModelWithDescriptor: &*desc] };
            let model = model.ok_or_else(|| {
                anyhow!("+[_ANEInMemoryModel inMemoryModelWithDescriptor:] returned nil for GDN chunk16")
            })?;

            let hex_id: Option<Retained<NSString>> =
                unsafe { msg_send![&*model, hexStringIdentifier] };
            let hex_id = hex_id
                .ok_or_else(|| anyhow!("-[_ANEInMemoryModel hexStringIdentifier] returned nil"))?;
            let hex_id_str = hex_id.to_string();
            if hex_id_str.is_empty() || hex_id_str.contains('/') || hex_id_str.contains("..") {
                bail!("Unexpected ANE hexStringIdentifier: {hex_id_str:?}");
            }

            let compile_dir = ns_temp_directory()?.join(&hex_id_str);
            std::fs::create_dir_all(&compile_dir).with_context(|| {
                format!(
                    "Failed to create ANE GDN compile dir '{}'",
                    compile_dir.display()
                )
            })?;
            if let Err(e) = std::fs::write(compile_dir.join("model.mil"), mil_text.as_bytes()) {
                let _ = std::fs::remove_dir_all(&compile_dir);
                return Err(e).with_context(|| {
                    format!(
                        "Failed to write GDN model.mil into '{}'",
                        compile_dir.display()
                    )
                });
            }

            let mut err_ptr: *mut NSError = std::ptr::null_mut();
            let compiled: bool = unsafe {
                msg_send![
                    &*model,
                    compileWithQoS: ANE_DEFAULT_QOS,
                    options: &*empty_dict,
                    error: &mut err_ptr
                ]
            };
            if !compiled {
                let detail = format_ns_error(err_ptr);
                let _ = std::fs::remove_dir_all(&compile_dir);
                bail!(
                    "ANE GDN chunk16 compileWithQoS failed for (H={heads}, D={head_dim}): {detail}"
                );
            }

            let mut load_err: *mut NSError = std::ptr::null_mut();
            let loaded: bool = unsafe {
                msg_send![
                    &*model,
                    loadWithQoS: ANE_DEFAULT_QOS,
                    options: &*empty_dict,
                    error: &mut load_err
                ]
            };
            if !loaded {
                let detail = format_ns_error(load_err);
                let _ = std::fs::remove_dir_all(&compile_dir);
                bail!(
                    "ANE GDN chunk16 loadWithQoS failed for (H={heads}, D={head_dim}): {detail}"
                );
            }

            Ok(Self {
                rt: *rt,
                model,
                compile_dir,
                heads,
                head_dim,
                loaded: true,
                workspace: None,
            })
        })
    }

    /// Number of value heads compiled into this program.
    #[inline]
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// Head dimension (`D = 128`) compiled into this program.
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Allocate (or reuse) zero-copy `IOSurface` buffers and ping-pong `_ANERequest`s for
    /// `n_chunks` sequential 16-token chunks (`T = 16 * n_chunks`).
    ///
    /// Chunk `c` reads `state_a` -> writes `state_b` when `c` is even, and reads `state_b` ->
    /// writes `state_a` when `c` is odd (zero state copies across all chunks!).
    pub fn prepare_chunks(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        n_chunks: usize,
    ) -> Result<()> {
        if n_chunks == 0 {
            bail!("AneGdnChunk16Program::prepare_chunks requires n_chunks > 0");
        }
        if let Some(ref ws) = self.workspace
            && ws.requests.len() >= n_chunks
        {
            return Ok(());
        }

        // Release old scratch before reallocating to avoid 2x peak RSS.
        self.workspace = None;

        let qkv_bytes = self.heads * 16 * self.head_dim * 2;
        let gb_bytes = self.heads * 32 * 2;
        let state_bytes = self.heads * self.head_dim * self.head_dim * 2;
        let masks_bytes = 32 * 32 * 2;

        let state_a = AneSurface::new(device, state_bytes)?;
        let state_b = AneSurface::new(device, state_bytes)?;
        let masks_surf = AneSurface::new(device, masks_bytes)?;
        fill_gdn_chunk16_masks(masks_surf.as_mut_slice::<u16>(32 * 32));

        let mut q_surfs = Vec::with_capacity(n_chunks);
        let mut k_surfs = Vec::with_capacity(n_chunks);
        let mut v_surfs = Vec::with_capacity(n_chunks);
        let mut gb_surfs = Vec::with_capacity(n_chunks);
        let mut y_surfs = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            q_surfs.push(AneSurface::new(device, qkv_bytes)?);
            k_surfs.push(AneSurface::new(device, qkv_bytes)?);
            v_surfs.push(AneSurface::new(device, qkv_bytes)?);
            gb_surfs.push(AneSurface::new(device, gb_bytes)?);
            y_surfs.push(AneSurface::new(device, qkv_bytes)?);
        }

        let mut requests = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let (st_in, st_out) = if (c & 1) == 0 {
                (&state_a, &state_b)
            } else {
                (&state_b, &state_a)
            };
            requests.push(AneRequest::new_multi(
                &self.rt,
                &[
                    &q_surfs[c],
                    &k_surfs[c],
                    &v_surfs[c],
                    &gb_surfs[c],
                    st_in,
                    &masks_surf,
                ],
                &[&y_surfs[c], st_out],
            )?);
        }

        self.workspace = Some(GdnChunkWorkspace {
            requests,
            q_surfs,
            k_surfs,
            v_surfs,
            gb_surfs,
            y_surfs,
            state_a,
            state_b,
            masks_surf,
        });
        Ok(())
    }

    /// Execute `n_chunks` sequential chunks on ANE via ping-pong `state_a <-> state_b`.
    ///
    /// Initial state must be written into [`Self::state_a`] before calling.
    /// Returns the final state surface (`state_a` if `n_chunks` is even, `state_b` if odd).
    pub fn eval_chunks(&self, n_chunks: usize) -> Result<&AneSurface> {
        let ws = self.workspace.as_ref().ok_or_else(|| {
            anyhow!("AneGdnChunk16Program has no active workspace; call prepare_chunks() first")
        })?;
        if n_chunks == 0 || n_chunks > ws.requests.len() {
            bail!(
                "AneGdnChunk16Program::eval_chunks({n_chunks}) out of bounds (allocated {})",
                ws.requests.len()
            );
        }
        autoreleasepool(|_| {
            let empty_dict = ns_empty_dictionary()?;
            for (c, req) in ws.requests[..n_chunks].iter().enumerate() {
                let mut err_ptr: *mut NSError = std::ptr::null_mut();
                let ok: bool = unsafe {
                    msg_send![
                        &*self.model,
                        evaluateWithQoS: ANE_DEFAULT_QOS,
                        options: &*empty_dict,
                        request: &*req.raw,
                        error: &mut err_ptr
                    ]
                };
                if !ok {
                    let detail = format_ns_error(err_ptr);
                    bail!("ANE GDN chunk16 evaluateWithQoS failed at chunk {c}/{n_chunks}: {detail}");
                }
            }
            Ok(())
        })?;
        Ok(if (n_chunks & 1) == 0 {
            &ws.state_a
        } else {
            &ws.state_b
        })
    }

    /// Reclaim all ephemeral `IOSurface` chunk buffers while keeping the compiled MIL program cached.
    pub fn release_scratch(&mut self) {
        self.workspace = None;
    }

    /// Total aligned bytes currently held by active chunk `IOSurface`s.
    pub fn scratch_bytes(&self) -> usize {
        let Some(ref ws) = self.workspace else {
            return 0;
        };
        let sum = |s: &[AneSurface]| -> usize { s.iter().map(AneSurface::aligned_bytes).sum() };
        sum(&ws.q_surfs)
            + sum(&ws.k_surfs)
            + sum(&ws.v_surfs)
            + sum(&ws.gb_surfs)
            + sum(&ws.y_surfs)
            + ws.state_a.aligned_bytes()
            + ws.state_b.aligned_bytes()
            + ws.masks_surf.aligned_bytes()
    }

    #[inline]
    pub fn q_surfs(&self) -> &[AneSurface] {
        self.workspace
            .as_ref()
            .map(|w| w.q_surfs.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn k_surfs(&self) -> &[AneSurface] {
        self.workspace
            .as_ref()
            .map(|w| w.k_surfs.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn v_surfs(&self) -> &[AneSurface] {
        self.workspace
            .as_ref()
            .map(|w| w.v_surfs.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn gb_surfs(&self) -> &[AneSurface] {
        self.workspace
            .as_ref()
            .map(|w| w.gb_surfs.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn y_surfs(&self) -> &[AneSurface] {
        self.workspace
            .as_ref()
            .map(|w| w.y_surfs.as_slice())
            .unwrap_or(&[])
    }

    #[inline]
    pub fn state_a(&self) -> Option<&AneSurface> {
        self.workspace.as_ref().map(|w| &w.state_a)
    }

    #[inline]
    pub fn state_b(&self) -> Option<&AneSurface> {
        self.workspace.as_ref().map(|w| &w.state_b)
    }
}

impl Drop for AneGdnChunk16Program {
    fn drop(&mut self) {
        self.workspace = None;
        if self.loaded {
            autoreleasepool(|_| {
                let mut err_ptr: *mut NSError = std::ptr::null_mut();
                let _ok: bool = unsafe {
                    msg_send![
                        &*self.model,
                        unloadWithQoS: ANE_DEFAULT_QOS,
                        error: &mut err_ptr
                    ]
                };
            });
            self.loaded = false;
        }
        let _ = std::fs::remove_dir_all(&self.compile_dir);
    }
}

// =============================================================================
// 6. Metal Bridge Parameter Structs & `AneBridgePipelines`
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AneSliceXParams {
    pub b: u32,
    pub k_full: u32,
    pub k0: u32,
    pub k_t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AneAccumParams {
    pub b: u32,
    pub n_full: u32,
    pub n0: u32,
    pub n_t: u32,
    pub valid_n: u32,
    pub add_mode: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AneDequantTileParams {
    pub m_full: u32,
    pub k_full: u32,
    pub row0: u32,
    pub k0: u32,
    pub n_t: u32,
    pub k_t: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AneGdnPackParams {
    pub t0: u32,
    pub h_start: u32,
    pub h_count: u32,
    pub head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AneGdnStateParams {
    pub h_start: u32,
    pub h_count: u32,
    pub head_dim: u32,
    pub pad: u32,
}

/// Compiled Metal compute pipelines for `shaders/ane_bridge.metal`.
pub struct AneBridgePipelines {
    pub bf16_to_fp16_tile: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub accum_fp16_to_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub accum_fp16_2tile_to_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub accum_fp16_4tile_to_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub accum_fp16_6tile_to_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub accum_fp16_to_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub f32_to_bf16_tile: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_q8_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_q4k_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_q5k_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq4xs_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq3s_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq3xxs_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq2s_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq2xs_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq2xxs_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq1m_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq1s_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_q6k_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_q8_0_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_iq4nl_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_q2_0_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequant_bf16_tile_to_fp16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gdn_pack_chunk16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gdn_unpack_chunk16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gdn_pack_state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gdn_unpack_state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

unsafe impl Send for AneBridgePipelines {}
unsafe impl Sync for AneBridgePipelines {}

impl AneBridgePipelines {
    /// Returns `true` if `dtype` has a native GPU tile dequantization kernel in `ane_bridge.metal`.
    #[inline]
    pub const fn supports_ggml_type(dtype: GgmlType) -> bool {
        matches!(
            dtype,
            GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_XS
                | GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
                | GgmlType::IQ1_M
                | GgmlType::IQ1_S
                | GgmlType::Q8_0
                | GgmlType::IQ4_NL
                | GgmlType::Q2_0
                | GgmlType::BF16
        )
    }

    /// Look up all `ane_bridge` pipelines from an already-compiled [`MetalContext`].
    pub fn from_context(ctx: &MetalContext) -> Result<Self> {
        let get = |name: &str| -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
            ctx.pipelines
                .get(name)
                .cloned()
                .ok_or_else(|| anyhow!("ANE bridge Metal pipeline '{name}' not found"))
        };
        Ok(Self {
            bf16_to_fp16_tile: get("ane_bf16_to_fp16_tile")?,
            accum_fp16_to_bf16: get("ane_accum_fp16_to_bf16")?,
            accum_fp16_2tile_to_bf16: get("ane_accum_fp16_2tile_to_bf16")?,
            accum_fp16_4tile_to_bf16: get("ane_accum_fp16_4tile_to_bf16")?,
            accum_fp16_6tile_to_bf16: get("ane_accum_fp16_6tile_to_bf16")?,
            accum_fp16_to_f32: get("ane_accum_fp16_to_f32")?,
            f32_to_bf16_tile: get("ane_f32_to_bf16_tile")?,
            dequant_q8_tile_to_fp16: get("ane_dequant_q8_tile_to_fp16")?,
            dequant_q4k_tile_to_fp16: get("ane_dequant_q4k_tile_to_fp16")?,
            dequant_q5k_tile_to_fp16: get("ane_dequant_q5k_tile_to_fp16")?,
            dequant_iq4xs_tile_to_fp16: get("ane_dequant_iq4xs_tile_to_fp16")?,
            dequant_iq3s_tile_to_fp16: get("ane_dequant_iq3s_tile_to_fp16")?,
            dequant_iq3xxs_tile_to_fp16: get("ane_dequant_iq3xxs_tile_to_fp16")?,
            dequant_iq2s_tile_to_fp16: get("ane_dequant_iq2s_tile_to_fp16")?,
            dequant_iq2xs_tile_to_fp16: get("ane_dequant_iq2xs_tile_to_fp16")?,
            dequant_iq2xxs_tile_to_fp16: get("ane_dequant_iq2xxs_tile_to_fp16")?,
            dequant_iq1m_tile_to_fp16: get("ane_dequant_iq1m_tile_to_fp16")?,
            dequant_iq1s_tile_to_fp16: get("ane_dequant_iq1s_tile_to_fp16")?,
            dequant_q6k_tile_to_fp16: get("ane_dequant_q6k_tile_to_fp16")?,
            dequant_q8_0_tile_to_fp16: get("ane_dequant_q8_0_tile_to_fp16")?,
            dequant_iq4nl_tile_to_fp16: get("ane_dequant_iq4nl_tile_to_fp16")?,
            dequant_q2_0_tile_to_fp16: get("ane_dequant_q2_0_tile_to_fp16")?,
            dequant_bf16_tile_to_fp16: get("ane_dequant_bf16_tile_to_fp16")?,
            gdn_pack_chunk16: get("ane_gdn_pack_chunk16")?,
            gdn_unpack_chunk16: get("ane_gdn_unpack_chunk16")?,
            gdn_pack_state: get("ane_gdn_pack_state")?,
            gdn_unpack_state: get("ane_gdn_unpack_state")?,
        })
    }

    /// Compile `shaders/ane_bridge.metal` into `ctx` (if not already present) and return handles.
    pub fn compile(ctx: &mut MetalContext) -> Result<Self> {
        if !ctx.pipelines.contains_key("ane_bf16_to_fp16_tile") {
            ctx.compile_library(&[("ane_bridge", ANE_BRIDGE_SHADER_SOURCE)], None)?;
        }
        Self::from_context(ctx)
    }

    /// Encode `ane_bf16_to_fp16_tile`: slice `x[0..b, k0..k0+k_t]` (BF16, stride `k_full`)
    /// into contiguous FP16 `dst_fp16[b, k_t]` (zero-padding columns `>= k_full`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bf16_to_fp16_tile(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_bf16: &MtlBuffer,
        x_offset: usize,
        dst_fp16: &MtlBuffer,
        b: usize,
        k_full: usize,
        k0: usize,
        k_t: usize,
    ) {
        if b == 0 || k_t == 0 {
            return;
        }
        let params = AneSliceXParams {
            b: b as u32,
            k_full: k_full as u32,
            k0: k0 as u32,
            k_t: k_t as u32,
        };
        let gx = k_t.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.bf16_to_fp16_tile,
            &[(x_bf16.raw(), x_offset), (dst_fp16.raw(), 0)],
            &[(2, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Encode `ane_accum_fp16_to_bf16`: write (`add_mode = false`) or FP32-add (`add_mode = true`)
    /// `src_fp16[b, n_t]` into `dst_bf16[0..b, n0..n0+valid_n]` (stride `n_full`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accum_fp16_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_fp16: &MtlBuffer,
        dst_bf16: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) {
        if b == 0 || valid_n == 0 {
            return;
        }
        let params = AneAccumParams {
            b: b as u32,
            n_full: n_full as u32,
            n0: n0 as u32,
            n_t: n_t as u32,
            valid_n: valid_n as u32,
            add_mode: u32::from(add_mode),
            pad0: 0,
            pad1: 0,
        };
        let gx = valid_n.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.accum_fp16_to_bf16,
            &[(src_fp16.raw(), 0), (dst_bf16.raw(), dst_offset)],
            &[(2, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Encode `ane_accum_fp16_2tile_to_bf16`: sum 2 FP16 K-tiles in pure FP32 and round once to BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accum_fp16_2tile_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src0: &MtlBuffer,
        src1: &MtlBuffer,
        dst_bf16: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) {
        if b == 0 || valid_n == 0 {
            return;
        }
        let params = AneAccumParams {
            b: b as u32,
            n_full: n_full as u32,
            n0: n0 as u32,
            n_t: n_t as u32,
            valid_n: valid_n as u32,
            add_mode: u32::from(add_mode),
            pad0: 0,
            pad1: 0,
        };
        let gx = valid_n.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.accum_fp16_2tile_to_bf16,
            &[
                (src0.raw(), 0),
                (src1.raw(), 0),
                (dst_bf16.raw(), dst_offset),
            ],
            &[(3, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Encode `ane_accum_fp16_4tile_to_bf16`: sum 4 FP16 K-tiles in pure FP32 and round once to BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accum_fp16_4tile_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        srcs: [&MtlBuffer; 4],
        dst_bf16: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) {
        if b == 0 || valid_n == 0 {
            return;
        }
        let params = AneAccumParams {
            b: b as u32,
            n_full: n_full as u32,
            n0: n0 as u32,
            n_t: n_t as u32,
            valid_n: valid_n as u32,
            add_mode: u32::from(add_mode),
            pad0: 0,
            pad1: 0,
        };
        let gx = valid_n.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.accum_fp16_4tile_to_bf16,
            &[
                (srcs[0].raw(), 0),
                (srcs[1].raw(), 0),
                (srcs[2].raw(), 0),
                (srcs[3].raw(), 0),
                (dst_bf16.raw(), dst_offset),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Encode `ane_accum_fp16_6tile_to_bf16`: sum 6 FP16 K-tiles in pure FP32 and round once to BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accum_fp16_6tile_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        srcs: [&MtlBuffer; 6],
        dst_bf16: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) {
        if b == 0 || valid_n == 0 {
            return;
        }
        let params = AneAccumParams {
            b: b as u32,
            n_full: n_full as u32,
            n0: n0 as u32,
            n_t: n_t as u32,
            valid_n: valid_n as u32,
            add_mode: u32::from(add_mode),
            pad0: 0,
            pad1: 0,
        };
        let gx = valid_n.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.accum_fp16_6tile_to_bf16,
            &[
                (srcs[0].raw(), 0),
                (srcs[1].raw(), 0),
                (srcs[2].raw(), 0),
                (srcs[3].raw(), 0),
                (srcs[4].raw(), 0),
                (srcs[5].raw(), 0),
                (dst_bf16.raw(), dst_offset),
            ],
            &[(7, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Encode `ane_accum_fp16_to_f32`: write or accumulate an FP16 tile into an FP32 buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accum_fp16_to_f32(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_fp16: &MtlBuffer,
        dst_f32: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) {
        if b == 0 || valid_n == 0 {
            return;
        }
        let params = AneAccumParams {
            b: b as u32,
            n_full: n_full as u32,
            n0: n0 as u32,
            n_t: n_t as u32,
            valid_n: valid_n as u32,
            add_mode: u32::from(add_mode),
            pad0: 0,
            pad1: 0,
        };
        let gx = valid_n.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.accum_fp16_to_f32,
            &[(src_fp16.raw(), 0), (dst_f32.raw(), dst_offset)],
            &[(2, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Encode `ane_f32_to_bf16_tile`: convert/add an FP32 tile into a BF16 output slice.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_f32_to_bf16_tile(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_f32: &MtlBuffer,
        dst_bf16: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) {
        if b == 0 || valid_n == 0 {
            return;
        }
        let params = AneAccumParams {
            b: b as u32,
            n_full: n_full as u32,
            n0: n0 as u32,
            n_t: n_t as u32,
            valid_n: valid_n as u32,
            add_mode: u32::from(add_mode),
            pad0: 0,
            pad1: 0,
        };
        let gx = valid_n.div_ceil(8).div_ceil(32);
        let gy = b.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.f32_to_bf16_tile,
            &[(src_f32.raw(), 0), (dst_bf16.raw(), dst_offset)],
            &[(2, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
    }

    /// Reduce `srcs.len()` FP16 K-partial tiles (`[b, n_t]` each) into `dst_bf16[0..b, n0..n0+valid_n]`
    /// with pure-FP32 accumulation before rounding once to BF16.
    ///
    /// Uses single-pass fused kernels for `1`, `2`, `4`, and `6` K-tiles; for any other count,
    /// accumulates in pure FP32 through `f32_staging` (`[b, n_t]` FP32) when provided.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_accum_fp16_k_tiles_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        srcs: &[&MtlBuffer],
        f32_staging: Option<&MtlBuffer>,
        dst_bf16: &MtlBuffer,
        dst_offset: usize,
        b: usize,
        n_full: usize,
        n0: usize,
        n_t: usize,
        valid_n: usize,
        add_mode: bool,
    ) -> Result<()> {
        match srcs.len() {
            0 => Ok(()),
            1 => {
                self.encode_accum_fp16_to_bf16(
                    enc, srcs[0], dst_bf16, dst_offset, b, n_full, n0, n_t, valid_n, add_mode,
                );
                Ok(())
            }
            2 => {
                self.encode_accum_fp16_2tile_to_bf16(
                    enc, srcs[0], srcs[1], dst_bf16, dst_offset, b, n_full, n0, n_t, valid_n,
                    add_mode,
                );
                Ok(())
            }
            4 => {
                self.encode_accum_fp16_4tile_to_bf16(
                    enc,
                    [srcs[0], srcs[1], srcs[2], srcs[3]],
                    dst_bf16,
                    dst_offset,
                    b,
                    n_full,
                    n0,
                    n_t,
                    valid_n,
                    add_mode,
                );
                Ok(())
            }
            6 => {
                self.encode_accum_fp16_6tile_to_bf16(
                    enc,
                    [srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], srcs[5]],
                    dst_bf16,
                    dst_offset,
                    b,
                    n_full,
                    n0,
                    n_t,
                    valid_n,
                    add_mode,
                );
                Ok(())
            }
            k => {
                let stage = f32_staging.ok_or_else(|| {
                    anyhow!(
                        "encode_accum_fp16_k_tiles_to_bf16 requires f32_staging for {k} K-tiles (fused single-pass supports 1, 2, 4, 6)"
                    )
                })?;
                for (i, &src) in srcs.iter().enumerate() {
                    self.encode_accum_fp16_to_f32(
                        enc,
                        src,
                        stage,
                        0,
                        b,
                        n_t,
                        0,
                        n_t,
                        valid_n,
                        i > 0,
                    );
                }
                self.encode_f32_to_bf16_tile(
                    enc, stage, dst_bf16, dst_offset, b, n_full, n0, n_t, valid_n, add_mode,
                );
                Ok(())
            }
        }
    }

    /// Encode `ane_dequant_q8_tile_to_fp16`: dequantize Pack-of-Pups symmetric Q8
    /// (`(q - 127) * scale`, `group_size = 128`) rows `row0..row0+n_t`, cols `k0..k0+k_t`
    /// directly into contiguous FP16 `dst_fp16[n_t, k_t]` (zero-padding past `m_full`/`k_full`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_dequant_q8_tile(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w_u8: &MtlBuffer,
        w_offset: usize,
        scales_f16: &MtlBuffer,
        scales_offset: usize,
        dst_fp16: &MtlBuffer,
        m_full: usize,
        k_full: usize,
        row0: usize,
        k0: usize,
        n_t: usize,
        k_t: usize,
    ) -> Result<()> {
        if !k_full.is_multiple_of(128) || !k0.is_multiple_of(128) || !k_t.is_multiple_of(128) {
            bail!(
                "encode_dequant_q8_tile requires k_full ({k_full}), k0 ({k0}), k_t ({k_t}) to be multiples of 128"
            );
        }
        if n_t == 0 || k_t == 0 {
            return Ok(());
        }
        let params = AneDequantTileParams {
            m_full: m_full as u32,
            k_full: k_full as u32,
            row0: row0 as u32,
            k0: k0 as u32,
            n_t: n_t as u32,
            k_t: k_t as u32,
            pad0: 0,
            pad1: 0,
        };
        let gx = (k_t / 16).div_ceil(32);
        let gy = n_t.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.dequant_q8_tile_to_fp16,
            &[
                (w_u8.raw(), w_offset),
                (scales_f16.raw(), scales_offset),
                (dst_fp16.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
        Ok(())
    }

    /// Encode `ane_dequant_q4k_tile_to_fp16`: dequantize GGML `Q4_K` superblocks directly
    /// into contiguous FP16 `dst_fp16[n_t, k_t]` (zero-padding past `m_full`/`k_full`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_dequant_q4k_tile(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w_q4k: &MtlBuffer,
        w_offset: usize,
        dst_fp16: &MtlBuffer,
        m_full: usize,
        k_full: usize,
        row0: usize,
        k0: usize,
        n_t: usize,
        k_t: usize,
    ) -> Result<()> {
        if !k_full.is_multiple_of(256) || !k0.is_multiple_of(256) || !k_t.is_multiple_of(256) {
            bail!(
                "encode_dequant_q4k_tile requires k_full ({k_full}), k0 ({k0}), k_t ({k_t}) to be multiples of 256"
            );
        }
        if n_t == 0 || k_t == 0 {
            return Ok(());
        }
        let params = AneDequantTileParams {
            m_full: m_full as u32,
            k_full: k_full as u32,
            row0: row0 as u32,
            k0: k0 as u32,
            n_t: n_t as u32,
            k_t: k_t as u32,
            pad0: 0,
            pad1: 0,
        };
        let gx = ((k_t >> 8) * 8).div_ceil(32);
        let gy = n_t.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.dequant_q4k_tile_to_fp16,
            &[(w_q4k.raw(), w_offset), (dst_fp16.raw(), 0)],
            &[(2, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
        Ok(())
    }

    /// Unified GGML superblock tile dequantizer covering `Q4_K` and all 9 Ora-2.5bpw formats
    /// (`Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`).
    ///
    /// `iq_tables` is only required for the 9 non-`Q4_K` formats (`build_iq_tables_gpu_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_dequant_ggml_tile(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        dtype: GgmlType,
        w_buf: &MtlBuffer,
        w_offset: usize,
        iq_tables: Option<&MtlBuffer>,
        dst_fp16: &MtlBuffer,
        m_full: usize,
        k_full: usize,
        row0: usize,
        k0: usize,
        n_t: usize,
        k_t: usize,
    ) -> Result<()> {
        if dtype == GgmlType::Q4_K {
            return self.encode_dequant_q4k_tile(
                enc, w_buf, w_offset, dst_fp16, m_full, k_full, row0, k0, n_t, k_t,
            );
        }
        if matches!(
            dtype,
            GgmlType::Q8_0 | GgmlType::IQ4_NL | GgmlType::Q2_0 | GgmlType::BF16
        ) {
            if n_t == 0 || k_t == 0 {
                return Ok(());
            }
            let align = match dtype {
                GgmlType::Q8_0 | GgmlType::IQ4_NL => 32usize,
                GgmlType::Q2_0 => 64usize,
                GgmlType::BF16 => 1usize,
                _ => unreachable!(),
            };
            if !k_full.is_multiple_of(align)
                || !k0.is_multiple_of(align)
                || !k_t.is_multiple_of(align)
            {
                bail!(
                    "encode_dequant_ggml_tile({dtype:?}) requires k_full ({k_full}), k0 ({k0}), k_t ({k_t}) to be multiples of {align}"
                );
            }
            let (pso, gx): (&ProtocolObject<dyn MTLComputePipelineState>, usize) = match dtype {
                GgmlType::Q8_0 => (&self.dequant_q8_0_tile_to_fp16, (k_t >> 5).div_ceil(32)),
                GgmlType::IQ4_NL => (&self.dequant_iq4nl_tile_to_fp16, (k_t >> 5).div_ceil(32)),
                GgmlType::Q2_0 => (&self.dequant_q2_0_tile_to_fp16, (k_t >> 6).div_ceil(32)),
                GgmlType::BF16 => (&self.dequant_bf16_tile_to_fp16, k_t.div_ceil(8).div_ceil(32)),
                _ => unreachable!(),
            };
            let params = AneDequantTileParams {
                m_full: m_full as u32,
                k_full: k_full as u32,
                row0: row0 as u32,
                k0: k0 as u32,
                n_t: n_t as u32,
                k_t: k_t as u32,
                pad0: 0,
                pad1: 0,
            };
            let gy = n_t.div_ceil(4);
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(w_buf.raw(), w_offset), (dst_fp16.raw(), 0)],
                &[(2, bytemuck::bytes_of(&params))],
                (gx, gy, 1),
                (32, 4, 1),
            );
            return Ok(());
        }
        if !k_full.is_multiple_of(256) || !k0.is_multiple_of(256) || !k_t.is_multiple_of(256) {
            bail!(
                "encode_dequant_ggml_tile({dtype:?}) requires k_full ({k_full}), k0 ({k0}), k_t ({k_t}) to be multiples of 256"
            );
        }
        if n_t == 0 || k_t == 0 {
            return Ok(());
        }
        let tbl = iq_tables.ok_or_else(|| {
            anyhow!("encode_dequant_ggml_tile({dtype:?}) requires an IqTables GPU buffer")
        })?;
        let pso: &ProtocolObject<dyn MTLComputePipelineState> = match dtype {
            GgmlType::Q5_K => &self.dequant_q5k_tile_to_fp16,
            GgmlType::IQ4_XS => &self.dequant_iq4xs_tile_to_fp16,
            GgmlType::IQ3_S => &self.dequant_iq3s_tile_to_fp16,
            GgmlType::IQ3_XXS => &self.dequant_iq3xxs_tile_to_fp16,
            GgmlType::IQ2_S => &self.dequant_iq2s_tile_to_fp16,
            GgmlType::IQ2_XS => &self.dequant_iq2xs_tile_to_fp16,
            GgmlType::IQ2_XXS => &self.dequant_iq2xxs_tile_to_fp16,
            GgmlType::IQ1_M => &self.dequant_iq1m_tile_to_fp16,
            GgmlType::IQ1_S => &self.dequant_iq1s_tile_to_fp16,
            GgmlType::Q6_K => &self.dequant_q6k_tile_to_fp16,
            other => bail!("encode_dequant_ggml_tile does not support GGML type {other:?}"),
        };
        let params = AneDequantTileParams {
            m_full: m_full as u32,
            k_full: k_full as u32,
            row0: row0 as u32,
            k0: k0 as u32,
            n_t: n_t as u32,
            k_t: k_t as u32,
            pad0: 0,
            pad1: 0,
        };
        let gx = ((k_t >> 8) * 16).div_ceil(32);
        let gy = n_t.div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[(w_buf.raw(), w_offset), (tbl.raw(), 0), (dst_fp16.raw(), 0)],
            &[(3, bytemuck::bytes_of(&params))],
            (gx, gy, 1),
            (32, 4, 1),
        );
        Ok(())
    }

    /// Encode `ane_gdn_pack_chunk16`: pack one 16-token GDN chunk (`t0..t0+16`, heads
    /// `h_start..h_start+h_count`) from Pack-of-Pups buffers into zero-copy FP16 ANE surfaces.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_pack_chunk16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_in: &MtlBuffer,
        k_in: &MtlBuffer,
        k_off: usize,
        v_in: &MtlBuffer,
        v_off: usize,
        g_in: &MtlBuffer,
        g_off: usize,
        beta_in: &MtlBuffer,
        b_off: usize,
        dst_q: &MtlBuffer,
        dst_k: &MtlBuffer,
        dst_v: &MtlBuffer,
        dst_gb: &MtlBuffer,
        t0: usize,
        h_start: usize,
        h_count: usize,
        head_dim: usize,
    ) {
        if h_count == 0 || head_dim == 0 {
            return;
        }
        let params = AneGdnPackParams {
            t0: t0 as u32,
            h_start: h_start as u32,
            h_count: h_count as u32,
            head_dim: head_dim as u32,
        };
        let gx = (head_dim / 4).div_ceil(32);
        MetalContext::dispatch_3d(
            enc,
            &self.gdn_pack_chunk16,
            &[
                (q_in.raw(), 0),
                (k_in.raw(), k_off),
                (v_in.raw(), v_off),
                (g_in.raw(), g_off),
                (beta_in.raw(), b_off),
                (dst_q.raw(), 0),
                (dst_k.raw(), 0),
                (dst_v.raw(), 0),
                (dst_gb.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&params))],
            (gx, 16, h_count),
            (32, 1, 1),
        );
    }

    /// Encode `ane_gdn_unpack_chunk16`: unpack one 16-token FP16 ANE output chunk into BF16 `y_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_unpack_chunk16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_y: &MtlBuffer,
        y_out: &MtlBuffer,
        t0: usize,
        h_start: usize,
        h_count: usize,
        head_dim: usize,
    ) {
        if h_count == 0 || head_dim == 0 {
            return;
        }
        let params = AneGdnPackParams {
            t0: t0 as u32,
            h_start: h_start as u32,
            h_count: h_count as u32,
            head_dim: head_dim as u32,
        };
        let gx = (head_dim / 4).div_ceil(32);
        MetalContext::dispatch_3d(
            enc,
            &self.gdn_unpack_chunk16,
            &[(src_y.raw(), 0), (y_out.raw(), 0)],
            &[(2, bytemuck::bytes_of(&params))],
            (gx, 16, h_count),
            (32, 1, 1),
        );
    }

    /// Encode `ane_gdn_pack_state`: transpose & convert FP32 `S[hv, dv, dk]` -> FP16 `S^T[h_loc, dk, dv]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_pack_state(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state_in: &MtlBuffer,
        dst_state: &MtlBuffer,
        h_start: usize,
        h_count: usize,
        head_dim: usize,
    ) {
        if h_count == 0 || head_dim == 0 {
            return;
        }
        let params = AneGdnStateParams {
            h_start: h_start as u32,
            h_count: h_count as u32,
            head_dim: head_dim as u32,
            pad: 0,
        };
        let g = head_dim.div_ceil(16);
        MetalContext::dispatch_3d(
            enc,
            &self.gdn_pack_state,
            &[(state_in.raw(), 0), (dst_state.raw(), 0)],
            &[(2, bytemuck::bytes_of(&params))],
            (g, g, h_count),
            (16, 16, 1),
        );
    }

    /// Encode `ane_gdn_unpack_state`: transpose & convert FP16 `S^T[h_loc, dk, dv]` -> FP32 `S[hv, dv, dk]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_unpack_state(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_state: &MtlBuffer,
        state_out: &MtlBuffer,
        h_start: usize,
        h_count: usize,
        head_dim: usize,
    ) {
        if h_count == 0 || head_dim == 0 {
            return;
        }
        let params = AneGdnStateParams {
            h_start: h_start as u32,
            h_count: h_count as u32,
            head_dim: head_dim as u32,
            pad: 0,
        };
        let g = head_dim.div_ceil(16);
        MetalContext::dispatch_3d(
            enc,
            &self.gdn_unpack_state,
            &[(src_state.raw(), 0), (state_out.raw(), 0)],
            &[(2, bytemuck::bytes_of(&params))],
            (g, g, h_count),
            (16, 16, 1),
        );
    }
}

// =============================================================================
// 7. Unit & Hardware GPU + ANE Parity Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{build_iq_tables_gpu_bytes, dequant_row_f32};
    use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
    use half::f16;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            // Uniform in [-1.0, 1.0)
            let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
    }

    fn quantize_q8_symmetric(weights: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u16>) {
        assert_eq!(cols % 128, 0);
        let n_groups = cols / 128;
        let mut q = vec![127u8; rows * cols];
        let mut scales = vec![0u16; rows * n_groups];
        for r in 0..rows {
            for g in 0..n_groups {
                let base = r * cols + g * 128;
                let max_abs = weights[base..base + 128]
                    .iter()
                    .fold(0.0f32, |a, &v| a.max(v.abs()));
                let sc = if max_abs == 0.0 { 1.0 / 127.0 } else { max_abs / 127.0 };
                let sc_h = f16::from_f32(sc);
                scales[r * n_groups + g] = sc_h.to_bits();
                let sc_eff = sc_h.to_f32();
                for i in 0..128 {
                    let qi = (weights[base + i] / sc_eff).round().clamp(-127.0, 127.0) as i32;
                    q[base + i] = (qi + 127) as u8;
                }
            }
        }
        (q, scales)
    }

    fn make_valid_ggml_block(dtype: GgmlType, rng: &mut Lcg) -> Vec<u8> {
        let bb = dtype.block_bytes();
        let mut blk = vec![0u8; bb];
        for byte in &mut blk {
            *byte = (rng.next_u32() & 0xFF) as u8;
        }
        // Set clean, small finite f16 scales so FP16 dequantized weights stay well within
        // normal FP16 range (no NaN/Inf/overflow from random exponent bits).
        let d_bits = f16::from_f32(0.015625 * (1.0 + (rng.next_u32() % 5) as f32 * 0.25)).to_bits();
        let dmin_bits =
            f16::from_f32(0.0078125 * (1.0 + (rng.next_u32() % 4) as f32 * 0.25)).to_bits();
        match dtype {
            GgmlType::Q4_K | GgmlType::Q5_K => {
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            }
            GgmlType::Q6_K => {
                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::IQ4_XS
            | GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS => {
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::IQ1_M => {
                // d_bits is split across the top 4 bits of sc[0..4] at bytes 48..56.
                let mut sc = [0u16; 4];
                for s in &mut sc {
                    *s = (rng.next_u32() & 0x0FFF) as u16;
                }
                sc[0] |= (d_bits & 0x000F) << 12;
                sc[1] |= (d_bits & 0x00F0) << 8;
                sc[2] |= (d_bits & 0x0F00) << 4;
                sc[3] |= d_bits & 0xF000;
                for (i, s) in sc.iter().enumerate() {
                    blk[48 + 2 * i..50 + 2 * i].copy_from_slice(&s.to_le_bytes());
                }
            }
            other => panic!("Unexpected test dtype {other:?}"),
        }
        blk
    }

    #[test]
    fn ane_env_parsers_handle_flags_and_clamping() {
        for v in ["1", "true", "TRUE", "on", "yes", " Yes "] {
            assert!(parse_ane_prefill_flag(v), "expected true for {v:?}");
        }
        for v in ["0", "false", "off", "no", "", "2"] {
            assert!(!parse_ane_prefill_flag(v), "expected false for {v:?}");
        }
        assert_eq!(parse_ane_split_pct("37", 37), 37);
        assert_eq!(parse_ane_split_pct("5", 37), MIN_ANE_SPLIT_PCT);
        assert_eq!(parse_ane_split_pct("99", 37), MAX_ANE_SPLIT_PCT);
        assert_eq!(parse_ane_split_pct("invalid", 42), 42);
        assert_eq!(parse_ane_split_pct("invalid", 5), MIN_ANE_SPLIT_PCT);
        assert_eq!(parse_ane_split_pct("invalid", 95), MAX_ANE_SPLIT_PCT);
    }

    #[test]
    fn ane_probe_recalibration_guard_detects_busy_mac_drift() {
        // Stable within +/-10% -> reuse saved calibration.
        assert!(!should_recalibrate_ane_probe(10.0, 10.0));
        assert!(!should_recalibrate_ane_probe(10.0, 10.9));
        assert!(!should_recalibrate_ane_probe(10.0, 9.2));
        assert!(!should_recalibrate_ane_probe(10.0, 11.0));

        // >10% slowdown (live Mac is busier than saved baseline) -> recalibrate.
        assert!(should_recalibrate_ane_probe(10.0, 11.1));
        assert!(should_recalibrate_ane_probe(10.0, 15.0));

        // >10% speedup (saved baseline was captured on a busy Mac, now idle) -> recalibrate.
        assert!(should_recalibrate_ane_probe(10.0, 9.0));
        assert!(should_recalibrate_ane_probe(15.0, 10.0));

        // Invalid / non-positive / non-finite measurements always trigger recalibration.
        assert!(should_recalibrate_ane_probe(0.0, 10.0));
        assert!(should_recalibrate_ane_probe(10.0, 0.0));
        assert!(should_recalibrate_ane_probe(-1.0, 10.0));
        assert!(should_recalibrate_ane_probe(f64::NAN, 10.0));
        assert!(should_recalibrate_ane_probe(10.0, f64::INFINITY));
    }

    #[test]
    fn ane_zero_copy_iosurface_and_dynamic_matmul_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");

        let b = 64usize;
        let k_full = 256usize;
        let k_t = 384usize; // includes 128 cols of zero-padding to test boundary handling!
        let n = 128usize;

        let mut rng = Lcg::new(0xA11E_0001);
        let x_bf16: Vec<u16> = (0..b * k_full)
            .map(|_| f32_to_bf16_rne(rng.next_f32() * 0.25))
            .collect();
        let w_f16: Vec<u16> = (0..n * k_t)
            .map(|i| {
                let col = i % k_t;
                if col < k_full {
                    f16::from_f32(rng.next_f32() * 0.25).to_bits()
                } else {
                    // Put non-zero weights in padded K columns to verify X zero-padding!
                    f16::from_f32(1.5).to_bits()
                }
            })
            .collect();

        let x_mtl = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
        let y_mtl = MtlBuffer::alloc(&ctx.device, b * n * 2).unwrap();

        let surf_a = AneSurface::new(&ctx.device, b * k_t * 2).unwrap();
        let surf_b = AneSurface::new(&ctx.device, n * k_t * 2).unwrap();
        let surf_y = AneSurface::new(&ctx.device, b * n * 2).unwrap();

        // Populate weight surface via zero-copy MtlBuffer view.
        surf_b.as_mut_slice::<u16>(n * k_t).copy_from_slice(&w_f16);

        // GPU slices BF16 X -> zero-copy FP16 AneSurface A.
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        bridge.encode_bf16_to_fp16_tile(&enc, &x_mtl, 0, surf_a.mtl_buf(), b, k_full, 0, k_t);
        enc.endEncoding();
        cb.commit();
        ctx.wait_cb(&cb);

        // Verify padded columns in surf_a are exact zero.
        let a_host = surf_a.as_slice::<u16>(b * k_t);
        for row in 0..b {
            for col in k_full..k_t {
                assert_eq!(a_host[row * k_t + col], 0, "expected zero pad at ({row},{col})");
            }
        }

        // Compile & execute dynamic FP16 matmul on ANE, and verify temp dir cleanup on Drop.
        let compile_dir = {
            let prog = AneMatmulProgram::compile(&rt, b, k_t, n).expect("compile ANE matmul");
            let dir = prog.compile_dir.clone();
            let req = AneRequest::new(&rt, &surf_a, &surf_b, &surf_y).expect("create ANE request");
            prog.eval(&req).expect("eval ANE matmul");
            dir
        };
        assert!(
            !compile_dir.exists(),
            "AneMatmulProgram::drop must clean up compile_dir '{}'",
            compile_dir.display()
        );

        // GPU converts ANE FP16 output -> BF16 Y.
        let cb2 = ctx.new_command_buffer();
        let enc2 = MetalContext::new_serial_encoder(&cb2);
        bridge.encode_accum_fp16_to_bf16(
            &enc2,
            surf_y.mtl_buf(),
            &y_mtl,
            0,
            b,
            n,
            0,
            n,
            n,
            false,
        );
        enc2.endEncoding();
        cb2.commit();
        ctx.wait_cb(&cb2);

        // Compare against CPU FP32 reference.
        let y_got = y_mtl.as_slice::<u16>(b * n);
        let mut max_abs_diff = 0.0f32;
        for bi in 0..b {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k_full {
                    let xv = bf16_to_f32(x_bf16[bi * k_full + ki]);
                    let wv = f16::from_bits(w_f16[ni * k_t + ki]).to_f32();
                    acc += xv * wv;
                }
                let got = bf16_to_f32(y_got[bi * n + ni]);
                max_abs_diff = max_abs_diff.max((got - acc).abs());
            }
        }
        assert!(
            max_abs_diff < 5e-3,
            "ANE dynamic matmul parity failed: max_abs_diff={max_abs_diff}"
        );
    }

    #[test]
    fn ane_dequant_q8_and_matmul_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");

        let b = 64usize;
        let m_full = 160usize;
        let k_full = 256usize;
        let row0 = 16usize;
        let n_t = 128usize;
        let k_t = 256usize;

        let mut rng = Lcg::new(0xA11E_0002);
        let x_bf16: Vec<u16> = (0..b * k_full)
            .map(|_| f32_to_bf16_rne(rng.next_f32() * 0.5))
            .collect();
        let w_f32: Vec<f32> = (0..m_full * k_full)
            .map(|_| rng.next_f32() * 0.5)
            .collect();
        let (w_q8, w_scales) = quantize_q8_symmetric(&w_f32, m_full, k_full);

        let x_mtl = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
        let w_u8_mtl = MtlBuffer::from_slice(&ctx.device, &w_q8).unwrap();
        let scales_mtl = MtlBuffer::from_slice(&ctx.device, &w_scales).unwrap();
        let y_mtl = MtlBuffer::alloc(&ctx.device, b * n_t * 2).unwrap();

        let surf_a = AneSurface::new(&ctx.device, b * k_t * 2).unwrap();
        let surf_w = AneSurface::new(&ctx.device, n_t * k_t * 2).unwrap();
        let surf_y = AneSurface::new(&ctx.device, b * n_t * 2).unwrap();

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        bridge.encode_bf16_to_fp16_tile(&enc, &x_mtl, 0, surf_a.mtl_buf(), b, k_full, 0, k_t);
        bridge
            .encode_dequant_q8_tile(
                &enc,
                &w_u8_mtl,
                0,
                &scales_mtl,
                0,
                surf_w.mtl_buf(),
                m_full,
                k_full,
                row0,
                0,
                n_t,
                k_t,
            )
            .unwrap();
        enc.endEncoding();
        cb.commit();
        ctx.wait_cb(&cb);

        let prog = AneMatmulProgram::compile(&rt, b, k_t, n_t).unwrap();
        let req = AneRequest::new(&rt, &surf_a, &surf_w, &surf_y).unwrap();
        prog.eval(&req).unwrap();

        let cb2 = ctx.new_command_buffer();
        let enc2 = MetalContext::new_serial_encoder(&cb2);
        bridge.encode_accum_fp16_to_bf16(
            &enc2,
            surf_y.mtl_buf(),
            &y_mtl,
            0,
            b,
            n_t,
            0,
            n_t,
            n_t,
            false,
        );
        enc2.endEncoding();
        cb2.commit();
        ctx.wait_cb(&cb2);

        let y_got = y_mtl.as_slice::<u16>(b * n_t);
        let n_groups = k_full / 128;
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for bi in 0..b {
            for ni in 0..n_t {
                let src_row = row0 + ni;
                let mut acc = 0.0f32;
                for ki in 0..k_full {
                    let xv = bf16_to_f32(x_bf16[bi * k_full + ki]);
                    let sc = f16::from_bits(w_scales[src_row * n_groups + (ki / 128)]).to_f32();
                    let wv = (w_q8[src_row * k_full + ki] as i32 - 127) as f32 * sc;
                    acc += xv * wv;
                }
                let got = bf16_to_f32(y_got[bi * n_t + ni]);
                let diff = (got - acc) as f64;
                sum_sq_err += diff * diff;
                sum_sq_ref += (acc as f64) * (acc as f64);
            }
        }
        let rel_rmse = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
        assert!(
            rel_rmse < 2e-3,
            "Q8 dequant + ANE matmul parity failed: rel_rmse={rel_rmse}"
        );
    }

    #[test]
    fn ane_dequant_all_ggml_formats_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");
        let iq_tbl_bytes = build_iq_tables_gpu_bytes();
        let iq_tbl_mtl = MtlBuffer::from_slice(&ctx.device, &iq_tbl_bytes).unwrap();

        let all_formats = [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_XS,
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_M,
        ];

        // Non-zero row0 & k0 plus partial-M and partial-K zero-padding!
        let m_full = 37usize;
        let k_full = 512usize;
        let row0 = 5usize;
        let k0 = 256usize;
        let n_t = 48usize; // valid rows: 5..37 (32 rows), zero-padded rows: 32..48
        let k_t = 768usize; // valid cols: 256..512 (256 cols), zero-padded cols: 256..768

        let mut rng = Lcg::new(0xA11E_0003);
        let dst_surf = AneSurface::new(&ctx.device, n_t * k_t * 2).unwrap();

        for dtype in all_formats {
            assert!(AneBridgePipelines::supports_ggml_type(dtype));
            let n_sb = k_full / 256;
            let row_bytes = dtype.row_bytes(k_full);
            let mut raw = Vec::with_capacity(m_full * row_bytes);
            for _ in 0..(m_full * n_sb) {
                raw.extend_from_slice(&make_valid_ggml_block(dtype, &mut rng));
            }
            let w_mtl = MtlBuffer::from_slice(&ctx.device, &raw).unwrap();

            // Pre-fill destination with sentinel 0x3C00 (1.0h) so zero-padding is actively verified.
            dst_surf.as_mut_slice::<u16>(n_t * k_t).fill(0x3C00);

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            bridge
                .encode_dequant_ggml_tile(
                    &enc,
                    dtype,
                    &w_mtl,
                    0,
                    Some(&iq_tbl_mtl),
                    dst_surf.mtl_buf(),
                    m_full,
                    k_full,
                    row0,
                    k0,
                    n_t,
                    k_t,
                )
                .unwrap_or_else(|e| panic!("encode_dequant_ggml_tile({dtype:?}) failed: {e}"));
            enc.endEncoding();
            cb.commit();
            ctx.wait_cb(&cb);

            let got_f16 = dst_surf.as_slice::<u16>(n_t * k_t);
            let mut ref_row = vec![0.0f32; k_full];
            let mut max_abs_diff = 0.0f32;

            for r in 0..n_t {
                let src_row = row0 + r;
                if src_row < m_full {
                    let row_slice = &raw[src_row * row_bytes..(src_row + 1) * row_bytes];
                    dequant_row_f32(dtype, row_slice, &mut ref_row).unwrap();
                    for c in 0..k_t {
                        let got = f16::from_bits(got_f16[r * k_t + c]).to_f32();
                        let src_col = k0 + c;
                        if src_col < k_full {
                            let expected = f16::from_f32(ref_row[src_col]).to_f32();
                            max_abs_diff = max_abs_diff.max((got - expected).abs());
                        } else {
                            assert_eq!(
                                got_f16[r * k_t + c], 0,
                                "{dtype:?} failed K zero-pad at r={r} c={c}"
                            );
                        }
                    }
                } else {
                    for c in 0..k_t {
                        assert_eq!(
                            got_f16[r * k_t + c], 0,
                            "{dtype:?} failed M zero-pad at r={r} c={c}"
                        );
                    }
                }
            }

            assert!(
                max_abs_diff < 1e-2,
                "GGML tile dequant parity failed for {dtype:?}: max_abs_diff={max_abs_diff}"
            );
        }
    }

    #[test]
    fn ane_concurrent_gpu_hybrid_smoke() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");

        // 4 K-tiles x 2 N-tiles = 8 ANE tiles executed concurrently with Metal GPU work!
        let b = 64usize;
        let k_full = 1024usize;
        let k_t = 256usize;
        let n_k = 4usize;
        let n_t = 128usize;
        let n_n = 2usize;
        let n_full = 384usize; // ANE computes rows 0..256, Metal GPU runs concurrently on its own work!
        let n_tiles = n_n * n_k;

        let mut rng = Lcg::new(0xA11E_0004);
        let x_bf16: Vec<u16> = (0..b * k_full)
            .map(|_| f32_to_bf16_rne(rng.next_f32() * 0.25))
            .collect();
        let w_f32: Vec<f32> = (0..n_full * k_full)
            .map(|_| rng.next_f32() * 0.25)
            .collect();
        let (w_q8, w_scales) = quantize_q8_symmetric(&w_f32, n_full, k_full);

        let x_mtl = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
        let w_u8_mtl = MtlBuffer::from_slice(&ctx.device, &w_q8).unwrap();
        let scales_mtl = MtlBuffer::from_slice(&ctx.device, &w_scales).unwrap();
        let y_ane_4tile = MtlBuffer::alloc(&ctx.device, b * n_full * 2).unwrap();
        let y_ane_f32_path = MtlBuffer::alloc(&ctx.device, b * n_full * 2).unwrap();
        let f32_stage = MtlBuffer::alloc(&ctx.device, b * n_t * 4).unwrap();
        let gpu_side_buf = MtlBuffer::alloc(&ctx.device, n_t * k_t * 2).unwrap();

        let mut pool = AneTilePool::new(rt);
        pool.prepare(&ctx.device, b, k_t, n_t, n_k, n_tiles)
            .expect("AneTilePool::prepare");
        assert_eq!(pool.cached_program_count(), 1);
        assert!(pool.scratch_bytes() > 0);

        // Stage 1: Metal GPU slices X[0..n_k] and dequantizes all 8 weight tiles into IOSurfaces.
        let cb_prep = ctx.new_command_buffer();
        let enc_prep = MetalContext::new_concurrent_encoder(&cb_prep);
        for ki in 0..n_k {
            bridge.encode_bf16_to_fp16_tile(
                &enc_prep,
                &x_mtl,
                0,
                pool.x_surfs()[ki].mtl_buf(),
                b,
                k_full,
                ki * k_t,
                k_t,
            );
        }
        for ni in 0..n_n {
            for ki in 0..n_k {
                let t = ni * n_k + ki;
                bridge
                    .encode_dequant_q8_tile(
                        &enc_prep,
                        &w_u8_mtl,
                        0,
                        &scales_mtl,
                        0,
                        pool.w_surfs()[t].mtl_buf(),
                        n_full,
                        k_full,
                        ni * n_t,
                        ki * k_t,
                        n_t,
                        k_t,
                    )
                    .unwrap();
            }
        }
        enc_prep.endEncoding();
        cb_prep.commit();
        ctx.wait_cb(&cb_prep);

        // Stage 2: Concurrent ANE eval on worker thread || Metal GPU work on main thread!
        std::thread::scope(|s| {
            let ane_handle = s.spawn(|| pool.eval_tiles(n_tiles));

            // Main thread submits concurrent Metal GPU work while ANE is running.
            let cb_gpu = ctx.new_command_buffer();
            let enc_gpu = MetalContext::new_serial_encoder(&cb_gpu);
            bridge
                .encode_dequant_q8_tile(
                    &enc_gpu,
                    &w_u8_mtl,
                    0,
                    &scales_mtl,
                    0,
                    &gpu_side_buf,
                    n_full,
                    k_full,
                    256,
                    0,
                    n_t,
                    k_t,
                )
                .unwrap();
            enc_gpu.endEncoding();
            cb_gpu.commit();
            ctx.wait_cb(&cb_gpu);

            ane_handle
                .join()
                .expect("ANE worker thread panicked")
                .expect("ANE eval_tiles failed");
        });

        // Stage 3: Pure-FP32 K-reduction via BOTH 4-tile direct kernel and f32-staging kernel.
        let cb_acc = ctx.new_command_buffer();
        let enc_acc = MetalContext::new_serial_encoder(&cb_acc);
        for ni in 0..n_n {
            let base = ni * n_k;
            bridge.encode_accum_fp16_4tile_to_bf16(
                &enc_acc,
                [
                    pool.y_surfs()[base].mtl_buf(),
                    pool.y_surfs()[base + 1].mtl_buf(),
                    pool.y_surfs()[base + 2].mtl_buf(),
                    pool.y_surfs()[base + 3].mtl_buf(),
                ],
                &y_ane_4tile,
                0,
                b,
                n_full,
                ni * n_t,
                n_t,
                n_t,
                false,
            );

            for ki in 0..n_k {
                bridge.encode_accum_fp16_to_f32(
                    &enc_acc,
                    pool.y_surfs()[base + ki].mtl_buf(),
                    &f32_stage,
                    0,
                    b,
                    n_t,
                    0,
                    n_t,
                    n_t,
                    ki > 0,
                );
            }
            bridge.encode_f32_to_bf16_tile(
                &enc_acc,
                &f32_stage,
                &y_ane_f32_path,
                0,
                b,
                n_full,
                ni * n_t,
                n_t,
                n_t,
                false,
            );
        }
        enc_acc.endEncoding();
        cb_acc.commit();
        ctx.wait_cb(&cb_acc);

        // Verify both reduction paths match CPU FP32 reference!
        let got_4tile = y_ane_4tile.as_slice::<u16>(b * n_full);
        let got_f32 = y_ane_f32_path.as_slice::<u16>(b * n_full);
        let n_groups = k_full / 128;
        let mut max_abs_4tile = 0.0f32;
        let mut max_abs_f32 = 0.0f32;
        for bi in 0..b {
            for ni in 0..(n_n * n_t) {
                let mut acc = 0.0f32;
                for ki in 0..k_full {
                    let xv = bf16_to_f32(x_bf16[bi * k_full + ki]);
                    let sc = f16::from_bits(w_scales[ni * n_groups + (ki / 128)]).to_f32();
                    let wv = (w_q8[ni * k_full + ki] as i32 - 127) as f32 * sc;
                    acc += xv * wv;
                }
                let v4 = bf16_to_f32(got_4tile[bi * n_full + ni]);
                let vf = bf16_to_f32(got_f32[bi * n_full + ni]);
                max_abs_4tile = max_abs_4tile.max((v4 - acc).abs());
                max_abs_f32 = max_abs_f32.max((vf - acc).abs());
            }
        }
        assert!(
            max_abs_4tile < 1e-2,
            "4-tile FP32 reduction parity failed: max_abs={max_abs_4tile}"
        );
        assert!(
            max_abs_f32 < 1e-2,
            "f32-stage reduction parity failed: max_abs={max_abs_f32}"
        );

        // Verify 2-tile and 6-tile accumulators produce exact FP32 sums.
        let y2_out = MtlBuffer::alloc(&ctx.device, b * n_t * 2).unwrap();
        let y6_out = MtlBuffer::alloc(&ctx.device, b * n_t * 2).unwrap();
        let cb_multi = ctx.new_command_buffer();
        let enc_multi = MetalContext::new_serial_encoder(&cb_multi);
        bridge.encode_accum_fp16_2tile_to_bf16(
            &enc_multi,
            pool.y_surfs()[0].mtl_buf(),
            pool.y_surfs()[1].mtl_buf(),
            &y2_out,
            0,
            b,
            n_t,
            0,
            n_t,
            n_t,
            false,
        );
        bridge.encode_accum_fp16_6tile_to_bf16(
            &enc_multi,
            [
                pool.y_surfs()[0].mtl_buf(),
                pool.y_surfs()[1].mtl_buf(),
                pool.y_surfs()[2].mtl_buf(),
                pool.y_surfs()[3].mtl_buf(),
                pool.y_surfs()[4].mtl_buf(),
                pool.y_surfs()[5].mtl_buf(),
            ],
            &y6_out,
            0,
            b,
            n_t,
            0,
            n_t,
            n_t,
            false,
        );
        enc_multi.endEncoding();
        cb_multi.commit();
        ctx.wait_cb(&cb_multi);

        let s_host: Vec<&[u16]> = (0..6)
            .map(|i| pool.y_surfs()[i].as_slice::<u16>(b * n_t))
            .collect();
        let y2_got = y2_out.as_slice::<u16>(b * n_t);
        let y6_got = y6_out.as_slice::<u16>(b * n_t);
        for idx in 0..(b * n_t) {
            let ref2 = f16::from_bits(s_host[0][idx]).to_f32()
                + f16::from_bits(s_host[1][idx]).to_f32();
            let ref6 = (0..6)
                .map(|i| f16::from_bits(s_host[i][idx]).to_f32())
                .sum::<f32>();
            assert!(
                (bf16_to_f32(y2_got[idx]) - ref2).abs() <= ref2.abs() * 0.01 + 1e-3,
                "2-tile sum mismatch at {idx}"
            );
            assert!(
                (bf16_to_f32(y6_got[idx]) - ref6).abs() <= ref6.abs() * 0.01 + 1e-3,
                "6-tile sum mismatch at {idx}"
            );
        }

        // Verify release_scratch frees IOSurfaces while keeping compiled ANE program cached!
        pool.release_scratch();
        assert_eq!(pool.scratch_bytes(), 0);
        assert_eq!(pool.active_n_tiles(), 0);
        assert_eq!(pool.cached_program_count(), 1);

        // Re-prepare with cached program (should be instant and work cleanly).
        pool.prepare(&ctx.device, b, k_t, n_t, 1, 1).unwrap();
        assert_eq!(pool.cached_program_count(), 1);
        pool.eval_tiles(1).unwrap();

        // Also verify Glimmer-sized K_t = 1792 (7 x 256) compiles and evaluates cleanly on ANE.
        pool.prepare(&ctx.device, 64, 1792, 256, 1, 1).unwrap();
        assert_eq!(pool.cached_program_count(), 2);
        pool.eval_tiles(1).unwrap();
        pool.release_scratch();
        assert_eq!(pool.scratch_bytes(), 0);
    }

    #[test]
    fn ane_seqlock_page_alignment_and_concurrent_read_write_consistency() {
        assert_eq!(std::mem::align_of::<AneSeqlockPage>(), 4096);
        assert_eq!(std::mem::size_of::<AneSeqlockPage>(), 4096);

        let page = Arc::new(AneSeqlockPage::new());
        const TOTAL_UPDATES: u64 = 10_000;
        const N_READERS: usize = 4;

        let torn_count = Arc::new(AtomicU64::new(0));
        let snapshots_checked = Arc::new(AtomicU64::new(0));

        std::thread::scope(|s| {
            let mut reader_handles = Vec::with_capacity(N_READERS);
            for _ in 0..N_READERS {
                let p = Arc::clone(&page);
                let torn = Arc::clone(&torn_count);
                let checked = Arc::clone(&snapshots_checked);
                reader_handles.push(s.spawn(move || {
                    let mut prev_frame = 0u64;
                    loop {
                        let snap = p.read_snapshot();
                        checked.fetch_add(1, Ordering::Relaxed);
                        if (snap.seq & 1) != 0 {
                            torn.fetch_add(1, Ordering::Relaxed);
                        }
                        let f = snap.frames_published;
                        if f < prev_frame {
                            torn.fetch_add(1, Ordering::Relaxed);
                        }
                        prev_frame = f;
                        if f > 0 {
                            // Writer encodes deterministic per-frame invariants across all fields:
                            //   seq == 2 * f
                            //   active_surface_slot == (f & 1)
                            //   tiles_completed == (f % 64) + 1
                            //   eval_us == f * 10 + 7
                            //   error_code == (f % 3)
                            let expected_slot = (f & 1) as u32;
                            let expected_tiles = ((f % 64) + 1) as u32;
                            let expected_eval_us = f * 10 + 7;
                            let expected_err = (f % 3) as u32;
                            if snap.seq != f * 2
                                || snap.active_surface_slot != expected_slot
                                || snap.tiles_completed != expected_tiles
                                || snap.eval_us != expected_eval_us
                                || snap.error_code != expected_err
                                || snap.publish_timestamp_ns == 0
                            {
                                torn.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if f >= TOTAL_UPDATES {
                            break;
                        }
                    }
                }));
            }

            // Single writer publishing 10,000 updates.
            for f in 1..=TOTAL_UPDATES {
                let published = page.publish_frame(
                    (f & 1) as u32,
                    ((f % 64) + 1) as u32,
                    f * 10 + 7,
                    (f % 3) as u32,
                );
                assert_eq!(published, f);
            }

            for h in reader_handles {
                h.join().expect("reader thread panicked");
            }
        });

        assert_eq!(
            torn_count.load(Ordering::Relaxed),
            0,
            "seqlock produced torn snapshots!"
        );
        assert!(snapshots_checked.load(Ordering::Relaxed) >= N_READERS as u64);
        let final_snap = page.wait_for_frame(TOTAL_UPDATES);
        assert_eq!(final_snap.frames_published, TOTAL_UPDATES);
        assert_eq!(final_snap.seq, TOTAL_UPDATES * 2);
    }

    #[test]
    fn ane_double_buf_pool_ping_pong_parity_on_live_ane() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };

        let b = 64usize;
        let k = 256usize;
        let n = 128usize;
        let mut rng = Lcg::new(0x5E01_0C42);

        let mut db_pool = AneDoubleBufPool::new(rt);
        let mut prev_frame = 0u64;

        for iter in 0..6usize {
            let x_f16: Vec<u16> = (0..b * k)
                .map(|_| f16::from_f32(rng.next_f32() * 0.25).to_bits())
                .collect();
            let w_f16: Vec<u16> = (0..n * k)
                .map(|_| f16::from_f32(rng.next_f32() * 0.25).to_bits())
                .collect();

            let (slot, pool_ref) = db_pool
                .prepare_next_slot(&ctx.device, b, k, n, 1, 1)
                .expect("prepare_next_slot");
            assert_eq!(slot, iter & 1, "slots must ping-pong 0, 1, 0, 1...");
            pool_ref.x_surfs()[0]
                .as_mut_slice::<u16>(b * k)
                .copy_from_slice(&x_f16);
            pool_ref.w_surfs()[0]
                .as_mut_slice::<u16>(n * k)
                .copy_from_slice(&w_f16);

            let frame = db_pool.submit_eval_async(slot, 1);
            assert_eq!(frame, (iter + 1) as u64);
            let snap = db_pool.wait_eval(frame).expect("wait_eval");
            assert_eq!(snap.error_code, 0);
            assert_eq!(snap.active_surface_slot, slot as u32);
            assert_eq!(snap.tiles_completed, 1);
            assert!(snap.frames_published > prev_frame);
            assert!(snap.eval_us > 0, "expected non-zero eval_us on live ANE");
            assert_eq!(db_pool.active_slot(), slot);
            prev_frame = snap.frames_published;

            let y_got = db_pool.slot(slot).y_surfs()[0].as_slice::<u16>(b * n);
            let mut max_abs = 0.0f32;
            for bi in 0..b {
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        let xv = f16::from_bits(x_f16[bi * k + ki]).to_f32();
                        let wv = f16::from_bits(w_f16[ni * k + ki]).to_f32();
                        acc += xv * wv;
                    }
                    let got = f16::from_bits(y_got[bi * n + ni]).to_f32();
                    max_abs = max_abs.max((got - acc).abs());
                }
            }
            assert!(
                max_abs < 5e-3,
                "AneDoubleBufPool ping-pong parity failed on iter {iter} (slot {slot}): max_abs={max_abs}"
            );
        }

        db_pool.reclaim();
        assert_eq!(db_pool.scratch_bytes(), 0);
    }

    #[test]
    fn ane_gdn_chunk16_euler_product_parity_and_timing() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let Ok(rt) = AneRuntime::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");

        let heads = 32usize;
        let head_dim = 128usize;
        let t_len = 64usize; // 4 chunks of 16 tokens
        let n_chunks = t_len / 16;

        let t_compile0 = Instant::now();
        let mut gdn_prog = AneGdnChunk16Program::compile(&rt, heads, head_dim)
            .expect("compile AneGdnChunk16Program on live ANE");
        let compile_ms = t_compile0.elapsed().as_secs_f64() * 1000.0;

        let mut rng = Lcg::new(0x6D17_C116);
        let q_scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut q_bf16 = vec![0u16; t_len * 16 * head_dim];
        let mut k_bf16 = vec![0u16; t_len * 16 * head_dim];
        for t in 0..t_len {
            for hk in 0..16 {
                let base = (t * 16 + hk) * head_dim;
                let mut qv = [0.0f32; 128];
                let mut kv = [0.0f32; 128];
                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for d in 0..head_dim {
                    qv[d] = rng.next_f32();
                    kv[d] = rng.next_f32();
                    q_sq += qv[d] * qv[d];
                    k_sq += kv[d] * kv[d];
                }
                let q_inv = q_scale / (q_sq + 1e-6).sqrt();
                let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
                for d in 0..head_dim {
                    q_bf16[base + d] = f32_to_bf16_rne(qv[d] * q_inv);
                    k_bf16[base + d] = f32_to_bf16_rne(kv[d] * k_inv);
                }
            }
        }
        let v_bf16: Vec<u16> = (0..t_len * heads * head_dim)
            .map(|_| f32_to_bf16_rne(rng.next_f32() * 0.5))
            .collect();
        let g_f32: Vec<f32> = (0..t_len * heads)
            .map(|_| 0.55 + 0.43 * (rng.next_f32() * 0.5 + 0.5))
            .collect();
        let beta_f32: Vec<f32> = (0..t_len * heads)
            .map(|_| 0.05 + 0.85 * (rng.next_f32() * 0.5 + 0.5))
            .collect();
        let state_init: Vec<f32> = (0..heads * head_dim * head_dim)
            .map(|_| rng.next_f32() * 0.25)
            .collect();

        // Exact FP32 CPU reference matching `gdn_recurrence_prefill_4lane`:
        //   mem = S @ k_t
        //   delta = (v_t - g_t * mem) * beta_t
        //   S = g_t * S + outer(delta, k_t)
        //   y_t = S @ q_t
        let mut s_ref = state_init.clone();
        let mut y_ref = vec![0.0f32; t_len * heads * head_dim];
        for hv in 0..heads {
            let hk = hv >> 1;
            let s_base = hv * head_dim * head_dim;
            for t in 0..t_len {
                let qk_base = (t * 16 + hk) * head_dim;
                let vy_base = (t * heads + hv) * head_dim;
                let gt = g_f32[t * heads + hv];
                let bt = beta_f32[t * heads + hv];
                let mut q_vec = [0.0f32; 128];
                let mut k_vec = [0.0f32; 128];
                for d in 0..head_dim {
                    q_vec[d] = bf16_to_f32(q_bf16[qk_base + d]);
                    k_vec[d] = bf16_to_f32(k_bf16[qk_base + d]);
                }
                for dv in 0..head_dim {
                    let row = s_base + dv * head_dim;
                    let mut mem = 0.0f32;
                    for dk in 0..head_dim {
                        mem += s_ref[row + dk] * k_vec[dk];
                    }
                    let vt = bf16_to_f32(v_bf16[vy_base + dv]);
                    let delta = (vt - gt * mem) * bt;
                    let mut yt = 0.0f32;
                    for dk in 0..head_dim {
                        let s_new = s_ref[row + dk] * gt + delta * k_vec[dk];
                        s_ref[row + dk] = s_new;
                        yt += s_new * q_vec[dk];
                    }
                    y_ref[vy_base + dv] = yt;
                }
            }
        }

        // Run through Metal pack -> ANE ping-pong chunks -> Metal unpack!
        let q_mtl = MtlBuffer::from_slice(&ctx.device, &q_bf16).unwrap();
        let k_mtl = MtlBuffer::from_slice(&ctx.device, &k_bf16).unwrap();
        let v_mtl = MtlBuffer::from_slice(&ctx.device, &v_bf16).unwrap();
        let g_mtl = MtlBuffer::from_slice(&ctx.device, &g_f32).unwrap();
        let b_mtl = MtlBuffer::from_slice(&ctx.device, &beta_f32).unwrap();
        let s_mtl = MtlBuffer::from_slice(&ctx.device, &state_init).unwrap();
        let y_mtl = MtlBuffer::alloc(&ctx.device, t_len * heads * head_dim * 2).unwrap();

        gdn_prog
            .prepare_chunks(&ctx.device, n_chunks)
            .expect("prepare_chunks");

        let cb_pack = ctx.new_command_buffer();
        let enc_pack = MetalContext::new_concurrent_encoder(&cb_pack);
        bridge.encode_gdn_pack_state(
            &enc_pack,
            &s_mtl,
            gdn_prog.state_a().unwrap().mtl_buf(),
            0,
            heads,
            head_dim,
        );
        for c in 0..n_chunks {
            bridge.encode_gdn_pack_chunk16(
                &enc_pack,
                &q_mtl,
                &k_mtl,
                0,
                &v_mtl,
                0,
                &g_mtl,
                0,
                &b_mtl,
                0,
                gdn_prog.q_surfs()[c].mtl_buf(),
                gdn_prog.k_surfs()[c].mtl_buf(),
                gdn_prog.v_surfs()[c].mtl_buf(),
                gdn_prog.gb_surfs()[c].mtl_buf(),
                c * 16,
                0,
                heads,
                head_dim,
            );
        }
        enc_pack.endEncoding();
        cb_pack.commit();
        ctx.wait_cb(&cb_pack);

        // Warmup + timed ANE execution across all 4 chunks.
        let final_state_surf = gdn_prog.eval_chunks(n_chunks).expect("eval_chunks");
        let cb_unpack = ctx.new_command_buffer();
        let enc_unpack = MetalContext::new_concurrent_encoder(&cb_unpack);
        bridge.encode_gdn_unpack_state(
            &enc_unpack,
            final_state_surf.mtl_buf(),
            &s_mtl,
            0,
            heads,
            head_dim,
        );
        for c in 0..n_chunks {
            bridge.encode_gdn_unpack_chunk16(
                &enc_unpack,
                gdn_prog.y_surfs()[c].mtl_buf(),
                &y_mtl,
                c * 16,
                0,
                heads,
                head_dim,
            );
        }
        enc_unpack.endEncoding();
        cb_unpack.commit();
        ctx.wait_cb(&cb_unpack);

        // Microbenchmark steady-state per-chunk & 512-token (32-chunk) ANE latency.
        const BENCH_ITERS: usize = 8;
        let t_eval0 = Instant::now();
        for _ in 0..BENCH_ITERS {
            let _ = gdn_prog.eval_chunks(n_chunks).unwrap();
        }
        let per_chunk_ms =
            t_eval0.elapsed().as_secs_f64() * 1000.0 / (BENCH_ITERS * n_chunks) as f64;
        let est_512_ms = per_chunk_ms * 32.0;

        let cosine_and_rel_l2 = |got: &[f32], expected: &[f32]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut norm_g = 0.0f64;
            let mut norm_e = 0.0f64;
            let mut err_sq = 0.0f64;
            for (&g, &e) in got.iter().zip(expected.iter()) {
                assert!(g.is_finite(), "NaN/Inf in ANE GDN output!");
                let gf = g as f64;
                let ef = e as f64;
                dot += gf * ef;
                norm_g += gf * gf;
                norm_e += ef * ef;
                let d = gf - ef;
                err_sq += d * d;
            }
            let cos = dot / (norm_g.sqrt() * norm_e.sqrt()).max(1e-12);
            let rel_l2 = (err_sq / norm_e.max(1e-12)).sqrt();
            (cos, rel_l2)
        };

        let y_got_f32: Vec<f32> = y_mtl
            .as_slice::<u16>(t_len * heads * head_dim)
            .iter()
            .map(|&b| bf16_to_f32(b))
            .collect();
        let s_got_f32 = s_mtl.as_slice::<f32>(heads * head_dim * head_dim);

        let (y_cos, y_rel_l2) = cosine_and_rel_l2(&y_got_f32, &y_ref);
        let (s_cos, s_rel_l2) = cosine_and_rel_l2(s_got_f32, &s_ref);

        eprintln!(
            "[ANE GDN chunk16] H={heads} D={head_dim} T={t_len} ({n_chunks} chunks) | \
             compile={compile_ms:.1} ms | per_chunk={per_chunk_ms:.3} ms | est_512tok={est_512_ms:.2} ms | \
             y: cos={y_cos:.6} rel_l2={y_rel_l2:.5} | state: cos={s_cos:.6} rel_l2={s_rel_l2:.5}"
        );

        assert!(
            y_cos > 0.998 && y_rel_l2 < 1.5e-2,
            "ANE GDN y_out parity failed: cos={y_cos:.6} rel_l2={y_rel_l2:.5}"
        );
        assert!(
            s_cos > 0.998 && s_rel_l2 < 1.5e-2,
            "ANE GDN state_out parity failed: cos={s_cos:.6} rel_l2={s_rel_l2:.5}"
        );

        gdn_prog.release_scratch();
        assert_eq!(gdn_prog.scratch_bytes(), 0);
    }

    #[test]
    fn ane_min_rows_floor_and_split_gating() {
        // Default floor is 128, clamped >= 16
        assert_eq!(DEFAULT_ANE_MIN_ROWS, 128);
        assert_eq!(MIN_ANE_MIN_ROWS_CLAMP, 16);
        assert_eq!(parse_ane_min_rows("128", DEFAULT_ANE_MIN_ROWS), 128);
        assert_eq!(parse_ane_min_rows("256", DEFAULT_ANE_MIN_ROWS), 256);
        assert_eq!(parse_ane_min_rows("0", DEFAULT_ANE_MIN_ROWS), 16);
        assert_eq!(parse_ane_min_rows("8", DEFAULT_ANE_MIN_ROWS), 16);
        assert_eq!(parse_ane_min_rows("15", DEFAULT_ANE_MIN_ROWS), 16);
        assert_eq!(parse_ane_min_rows("16", DEFAULT_ANE_MIN_ROWS), 16);
        assert_eq!(parse_ane_min_rows("not_a_num", 128), 128);
        assert_eq!(parse_ane_min_rows("not_a_num", 4), 16);

        // Short prompts (T < 128) stay 100% on GPU; T >= 128 enables ANE
        assert!(!should_use_ane_for_rows(0, DEFAULT_ANE_MIN_ROWS));
        assert!(!should_use_ane_for_rows(32, DEFAULT_ANE_MIN_ROWS));
        assert!(!should_use_ane_for_rows(127, DEFAULT_ANE_MIN_ROWS));
        assert!(should_use_ane_for_rows(128, DEFAULT_ANE_MIN_ROWS));
        assert!(should_use_ane_for_rows(512, DEFAULT_ANE_MIN_ROWS));
        // Even if caller passes min_rows < 16, hard clamp enforces >= 16
        assert!(!should_use_ane_for_rows(15, 1));
        assert!(should_use_ane_for_rows(16, 1));

        // compute_ane_row_split respects min-row floor and sweepable PEWTER_ANE_SPLIT_PCT (10..=75)
        assert_eq!(compute_ane_row_split(64, 37, 128, 32), 0);
        assert_eq!(compute_ane_row_split(127, 50, 128, 32), 0);
        assert_eq!(compute_ane_row_split(512, 37, 128, 32), 160); // floor(512*37/100 / 32)*32 = 160
        assert_eq!(compute_ane_row_split(512, 50, 128, 32), 256);
        assert_eq!(compute_ane_row_split(512, 5, 128, 16), 48); // clamped to MIN_ANE_SPLIT_PCT=10 -> 51 -> 48
        assert_eq!(compute_ane_row_split(512, 95, 128, 32), 384); // clamped to MAX_ANE_SPLIT_PCT=75 -> 384
    }

    #[test]
    fn ane_watchdog_config_and_shared_event_reraise() {
        // Env parser: default 10 ms, 0/off/false/no disables
        assert_eq!(DEFAULT_ANE_WATCHDOG_MS, 10);
        assert_eq!(parse_ane_watchdog_ms("10", DEFAULT_ANE_WATCHDOG_MS), 10);
        assert_eq!(parse_ane_watchdog_ms("25", DEFAULT_ANE_WATCHDOG_MS), 25);
        assert_eq!(parse_ane_watchdog_ms("0", DEFAULT_ANE_WATCHDOG_MS), 0);
        assert_eq!(parse_ane_watchdog_ms("off", DEFAULT_ANE_WATCHDOG_MS), 0);
        assert_eq!(parse_ane_watchdog_ms("false", DEFAULT_ANE_WATCHDOG_MS), 0);
        assert_eq!(parse_ane_watchdog_ms("no", DEFAULT_ANE_WATCHDOG_MS), 0);
        assert_eq!(parse_ane_watchdog_ms("invalid", DEFAULT_ANE_WATCHDOG_MS), 10);

        let Ok(ctx) = MetalContext::new() else {
            return;
        };

        // 1. Enabled watchdog (5 ms slice for fast deterministic unit test)
        let wd = Arc::new(AneSharedEventWatchdog::with_interval_ms(&ctx.device, 5).unwrap());
        assert!(wd.is_enabled());
        assert_eq!(wd.watchdog_ms(), 5);
        assert_eq!(wd.signaled_value(), 0);

        // Pre-signaled value returns immediately with 0 ticks
        wd.signal(1);
        assert_eq!(wd.signaled_value(), 1);
        assert!(wd.wait_until(1, Duration::from_millis(50)));
        assert_eq!(wd.stats().ticks, 0);

        // Asynchronous signal arrives after ~25 ms -> watchdog wakes cleanly without busy-spinning
        let wd_sig = Arc::clone(&wd);
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            wd_sig.signal(2);
        });
        assert!(wd.wait_until(2, Duration::from_millis(500)));
        h.join().unwrap();
        let st = wd.stats();
        assert!(
            st.ticks >= 1 && st.reraises >= 1,
            "expected >=1 watchdog tick & re-raise while waiting, got {st:?}"
        );

        // Scoped periodic re-raise wrapper runs closure and performs periodic re-raises while active
        let prev_reraises = wd.stats().reraises;
        let out = wd.run_with_periodic_reraise(|| {
            std::thread::sleep(Duration::from_millis(25));
            42usize
        });
        assert_eq!(out, 42);
        assert!(
            wd.stats().reraises > prev_reraises,
            "expected periodic re-raise during run_with_periodic_reraise"
        );

        // 2. Disabled watchdog (0 ms) performs zero ticks/re-raises
        let wd_off = AneSharedEventWatchdog::with_interval_ms(&ctx.device, 0).unwrap();
        assert!(!wd_off.is_enabled());
        assert_eq!(wd_off.watchdog_ms(), 0);
        let out_off = wd_off.run_with_periodic_reraise(|| 7usize);
        assert_eq!(out_off, 7);
        assert!(!wd_off.wait_until(99, Duration::from_millis(5)));
        assert_eq!(wd_off.stats().ticks, 0);
        assert_eq!(wd_off.stats().reraises, 0);
    }

    #[test]
    fn ane_bridge_vec16b_aligned_and_odd_tail_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let bridge = AneBridgePipelines::compile(&mut ctx).expect("compile ane_bridge.metal");
        let mut rng = Lcg::new(0x16B0_C0DE);

        // Test BOTH 16-byte aligned dimensions (hitting uint4 fast path) AND odd/unaligned
        // dimensions (hitting scalar tail + partial boundary paths) for 0-ULP bit-exactness!
        let cases: &[(usize, usize, usize, usize, usize, usize, usize, usize)] = &[
            // (B, K_full, k0, K_t, N_full, n0, N_t, valid_n)
            (16, 256, 0, 320, 256, 0, 256, 256),  // 16B aligned + K zero-pad
            (16, 256, 64, 128, 384, 64, 128, 128), // 16B aligned with non-zero k0/n0
            (13, 131, 5, 139, 141, 3, 135, 131),  // completely odd dims & offsets!
            (7, 133, 3, 160, 144, 0, 128, 123),   // aligned K_t/N_t with odd K_full/valid_n tail!
        ];

        for &(b, k_full, k0, k_t, n_full, n0, n_t, valid_n) in cases {
            // --- 1. ane_bf16_to_fp16_tile (including clamp to +/-65504 and K zero-padding) ---
            let mut x_bf16: Vec<u16> = (0..b * k_full)
                .map(|_| f32_to_bf16_rne(rng.next_f32() * 120.0))
                .collect();
            // Inject extreme BF16 values (> 65504 and < -65504) to verify exact clamping!
            x_bf16[0] = f32_to_bf16_rne(100_000.0);
            if x_bf16.len() > 1 {
                x_bf16[1] = f32_to_bf16_rne(-100_000.0);
            }
            let x_mtl = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
            let dst_fp16 = MtlBuffer::alloc(&ctx.device, b * k_t * 2).unwrap();
            dst_fp16.as_mut_slice::<u16>(b * k_t).fill(0x3C00); // sentinel 1.0h

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            bridge.encode_bf16_to_fp16_tile(&enc, &x_mtl, 0, &dst_fp16, b, k_full, k0, k_t);
            enc.endEncoding();
            cb.commit();
            ctx.wait_cb(&cb);

            let got_fp16 = dst_fp16.as_slice::<u16>(b * k_t);
            for row in 0..b {
                for col in 0..k_t {
                    let sc = k0 + col;
                    let expected = if sc < k_full {
                        let v = bf16_to_f32(x_bf16[row * k_full + sc]).clamp(-65504.0, 65504.0);
                        f16::from_f32(v).to_bits()
                    } else {
                        0u16
                    };
                    assert_eq!(
                        got_fp16[row * k_t + col], expected,
                        "ane_bf16_to_fp16_tile 0-ULP mismatch at case ({b},{k_full},{k0},{k_t}) row={row} col={col}"
                    );
                }
            }

            // --- 2. ane_dequant_bf16_tile_to_fp16 (rows/cols with M and K zero-padding) ---
            let m_full = b.saturating_sub(2).max(1);
            let w_dst_fp16 = MtlBuffer::alloc(&ctx.device, b * k_t * 2).unwrap();
            w_dst_fp16.as_mut_slice::<u16>(b * k_t).fill(0x3C00);
            let cb_w = ctx.new_command_buffer();
            let enc_w = MetalContext::new_serial_encoder(&cb_w);
            bridge
                .encode_dequant_ggml_tile(
                    &enc_w,
                    GgmlType::BF16,
                    &x_mtl,
                    0,
                    None,
                    &w_dst_fp16,
                    m_full,
                    k_full,
                    0,
                    k0,
                    b,
                    k_t,
                )
                .unwrap();
            enc_w.endEncoding();
            cb_w.commit();
            ctx.wait_cb(&cb_w);

            let got_w = w_dst_fp16.as_slice::<u16>(b * k_t);
            for row in 0..b {
                for col in 0..k_t {
                    let sc = k0 + col;
                    let expected = if row < m_full && sc < k_full {
                        let v = bf16_to_f32(x_bf16[row * k_full + sc]).clamp(-65504.0, 65504.0);
                        f16::from_f32(v).to_bits()
                    } else {
                        0u16
                    };
                    assert_eq!(
                        got_w[row * k_t + col], expected,
                        "ane_dequant_bf16_tile_to_fp16 0-ULP mismatch at row={row} col={col}"
                    );
                }
            }

            // --- 3. ane_accum_fp16_{1,2,4,6}tile_to_bf16, ane_accum_fp16_to_f32, ane_f32_to_bf16_tile ---
            // Use exact dyadic FP16 multiples of 1/16 in [-4.0, +4.0] so multi-tile FP32 sums are
            // strictly associative even under `-ffast-math` and verify 0-ULP bit-exactness!
            let mut tile_hosts: Vec<Vec<u16>> = Vec::with_capacity(6);
            let mut tile_bufs: Vec<MtlBuffer> = Vec::with_capacity(6);
            for _ in 0..6 {
                let data: Vec<u16> = (0..b * n_t)
                    .map(|_| {
                        let v = ((rng.next_u32() % 129) as f32 - 64.0) * 0.0625;
                        f16::from_f32(v).to_bits()
                    })
                    .collect();
                tile_bufs.push(MtlBuffer::from_slice(&ctx.device, &data).unwrap());
                tile_hosts.push(data);
            }
            let init_bf16: Vec<u16> = (0..b * n_full)
                .map(|_| {
                    let v = ((rng.next_u32() % 97) as f32 - 48.0) * 0.0625;
                    f32_to_bf16_rne(v)
                })
                .collect();
            let init_f32: Vec<f32> = (0..b * n_full)
                .map(|_| ((rng.next_u32() % 97) as f32 - 48.0) * 0.0625)
                .collect();
            let src_f32_host: Vec<f32> = (0..b * n_t)
                .map(|_| ((rng.next_u32() % 161) as f32 - 80.0) * 0.0625)
                .collect();
            let src_f32_buf = MtlBuffer::from_slice(&ctx.device, &src_f32_host).unwrap();

            for &add_mode in &[false, true] {
                for &k_tiles in &[1usize, 2, 4, 6] {
                    let dst_bf16 = MtlBuffer::from_slice(&ctx.device, &init_bf16).unwrap();
                    let cb_a = ctx.new_command_buffer();
                    let enc_a = MetalContext::new_serial_encoder(&cb_a);
                    let refs: Vec<&MtlBuffer> = tile_bufs[..k_tiles].iter().collect();
                    bridge
                        .encode_accum_fp16_k_tiles_to_bf16(
                            &enc_a, &refs, None, &dst_bf16, 0, b, n_full, n0, n_t, valid_n,
                            add_mode,
                        )
                        .unwrap();
                    enc_a.endEncoding();
                    cb_a.commit();
                    ctx.wait_cb(&cb_a);

                    let got = dst_bf16.as_slice::<u16>(b * n_full);
                    for row in 0..b {
                        for col in 0..n_full {
                            let idx = row * n_full + col;
                            let expected = if col >= n0 && col < n0 + valid_n {
                                let sc = row * n_t + (col - n0);
                                let mut acc = match k_tiles {
                                    1 => f16::from_bits(tile_hosts[0][sc]).to_f32(),
                                    2 => {
                                        f16::from_bits(tile_hosts[0][sc]).to_f32()
                                            + f16::from_bits(tile_hosts[1][sc]).to_f32()
                                    }
                                    4 => {
                                        (f16::from_bits(tile_hosts[0][sc]).to_f32()
                                            + f16::from_bits(tile_hosts[1][sc]).to_f32())
                                            + (f16::from_bits(tile_hosts[2][sc]).to_f32()
                                                + f16::from_bits(tile_hosts[3][sc]).to_f32())
                                    }
                                    6 => {
                                        (f16::from_bits(tile_hosts[0][sc]).to_f32()
                                            + f16::from_bits(tile_hosts[1][sc]).to_f32())
                                            + (f16::from_bits(tile_hosts[2][sc]).to_f32()
                                                + f16::from_bits(tile_hosts[3][sc]).to_f32())
                                            + (f16::from_bits(tile_hosts[4][sc]).to_f32()
                                                + f16::from_bits(tile_hosts[5][sc]).to_f32())
                                    }
                                    _ => unreachable!(),
                                };
                                if add_mode {
                                    acc += bf16_to_f32(init_bf16[idx]);
                                }
                                f32_to_bf16_rne(acc)
                            } else {
                                init_bf16[idx]
                            };
                            assert_eq!(
                                got[idx], expected,
                                "ane_accum_{k_tiles}tile (add={add_mode}) 0-ULP mismatch at ({b},{n_full},{n0},{n_t},{valid_n}) row={row} col={col}"
                            );
                        }
                    }
                }

                // ane_accum_fp16_to_f32
                let dst_f32 = MtlBuffer::from_slice(&ctx.device, &init_f32).unwrap();
                let cb_f32 = ctx.new_command_buffer();
                let enc_f32 = MetalContext::new_serial_encoder(&cb_f32);
                bridge.encode_accum_fp16_to_f32(
                    &enc_f32,
                    &tile_bufs[0],
                    &dst_f32,
                    0,
                    b,
                    n_full,
                    n0,
                    n_t,
                    valid_n,
                    add_mode,
                );
                enc_f32.endEncoding();
                cb_f32.commit();
                ctx.wait_cb(&cb_f32);

                let got_f32 = dst_f32.as_slice::<f32>(b * n_full);
                for row in 0..b {
                    for col in 0..n_full {
                        let idx = row * n_full + col;
                        let expected = if col >= n0 && col < n0 + valid_n {
                            let mut acc = f16::from_bits(tile_hosts[0][row * n_t + (col - n0)]).to_f32();
                            if add_mode {
                                acc += init_f32[idx];
                            }
                            acc
                        } else {
                            init_f32[idx]
                        };
                        assert_eq!(
                            got_f32[idx].to_bits(),
                            expected.to_bits(),
                            "ane_accum_fp16_to_f32 (add={add_mode}) 0-ULP mismatch at row={row} col={col}"
                        );
                    }
                }

                // ane_f32_to_bf16_tile
                let dst_bf16_from_f32 = MtlBuffer::from_slice(&ctx.device, &init_bf16).unwrap();
                let cb_fb = ctx.new_command_buffer();
                let enc_fb = MetalContext::new_serial_encoder(&cb_fb);
                bridge.encode_f32_to_bf16_tile(
                    &enc_fb,
                    &src_f32_buf,
                    &dst_bf16_from_f32,
                    0,
                    b,
                    n_full,
                    n0,
                    n_t,
                    valid_n,
                    add_mode,
                );
                enc_fb.endEncoding();
                cb_fb.commit();
                ctx.wait_cb(&cb_fb);

                let got_fb = dst_bf16_from_f32.as_slice::<u16>(b * n_full);
                for row in 0..b {
                    for col in 0..n_full {
                        let idx = row * n_full + col;
                        let expected = if col >= n0 && col < n0 + valid_n {
                            let mut acc = src_f32_host[row * n_t + (col - n0)];
                            if add_mode {
                                acc += bf16_to_f32(init_bf16[idx]);
                            }
                            f32_to_bf16_rne(acc)
                        } else {
                            init_bf16[idx]
                        };
                        assert_eq!(
                            got_fb[idx], expected,
                            "ane_f32_to_bf16_tile (add={add_mode}) 0-ULP mismatch at row={row} col={col}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn causal_chunk_pair_scheduler_plans_pp1024_pp2048_and_tails_exactly() {
        assert!(!parse_ane_chunk_pipe_env(None));
        assert!(!parse_ane_chunk_pipe_env(Some("0")));
        assert!(parse_ane_chunk_pipe_env(Some("1")));
        assert!(parse_ane_chunk_pipe_env(Some("true")));

        // Disabled -> 0 pairs, full tail
        let off = plan_causal_chunk_pairs(2048, 512, false);
        assert!(!off.has_pairs());
        assert_eq!(off.tail_start, 0);
        assert_eq!(off.tail_len, 2048);

        // Prompt shorter than 2 * min_bucket (512) -> 0 pairs
        let short = plan_causal_chunk_pairs(511, 512, true);
        assert!(!short.has_pairs());
        assert_eq!(short.tail_len, 511);

        // pp1024 with max_chunk=512 -> 1 causal pair (0..512, 512..1024), 0 tail
        let p1024 = plan_causal_chunk_pairs(1024, 512, true);
        assert_eq!(p1024.chunk_len, 512);
        assert_eq!(p1024.pairs.len(), 1);
        assert_eq!(
            p1024.pairs[0],
            CausalChunkPair {
                chunk0_start: 0,
                chunk0_len: 512,
                chunk1_start: 512,
                chunk1_len: 512,
            }
        );
        assert_eq!(p1024.tail_start, 1024);
        assert_eq!(p1024.tail_len, 0);

        // pp1024 with max_chunk=1024 still splits into (0..512, 512..1024) because 1024 < 2*1024!
        let p1024_big = plan_causal_chunk_pairs(1024, 1024, true);
        assert_eq!(p1024_big.chunk_len, 512);
        assert_eq!(p1024_big.pairs.len(), 1);

        // pp2048 with max_chunk=512 -> 2 causal pairs + 0 tail
        let p2048 = plan_causal_chunk_pairs(2048, 512, true);
        assert_eq!(p2048.chunk_len, 512);
        assert_eq!(p2048.pairs.len(), 2);
        assert_eq!(p2048.pairs[1].chunk0_start, 1024);
        assert_eq!(p2048.pairs[1].chunk1_start, 1536);
        assert_eq!(p2048.tail_len, 0);

        // pp1300 with max_chunk=512 -> 1 pair (0..512, 512..1024) + 276 tail
        let p1300 = plan_causal_chunk_pairs(1300, 512, true);
        assert_eq!(p1300.chunk_len, 512);
        assert_eq!(p1300.pairs.len(), 1);
        assert_eq!(p1300.tail_start, 1024);
        assert_eq!(p1300.tail_len, 276);
    }
}
