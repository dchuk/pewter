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

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use objc2::encode::{Encoding, RefEncode};
use objc2::msg_send;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2_foundation::{NSData, NSError, NSString};
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice};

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

/// Returns whether hybrid GPU || ANE prefill is enabled via `PEWTER_ANE_PREFILL`
/// (defaults to `true` on Apple Silicon; set `PEWTER_ANE_PREFILL=0|false|off|no` to disable).
pub fn ane_prefill_enabled_from_env() -> bool {
    std::env::var("PEWTER_ANE_PREFILL")
        .map(|v| parse_ane_prefill_flag(&v))
        .unwrap_or(true)
}

/// Returns the ANE row-split percentage from `PEWTER_ANE_SPLIT_PCT` (clamped to `10..=75`),
/// falling back to `default_pct.clamp(10, 75)`.
pub fn ane_split_pct_from_env(default_pct: usize) -> usize {
    match std::env::var("PEWTER_ANE_SPLIT_PCT") {
        Ok(raw) => parse_ane_split_pct(&raw, default_pct),
        Err(_) => default_pct.clamp(MIN_ANE_SPLIT_PCT, MAX_ANE_SPLIT_PCT),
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

/// Pre-bound `_ANERequest` pairing input surfaces `(A, B)` with output surface `Y`.
///
/// The caller must keep the referenced `AneSurface`s alive for as long as this
/// `AneRequest` is evaluated or retained.
pub struct AneRequest {
    raw: Retained<AnyObject>,
    _io_objs: [Retained<AnyObject>; 3],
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
        autoreleasepool(|_| {
            let wrap_surf = |surf: &AneSurface, label: &str| -> Result<Retained<AnyObject>> {
                let surf_ptr: *mut __IOSurface = surf.iosurface_raw().cast::<__IOSurface>();
                let obj: Option<Retained<AnyObject>> = unsafe {
                    msg_send![rt.cls_io_surf, objectWithIOSurface: surf_ptr]
                };
                obj.ok_or_else(|| anyhow!("+[_ANEIOSurfaceObject objectWithIOSurface:] returned nil for {label}"))
            };

            let obj_a = wrap_surf(a, "input A")?;
            let obj_b = wrap_surf(b, "input B")?;
            let obj_out = wrap_surf(out, "output Y")?;

            let idx0 = ns_number_usize(0)?;
            let idx1 = ns_number_usize(1)?;

            let inputs = ns_array_from_objects(&[&*obj_a, &*obj_b])?;
            let in_indices = ns_array_from_objects(&[&*idx0, &*idx1])?;
            let outputs = ns_array_from_objects(&[&*obj_out])?;
            let out_indices = ns_array_from_objects(&[&*idx0])?;

            let nil_obj: *mut AnyObject = std::ptr::null_mut();
            let raw: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    rt.cls_request,
                    requestWithInputs: &*inputs,
                    inputIndices: &*in_indices,
                    outputs: &*outputs,
                    outputIndices: &*out_indices,
                    weightsBuffer: nil_obj,
                    perfStats: nil_obj,
                    procedureIndex: &*idx0
                ]
            };
            let raw = raw.ok_or_else(|| anyhow!("+[_ANERequest requestWithInputs:...] returned nil"))?;

            Ok(Self {
                raw,
                _io_objs: [obj_a, obj_b, obj_out],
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
        let gx = k_t.div_ceil(4).div_ceil(32);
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
        let gx = valid_n.div_ceil(4).div_ceil(32);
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
        let gx = valid_n.div_ceil(4).div_ceil(32);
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
        let gx = valid_n.div_ceil(4).div_ceil(32);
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
        let gx = valid_n.div_ceil(4).div_ceil(32);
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
        let gx = valid_n.div_ceil(4).div_ceil(32);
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
        let gx = valid_n.div_ceil(4).div_ceil(32);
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
                GgmlType::BF16 => 4usize,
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
                GgmlType::BF16 => (&self.dequant_bf16_tile_to_fp16, (k_t >> 2).div_ceil(32)),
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
}
