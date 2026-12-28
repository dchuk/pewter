use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::Pod;
use objc2::rc::Retained;
use objc2::runtime::{ProtocolObject, ProtocolObject as Proto};
use objc2_foundation::{NSArray, NSRange, NSString, NSURL};
use objc2_metal::{
    MTLAllocation, MTLBarrierScope, MTLBinaryArchive, MTLBinaryArchiveDescriptor,
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType,
    MTLFunction, MTLFunctionType, MTLGPUFamily, MTLLanguageVersion, MTLLibrary, MTLMathMode,
    MTLPipelineOption, MTLResidencySet, MTLResidencySetDescriptor, MTLResource,
    MTLResourceOptions, MTLSize,
};

const PAGE_SIZE: usize = 4096;
const METAL_LANG_VERSION_3_1: &str = "3.1";
const METAL_LANG_VERSION_3_2: &str = "3.2";
const METAL_LANG_VERSION_4_0: &str = "4.0";

/// Parse Apple Silicon GPU architecture generation from a Metal device display name
/// (`"Apple M1..."` -> 13, `"Apple M2..."` -> 14, `"Apple M3..."` -> 15, `"Apple M4..."` -> 16,
/// `"Apple M5..."` -> 17, etc.).
pub fn parse_apple_silicon_arch_gen(device_name: &str) -> Option<u32> {
    let bytes = device_name.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        if bytes[i] == b'M' && bytes[i + 1].is_ascii_digit() {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            if !prev_ok {
                continue;
            }
            let mut j = i + 1;
            let mut gen_num: u32 = 0;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                gen_num = gen_num.saturating_mul(10).saturating_add((bytes[j] - b'0') as u32);
                j += 1;
            }
            let next_ok = j == bytes.len() || bytes[j].is_ascii_whitespace();
            if next_ok && gen_num >= 1 {
                return Some(12u32.saturating_add(gen_num));
            }
        }
    }
    None
}

/// Raw `MTLGPUFamilyApple10` enum value (Apple M5 family hardware Neural Accelerators / Metal 4.1 MPP).
pub const MTL_GPU_FAMILY_APPLE10_RAW: isize = 1010;

/// Probe whether `device` supports Apple10 (M5 family Neural Accelerators / Metal 4.1 MPP).
pub fn supports_apple10_mpp_for_device(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    device.supportsFamily(MTLGPUFamily(MTL_GPU_FAMILY_APPLE10_RAW))
}

/// Detect Apple Silicon GPU architecture generation (`M1=13`, `M2=14`, `M3=15`, `M4=16`, `M5=17`)
/// via device name with `MTLGPUFamily` fallback (`Apple10` -> 17, `Apple9` -> 15, `Apple8` -> 14, `Apple7` -> 13).
pub fn metal_arch_gen_for_device(device: &ProtocolObject<dyn MTLDevice>) -> u32 {
    let name = device.name().to_string();
    if let Some(arch_gen) = parse_apple_silicon_arch_gen(&name) {
        return arch_gen;
    }
    if supports_apple10_mpp_for_device(device) {
        17
    } else if device.supportsFamily(MTLGPUFamily::Apple9) {
        15
    } else if device.supportsFamily(MTLGPUFamily::Apple8) {
        14
    } else if device.supportsFamily(MTLGPUFamily::Apple7) {
        13
    } else {
        0
    }
}

fn select_metal_language_version(
    device: &ProtocolObject<dyn MTLDevice>,
) -> (MTLLanguageVersion, &'static str) {
    if let Ok(raw) = std::env::var("PEWTER_METAL_LANG") {
        match raw.trim() {
            "3.1" | "31" => return (MTLLanguageVersion::Version3_1, METAL_LANG_VERSION_3_1),
            "3.2" | "32" => return (MTLLanguageVersion::Version3_2, METAL_LANG_VERSION_3_2),
            "4.0" | "4" | "40" => {
                if device.supportsFamily(MTLGPUFamily::Metal4) {
                    return (MTLLanguageVersion::Version4_0, METAL_LANG_VERSION_4_0);
                }
            }
            _ => {}
        }
    }
    if device.supportsFamily(MTLGPUFamily::Metal4) {
        (MTLLanguageVersion::Version4_0, METAL_LANG_VERSION_4_0)
    } else {
        (MTLLanguageVersion::Version3_1, METAL_LANG_VERSION_3_1)
    }
}

fn residency_set_enabled() -> bool {
    std::env::var("PEWTER_RESIDENCY_SET")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

/// Periodic `MTLResidencySet::requestResidency()` heartbeat interval in milliseconds
/// (`paperniuk/splash` PR #202 anti-eviction fix for Apple7/8 M1/M2 under memory pressure).
/// Defaults to `1000 ms`; set `PEWTER_RESIDENCY_HEARTBEAT_MS=0` to disable.
fn residency_heartbeat_ms() -> u64 {
    std::env::var("PEWTER_RESIDENCY_HEARTBEAT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1000)
}

fn unretained_cb_enabled() -> bool {
    std::env::var("PEWTER_UNRETAINED_CB")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
        .unwrap_or(false)
}

/// Maximum wall-clock duration spent spinning a CPU P-core in [`wait_command_buffer`]
/// before falling back to blocking `MTLCommandBuffer::waitUntilCompleted()`.
///
/// Decode steps (`< 250 ms`) stay awake to prevent sleeping-core cache snoops and
/// inter-step wakeup gaps (inspired by `koshibatRL/dram-per-token`, MIT), while long
/// multi-second prefill chunks yield the core instead of burning CPU power.
const WAIT_AWAKE_SPIN_CAP: Duration = Duration::from_millis(250);

fn parse_wait_awake_value(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        _ => None,
    }
}

/// Explicit `PEWTER_WAIT_AWAKE` override (`Some(true/false)` if set in env, else `None`).
pub fn wait_awake_env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("PEWTER_WAIT_AWAKE")
            .ok()
            .and_then(|v| parse_wait_awake_value(&v))
    })
}

/// Returns whether awake-CPU Metal command buffer waiting (`PEWTER_WAIT_AWAKE`) is enabled.
///
/// Cached once per process via `OnceLock`:
/// - `1` / `true` / `on` -> `true`
/// - `0` / `false` / `off` -> `false`
/// - Unset or unrecognized -> defaults to `true` on macOS (`false` elsewhere).
pub fn wait_awake_enabled() -> bool {
    wait_awake_env_override().unwrap_or(cfg!(target_os = "macos"))
}

/// Auto-gated awake-wait selector: enables awake-CPU Metal waiting when weights are resident
/// (`+5.8%` on M1 Pro Resident Pack-of-Pups), and disables it by default when background NVMe
/// SLRU / `SpinPool` workers already occupy the P-cores (avoiding `-9.5%` P-core contention),
/// unless explicitly overridden via `PEWTER_WAIT_AWAKE=0|1`.
#[inline]
pub fn wait_awake_for_resident(is_resident: bool) -> bool {
    wait_awake_env_override().unwrap_or(cfg!(target_os = "macos") && is_resident)
}

/// Wait for `cb` using awake-CPU polling when `wait_awake_for_resident(is_resident)` is true,
/// else blocking `waitUntilCompleted()`.
#[inline]
pub fn wait_command_buffer_if(cb: &ProtocolObject<dyn MTLCommandBuffer>, is_resident: bool) {
    wait_command_buffer_with_mode(cb, wait_awake_for_resident(is_resident));
}

#[inline]
fn wait_command_buffer_with_mode(cb: &ProtocolObject<dyn MTLCommandBuffer>, awake: bool) {
    if awake {
        let initial = cb.status();
        if !matches!(
            initial,
            MTLCommandBufferStatus::NotEnqueued
                | MTLCommandBufferStatus::Completed
                | MTLCommandBufferStatus::Error
        ) {
            let start = Instant::now();
            let mut spins: u32 = 0;
            loop {
                let status = cb.status();
                if matches!(
                    status,
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                ) {
                    break;
                }
                spins = spins.wrapping_add(1);
                if (spins & 0x3FF) == 0 && start.elapsed() >= WAIT_AWAKE_SPIN_CAP {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }
    cb.waitUntilCompleted();
}

/// Wait for a committed Metal command buffer to complete.
///
/// When [`wait_awake_enabled()`] is `true`, spins tightly with `std::hint::spin_loop()`
/// checking `cb.status()` until `Completed` or `Error` (capped at `250 ms` so long
/// multi-second prefills fall back to sleeping), then calls `cb.waitUntilCompleted()`
/// to synchronize Metal's completion barriers and error state.
/// When `false`, delegates directly to `cb.waitUntilCompleted()` with zero overhead.
#[inline]
pub fn wait_command_buffer(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
    wait_command_buffer_with_mode(cb, wait_awake_enabled());
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn fnv1a_update_framed(h: u64, bytes: &[u8]) -> u64 {
    let h = fnv1a_update(h, &(bytes.len() as u64).to_le_bytes());
    fnv1a_update(h, bytes)
}

fn compute_pipeline_archive_hash(
    device_name: &str,
    metal_lang_version: &str,
    sources: &[(&str, &str)],
) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h = FNV_OFFSET_BASIS;
    h = fnv1a_update_framed(h, device_name.as_bytes());
    h = fnv1a_update_framed(h, metal_lang_version.as_bytes());
    h = fnv1a_update(h, &(sources.len() as u64).to_le_bytes());
    for &(label, src) in sources {
        h = fnv1a_update_framed(h, label.as_bytes());
        h = fnv1a_update_framed(h, src.as_bytes());
    }
    h
}

fn pipeline_archive_filename(hash: u64) -> String {
    format!("pipelines_{hash:016x}.binarchive")
}

fn is_dead_tmp_pid(name: &str, current_tmp_prefix: &str) -> bool {
    let Some(rest) = name.strip_prefix(current_tmp_prefix) else {
        return false;
    };
    let Some(pid_str) = rest.strip_suffix(".tmp") else {
        return false;
    };
    let Ok(pid) = pid_str.parse::<libc::pid_t>() else {
        return true;
    };
    if pid <= 0 {
        return true;
    }
    let alive = unsafe { libc::kill(pid, 0) == 0 }
        || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    !alive
}

fn prune_stale_archives(cache_dir: &Path, keep_filename: &str) {
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return;
    };
    let current_tmp_prefix = format!("{keep_filename}.");
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if name == keep_filename {
            continue;
        }
        let is_stale_archive = name.starts_with("pipelines_") && name.ends_with(".binarchive");
        let is_orphan_tmp = name.contains(".binarchive.")
            && name.ends_with(".tmp")
            && (!name.starts_with(&current_tmp_prefix)
                || is_dead_tmp_pid(name, &current_tmp_prefix));
        if is_stale_archive || is_orphan_tmp {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Thin, safe wrapper around a Metal `MTLBuffer` (`StorageModeShared`).
#[derive(Clone)]
pub struct MtlBuffer {
    inner: Retained<ProtocolObject<dyn MTLBuffer>>,
    byte_len: usize,
}

// Metal buffers are safe to share across host threads when synchronized via
// command buffers / explicit host barriers.
unsafe impl Send for MtlBuffer {}
unsafe impl Sync for MtlBuffer {}

impl MtlBuffer {
    /// Allocate a zeroed shared-memory Metal buffer of `len_bytes` bytes.
    pub fn alloc(device: &ProtocolObject<dyn MTLDevice>, len_bytes: usize) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let buf = device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("Failed to allocate Metal buffer of {len_bytes} bytes"))?;
        Ok(Self {
            inner: buf,
            byte_len: len_bytes,
        })
    }

    /// Allocate a shared-memory Metal buffer initialized from a `Pod` slice.
    pub fn from_slice<T: Pod>(device: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Result<Self> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return Self::alloc(device, 0);
        }
        let ptr = NonNull::new(bytes.as_ptr() as *mut c_void)
            .ok_or_else(|| anyhow!("Null slice pointer"))?;
        let buf = unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| {
            anyhow!(
                "Failed to allocate Metal buffer from slice ({} bytes)",
                bytes.len()
            )
        })?;
        Ok(Self {
            inner: buf,
            byte_len: bytes.len(),
        })
    }

    /// Wrap an existing 4096-byte page-aligned mmap region with zero copy.
    ///
    /// # Safety
    /// The caller MUST keep the backing `Mmap` alive for at least as long as
    /// this `MtlBuffer` (and any in-flight GPU work referencing it) exists.
    pub unsafe fn from_mmap_nocopy(
        device: &ProtocolObject<dyn MTLDevice>,
        ptr: *mut c_void,
        len_bytes: usize,
    ) -> Result<Self> {
        if ptr.is_null() {
            bail!("from_mmap_nocopy received null pointer");
        }
        if !(ptr as usize).is_multiple_of(PAGE_SIZE) {
            bail!(
                "from_mmap_nocopy pointer {:p} is not {}-byte page aligned",
                ptr,
                PAGE_SIZE
            );
        }
        if len_bytes == 0 {
            bail!("from_mmap_nocopy requires non-zero length");
        }
        // Round up to a multiple of PAGE_SIZE (valid for mmap regions, which are page-backed).
        let aligned_len = len_bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let nn = NonNull::new(ptr).ok_or_else(|| anyhow!("Null mmap pointer"))?;
        let buf = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                aligned_len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or_else(|| {
            anyhow!(
                "newBufferWithBytesNoCopy failed for ptr={:p} len={} (aligned={})",
                ptr,
                len_bytes,
                aligned_len
            )
        })?;
        Ok(Self {
            inner: buf,
            byte_len: len_bytes,
        })
    }

    /// View the first `count` elements of type `T` in unified shared memory.
    pub fn as_slice<T: Pod>(&self, count: usize) -> &[T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("as_slice byte size overflow");
        assert!(
            needed <= self.inner.length(),
            "MtlBuffer::as_slice out of bounds: need {needed} bytes, buffer has {} bytes",
            self.inner.length()
        );
        if count == 0 {
            return &[];
        }
        let ptr = self.inner.contents().as_ptr() as *const T;
        assert!(
            (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
            "MtlBuffer pointer {:p} not aligned for {}",
            ptr,
            std::any::type_name::<T>()
        );
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }

    /// Mutably view the first `count` elements of type `T` in unified shared memory.
    pub fn as_mut_slice<T: Pod>(&self, count: usize) -> &mut [T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("as_mut_slice byte size overflow");
        assert!(
            needed <= self.inner.length(),
            "MtlBuffer::as_mut_slice out of bounds: need {needed} bytes, buffer has {} bytes",
            self.inner.length()
        );
        if count == 0 {
            return &mut [];
        }
        let ptr = self.inner.contents().as_ptr() as *mut T;
        assert!(
            (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
            "MtlBuffer pointer {:p} not aligned for {}",
            ptr,
            std::any::type_name::<T>()
        );
        unsafe { std::slice::from_raw_parts_mut(ptr, count) }
    }

    /// Underlying `MTLBuffer` protocol object reference.
    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.inner
    }

    /// Raw shared-memory host pointer.
    #[inline]
    pub fn contents_ptr(&self) -> *mut c_void {
        self.inner.contents().as_ptr()
    }

    /// Logical byte length requested when constructing this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }
}

struct ResidencySetHandle {
    inner: std::sync::Mutex<Retained<ProtocolObject<dyn MTLResidencySet>>>,
}

// `MTLResidencySet` is serialized by `self.inner` mutex on mutations and safe to keep alive
// alongside the queue that references it across threads.
unsafe impl Send for ResidencySetHandle {}
unsafe impl Sync for ResidencySetHandle {}

struct ResidencySetGuard {
    handle: std::sync::Arc<ResidencySetHandle>,
    stop: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    heartbeat: Option<std::thread::JoinHandle<()>>,
}

impl ResidencySetGuard {
    fn new(rs: Retained<ProtocolObject<dyn MTLResidencySet>>) -> Self {
        let handle = std::sync::Arc::new(ResidencySetHandle {
            inner: std::sync::Mutex::new(rs),
        });
        let stop = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let interval_ms = residency_heartbeat_ms();
        let heartbeat = if interval_ms > 0 {
            let h_bg = std::sync::Arc::clone(&handle);
            let s_bg = std::sync::Arc::clone(&stop);
            std::thread::Builder::new()
                .name("pewter-residency-hb".to_string())
                .spawn(move || {
                    let wait_dur = std::time::Duration::from_millis(interval_ms.clamp(100, 30_000));
                    let (mu, cv) = &*s_bg;
                    let mut stopped = mu.lock().unwrap();
                    while !*stopped {
                        let (guard, _) = cv.wait_timeout(stopped, wait_dur).unwrap();
                        stopped = guard;
                        if *stopped {
                            break;
                        }
                        // Non-blocking heartbeat: keep calling `requestResidency()` even while
                        // GPU commands run so macOS doesn't demote resident pages on Apple7/8.
                        if let Ok(rs) = h_bg.inner.try_lock() {
                            rs.requestResidency();
                        }
                    }
                })
                .ok()
        } else {
            None
        };
        Self {
            handle,
            stop,
            heartbeat,
        }
    }
}

impl Drop for ResidencySetGuard {
    fn drop(&mut self) {
        let (mu, cv) = &*self.stop;
        if let Ok(mut stopped) = mu.lock() {
            *stopped = true;
            cv.notify_all();
        }
        if let Some(h) = self.heartbeat.take() {
            let _ = h.join();
        }
    }
}

/// Core Metal runtime context holding device, primary + auxiliary command queues,
/// optional Metal 3.2/4.0 `MTLResidencySet`, and compiled pipelines.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub aux_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    residency_set: Option<ResidencySetGuard>,
    pub lang_version: MTLLanguageVersion,
    pub lang_version_str: &'static str,
    pub metal4_supported: bool,
    pub apple10_mpp_supported: bool,
    pub arch_gen: u32,
    pub unretained_cb: bool,
    pub pipelines: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

impl MetalContext {
    /// Initialize Metal on the default Apple Silicon GPU (auto-targeting Metal 4.0 when supported).
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("No Metal GPU device found")?;
        let queue = device
            .newCommandQueue()
            .context("Failed to create Metal command queue")?;
        let aux_queue = device
            .newCommandQueue()
            .context("Failed to create auxiliary Metal command queue")?;

        let metal4_supported = device.supportsFamily(MTLGPUFamily::Metal4);
        let apple10_mpp_supported = supports_apple10_mpp_for_device(&device);
        let arch_gen = metal_arch_gen_for_device(&device);
        let (lang_version, lang_version_str) = select_metal_language_version(&device);
        let unretained_cb = unretained_cb_enabled();

        let residency_set = if residency_set_enabled() {
            let desc = MTLResidencySetDescriptor::new();
            unsafe {
                desc.setInitialCapacity(256);
            }
            desc.setLabel(Some(&NSString::from_str("pewter.residency")));
            match device.newResidencySetWithDescriptor_error(&desc) {
                Ok(rs) => {
                    rs.requestResidency();
                    queue.addResidencySet(&rs);
                    aux_queue.addResidencySet(&rs);
                    Some(ResidencySetGuard::new(rs))
                }
                Err(_) => None,
            }
        } else {
            None
        };

        Ok(Self {
            device,
            queue,
            aux_queue,
            residency_set,
            lang_version,
            lang_version_str,
            metal4_supported,
            apple10_mpp_supported,
            arch_gen,
            unretained_cb,
            pipelines: HashMap::new(),
        })
    }

    /// Apple Silicon GPU architecture generation (`M1=13`, `M2=14`, `M3=15`, `M4=16`, `M5=17`).
    #[inline]
    pub fn metal_arch_gen(&self) -> u32 {
        self.arch_gen
    }

    /// Whether this GPU supports `MTLGPUFamilyApple10` (M5 Neural Accelerators / Metal 4.1 MPP).
    #[inline]
    pub fn supports_apple10_mpp(&self) -> bool {
        self.apple10_mpp_supported
    }

    /// Short display tag for active Metal target (e.g. `4.0+res` or `3.1`).
    pub fn metal_target_tag(&self) -> String {
        if self.residency_set.is_some() {
            format!("{}+res", self.lang_version_str)
        } else {
            self.lang_version_str.to_string()
        }
    }

    /// Register long-lived Metal buffers into the queue-attached `MTLResidencySet` (Metal 3.2/4.0)
    /// so the GPU pins residency once instead of re-tracking them on every command buffer commit.
    pub fn register_resident(&self, bufs: &[&MtlBuffer]) {
        let Some(ref rs_guard) = self.residency_set else {
            return;
        };
        if bufs.is_empty() {
            return;
        }
        if let Ok(rs) = rs_guard.handle.inner.lock() {
            for buf in bufs {
                let alloc: &ProtocolObject<dyn MTLAllocation> = Proto::from_ref(buf.raw());
                rs.addAllocation(alloc);
            }
            rs.commit();
            rs.requestResidency();
        }
    }

    /// Device display name (e.g., `Apple M1 Pro`).
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Recommended max GPU working set size in bytes.
    pub fn max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Compile all `(name, source)` Metal shader sources and register every kernel function.
    ///
    /// When `cache_dir` is provided, loads/updates `cache_dir/pipelines_<hash>.binarchive`
    /// via `MTLBinaryArchive` (using crash-atomic temp-file serialization + rename and
    /// stale-archive pruning) so subsequent launches skip shader JIT compilation.
    pub fn compile_library(
        &mut self,
        sources: &[(&str, &str)],
        cache_dir: Option<&Path>,
    ) -> Result<()> {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Fast);
        opts.setLanguageVersion(self.lang_version);

        // Optionally open or create a shader-hashed binary archive for pipeline caching.
        let archive_name = cache_dir.map(|_| {
            let hash = compute_pipeline_archive_hash(
                &self.device_name(),
                self.lang_version_str,
                sources,
            );
            pipeline_archive_filename(hash)
        });
        let archive_path = match (cache_dir, archive_name.as_deref()) {
            (Some(dir), Some(name)) => Some(dir.join(name)),
            _ => None,
        };
        let mut archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> = None;
        let mut archive_dirty = false;

        if let Some(ref path) = archive_path {
            let loaded = if path.is_file() {
                let desc = MTLBinaryArchiveDescriptor::new();
                let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
                desc.setUrl(Some(&url));
                self.device
                    .newBinaryArchiveWithDescriptor_error(&desc)
                    .ok()
            } else {
                None
            };

            if let Some(arch) = loaded {
                archive = Some(arch);
            } else {
                let desc = MTLBinaryArchiveDescriptor::new();
                if let Ok(arch) = self.device.newBinaryArchiveWithDescriptor_error(&desc) {
                    archive = Some(arch);
                    archive_dirty = true;
                }
            }
        }

        for &(label, src) in sources {
            let ns_src = NSString::from_str(src);
            let library = self
                .device
                .newLibraryWithSource_options_error(&ns_src, Some(&opts))
                .map_err(|err| {
                    anyhow!(
                        "Failed to compile Metal shader '{label}': {}",
                        err.localizedDescription()
                    )
                })?;

            let fn_names = library.functionNames();
            let count = fn_names.count();
            for i in 0..count {
                let fn_name = fn_names.objectAtIndex(i);
                let Some(func) = library.newFunctionWithName(&fn_name) else {
                    continue;
                };
                if func.functionType() != MTLFunctionType::Kernel {
                    continue;
                }
                let name_str = fn_name.to_string();

                let pso = if let Some(ref arch) = archive {
                    let desc = MTLComputePipelineDescriptor::new();
                    desc.setComputeFunction(Some(&func));
                    let arch_arr = NSArray::from_slice(&[arch.as_ref()]);
                    desc.setBinaryArchives(Some(&arch_arr));

                    let built = self.device
                        .newComputePipelineStateWithDescriptor_options_reflection_error(
                            &desc,
                            MTLPipelineOption::None,
                            None,
                        );
                    match built {
                        Ok(pso) => {
                            if arch
                                .addComputePipelineFunctionsWithDescriptor_error(&desc)
                                .is_ok()
                            {
                                archive_dirty = true;
                            }
                            pso
                        }
                        Err(_) => {
                            // Fall back to direct compilation without archive.
                            self.device
                                .newComputePipelineStateWithFunction_error(&func)
                                .map_err(|err| {
                                    anyhow!(
                                        "Failed to build pipeline '{name_str}' from '{label}': {}",
                                        err.localizedDescription()
                                    )
                                })?
                        }
                    }
                } else {
                    self.device
                        .newComputePipelineStateWithFunction_error(&func)
                        .map_err(|err| {
                            anyhow!(
                                "Failed to build pipeline '{name_str}' from '{label}': {}",
                                err.localizedDescription()
                            )
                        })?
                };

                self.pipelines.insert(name_str, pso);
            }
        }

        if archive_dirty
            && let (Some(arch), Some(path), Some(name)) =
                (archive, archive_path.as_deref(), archive_name.as_deref())
            && let Some(parent) = path.parent()
            && std::fs::create_dir_all(parent).is_ok()
        {
            let tmp_path = parent.join(format!("{name}.{}.tmp", std::process::id()));
            let _ = std::fs::remove_file(&tmp_path);
            let url = NSURL::fileURLWithPath(&NSString::from_str(&tmp_path.to_string_lossy()));
            if arch.serializeToURL_error(&url).is_ok() {
                if std::fs::rename(&tmp_path, path).is_err() {
                    let _ = std::fs::remove_file(&tmp_path);
                }
            } else {
                let _ = std::fs::remove_file(&tmp_path);
            }
        }

        if let (Some(dir), Some(name)) = (cache_dir, archive_name.as_deref()) {
            prune_stale_archives(dir, name);
        }

        Ok(())
    }

    /// Look up a compiled compute pipeline state by kernel function name.
    pub fn pipeline(&self, name: &str) -> Result<&ProtocolObject<dyn MTLComputePipelineState>> {
        self.pipelines
            .get(name)
            .map(|p| p.as_ref())
            .ok_or_else(|| anyhow!("Metal compute pipeline '{name}' not found"))
    }

    /// Allocate a new command buffer on this context's primary command queue.
    pub fn new_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        if self.unretained_cb {
            self.queue
                .commandBufferWithUnretainedReferences()
                .expect("Metal commandQueue.commandBufferWithUnretainedReferences() returned nil")
        } else {
            self.queue
                .commandBuffer()
                .expect("Metal commandQueue.commandBuffer() returned nil")
        }
    }

    /// Allocate a new command buffer on the auxiliary command queue (used to overlap
    /// DFlash2 `append_and_propose` concurrently with target `rollback_async` on idle GPU cores).
    pub fn new_aux_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        if self.unretained_cb {
            self.aux_queue
                .commandBufferWithUnretainedReferences()
                .expect("Metal aux commandQueue.commandBufferWithUnretainedReferences() returned nil")
        } else {
            self.aux_queue
                .commandBuffer()
                .expect("Metal aux commandQueue.commandBuffer() returned nil")
        }
    }

    /// Wait for a committed command buffer using Pewter's configured wait policy
    /// (`PEWTER_WAIT_AWAKE`, defaulting to awake-CPU spin with a 250 ms safety cap on macOS).
    #[inline]
    pub fn wait_cb(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        wait_command_buffer(cb);
    }

    /// Create a concurrent compute command encoder (`MTLDispatchType::Concurrent`).
    pub fn new_concurrent_encoder(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("computeCommandEncoderWithDispatchType(Concurrent) returned nil")
    }

    /// Create a serial compute command encoder (`MTLDispatchType::Serial`).
    pub fn new_serial_encoder(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
            .expect("computeCommandEncoderWithDispatchType(Serial) returned nil")
    }

    /// Pre-wire `StorageModeShared` scratch buffers on GPU at load time via a single
    /// `MTLBlitCommandEncoder` fill pass, eliminating the ~100-140 ms macOS page-fault stall on
    /// the first inference request (`warpgrid` startup pre-wiring optimization), and register them
    /// into the active `MTLResidencySet`.
    pub fn prewire_buffers(&self, bufs: &[&MtlBuffer]) {
        if bufs.is_empty() {
            return;
        }
        self.register_resident(bufs);
        let cb = self.new_command_buffer();
        if let Some(blit) = cb.blitCommandEncoder() {
            for buf in bufs {
                let len = buf.len();
                if len > 0 {
                    blit.fillBuffer_range_value(buf.raw(), NSRange::new(0, len), 0);
                }
            }
            blit.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }
    }

    /// Encode a 3D threadgroup dispatch with sequential `(buffer, byte_offset)` bindings
    /// at indices `0..buffers.len()` and inline `setBytes` bindings at `(index, data)`.
    pub fn dispatch_3d(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        encoder.setComputePipelineState(pso);
        for (idx, &(buf, offset)) in buffers.iter().enumerate() {
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(buf), offset, idx);
            }
        }
        for &(idx, slice) in bytes {
            if !slice.is_empty() {
                let ptr = NonNull::new(slice.as_ptr() as *mut c_void).expect("non-null byte slice");
                unsafe {
                    encoder.setBytes_length_atIndex(ptr, slice.len(), idx);
                }
            }
        }
        let grid = MTLSize {
            width: grid_tgs.0,
            height: grid_tgs.1,
            depth: grid_tgs.2,
        };
        let tg = MTLSize {
            width: tg_size.0,
            height: tg_size.1,
            depth: tg_size.2,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    /// Encode a 2D threadgroup dispatch (`depth = 1`).
    pub fn dispatch_2d(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        Self::dispatch_3d(encoder, pso, buffers, bytes, grid_tgs, tg_size);
    }

    /// Encode a 1D threadgroup dispatch.
    pub fn dispatch_1d(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        Self::dispatch_3d(encoder, pso, buffers, bytes, grid_tgs, tg_size);
    }

    /// Encode a 3D threadgroup dispatch with explicit `(slot_index, buffer, byte_offset)` bindings.
    pub fn dispatch_3d_indexed(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(usize, &ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        encoder.setComputePipelineState(pso);
        for &(idx, buf, offset) in buffers {
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(buf), offset, idx);
            }
        }
        for &(idx, slice) in bytes {
            if !slice.is_empty() {
                let ptr = NonNull::new(slice.as_ptr() as *mut c_void).expect("non-null byte slice");
                unsafe {
                    encoder.setBytes_length_atIndex(ptr, slice.len(), idx);
                }
            }
        }
        let grid = MTLSize {
            width: grid_tgs.0,
            height: grid_tgs.1,
            depth: grid_tgs.2,
        };
        let tg = MTLSize {
            width: tg_size.0,
            height: tg_size.1,
            depth: tg_size.2,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    /// Insert a full buffer-scope memory barrier on a compute encoder.
    #[inline]
    pub fn barrier_all(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// Insert a fine-grained resource memory barrier for a specific set of buffers.
    pub fn barrier_buffers(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        bufs: &[&ProtocolObject<dyn MTLBuffer>],
    ) {
        if bufs.is_empty() {
            return;
        }
        let resources: Vec<NonNull<Proto<dyn MTLResource>>> = bufs
            .iter()
            .map(|b| {
                let res: &Proto<dyn MTLResource> = Proto::from_ref(*b);
                NonNull::from(res)
            })
            .collect();
        let ptr = NonNull::new(resources.as_ptr() as *mut NonNull<Proto<dyn MTLResource>>)
            .expect("non-empty resource list");
        unsafe {
            encoder.memoryBarrierWithResources_count(ptr, resources.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct ScratchDirGuard(PathBuf);

    impl Drop for ScratchDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn pipeline_archive_hash_is_deterministic_and_sensitive() {
        let srcs_a = [
            ("rms.metal", "kernel void rms() {}"),
            ("gemm.metal", "kernel void gemm() {}"),
        ];
        let h1 = compute_pipeline_archive_hash("Apple M3 Max", "3.1", &srcs_a);
        let h2 = compute_pipeline_archive_hash("Apple M3 Max", "3.1", &srcs_a);
        assert_eq!(h1, h2);

        let filename = pipeline_archive_filename(h1);
        assert!(filename.starts_with("pipelines_"));
        assert!(filename.ends_with(".binarchive"));
        assert_eq!(filename.len(), "pipelines_".len() + 16 + ".binarchive".len());

        // Sensitive to device name, language version, source content, label, and order.
        assert_ne!(
            h1,
            compute_pipeline_archive_hash("Apple M4 Max", "3.1", &srcs_a)
        );
        assert_ne!(
            h1,
            compute_pipeline_archive_hash("Apple M3 Max", "3.2", &srcs_a)
        );
        let srcs_modified = [
            ("rms.metal", "kernel void rms() { /* v2 */ }"),
            ("gemm.metal", "kernel void gemm() {}"),
        ];
        assert_ne!(
            h1,
            compute_pipeline_archive_hash("Apple M3 Max", "3.1", &srcs_modified)
        );
        let srcs_reordered = [srcs_a[1], srcs_a[0]];
        assert_ne!(
            h1,
            compute_pipeline_archive_hash("Apple M3 Max", "3.1", &srcs_reordered)
        );

        // Framed hashing prevents concatenation ambiguity across boundaries.
        let h_ab_c = compute_pipeline_archive_hash("GPU", "3.1", &[("ab", "c")]);
        let h_a_bc = compute_pipeline_archive_hash("GPU", "3.1", &[("a", "bc")]);
        assert_ne!(h_ab_c, h_a_bc);
    }

    #[test]
    fn prune_stale_archives_removes_old_and_orphan_tmp_files() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("metal_archive_prune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let cur_hash = compute_pipeline_archive_hash(
            "Apple Test GPU",
            METAL_LANG_VERSION_4_0,
            &[("k.metal", "kernel void k() {}")],
        );
        let keep_name = pipeline_archive_filename(cur_hash);
        let cur_live_tmp = format!("{keep_name}.{}.tmp", std::process::id());

        let files = [
            keep_name.as_str(),
            "pipelines_v1.binarchive",
            "pipelines_0123456789abcdef.binarchive",
            "pipelines_0123456789abcdef.binarchive.99999.tmp",
            "pipelines_v1.binarchive.42.tmp",
            cur_live_tmp.as_str(),
            "unrelated.txt",
        ];
        for f in files {
            std::fs::write(dir.join(f), b"stub").unwrap();
        }

        prune_stale_archives(&dir, &keep_name);

        assert!(dir.join(&keep_name).is_file(), "current archive must stay");
        assert!(
            dir.join(&cur_live_tmp).is_file(),
            "active tmp for current hash/live pid must stay"
        );
        assert!(
            dir.join("unrelated.txt").is_file(),
            "unrelated files must stay"
        );
        assert!(
            !dir.join("pipelines_v1.binarchive").exists(),
            "legacy v1 archive should be pruned"
        );
        assert!(
            !dir.join("pipelines_0123456789abcdef.binarchive").exists(),
            "older hashed archive should be pruned"
        );
        assert!(
            !dir.join("pipelines_0123456789abcdef.binarchive.99999.tmp")
                .exists(),
            "orphaned tmp for stale hash should be pruned"
        );
        assert!(
            !dir.join("pipelines_v1.binarchive.42.tmp").exists(),
            "orphaned tmp for legacy archive should be pruned"
        );
    }

    #[test]
    fn wait_awake_env_parser_handles_known_values() {
        for v in ["1", "true", "TRUE", "on", " On "] {
            assert_eq!(parse_wait_awake_value(v), Some(true), "expected true for {v:?}");
        }
        for v in ["0", "false", "FALSE", "off", " Off "] {
            assert_eq!(parse_wait_awake_value(v), Some(false), "expected false for {v:?}");
        }
        for v in ["", " ", "yes", "2", "invalid"] {
            assert_eq!(parse_wait_awake_value(v), None, "expected None for {v:?}");
        }
    }

    #[test]
    fn wait_command_buffer_completes_in_blocking_and_awake_modes() {
        let Ok(ctx) = MetalContext::new() else {
            // Headless / sandboxed test runner without Metal GPU access.
            return;
        };

        // 1. Blocking mode (PEWTER_WAIT_AWAKE=0 equivalent) on empty command buffer.
        let cb_block = ctx.new_command_buffer();
        cb_block.commit();
        wait_command_buffer_with_mode(&cb_block, false);
        assert_eq!(cb_block.status(), MTLCommandBufferStatus::Completed);
        assert!(cb_block.error().is_none());

        // 2. Awake-spin mode (PEWTER_WAIT_AWAKE=1 equivalent) on empty command buffer.
        let cb_awake = ctx.new_command_buffer();
        cb_awake.commit();
        wait_command_buffer_with_mode(&cb_awake, true);
        assert_eq!(cb_awake.status(), MTLCommandBufferStatus::Completed);
        assert!(cb_awake.error().is_none());

        // 3. Awake-spin mode with real GPU blit work + public `wait_cb` / `wait_command_buffer`.
        let buf = MtlBuffer::alloc(&ctx.device, 64 * 1024).expect("alloc 64 KiB buffer");
        let cb_blit = ctx.new_command_buffer();
        let blit = cb_blit.blitCommandEncoder().expect("blitCommandEncoder");
        blit.fillBuffer_range_value(buf.raw(), NSRange::new(0, buf.len()), 0xA5);
        blit.endEncoding();
        cb_blit.commit();
        wait_command_buffer_with_mode(&cb_blit, true);
        assert_eq!(cb_blit.status(), MTLCommandBufferStatus::Completed);
        assert!(cb_blit.error().is_none());
        assert!(buf.as_slice::<u8>(buf.len()).iter().all(|&b| b == 0xA5));

        let cb_pub = ctx.new_command_buffer();
        cb_pub.commit();
        ctx.wait_cb(&cb_pub);
        assert_eq!(cb_pub.status(), MTLCommandBufferStatus::Completed);
        assert!(cb_pub.error().is_none());
    }

    #[test]
    fn metal_arch_gen_parses_apple_silicon_generations() {
        assert_eq!(parse_apple_silicon_arch_gen("Apple M1"), Some(13));
        assert_eq!(parse_apple_silicon_arch_gen("Apple M1 Pro"), Some(13));
        assert_eq!(parse_apple_silicon_arch_gen("Apple M2 Max"), Some(14));
        assert_eq!(parse_apple_silicon_arch_gen("Apple M3 Ultra"), Some(15));
        assert_eq!(parse_apple_silicon_arch_gen("Apple M4 Pro"), Some(16));
        assert_eq!(parse_apple_silicon_arch_gen("Apple M5 Max"), Some(17));
        assert_eq!(parse_apple_silicon_arch_gen("AMD Radeon Pro"), None);
        assert_eq!(parse_apple_silicon_arch_gen("Apple A17 Pro"), None);

        if let Ok(ctx) = MetalContext::new() {
            let arch_gen = ctx.metal_arch_gen();
            assert_eq!(arch_gen, metal_arch_gen_for_device(&ctx.device));
            assert_eq!(
                ctx.supports_apple10_mpp(),
                supports_apple10_mpp_for_device(&ctx.device)
            );
            if ctx.device_name().contains("Apple M") {
                assert!(
                    arch_gen >= 13,
                    "expected arch_gen >= 13 on Apple Silicon, got {arch_gen}"
                );
            }
        }
    }
}
