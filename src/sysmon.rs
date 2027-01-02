//! Zero-sudo Apple Silicon hardware telemetry for the realtime TUI dashboard and `/v1/metrics`.
//!
//! Combines three native macOS user-space sources (zero `sudo` required):
//! 1. **IOKit `IOAccelerator` `PerformanceStatistics`** — GPU device/renderer/tiler utilization %,
//!    system GPU memory in-use/allocated, chip model name, and GPU core count.
//! 2. **`libIOReport.dylib` (`Energy Model` channels via `dlopen`/`dlsym`)** — optional sudoless
//!    GPU, CPU, and ANE power draw in Watts (adapted from `vladkens/macmon`, MIT).
//! 3. **Mach `task_vm_info` + `host_statistics64` + `sysctl` + `NSProcessInfo`** — process dirty
//!    `phys_footprint`, RSS, system Unified RAM used/total, swap usage, and macOS thermal state.

use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Once, OnceLock};
use std::time::Instant;

// =============================================================================
// macOS Mach Task Role + Thread QoS Elevation (youssofal/MTPLX d35f3203)
// =============================================================================

/// Promote the process task category to `TASK_DEFAULT_APPLICATION` (once per process)
/// and elevate the calling inference worker thread to `QOS_CLASS_USER_INTERACTIVE`
/// (kernel priority 46) so macOS does not throttle inference behind concurrent builds.
#[cfg(target_os = "macos")]
pub fn elevate_inference_qos() -> bool {
    const TASK_CATEGORY_POLICY: u32 = 1;
    const TASK_DEFAULT_APPLICATION: i32 = 7;
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    unsafe extern "C" {
        fn task_policy_set(task: u32, flavor: u32, policy_info: *const i32, count: u32) -> i32;
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
    }

    static TASK_ROLE_ONCE: Once = Once::new();
    TASK_ROLE_ONCE.call_once(|| {
        #[allow(deprecated)]
        let task = unsafe { libc::mach_task_self() };
        let role: i32 = TASK_DEFAULT_APPLICATION;
        let _ = unsafe { task_policy_set(task, TASK_CATEGORY_POLICY, &role, 1) };
    });

    let rc = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    rc == 0
}

#[cfg(not(target_os = "macos"))]
pub fn elevate_inference_qos() -> bool {
    false
}

// =============================================================================
// macOS Allocator Pressure Relief, P-Core Detection & Live Memory Pressure
// (clean-room Rust FFI inspired by `haseebeqx/mist`, MIT)
// =============================================================================

/// Ask macOS's default `malloc` zone to immediately return freed/dirty pages to the OS,
/// lowering `phys_footprint` after model load or ephemeral scratch reclamation.
#[cfg(target_os = "macos")]
pub fn release_free_host_memory() -> usize {
    unsafe extern "C" {
        fn malloc_default_zone() -> *mut c_void;
        fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
    }
    unsafe {
        let zone = malloc_default_zone();
        if zone.is_null() {
            0
        } else {
            malloc_zone_pressure_relief(zone, 0)
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn release_free_host_memory() -> usize {
    0
}

/// Detect Apple Silicon Performance-core count (`hw.perflevel0.physicalcpu`), falling back to 4.
#[cfg(target_os = "macos")]
pub fn apple_perf_core_count() -> usize {
    static PERF_CORES: OnceLock<usize> = OnceLock::new();
    *PERF_CORES.get_or_init(|| {
        let mut n: i32 = 0;
        let mut sz = std::mem::size_of::<i32>();
        let name = CString::new("hw.perflevel0.physicalcpu").unwrap();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut n as *mut i32) as *mut c_void,
                &mut sz,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && n > 0 {
            n as usize
        } else {
            4
        }
    })
}

#[cfg(not(target_os = "macos"))]
pub fn apple_perf_core_count() -> usize {
    4
}

static MEM_PRESSURE_LEVEL: AtomicU32 = AtomicU32::new(0);

#[cfg(target_os = "macos")]
extern "C" fn on_macos_memory_pressure(ctx: *mut c_void) {
    const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x2;
    const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x4;
    unsafe extern "C" {
        fn dispatch_source_get_data(source: *mut c_void) -> usize;
    }
    if ctx.is_null() {
        return;
    }
    let flags = unsafe { dispatch_source_get_data(ctx) };
    let level = if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0 {
        2
    } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) != 0 {
        1
    } else {
        0
    };
    MEM_PRESSURE_LEVEL.store(level, Ordering::Relaxed);
}

/// Ensure the live macOS GCD `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` watcher is registered
/// and return the current pressure level: `0 = Normal`, `1 = Warn`, `2 = Critical`.
#[cfg(target_os = "macos")]
pub fn macos_memory_pressure_level() -> u32 {
    static WATCHER_ONCE: Once = Once::new();
    WATCHER_ONCE.call_once(|| {
        const QOS_CLASS_UTILITY: isize = 0x11;
        const DISPATCH_MEMORYPRESSURE_NORMAL: usize = 0x1;
        const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x2;
        const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x4;
        unsafe extern "C" {
            static _dispatch_source_type_memorypressure: c_void;
            fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
            fn dispatch_source_create(
                kind: *const c_void,
                handle: usize,
                mask: usize,
                queue: *mut c_void,
            ) -> *mut c_void;
            fn dispatch_set_context(object: *mut c_void, context: *mut c_void);
            fn dispatch_source_set_event_handler_f(
                source: *mut c_void,
                handler: extern "C" fn(*mut c_void),
            );
            fn dispatch_resume(object: *mut c_void);
        }
        unsafe {
            let q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
            if q.is_null() {
                return;
            }
            let src = dispatch_source_create(
                &_dispatch_source_type_memorypressure as *const c_void,
                0,
                DISPATCH_MEMORYPRESSURE_NORMAL
                    | DISPATCH_MEMORYPRESSURE_WARN
                    | DISPATCH_MEMORYPRESSURE_CRITICAL,
                q,
            );
            if !src.is_null() {
                dispatch_set_context(src, src);
                dispatch_source_set_event_handler_f(src, on_macos_memory_pressure);
                dispatch_resume(src);
            }
        }
    });
    MEM_PRESSURE_LEVEL.load(Ordering::Relaxed)
}

#[cfg(not(target_os = "macos"))]
pub fn macos_memory_pressure_level() -> u32 {
    0
}

pub fn memory_pressure_label(level: u32) -> &'static str {
    match level {
        2 => "Critical",
        1 => "Warn",
        _ => "Normal",
    }
}

// =============================================================================
// Public Snapshot Types
// =============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HwMetrics {
    pub chip_model: String,
    pub gpu_cores: u32,
    pub gpu_device_util_pct: u32,
    pub gpu_renderer_util_pct: u32,
    pub gpu_tiler_util_pct: u32,
    pub gpu_in_use_mem_gb: f64,
    pub gpu_alloc_mem_gb: f64,
    pub gpu_power_w: Option<f64>,
    pub cpu_power_w: Option<f64>,
    pub ane_power_w: Option<f64>,
    pub proc_phys_gb: f64,
    pub proc_rss_gb: f64,
    pub sys_ram_used_gb: f64,
    pub sys_ram_total_gb: f64,
    pub swap_used_gb: f64,
    pub swap_total_gb: f64,
    pub thermal_state: String,
    #[serde(default)]
    pub mem_pressure: String,
    #[serde(default)]
    pub sys_ram_avail_gb: f64,
    #[serde(default)]
    pub nvme_read_mbs: f64,
    #[serde(default)]
    pub nvme_write_mbs: f64,
}

// =============================================================================
// CoreFoundation & IOKit Minimal FFI (Zero External Crate Overhead)
// =============================================================================

type CFTypeRef = *const c_void;
type CFAllocatorRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type CFStringRef = *const c_void;
type CFArrayRef = *const c_void;
type CFNumberRef = *const c_void;
type CFIndex = isize;

const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_CF_NUMBER_SINT64_TYPE: c_int = 4;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: CFTypeRef);
    fn CFStringCreateWithCString(
        alloc: CFAllocatorRef,
        c_str: *const c_char,
        encoding: u32,
    ) -> CFStringRef;
    fn CFStringGetCString(
        the_string: CFStringRef,
        buffer: *mut c_char,
        buffer_size: CFIndex,
        encoding: u32,
    ) -> bool;
    fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(
        number: CFNumberRef,
        the_type: c_int,
        value_ptr: *mut c_void,
    ) -> bool;
    fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
    fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> *const c_void;
    fn CFGetTypeID(cf: CFTypeRef) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFArrayGetTypeID() -> usize;
}

type MachPort = u32;
type IoObject = MachPort;
type IoIterator = IoObject;
type KernReturn = i32;
const K_IORETURN_SUCCESS: KernReturn = 0;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> CFMutableDictionaryRef;
    fn IOServiceGetMatchingServices(
        main_port: MachPort,
        matching: CFMutableDictionaryRef,
        existing: *mut IoIterator,
    ) -> KernReturn;
    fn IOIteratorNext(iterator: IoIterator) -> IoObject;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: CFStringRef,
        allocator: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOObjectRelease(object: IoObject) -> KernReturn;
}

struct CfOwned(CFTypeRef);
impl Drop for CfOwned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

unsafe fn cf_str_new(s: &str) -> Option<CfOwned> {
    let c = CString::new(s).ok()?;
    let ptr = unsafe { CFStringCreateWithCString(ptr::null(), c.as_ptr(), K_CF_STRING_ENCODING_UTF8) };
    if ptr.is_null() {
        None
    } else {
        Some(CfOwned(ptr))
    }
}

unsafe fn cf_str_to_rust(cf: CFTypeRef) -> Option<String> {
    if cf.is_null() || unsafe { CFGetTypeID(cf) != CFStringGetTypeID() } {
        return None;
    }
    let mut buf = [0u8; 256];
    let ok = unsafe {
        CFStringGetCString(
            cf,
            buf.as_mut_ptr() as *mut c_char,
            buf.len() as CFIndex,
            K_CF_STRING_ENCODING_UTF8,
        )
    };
    if ok {
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
        cstr.to_str().ok().map(|s| s.to_string())
    } else {
        None
    }
}

unsafe fn cf_num_to_i64(cf: CFTypeRef) -> Option<i64> {
    if cf.is_null() || unsafe { CFGetTypeID(cf) != CFNumberGetTypeID() } {
        return None;
    }
    let mut val: i64 = 0;
    let ok = unsafe {
        CFNumberGetValue(
            cf,
            K_CF_NUMBER_SINT64_TYPE,
            (&mut val as *mut i64) as *mut c_void,
        )
    };
    if ok { Some(val) } else { None }
}

unsafe fn dict_get_i64(dict: CFDictionaryRef, key: &str) -> Option<i64> {
    let k = unsafe { cf_str_new(key)? };
    let v = unsafe { CFDictionaryGetValue(dict, k.0) };
    unsafe { cf_num_to_i64(v) }
}

// =============================================================================
// Optional libIOReport.dylib Power Sampler (Sudoless, vladkens/macmon pattern)
// =============================================================================

type IoReportSubscriptionRef = *const c_void;
type FnCopyChannelsInGroup = unsafe extern "C" fn(
    group: CFStringRef,
    subgroup: CFStringRef,
    a: u64,
    b: u64,
    c: u64,
) -> CFMutableDictionaryRef;
type FnCreateSubscription = unsafe extern "C" fn(
    a: *const c_void,
    desired_channels: CFMutableDictionaryRef,
    subbed_channels: *mut CFMutableDictionaryRef,
    channel_id: u64,
    b: CFTypeRef,
) -> IoReportSubscriptionRef;
type FnCreateSamples = unsafe extern "C" fn(
    sub: IoReportSubscriptionRef,
    subbed_channels: CFMutableDictionaryRef,
    a: CFTypeRef,
) -> CFDictionaryRef;
type FnCreateSamplesDelta = unsafe extern "C" fn(
    prev: CFDictionaryRef,
    curr: CFDictionaryRef,
    a: CFTypeRef,
) -> CFDictionaryRef;
type FnChannelGetChannelName = unsafe extern "C" fn(item: CFDictionaryRef) -> CFStringRef;
type FnChannelGetUnitLabel = unsafe extern "C" fn(item: CFDictionaryRef) -> CFStringRef;
type FnSimpleGetIntegerValue = unsafe extern "C" fn(item: CFDictionaryRef, idx: i32) -> i64;

struct IoReportPower {
    _lib: *mut c_void,
    sub: IoReportSubscriptionRef,
    subbed_channels: CFMutableDictionaryRef,
    create_samples: FnCreateSamples,
    create_samples_delta: FnCreateSamplesDelta,
    channel_get_name: FnChannelGetChannelName,
    channel_get_unit: FnChannelGetUnitLabel,
    simple_get_int: FnSimpleGetIntegerValue,
    prev_sample: CFDictionaryRef,
    prev_ts: Instant,
}

// SAFETY: `IoReportPower` is only accessed through `&mut self` on a single polling thread.
unsafe impl Send for IoReportPower {}

impl Drop for IoReportPower {
    fn drop(&mut self) {
        unsafe {
            if !self.prev_sample.is_null() {
                CFRelease(self.prev_sample);
            }
            if !self.subbed_channels.is_null() {
                CFRelease(self.subbed_channels as CFTypeRef);
            }
            if !self.sub.is_null() {
                CFRelease(self.sub);
            }
            if !self._lib.is_null() {
                libc::dlclose(self._lib);
            }
        }
    }
}

impl IoReportPower {
    fn try_init() -> Option<Self> {
        unsafe {
            let path = CString::new("/usr/lib/libIOReport.dylib").ok()?;
            let lib = libc::dlopen(path.as_ptr(), libc::RTLD_LAZY);
            if lib.is_null() {
                return None;
            }

            macro_rules! load_sym {
                ($name:literal, $ty:ty) => {{
                    let cname = CString::new($name).ok()?;
                    let sym = libc::dlsym(lib, cname.as_ptr());
                    if sym.is_null() {
                        libc::dlclose(lib);
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, $ty>(sym)
                }};
            }

            let copy_channels =
                load_sym!("IOReportCopyChannelsInGroup", FnCopyChannelsInGroup);
            let create_sub = load_sym!("IOReportCreateSubscription", FnCreateSubscription);
            let create_samples = load_sym!("IOReportCreateSamples", FnCreateSamples);
            let create_samples_delta =
                load_sym!("IOReportCreateSamplesDelta", FnCreateSamplesDelta);
            let channel_get_name =
                load_sym!("IOReportChannelGetChannelName", FnChannelGetChannelName);
            let channel_get_unit =
                load_sym!("IOReportChannelGetUnitLabel", FnChannelGetUnitLabel);
            let simple_get_int =
                load_sym!("IOReportSimpleGetIntegerValue", FnSimpleGetIntegerValue);

            let group_key = cf_str_new("Energy Model")?;
            let channels = copy_channels(group_key.0, ptr::null(), 0, 0, 0);
            if channels.is_null() {
                libc::dlclose(lib);
                return None;
            }
            let _channels_guard = CfOwned(channels as CFTypeRef);

            let mut subbed_channels: CFMutableDictionaryRef = ptr::null_mut();
            let sub = create_sub(ptr::null(), channels, &mut subbed_channels, 0, ptr::null());
            if sub.is_null() || subbed_channels.is_null() {
                if !sub.is_null() {
                    CFRelease(sub);
                }
                if !subbed_channels.is_null() {
                    CFRelease(subbed_channels as CFTypeRef);
                }
                libc::dlclose(lib);
                return None;
            }

            let prev_sample = create_samples(sub, subbed_channels, ptr::null());
            if prev_sample.is_null() {
                CFRelease(subbed_channels as CFTypeRef);
                CFRelease(sub);
                libc::dlclose(lib);
                return None;
            }

            Some(Self {
                _lib: lib,
                sub,
                subbed_channels,
                create_samples,
                create_samples_delta,
                channel_get_name,
                channel_get_unit,
                simple_get_int,
                prev_sample,
                prev_ts: Instant::now(),
            })
        }
    }

    /// Sample `(gpu_watts, cpu_watts, ane_watts)` over the interval since the previous sample.
    fn sample_watts(&mut self) -> (Option<f64>, Option<f64>, Option<f64>) {
        let dt = self.prev_ts.elapsed().as_secs_f64();
        if dt < 0.05 {
            return (None, None, None);
        }
        unsafe {
            let curr = (self.create_samples)(self.sub, self.subbed_channels, ptr::null());
            if curr.is_null() {
                return (None, None, None);
            }
            let delta = (self.create_samples_delta)(self.prev_sample, curr, ptr::null());
            CFRelease(self.prev_sample);
            self.prev_sample = curr;
            self.prev_ts = Instant::now();
            if delta.is_null() {
                return (None, None, None);
            }
            let _delta_guard = CfOwned(delta as CFTypeRef);

            let Some(arr_key) = cf_str_new("IOReportChannels") else {
                return (None, None, None);
            };
            let arr_raw = CFDictionaryGetValue(delta, arr_key.0);
            if arr_raw.is_null() || CFGetTypeID(arr_raw) != CFArrayGetTypeID() {
                return (None, None, None);
            }

            let count = CFArrayGetCount(arr_raw);
            let mut gpu_j = 0.0f64;
            let mut cpu_j = 0.0f64;
            let mut ane_j = 0.0f64;
            let mut seen_gpu = false;
            let mut seen_cpu = false;
            let mut seen_ane = false;

            for i in 0..count {
                let item = CFArrayGetValueAtIndex(arr_raw, i);
                if item.is_null() || CFGetTypeID(item) != CFDictionaryGetTypeID() {
                    continue;
                }
                let Some(name) = cf_str_to_rust((self.channel_get_name)(item)) else {
                    continue;
                };
                let unit = cf_str_to_rust((self.channel_get_unit)(item)).unwrap_or_default();
                let raw_val = (self.simple_get_int)(item, 0);
                if raw_val < 0 {
                    continue;
                }
                let joules = match unit.trim() {
                    "nJ" => raw_val as f64 * 1e-9,
                    "uJ" => raw_val as f64 * 1e-6,
                    "mJ" => raw_val as f64 * 1e-3,
                    "J" => raw_val as f64,
                    _ => continue,
                };
                if name == "GPU Energy" {
                    gpu_j += joules;
                    seen_gpu = true;
                } else if name == "CPU Energy" {
                    cpu_j += joules;
                    seen_cpu = true;
                } else if name.starts_with("ANE") && name.contains("Energy") {
                    ane_j += joules;
                    seen_ane = true;
                }
            }

            (
                seen_gpu.then_some(gpu_j / dt),
                seen_cpu.then_some(cpu_j / dt),
                seen_ane.then_some(ane_j / dt),
            )
        }
    }
}

// =============================================================================
// Mach / Sysctl / NSProcessInfo Samplers
// =============================================================================

/// Current process `(phys_footprint_gb, resident_rss_gb)` via Mach `task_info(TASK_VM_INFO)`.
pub fn process_memory_gb() -> (f64, f64) {
    #[repr(C)]
    struct TaskVmInfoRev1 {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
        min_address: u64,
        max_address: u64,
    }
    const TASK_VM_INFO: u32 = 22;
    let mut info: TaskVmInfoRev1 = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<TaskVmInfoRev1>() / std::mem::size_of::<u32>()) as u32;
    #[allow(deprecated)]
    let task = unsafe { libc::mach_task_self() };
    let kr = unsafe {
        libc::task_info(
            task,
            TASK_VM_INFO,
            (&mut info as *mut TaskVmInfoRev1) as *mut i32,
            &mut count,
        )
    };
    if kr == 0 {
        (
            info.phys_footprint as f64 / 1e9,
            info.resident_size as f64 / 1e9,
        )
    } else {
        (0.0, 0.0)
    }
}

/// System unified memory `(used_gb, total_gb, avail_gb)` via `sysctl hw.memsize` + Mach `host_statistics64`.
/// `avail_gb` uses macOS 16 KiB compressor-aware accounting:
/// `free + purgeable + max(inactive / 2, external_page_count)`
/// (XNU `free_count` already includes `speculative_count`, so speculative pages are not double-counted).
fn system_ram_gb() -> (f64, f64, f64) {
    let mut total_bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let name = CString::new("hw.memsize").unwrap();
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut total_bytes as *mut u64) as *mut c_void,
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || total_bytes == 0 {
        return (0.0, 0.0, 0.0);
    }

    let mut page_size: u64 = 16384;
    let mut ps_len = std::mem::size_of::<u64>();
    let ps_name = CString::new("hw.pagesize").unwrap();
    unsafe {
        libc::sysctlbyname(
            ps_name.as_ptr(),
            (&mut page_size as *mut u64) as *mut c_void,
            &mut ps_len,
            ptr::null_mut(),
            0,
        );
    }

    // `vm_statistics64` layout from `<mach/vm_statistics.h>`
    #[repr(C)]
    #[derive(Default)]
    struct VmStat64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }
    const HOST_VM_INFO64: i32 = 4;
    let mut stat = VmStat64::default();
    let mut count = (std::mem::size_of::<VmStat64>() / std::mem::size_of::<u32>()) as u32;
    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    let kr = unsafe {
        libc::host_statistics64(
            host,
            HOST_VM_INFO64,
            (&mut stat as *mut VmStat64) as *mut i32,
            &mut count,
        )
    };
    let total_gb = total_bytes as f64 / 1_073_741_824.0;
    if kr == 0 {
        // Matches macOS Activity Monitor "Memory Used" = App (internal - purgeable) + Wired + Compressed
        let app_pages = (stat.internal_page_count as u64).saturating_sub(stat.purgeable_count as u64);
        let used_pages = app_pages + stat.wire_count as u64 + stat.compressor_page_count as u64;
        let used_gb = (used_pages * page_size) as f64 / 1_073_741_824.0;
        // XNU `vm_statistics64.free_count` already includes `speculative_count`
        // (per KyaniteLabs/SandRunes PR #516 / llama.cpp#34961), so do not add it again.
        let avail_gb = compute_macos_available_ram_gb(
            stat.free_count,
            stat.inactive_count,
            stat.purgeable_count,
            stat.external_page_count,
            page_size,
            total_gb,
        );
        (used_gb.min(total_gb), total_gb, avail_gb)
    } else {
        (0.0, total_gb, 0.0)
    }
}

/// Compute compressor-aware available Unified RAM in GiB from XNU `vm_statistics64` page counters.
///
/// XNU's `vm_statistics64.free_count` ALREADY includes `speculative_count`, so speculative
/// pages are intentionally omitted here to avoid double-counting available RAM.
#[inline]
pub fn compute_macos_available_ram_gb(
    free_count: u32,
    inactive_count: u32,
    purgeable_count: u32,
    external_page_count: u32,
    page_size: u64,
    total_gb: f64,
) -> f64 {
    let reclaimable = ((inactive_count as u64) >> 1).max(external_page_count as u64);
    let avail_pages = (free_count as u64)
        .saturating_add(purgeable_count as u64)
        .saturating_add(reclaimable);
    let avail_bytes = avail_pages.saturating_mul(page_size);
    (avail_bytes as f64 / 1_073_741_824.0).min(total_gb)
}

/// Live compressor-aware available Unified RAM in GiB on macOS.
pub fn macos_available_ram_gb() -> f64 {
    system_ram_gb().2
}

/// System swap `(used_gb, total_gb)` via `sysctl vm.swapusage`.
fn system_swap_gb() -> (f64, f64) {
    #[repr(C)]
    #[derive(Default)]
    struct XswUsage {
        xsu_total: u64,
        xsu_avail: u64,
        xsu_used: u64,
        xsu_pagesize: u32,
        xsu_encrypted: bool,
    }
    let mut xsw = XswUsage::default();
    let mut len = std::mem::size_of::<XswUsage>();
    let name = CString::new("vm.swapusage").unwrap();
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut xsw as *mut XswUsage) as *mut c_void,
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    if rc == 0 {
        (
            xsw.xsu_used as f64 / 1_073_741_824.0,
            xsw.xsu_total as f64 / 1_073_741_824.0,
        )
    } else {
        (0.0, 0.0)
    }
}

/// macOS thermal pressure state via `NSProcessInfo.processInfo.thermalState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ThermalLevel {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3,
}

/// Live macOS thermal pressure level (`NSProcessInfo.processInfo.thermalState`).
#[cfg(target_os = "macos")]
pub fn current_thermal_level() -> ThermalLevel {
    use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
    let info = NSProcessInfo::processInfo();
    match info.thermalState() {
        NSProcessInfoThermalState::Nominal => ThermalLevel::Nominal,
        NSProcessInfoThermalState::Fair => ThermalLevel::Fair,
        NSProcessInfoThermalState::Serious => ThermalLevel::Serious,
        NSProcessInfoThermalState::Critical => ThermalLevel::Critical,
        _ => ThermalLevel::Nominal,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn current_thermal_level() -> ThermalLevel {
    ThermalLevel::Nominal
}

/// Minimum stepped-down prefill chunk size under RAM or thermal pressure (`warpgrid` `f93a67d052`).
pub const PREFILL_STRESS_MIN_CHUNK: usize = 128;

/// Free-RAM recovery hysteresis (`+0.5 GiB`) to prevent prefill chunk oscillation near threshold.
pub const PREFILL_STRESS_MEM_HYSTERESIS_GB: f64 = 0.5;

/// Default minimum free Unified RAM threshold (`2.0 GiB`) before stepping down prefill chunks.
pub const DEFAULT_PREFILL_MIN_FREE_MEM_GB: f64 = 2.0;

/// Default thermal cooldown duration (`50 ms`) between chunks when `thermalState >= Serious`.
pub const DEFAULT_PREFILL_THERMAL_COOLDOWN_MS: u64 = 50;

/// Recommended prefill chunk size and optional cooldown returned by [`PrefillStressGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunkAction {
    pub chunk_size: usize,
    pub cooldown_ms: u64,
    pub low_mem_throttled: bool,
    pub thermal_throttled: bool,
}

/// Graceful thermal and free-RAM prefill chunk step-down guard (`warpgrid` `f93a67d052`).
///
/// - When available RAM drops below `min_free_mem_gb`, steps chunk size down to
///   `max(128, base_chunk / 4)` (clamped to `<= base_chunk`) and stays stepped down until
///   available RAM recovers to at least `min_free_mem_gb + 0.5 GiB` (`+0.5 GiB` hysteresis).
/// - When `thermalState >= Serious`, steps chunk size down to `max(128, base_chunk / 2)`
///   (clamped to `<= base_chunk`) and requests `thermal_cooldown_ms` cooldown between chunks.
/// - When both conditions hold, applies the stricter chunk size (`chunk / 4`) and cooldown.
#[derive(Debug, Clone)]
pub struct PrefillStressGuard {
    pub min_free_mem_gb: f64,
    pub thermal_cooldown_ms: u64,
    low_mem_active: bool,
}

impl Default for PrefillStressGuard {
    fn default() -> Self {
        Self::new(
            DEFAULT_PREFILL_MIN_FREE_MEM_GB,
            DEFAULT_PREFILL_THERMAL_COOLDOWN_MS,
        )
    }
}

impl PrefillStressGuard {
    pub fn new(min_free_mem_gb: f64, thermal_cooldown_ms: u64) -> Self {
        let clean_min = if min_free_mem_gb.is_finite() && min_free_mem_gb > 0.0 {
            min_free_mem_gb
        } else {
            DEFAULT_PREFILL_MIN_FREE_MEM_GB
        };
        Self {
            min_free_mem_gb: clean_min,
            thermal_cooldown_ms,
            low_mem_active: false,
        }
    }

    #[inline]
    pub fn is_low_mem_active(&self) -> bool {
        self.low_mem_active
    }

    pub fn reset(&mut self) {
        self.low_mem_active = false;
    }

    /// Evaluate prefill chunk step-down and thermal cooldown for explicit `(avail_mem_gb, thermal)`.
    pub fn evaluate(
        &mut self,
        base_chunk: usize,
        avail_mem_gb: f64,
        thermal: ThermalLevel,
    ) -> PrefillChunkAction {
        if avail_mem_gb.is_finite() {
            if !self.low_mem_active && avail_mem_gb < self.min_free_mem_gb {
                self.low_mem_active = true;
            } else if self.low_mem_active
                && avail_mem_gb >= self.min_free_mem_gb + PREFILL_STRESS_MEM_HYSTERESIS_GB
            {
                self.low_mem_active = false;
            }
        }

        let thermal_throttled = thermal >= ThermalLevel::Serious;
        let low_mem_throttled = self.low_mem_active;

        let mut chunk_size = base_chunk;
        if thermal_throttled {
            let half = (base_chunk / 2)
                .max(PREFILL_STRESS_MIN_CHUNK)
                .min(base_chunk);
            chunk_size = chunk_size.min(half);
        }
        if low_mem_throttled {
            let quarter = (base_chunk / 4)
                .max(PREFILL_STRESS_MIN_CHUNK)
                .min(base_chunk);
            chunk_size = chunk_size.min(quarter);
        }

        let cooldown_ms = if thermal_throttled {
            self.thermal_cooldown_ms
        } else {
            0
        };

        PrefillChunkAction {
            chunk_size,
            cooldown_ms,
            low_mem_throttled,
            thermal_throttled,
        }
    }

    /// Evaluate prefill chunk step-down against live macOS available Unified RAM and thermal state.
    pub fn evaluate_live(&mut self, base_chunk: usize) -> PrefillChunkAction {
        self.evaluate(base_chunk, macos_available_ram_gb(), current_thermal_level())
    }
}

/// macOS thermal pressure state label via `NSProcessInfo.processInfo.thermalState`.
fn thermal_state_label() -> String {
    match current_thermal_level() {
        ThermalLevel::Nominal => "Nominal".to_string(),
        ThermalLevel::Fair => "Fair".to_string(),
        ThermalLevel::Serious => "Serious".to_string(),
        ThermalLevel::Critical => "Critical".to_string(),
    }
}

/// Current process cumulative `(diskio_bytes_read, diskio_bytes_written)` via sudoless
/// `proc_pid_rusage(getpid(), RUSAGE_INFO_V4, ...)` (vladkens/macmon pattern).
#[cfg(target_os = "macos")]
pub fn process_diskio_bytes() -> Option<(u64, u64)> {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let pid = unsafe { libc::getpid() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4) as *mut libc::rusage_info_t,
        )
    };
    if rc == 0 {
        Some((info.ri_diskio_bytesread, info.ri_diskio_byteswritten))
    } else {
        None
    }
}

#[cfg(not(target_os = "macos"))]
pub fn process_diskio_bytes() -> Option<(u64, u64)> {
    None
}

/// Compute live `(read_mbs, write_mbs)` in decimal MB/s from consecutive cumulative byte
/// counters and elapsed seconds using `saturating_sub`.
pub fn compute_nvme_mbs(
    prev_read: u64,
    prev_write: u64,
    curr_read: u64,
    curr_write: u64,
    dt_secs: f64,
) -> (f64, f64) {
    if !dt_secs.is_finite() || dt_secs <= 0.0 {
        return (0.0, 0.0);
    }
    let dr = curr_read.saturating_sub(prev_read) as f64;
    let dw = curr_write.saturating_sub(prev_write) as f64;
    let denom = 1_000_000.0 * dt_secs;
    (dr / denom, dw / denom)
}

/// Query IOKit `IOAccelerator` `PerformanceStatistics` via single-key
/// `IORegistryEntryCreateCFProperty` (zero sudo, avoids copying full IOKit dict every tick).
fn sample_io_accelerator() -> (String, u32, u32, u32, u32, f64, f64) {
    static STATIC_GPU_INFO: OnceLock<(String, u32)> = OnceLock::new();

    let mut dev_util = 0u32;
    let mut ren_util = 0u32;
    let mut til_util = 0u32;
    let mut in_use_gb = 0.0f64;
    let mut alloc_gb = 0.0f64;

    let cached_static = STATIC_GPU_INFO.get().cloned();
    let mut model = cached_static
        .as_ref()
        .map(|(m, _)| m.clone())
        .unwrap_or_default();
    let mut cores = cached_static.as_ref().map(|(_, c)| *c).unwrap_or(0);

    unsafe {
        let Ok(svc_name) = CString::new("IOAccelerator") else {
            return (model, cores, dev_util, ren_util, til_util, in_use_gb, alloc_gb);
        };
        let matching = IOServiceMatching(svc_name.as_ptr());
        if matching.is_null() {
            return (model, cores, dev_util, ren_util, til_util, in_use_gb, alloc_gb);
        }
        let mut iter: IoIterator = 0;
        if IOServiceGetMatchingServices(0, matching, &mut iter) != K_IORETURN_SUCCESS {
            return (model, cores, dev_util, ren_util, til_util, in_use_gb, alloc_gb);
        }

        let ps_key = cf_str_new("PerformanceStatistics");
        let need_static = cached_static.is_none();
        let model_key = if need_static { cf_str_new("model") } else { None };
        let cores_key = if need_static {
            cf_str_new("gpu-core-count")
        } else {
            None
        };

        let mut serv = IOIteratorNext(iter);
        while serv != 0 {
            if need_static {
                if model.is_empty()
                    && let Some(ref mk) = model_key
                {
                    let raw = IORegistryEntryCreateCFProperty(serv, mk.0, ptr::null(), 0);
                    if !raw.is_null() {
                        let guard = CfOwned(raw);
                        if let Some(m) = cf_str_to_rust(guard.0) {
                            model = m;
                        }
                    }
                }
                if cores == 0
                    && let Some(ref ck) = cores_key
                {
                    let raw = IORegistryEntryCreateCFProperty(serv, ck.0, ptr::null(), 0);
                    if !raw.is_null() {
                        let guard = CfOwned(raw);
                        if let Some(c) = cf_num_to_i64(guard.0) {
                            cores = c.max(0) as u32;
                        }
                    }
                }
            }

            if let Some(ref pk) = ps_key {
                let ps_raw = IORegistryEntryCreateCFProperty(serv, pk.0, ptr::null(), 0);
                if !ps_raw.is_null() {
                    let ps_guard = CfOwned(ps_raw);
                    if CFGetTypeID(ps_guard.0) == CFDictionaryGetTypeID() {
                        let ps = ps_guard.0 as CFDictionaryRef;
                        if let Some(v) = dict_get_i64(ps, "Device Utilization %") {
                            dev_util = v.clamp(0, 100) as u32;
                        }
                        if let Some(v) = dict_get_i64(ps, "Renderer Utilization %") {
                            ren_util = v.clamp(0, 100) as u32;
                        }
                        if let Some(v) = dict_get_i64(ps, "Tiler Utilization %") {
                            til_util = v.clamp(0, 100) as u32;
                        }
                        if let Some(v) = dict_get_i64(ps, "In use system memory") {
                            in_use_gb = v.max(0) as f64 / 1e9;
                        }
                        if let Some(v) = dict_get_i64(ps, "Alloc system memory") {
                            alloc_gb = v.max(0) as f64 / 1e9;
                        }
                        IOObjectRelease(serv);
                        break;
                    }
                }
            }
            IOObjectRelease(serv);
            serv = IOIteratorNext(iter);
        }
        IOObjectRelease(iter);
    }

    if cached_static.is_none() && (!model.is_empty() || cores > 0) {
        let _ = STATIC_GPU_INFO.set((model.clone(), cores));
    }

    (model, cores, dev_util, ren_util, til_util, in_use_gb, alloc_gb)
}

// =============================================================================
// Stateful Monitor
// =============================================================================

pub struct SysMonitor {
    ioreport: Option<IoReportPower>,
    last_gpu_w: Option<f64>,
    last_cpu_w: Option<f64>,
    last_ane_w: Option<f64>,
    prev_diskio: Option<(u64, u64, Instant)>,
    last_nvme_read_mbs: f64,
    last_nvme_write_mbs: f64,
}

impl SysMonitor {
    pub fn new() -> Self {
        let prev_diskio = process_diskio_bytes().map(|(r, w)| (r, w, Instant::now()));
        Self {
            ioreport: IoReportPower::try_init(),
            last_gpu_w: None,
            last_cpu_w: None,
            last_ane_w: None,
            prev_diskio,
            last_nvme_read_mbs: 0.0,
            last_nvme_write_mbs: 0.0,
        }
    }

    pub fn sample(&mut self) -> HwMetrics {
        let (chip_model, gpu_cores, gpu_device_util_pct, gpu_renderer_util_pct, gpu_tiler_util_pct, gpu_in_use_mem_gb, gpu_alloc_mem_gb) =
            sample_io_accelerator();
        let (proc_phys_gb, proc_rss_gb) = process_memory_gb();
        let (sys_ram_used_gb, sys_ram_total_gb, sys_ram_avail_gb) = system_ram_gb();
        let (swap_used_gb, swap_total_gb) = system_swap_gb();
        let thermal_state = thermal_state_label();
        let mem_pressure = memory_pressure_label(macos_memory_pressure_level()).to_string();

        if let Some((curr_r, curr_w)) = process_diskio_bytes() {
            let now = Instant::now();
            if let Some((prev_r, prev_w, prev_ts)) = self.prev_diskio {
                let dt = now.saturating_duration_since(prev_ts).as_secs_f64();
                if dt >= 0.01 {
                    let (rm, wm) = compute_nvme_mbs(prev_r, prev_w, curr_r, curr_w, dt);
                    self.last_nvme_read_mbs = rm;
                    self.last_nvme_write_mbs = wm;
                    self.prev_diskio = Some((curr_r, curr_w, now));
                }
            } else {
                self.prev_diskio = Some((curr_r, curr_w, now));
            }
        }

        if let Some(ref mut ior) = self.ioreport {
            let (gw, cw, aw) = ior.sample_watts();
            if gw.is_some() {
                self.last_gpu_w = gw;
            }
            if cw.is_some() {
                self.last_cpu_w = cw;
            }
            if aw.is_some() {
                self.last_ane_w = aw;
            }
        }

        HwMetrics {
            chip_model,
            gpu_cores,
            gpu_device_util_pct,
            gpu_renderer_util_pct,
            gpu_tiler_util_pct,
            gpu_in_use_mem_gb,
            gpu_alloc_mem_gb,
            gpu_power_w: self.last_gpu_w,
            cpu_power_w: self.last_cpu_w,
            ane_power_w: self.last_ane_w,
            proc_phys_gb,
            proc_rss_gb,
            sys_ram_used_gb,
            sys_ram_total_gb,
            swap_used_gb,
            swap_total_gb,
            thermal_state,
            mem_pressure,
            sys_ram_avail_gb,
            nvme_read_mbs: self.last_nvme_read_mbs,
            nvme_write_mbs: self.last_nvme_write_mbs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sys_monitor_samples_memory_and_thermal_safely() {
        let mut mon = SysMonitor::new();
        let m = mon.sample();
        assert!(m.sys_ram_total_gb >= 0.0);
        assert!(m.proc_rss_gb >= 0.0);
        assert!(!m.thermal_state.is_empty());
        assert!(m.gpu_device_util_pct <= 100);
        assert!(m.nvme_read_mbs >= 0.0 && m.nvme_read_mbs.is_finite());
        assert!(m.nvme_write_mbs >= 0.0 && m.nvme_write_mbs.is_finite());
    }

    #[test]
    fn proc_pid_rusage_nvme_sampling_and_rate_math() {
        // Live syscall succeeds on macOS and returns non-decreasing counters.
        #[cfg(target_os = "macos")]
        {
            let first = process_diskio_bytes().expect("proc_pid_rusage RUSAGE_INFO_V4 must succeed");
            let second = process_diskio_bytes().expect("second proc_pid_rusage must succeed");
            assert!(second.0 >= first.0);
            assert!(second.1 >= first.1);
        }

        // Exact rate calculation & saturating_sub under counter regression / zero dt.
        let (r, w) = compute_nvme_mbs(10_000_000, 2_000_000, 60_000_000, 14_500_000, 0.5);
        assert!((r - 100.0).abs() < 1e-6);
        assert!((w - 25.0).abs() < 1e-6);

        let (r_reg, w_reg) = compute_nvme_mbs(50_000_000, 10_000_000, 10_000_000, 0, 1.0);
        assert_eq!((r_reg, w_reg), (0.0, 0.0));
        assert_eq!(compute_nvme_mbs(0, 0, 1_000_000, 1_000_000, 0.0), (0.0, 0.0));
        assert_eq!(compute_nvme_mbs(0, 0, 1_000_000, 1_000_000, f64::NAN), (0.0, 0.0));
    }

    #[test]
    fn elevate_inference_qos_succeeds_on_macos() {
        #[cfg(target_os = "macos")]
        assert!(elevate_inference_qos());
    }

    #[test]
    fn macos_pressure_relief_pcores_and_avail_ram_work() {
        let pcores = apple_perf_core_count();
        assert!((1..=64).contains(&pcores));
        let lvl = macos_memory_pressure_level();
        assert!(lvl <= 2);
        assert!(matches!(memory_pressure_label(lvl), "Normal" | "Warn" | "Critical"));
        let _reclaimed = release_free_host_memory();
        let avail = macos_available_ram_gb();
        assert!(avail >= 0.0 && avail.is_finite());
    }

    #[test]
    fn macos_available_ram_does_not_double_count_speculative_pages() {
        // 16 KiB Apple Silicon pages: 65_536 pages == 1.0 GiB.
        const PAGE: u64 = 16_384;
        const ONE_GIB_PAGES: u32 = 65_536;

        // free_count = 4 GiB (which in XNU already contains e.g. 2 GiB speculative pages),
        // inactive_count = 6 GiB (inactive >> 1 == 3 GiB), purgeable = 1 GiB, external = 2 GiB.
        // Expected available = 4 + 1 + max(3, 2) = 8.0 GiB (NOT 10.0 GiB with double-counted spec).
        let avail = compute_macos_available_ram_gb(
            4 * ONE_GIB_PAGES,
            6 * ONE_GIB_PAGES,
            ONE_GIB_PAGES,
            2 * ONE_GIB_PAGES,
            PAGE,
            24.0,
        );
        assert!((avail - 8.0).abs() < 1e-9, "expected 8.0 GiB, got {avail}");

        // When external_page_count exceeds inactive/2, external_page_count wins cleanly.
        let avail_ext = compute_macos_available_ram_gb(
            2 * ONE_GIB_PAGES,
            2 * ONE_GIB_PAGES, // inactive >> 1 == 1 GiB
            ONE_GIB_PAGES,
            5 * ONE_GIB_PAGES, // external == 5 GiB > 1 GiB
            PAGE,
            24.0,
        );
        assert!((avail_ext - 8.0).abs() < 1e-9, "expected 8.0 GiB, got {avail_ext}");

        // Output is clamped to total_gb.
        let clamped = compute_macos_available_ram_gb(
            20 * ONE_GIB_PAGES,
            10 * ONE_GIB_PAGES,
            5 * ONE_GIB_PAGES,
            5 * ONE_GIB_PAGES,
            PAGE,
            16.0,
        );
        assert!((clamped - 16.0).abs() < 1e-9, "expected clamped 16.0 GiB, got {clamped}");
    }

    #[test]
    fn prefill_stress_guard_steps_down_on_low_ram_hysteresis_and_thermal_pressure() {
        let mut guard = PrefillStressGuard::new(2.0, 75);

        // 1. Nominal + ample RAM -> full chunk, zero cooldown.
        let a0 = guard.evaluate(2048, 4.0, ThermalLevel::Nominal);
        assert_eq!(a0.chunk_size, 2048);
        assert_eq!(a0.cooldown_ms, 0);
        assert!(!a0.low_mem_throttled);
        assert!(!a0.thermal_throttled);

        // 2. Fair thermal stays unthrottled; Serious halves chunk and requests cooldown.
        let a_fair = guard.evaluate(2048, 4.0, ThermalLevel::Fair);
        assert_eq!(a_fair.chunk_size, 2048);
        assert_eq!(a_fair.cooldown_ms, 0);

        let a_serious = guard.evaluate(2048, 4.0, ThermalLevel::Serious);
        assert_eq!(a_serious.chunk_size, 1024);
        assert_eq!(a_serious.cooldown_ms, 75);
        assert!(a_serious.thermal_throttled);
        assert!(!a_serious.low_mem_throttled);

        // 3. Low free RAM (< 2.0 GiB) steps down to max(128, chunk / 4) = 512.
        let a_low = guard.evaluate(2048, 1.8, ThermalLevel::Nominal);
        assert_eq!(a_low.chunk_size, 512);
        assert_eq!(a_low.cooldown_ms, 0);
        assert!(a_low.low_mem_throttled);
        assert!(guard.is_low_mem_active());

        // 4. +0.5 GiB hysteresis: at 2.2 GiB (< 2.5 GiB) stays throttled; at 2.5 GiB recovers!
        let a_hyst_hold = guard.evaluate(2048, 2.2, ThermalLevel::Nominal);
        assert_eq!(a_hyst_hold.chunk_size, 512);
        assert!(a_hyst_hold.low_mem_throttled);

        let a_hyst_clear = guard.evaluate(2048, 2.5, ThermalLevel::Nominal);
        assert_eq!(a_hyst_clear.chunk_size, 2048);
        assert!(!a_hyst_clear.low_mem_throttled);
        assert!(!guard.is_low_mem_active());

        // 5. Combined low RAM + Critical thermal applies stricter chunk/4 AND cooldown, with 128 floor.
        let a_both = guard.evaluate(256, 1.0, ThermalLevel::Critical);
        assert_eq!(a_both.chunk_size, PREFILL_STRESS_MIN_CHUNK);
        assert_eq!(a_both.cooldown_ms, 75);
        assert!(a_both.low_mem_throttled);
        assert!(a_both.thermal_throttled);

        // 6. Never inflates chunks smaller than 128.
        let a_tiny = guard.evaluate(64, 1.0, ThermalLevel::Serious);
        assert_eq!(a_tiny.chunk_size, 64);
        assert_eq!(a_tiny.cooldown_ms, 75);
    }
}
