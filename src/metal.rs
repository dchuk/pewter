use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::Pod;
use objc2::Message;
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

/// Embedded Apple10/M5 INT8 prefill + portable reference Metal shader source.
pub const INT8_PREFILL_SHADER_SOURCE: &str = include_str!("../shaders/int8_prefill.metal");

/// Parse a macOS product version string (e.g. `"26.5.1"`, `"27.0"`, `"15.4"`) into its major version.
pub fn parse_macos_major_version(ver: &str) -> u32 {
    ver.trim()
        .split('.')
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
}

/// Query the running macOS product major version (e.g. `15`, `26`, `27`) via
/// `sysctlbyname("kern.osproductversion")` without spawning `sw_vers`, cached in a `OnceLock`.
/// Returns `0` on non-macOS platforms or if the syscall fails.
pub fn macos_major_version() -> u32 {
    static MACOS_MAJOR: OnceLock<u32> = OnceLock::new();
    *MACOS_MAJOR.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let mut buf = [0u8; 64];
            let mut len = buf.len();
            let name = c"kern.osproductversion";
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    buf.as_mut_ptr() as *mut c_void,
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && len > 0 {
                let end = buf[..len.min(buf.len())]
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or_else(|| len.min(buf.len()));
                if let Ok(ver) = std::str::from_utf8(&buf[..end]) {
                    return parse_macos_major_version(ver);
                }
            }
            0
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    })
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

/// Default GPU command-buffer wait timeout in seconds (`PEWTER_GPU_TIMEOUT_SECS`, `0` disables).
pub const DEFAULT_GPU_TIMEOUT_SECS: u64 = 60;

/// Small-buffer threshold (`1 MiB`): buffers `<= 1 MiB` route into the dedicated small-buffer
/// `MTLResidencySet` partition instead of static weight or dynamic KV/scratch partitions.
pub const SMALL_BUFFER_RESIDENCY_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Static weight partition seal threshold (`1 GiB`): once a static weight `MTLResidencySet`
/// reaches `>= 1 GiB`, it is sealed and subsequent static weights spill into a new balanced
/// static partition (`ashhart/TensorFold` PR #10424).
pub const STATIC_PARTITION_SEAL_BYTES: usize = 1024 * 1024 * 1024;

/// Logical partition kind inside Pewter's partitioned `MTLResidencySet` pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyPartitionKind {
    StaticWeight,
    Dynamic,
    Small,
}

/// Result of waiting on a Metal command buffer under bounded timeout protection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuWaitOutcome {
    Completed,
    Error,
    TimedOut,
}

/// Process-wide atomic flag flipped to `true` when a Metal 4 command buffer times out and is
/// quarantined (`zach0028/oxil` PR #90); subsequent command buffers route to the independent
/// Metal 3 fallback `MTLCommandQueue`.
static METAL4_DEMOTED: AtomicBool = AtomicBool::new(false);

/// Total number of Metal command buffer waits that tripped `PEWTER_GPU_TIMEOUT_SECS`.
static GPU_TIMEOUT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Process-wide flag set whenever any Metal command buffer finishes with `GpuWaitOutcome::Error`
/// or `GpuWaitOutcome::TimedOut`, so checkpointing / inference paths never persist poisoned state.
static HAD_GPU_ERROR: AtomicBool = AtomicBool::new(false);

/// Total number of GPU command-buffer error or timeout events observed in this process.
static GPU_ERROR_COUNT: AtomicU64 = AtomicU64::new(0);

/// Most recent GPU command-buffer error or timeout diagnostic message.
static LAST_GPU_ERROR: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn record_gpu_error(msg: String) {
    HAD_GPU_ERROR.store(true, Ordering::Release);
    GPU_ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
    let slot = LAST_GPU_ERROR.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(msg);
    }
}

/// Returns `true` if any Metal command buffer has failed (`GpuWaitOutcome::Error`) or timed out
/// (`GpuWaitOutcome::TimedOut`) since process start or the last [`clear_gpu_error()`].
#[inline]
pub fn had_gpu_error() -> bool {
    HAD_GPU_ERROR.load(Ordering::Acquire)
}

/// Returns the most recent Metal command-buffer error or timeout message, if any.
pub fn last_gpu_error() -> Option<String> {
    LAST_GPU_ERROR
        .get()
        .and_then(|m| m.lock().ok().and_then(|g| g.clone()))
}

/// Total number of Metal command-buffer errors and timeouts recorded in this process.
#[inline]
pub fn gpu_error_count() -> u64 {
    GPU_ERROR_COUNT.load(Ordering::Relaxed)
}

/// Clear the recorded GPU error latch (`had_gpu_error()` -> `false`, `last_gpu_error()` -> `None`).
pub fn clear_gpu_error() {
    HAD_GPU_ERROR.store(false, Ordering::Release);
    if let Some(slot) = LAST_GPU_ERROR.get()
        && let Ok(mut guard) = slot.lock()
    {
        *guard = None;
    }
}

fn format_cb_error(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> String {
    if let Some(err) = cb.error() {
        format!(
            "Metal command buffer error (status={:?}): {}",
            cb.status(),
            err.localizedDescription()
        )
    } else {
        format!("Metal command buffer failed (status={:?})", cb.status())
    }
}

pub(crate) fn outcome_to_checked_result(
    outcome: GpuWaitOutcome,
    detail: Option<String>,
) -> Result<(), String> {
    match outcome {
        GpuWaitOutcome::Completed => Ok(()),
        GpuWaitOutcome::Error => Err(detail
            .unwrap_or_else(|| "Metal command buffer completed with GPU error status".to_string())),
        GpuWaitOutcome::TimedOut => Err(detail
            .unwrap_or_else(|| "Metal command buffer timed out and was quarantined".to_string())),
    }
}

/// Process-lifetime quarantine holding timed-out `MTLCommandBuffer` handles so Metal / GPU
/// hardware never hits a use-after-free if an unresponsive command buffer finishes late.
struct QuarantinedCommandBuffer {
    _cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

unsafe impl Send for QuarantinedCommandBuffer {}
unsafe impl Sync for QuarantinedCommandBuffer {}

static QUARANTINED_CBS: OnceLock<Mutex<Vec<QuarantinedCommandBuffer>>> = OnceLock::new();

/// Parse `PEWTER_GPU_TIMEOUT_SECS` (`"0"` -> `Some(None)` disabled; positive integer -> `Some(Some(Duration))`).
pub(crate) fn parse_gpu_timeout_secs(raw: &str) -> Option<Option<Duration>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let secs = trimmed.parse::<u64>().ok()?;
    if secs == 0 {
        Some(None)
    } else {
        Some(Some(Duration::from_secs(secs)))
    }
}

/// Configured GPU wait timeout (`PEWTER_GPU_TIMEOUT_SECS`, default `60` s, `0` disables).
pub fn gpu_timeout_duration() -> Option<Duration> {
    static TIMEOUT: OnceLock<Option<Duration>> = OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        std::env::var("PEWTER_GPU_TIMEOUT_SECS")
            .ok()
            .and_then(|v| parse_gpu_timeout_secs(&v))
            .unwrap_or(Some(Duration::from_secs(DEFAULT_GPU_TIMEOUT_SECS)))
    })
}

/// Returns `true` if Metal 4 has been demoted to the independent Metal 3 fallback queue after
/// a command-buffer timeout/quarantine event.
#[inline]
pub fn is_metal4_demoted() -> bool {
    METAL4_DEMOTED.load(Ordering::Acquire)
}

/// Total number of quarantined GPU timeouts observed in this process.
#[inline]
pub fn gpu_timeout_count() -> u64 {
    GPU_TIMEOUT_COUNT.load(Ordering::Relaxed)
}

fn quarantine_and_demote_cb(cb: &ProtocolObject<dyn MTLCommandBuffer>, waited: Duration) {
    let retained = cb.retain();
    let quarantine = QUARANTINED_CBS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut vec) = quarantine.lock() {
        vec.push(QuarantinedCommandBuffer { _cb: retained });
    }
    let count = GPU_TIMEOUT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    let was_demoted = METAL4_DEMOTED.swap(true, Ordering::AcqRel);
    let msg = format!(
        "Metal command buffer timed out after {:.1}s (status={:?}, count={count}); \
         quarantined handle for process lifetime{}",
        waited.as_secs_f64(),
        cb.status(),
        if was_demoted {
            " (Metal 3 fallback already active)"
        } else {
            " and demoted to independent Metal 3 command queue"
        }
    );
    eprintln!("[pewter] WARNING: {msg}");
    record_gpu_error(msg);
}

/// Deterministic, lock-free-compatible state machine modeling GPU timeout detection,
/// process-lifetime handle quarantine, and atomic Metal 4 -> Metal 3 fallback demotion.
#[derive(Debug)]
pub(crate) struct GpuTimeoutDemotionMachine<H> {
    demoted: AtomicBool,
    timeout_count: AtomicU64,
    quarantine: Mutex<Vec<H>>,
}

impl<H> GpuTimeoutDemotionMachine<H> {
    pub(crate) fn new() -> Self {
        Self {
            demoted: AtomicBool::new(false),
            timeout_count: AtomicU64::new(0),
            quarantine: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    pub(crate) fn is_demoted(&self) -> bool {
        self.demoted.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn timeout_count(&self) -> u64 {
        self.timeout_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn quarantined_len(&self) -> usize {
        self.quarantine.lock().map(|v| v.len()).unwrap_or(0)
    }

    /// Select which queue generation should issue the next command buffer (`3` after demotion,
    /// `4` while Metal 4 is healthy).
    #[inline]
    pub(crate) fn active_queue_gen(&self, metal4_supported: bool) -> u8 {
        if metal4_supported && !self.is_demoted() {
            4
        } else {
            3
        }
    }

    /// Record completion or timeout for a handle `h`; on timeout, moves `h` into the
    /// process-lifetime quarantine vector and atomically marks Metal 4 demoted.
    pub(crate) fn record_wait_outcome(&self, outcome: GpuWaitOutcome, handle: H) -> GpuWaitOutcome {
        if outcome == GpuWaitOutcome::TimedOut {
            if let Ok(mut vec) = self.quarantine.lock() {
                vec.push(handle);
            }
            self.timeout_count.fetch_add(1, Ordering::Relaxed);
            self.demoted.store(true, Ordering::Release);
        }
        outcome
    }
}

#[inline]
fn finalize_cb_wait(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> GpuWaitOutcome {
    cb.waitUntilCompleted();
    if cb.status() == MTLCommandBufferStatus::Error || cb.error().is_some() {
        let msg = format_cb_error(cb);
        eprintln!("[pewter] ERROR: {msg}");
        record_gpu_error(msg);
        GpuWaitOutcome::Error
    } else {
        GpuWaitOutcome::Completed
    }
}

/// Wait for `cb` using awake-CPU polling when `wait_awake_for_resident(is_resident)` is true,
/// else sleep-polling under the bounded `PEWTER_GPU_TIMEOUT_SECS` watchdog (or blocking
/// `waitUntilCompleted()` when `PEWTER_GPU_TIMEOUT_SECS=0`).
///
/// Any GPU error or timeout is logged and latched into [`had_gpu_error()`] / [`last_gpu_error()`].
#[inline]
pub fn wait_command_buffer_if(cb: &ProtocolObject<dyn MTLCommandBuffer>, is_resident: bool) {
    let _ = wait_command_buffer_with_mode_and_timeout(
        cb,
        wait_awake_for_resident(is_resident),
        gpu_timeout_duration(),
    );
}

/// Checked variant of [`wait_command_buffer_if`] that propagates GPU command-buffer errors and
/// timeouts as `Err(String)` (while also latching [`had_gpu_error()`] / [`last_gpu_error()`]).
#[inline]
pub fn wait_command_buffer_if_checked(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    is_resident: bool,
) -> Result<(), String> {
    let outcome = wait_command_buffer_with_mode_and_timeout(
        cb,
        wait_awake_for_resident(is_resident),
        gpu_timeout_duration(),
    );
    outcome_to_checked_result(outcome, last_gpu_error())
}

#[inline]
fn wait_command_buffer_with_mode(cb: &ProtocolObject<dyn MTLCommandBuffer>, awake: bool) {
    let _ = wait_command_buffer_with_mode_and_timeout(cb, awake, gpu_timeout_duration());
}

fn wait_command_buffer_with_mode_and_timeout(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    awake: bool,
    timeout: Option<Duration>,
) -> GpuWaitOutcome {
    let initial = cb.status();
    if matches!(
        initial,
        MTLCommandBufferStatus::NotEnqueued
            | MTLCommandBufferStatus::Completed
            | MTLCommandBufferStatus::Error
    ) {
        return finalize_cb_wait(cb);
    }

    let start = Instant::now();
    if awake {
        let spin_cap = match timeout {
            Some(limit) => WAIT_AWAKE_SPIN_CAP.min(limit),
            None => WAIT_AWAKE_SPIN_CAP,
        };
        let mut spins: u32 = 0;
        loop {
            let status = cb.status();
            if matches!(
                status,
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ) {
                return finalize_cb_wait(cb);
            }
            spins = spins.wrapping_add(1);
            if (spins & 0x3FF) == 0 && start.elapsed() >= spin_cap {
                break;
            }
            std::hint::spin_loop();
        }
    }

    let Some(max_wait) = timeout else {
        return finalize_cb_wait(cb);
    };

    // Bounded sleep-polling watchdog after the awake spin threshold: guarantees we never hang
    // indefinitely on a wedged Metal 4 command buffer, quarantining it and demoting to Metal 3.
    let mut poll_sleep = Duration::from_micros(100);
    let max_poll_sleep = Duration::from_millis(2);
    loop {
        let status = cb.status();
        if matches!(
            status,
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) {
            return finalize_cb_wait(cb);
        }
        let elapsed = start.elapsed();
        if elapsed >= max_wait {
            quarantine_and_demote_cb(cb, elapsed);
            return GpuWaitOutcome::TimedOut;
        }
        let rem = max_wait.saturating_sub(elapsed);
        std::thread::sleep(poll_sleep.min(rem));
        if poll_sleep < max_poll_sleep {
            poll_sleep = (poll_sleep * 2).min(max_poll_sleep);
        }
    }
}

/// Wait for a committed Metal command buffer to complete.
///
/// When [`wait_awake_enabled()`] is `true`, spins tightly with `std::hint::spin_loop()`
/// checking `cb.status()` until `Completed` or `Error` (capped at `250 ms` so long
/// multi-second prefills fall back to sleeping), then calls `cb.waitUntilCompleted()`
/// to synchronize Metal's completion barriers and error state.
/// When `false`, delegates directly to `cb.waitUntilCompleted()` with zero overhead.
///
/// Any GPU error or timeout is logged and latched into [`had_gpu_error()`] / [`last_gpu_error()`].
#[inline]
pub fn wait_command_buffer(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
    wait_command_buffer_with_mode(cb, wait_awake_enabled());
}

/// Checked variant of [`wait_command_buffer`] returning `Err(String)` on `GpuWaitOutcome::Error`
/// or `GpuWaitOutcome::TimedOut` (while latching [`had_gpu_error()`] / [`last_gpu_error()`]).
#[inline]
pub fn wait_command_buffer_checked(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Result<(), String> {
    let outcome = wait_command_buffer_with_mode_and_timeout(
        cb,
        wait_awake_enabled(),
        gpu_timeout_duration(),
    );
    outcome_to_checked_result(outcome, last_gpu_error())
}

// =============================================================================
// MTLBinaryArchive Size Cap (64 MiB default, `Strata` #12554)
// =============================================================================

/// Default maximum `MTLBinaryArchive` file size in MiB (`PEWTER_BINARY_ARCHIVE_MAX_MIB`,
/// default `64` MiB; `0` disables archive persistence) to prevent multi-GB startup Malloc bloat.
pub const DEFAULT_BINARY_ARCHIVE_MAX_MIB: usize = 64;

pub(crate) fn parse_binary_archive_max_bytes(raw: &str) -> Option<u64> {
    let mib = raw.trim().parse::<u64>().ok()?;
    Some(mib.saturating_mul(1024 * 1024))
}

/// Configured `MTLBinaryArchive` cap in bytes (`PEWTER_BINARY_ARCHIVE_MAX_MIB`, default `64` MiB).
pub fn binary_archive_max_bytes() -> u64 {
    std::env::var("PEWTER_BINARY_ARCHIVE_MAX_MIB")
        .ok()
        .and_then(|v| parse_binary_archive_max_bytes(&v))
        .unwrap_or((DEFAULT_BINARY_ARCHIVE_MAX_MIB as u64) * 1024 * 1024)
}

/// Validate an existing `MTLBinaryArchive` file against `max_bytes` before loading.
/// Returns `true` if the file exists and is within `max_bytes`; removes oversized files and
/// returns `false` so the caller rebuilds cleanly.
pub(crate) fn check_existing_archive_within_cap(path: &Path, max_bytes: u64) -> bool {
    if !path.is_file() {
        return false;
    }
    if max_bytes == 0 {
        let _ = std::fs::remove_file(path);
        return false;
    }
    match std::fs::metadata(path) {
        Ok(meta) if meta.len() <= max_bytes => true,
        Ok(meta) => {
            eprintln!(
                "[pewter] Binary archive '{}' is {:.1} MiB (> {:.1} MiB cap); deleting and rebuilding cleanly",
                path.display(),
                meta.len() as f64 / (1024.0 * 1024.0),
                max_bytes as f64 / (1024.0 * 1024.0),
            );
            let _ = std::fs::remove_file(path);
            false
        }
        Err(_) => false,
    }
}

/// Commit a serialized temporary binary archive `tmp_path` to `final_path` only if its size is
/// `<= max_bytes`; otherwise delete both `tmp_path` and any stale `final_path` to prevent bloat.
pub(crate) fn commit_archive_within_cap(tmp_path: &Path, final_path: &Path, max_bytes: u64) -> bool {
    if max_bytes == 0 {
        let _ = std::fs::remove_file(tmp_path);
        let _ = std::fs::remove_file(final_path);
        return false;
    }
    let Ok(meta) = std::fs::metadata(tmp_path) else {
        let _ = std::fs::remove_file(tmp_path);
        return false;
    };
    if meta.len() > max_bytes {
        eprintln!(
            "[pewter] Serialized binary archive '{}' is {:.1} MiB (> {:.1} MiB cap); skipping persistence",
            final_path.display(),
            meta.len() as f64 / (1024.0 * 1024.0),
            max_bytes as f64 / (1024.0 * 1024.0),
        );
        let _ = std::fs::remove_file(tmp_path);
        let _ = std::fs::remove_file(final_path);
        return false;
    }
    if std::fs::rename(tmp_path, final_path).is_err() {
        let _ = std::fs::remove_file(tmp_path);
        return false;
    }
    true
}

// =============================================================================
// OOM Reclaimer Callback Hook (`oxil` #109)
// =============================================================================

type OomReclaimerCallback = Arc<dyn Fn(usize) -> usize + Send + Sync>;

static OOM_RECLAIMERS: OnceLock<Mutex<Vec<(usize, OomReclaimerCallback)>>> = OnceLock::new();
static NEXT_OOM_RECLAIMER_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static IN_OOM_RECLAIM: Cell<bool> = const { Cell::new(false) };
}

/// Register a process-wide OOM reclaimer callback invoked when `MtlBuffer::alloc` (or
/// `MtlBuffer::from_slice`) encounters a nil Metal allocation before returning an OOM error.
///
/// The callback receives `requested_bytes` and returns an estimate of bytes freed.
/// Returns a unique registration ID that may later be passed to [`unregister_oom_reclaimer`].
pub fn register_oom_reclaimer<F>(reclaimer: F) -> usize
where
    F: Fn(usize) -> usize + Send + Sync + 'static,
{
    let id = NEXT_OOM_RECLAIMER_ID.fetch_add(1, Ordering::Relaxed);
    let registry = OOM_RECLAIMERS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut list) = registry.lock() {
        list.push((id, Arc::new(reclaimer)));
    }
    id
}

/// Unregister a previously registered OOM reclaimer callback by ID.
pub fn unregister_oom_reclaimer(id: usize) -> bool {
    let Some(registry) = OOM_RECLAIMERS.get() else {
        return false;
    };
    if let Ok(mut list) = registry.lock()
        && let Some(pos) = list.iter().position(|(rid, _)| *rid == id)
    {
        list.swap_remove(pos);
        return true;
    }
    false
}

/// Invoke all registered OOM reclaimer callbacks (plus macOS allocator pressure relief) without
/// holding the registry lock. Re-entrancy guarded on the calling thread to prevent recursion if a
/// reclaimer performs a small allocation. Returns total estimated bytes reclaimed.
pub fn try_reclaim_on_oom(requested_bytes: usize) -> usize {
    let entered = IN_OOM_RECLAIM.with(|flag| {
        if flag.get() {
            false
        } else {
            flag.set(true);
            true
        }
    });
    if !entered {
        return 0;
    }

    struct ReclaimReset;
    impl Drop for ReclaimReset {
        fn drop(&mut self) {
            IN_OOM_RECLAIM.with(|flag| flag.set(false));
        }
    }
    let _reset = ReclaimReset;

    let callbacks: Vec<OomReclaimerCallback> = OOM_RECLAIMERS
        .get()
        .and_then(|m| m.lock().ok().map(|v| v.iter().map(|(_, cb)| Arc::clone(cb)).collect()))
        .unwrap_or_default();

    let mut reclaimed = 0usize;
    for cb in callbacks {
        reclaimed = reclaimed.saturating_add(cb(requested_bytes));
    }
    reclaimed = reclaimed.saturating_add(crate::sysmon::release_free_host_memory());
    reclaimed
}

// =============================================================================
// IOKit `gpu-core-count` Detection + Wave-Fit Split-K (`ashhart/HKV` PR #59)
// =============================================================================

/// Chip-name fallback for Apple Silicon GPU core count when IOKit is unavailable.
pub fn estimate_gpu_core_count_from_name(device_name: &str) -> u32 {
    let lower = device_name.to_ascii_lowercase();
    let is_ultra = lower.contains("ultra");
    let is_max = lower.contains("max");
    let is_pro = lower.contains("pro");
    match parse_apple_silicon_arch_gen(device_name) {
        Some(13) => {
            // M1 family
            if is_ultra {
                64
            } else if is_max {
                32
            } else if is_pro {
                14
            } else {
                8
            }
        }
        Some(14) => {
            // M2 family
            if is_ultra {
                76
            } else if is_max {
                38
            } else if is_pro {
                19
            } else {
                10
            }
        }
        Some(15) => {
            // M3 family
            if is_ultra {
                80
            } else if is_max {
                40
            } else if is_pro {
                18
            } else {
                10
            }
        }
        Some(16) => {
            // M4 family
            if is_ultra {
                80
            } else if is_max {
                40
            } else if is_pro {
                20
            } else {
                10
            }
        }
        Some(arch_gen) if arch_gen >= 17 => {
            // M5+ family
            if is_ultra {
                80
            } else if is_max {
                40
            } else if is_pro {
                20
            } else {
                10
            }
        }
        _ => 16,
    }
}

#[cfg(target_os = "macos")]
fn query_iokit_gpu_core_count() -> Option<u32> {
    use std::ffi::{CString, c_char, c_int};
    use std::ptr;

    type CfTypeRef = *const c_void;
    type CfAllocatorRef = *const c_void;
    type CfMutableDictionaryRef = *mut c_void;
    type CfStringRef = *const c_void;
    type CfNumberRef = *const c_void;
    type MachPort = u32;
    type IoObject = MachPort;
    type IoIterator = IoObject;
    type KernReturn = i32;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT64_TYPE: c_int = 4;
    const K_IORETURN_SUCCESS: KernReturn = 0;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: CfTypeRef);
        fn CFStringCreateWithCString(
            alloc: CfAllocatorRef,
            c_str: *const c_char,
            encoding: u32,
        ) -> CfStringRef;
        fn CFNumberGetValue(
            number: CfNumberRef,
            the_type: c_int,
            value_ptr: *mut c_void,
        ) -> bool;
        fn CFGetTypeID(cf: CfTypeRef) -> usize;
        fn CFNumberGetTypeID() -> usize;
    }

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> CfMutableDictionaryRef;
        fn IOServiceGetMatchingServices(
            main_port: MachPort,
            matching: CfMutableDictionaryRef,
            existing: *mut IoIterator,
        ) -> KernReturn;
        fn IOIteratorNext(iterator: IoIterator) -> IoObject;
        fn IORegistryEntryCreateCFProperty(
            entry: IoObject,
            key: CfStringRef,
            allocator: CfAllocatorRef,
            options: u32,
        ) -> CfTypeRef;
        fn IOObjectRelease(object: IoObject) -> KernReturn;
    }

    struct CfGuard(CfTypeRef);
    impl Drop for CfGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    static CACHED_CORES: OnceLock<Option<u32>> = OnceLock::new();
    *CACHED_CORES.get_or_init(|| unsafe {
        let svc_name = CString::new("IOAccelerator").ok()?;
        let matching = IOServiceMatching(svc_name.as_ptr());
        if matching.is_null() {
            return None;
        }
        let mut iter: IoIterator = 0;
        if IOServiceGetMatchingServices(0, matching, &mut iter) != K_IORETURN_SUCCESS {
            return None;
        }
        let key_c = CString::new("gpu-core-count").ok()?;
        let key_cf = CFStringCreateWithCString(
            ptr::null(),
            key_c.as_ptr(),
            K_CF_STRING_ENCODING_UTF8,
        );
        if key_cf.is_null() {
            let _ = IOObjectRelease(iter);
            return None;
        }
        let key_guard = CfGuard(key_cf);

        let mut found: Option<u32> = None;
        let mut serv = IOIteratorNext(iter);
        while serv != 0 {
            if found.is_none() {
                let raw = IORegistryEntryCreateCFProperty(serv, key_guard.0, ptr::null(), 0);
                if !raw.is_null() {
                    let raw_guard = CfGuard(raw);
                    if CFGetTypeID(raw_guard.0) == CFNumberGetTypeID() {
                        let mut val: i64 = 0;
                        if CFNumberGetValue(
                            raw_guard.0,
                            K_CF_NUMBER_SINT64_TYPE,
                            (&mut val as *mut i64) as *mut c_void,
                        ) && val > 0
                            && val <= 1024
                        {
                            found = Some(val as u32);
                        }
                    }
                }
            }
            let _ = IOObjectRelease(serv);
            serv = IOIteratorNext(iter);
        }
        let _ = IOObjectRelease(iter);
        found
    })
}

#[cfg(not(target_os = "macos"))]
fn query_iokit_gpu_core_count() -> Option<u32> {
    None
}

/// Detect the active Apple Silicon GPU core count via IOKit `IOAccelerator` `gpu-core-count`
/// (cached once per process, zero-panic) with chip-name fallback (`7..=80` across M1–M5 Ultra).
pub fn detect_gpu_core_count(device_name: &str) -> u32 {
    query_iokit_gpu_core_count()
        .filter(|&c| c > 0)
        .unwrap_or_else(|| estimate_gpu_core_count_from_name(device_name))
        .max(1)
}

/// Wave-Fit Split-K planner (`ashhart/HKV` PR #59):
/// picks a split count in `1..=max(1, kv_len / min_kv_per_split.max(1))` targeting
/// `gpu_core_count * 2` total threadgroups (`n_heads * split_k <= gpu_core_count * 2`) while
/// snapping down sparse straggler tail waves (`0 < (tgs % gpu_cores) < gpu_cores / 2`) so every
/// launched wave maintains `>= 50%` GPU core utilization.
pub fn wavefit_split_k_for_cores(
    gpu_core_count: u32,
    n_heads: usize,
    kv_len: usize,
    min_kv_per_split: usize,
) -> usize {
    if n_heads == 0 || kv_len == 0 {
        return 1;
    }
    let cores = (gpu_core_count as usize).max(1);
    let min_kv = min_kv_per_split.max(1);
    let max_splits = (kv_len / min_kv).max(1);
    if max_splits <= 1 {
        return 1;
    }

    let target_tgs = cores.saturating_mul(2);
    if n_heads >= target_tgs {
        return 1;
    }

    let mut split_k = (target_tgs / n_heads).min(max_splits).max(1);

    let tgs = n_heads.saturating_mul(split_k);
    if tgs > cores {
        let tail = tgs % cores;
        if tail > 0 && tail.saturating_mul(2) < cores {
            let snapped = (cores / n_heads).max(1);
            if snapped < split_k {
                split_k = snapped;
            }
        }
    }

    split_k.max(1)
}

// =============================================================================
// UMA Sentinel Spin-Wait (`haseebeqx/mist` `dc3f800c40`)
// =============================================================================

pub(crate) fn parse_uma_sentinel_value(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Whether `PEWTER_UMA_SENTINEL` lock-free UMA spin-waiting is enabled for Low-RAM router syncs
/// (default `true` ON — verified `+38.67%` decode / `-21.96%` wall on M1 Pro `--pups-low-ram`;
/// set `PEWTER_UMA_SENTINEL=0` to disable).
pub fn uma_sentinel_enabled() -> bool {
    std::env::var("PEWTER_UMA_SENTINEL")
        .ok()
        .map(|v| parse_uma_sentinel_value(&v))
        .unwrap_or(true)
}

/// Adaptive lock-free spin-wait on a shared `AtomicU32` until `predicate(val)` becomes true or
/// `timeout_ms` elapses:
/// 1. Hot tight `std::hint::spin_loop()` for the first `200 µs` (zero Mach IPC wakeups).
/// 2. Cooperative `std::thread::yield_now()` from `200 µs .. 2 ms`.
/// 3. Short sleep backoff (`50 µs ..= 500 µs`) beyond `2 ms` until `timeout_ms`.
pub(crate) fn spin_wait_atomic_u32(
    atom: &AtomicU32,
    timeout_ms: u64,
    predicate: impl Fn(u32) -> bool,
) -> bool {
    if predicate(atom.load(Ordering::Acquire)) {
        return true;
    }
    if timeout_ms == 0 {
        return false;
    }

    let deadline = Duration::from_millis(timeout_ms);
    let hot_spin_limit = Duration::from_micros(200).min(deadline);
    let yield_limit = Duration::from_millis(2).min(deadline);
    let start = Instant::now();

    // Phase 1: hot tight spin
    let mut spins: u32 = 0;
    loop {
        if predicate(atom.load(Ordering::Acquire)) {
            return true;
        }
        spins = spins.wrapping_add(1);
        if (spins & 0xFF) == 0 && start.elapsed() >= hot_spin_limit {
            break;
        }
        std::hint::spin_loop();
    }

    // Phase 2: cooperative yield
    loop {
        if predicate(atom.load(Ordering::Acquire)) {
            return true;
        }
        let elapsed = start.elapsed();
        if elapsed >= deadline {
            return predicate(atom.load(Ordering::Acquire));
        }
        if elapsed >= yield_limit {
            break;
        }
        std::thread::yield_now();
    }

    // Phase 3: bounded sleep backoff
    let mut sleep_us = 50u64;
    loop {
        if predicate(atom.load(Ordering::Acquire)) {
            return true;
        }
        let elapsed = start.elapsed();
        if elapsed >= deadline {
            return predicate(atom.load(Ordering::Acquire));
        }
        let rem = deadline.saturating_sub(elapsed);
        std::thread::sleep(Duration::from_micros(sleep_us).min(rem));
        sleep_us = (sleep_us * 2).min(500);
    }
}

/// Cache-line-isolated (`64 B`) `StorageModeShared` Metal buffer wrapping a single `AtomicU32`
/// completion stamp (`haseebeqx/mist` `dc3f800c40`) for zero-IPC UMA spin-waiting.
pub struct UmaSentinel {
    buf: MtlBuffer,
}

impl UmaSentinel {
    /// Dedicated Apple Silicon cache-line size (64 bytes) to eliminate false sharing.
    pub const SENTINEL_BYTES: usize = 64;

    /// Allocate a zero-initialized 64-byte `StorageModeShared` UMA sentinel buffer.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let buf = MtlBuffer::alloc(device, Self::SENTINEL_BYTES)?;
        let this = Self { buf };
        this.store(0);
        Ok(this)
    }

    /// Underlying `MtlBuffer` for binding to a Metal compute/blit command encoder.
    #[inline]
    pub fn buffer(&self) -> &MtlBuffer {
        &self.buf
    }

    /// Raw `MTLBuffer` protocol reference.
    #[inline]
    pub fn raw_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        self.buf.raw()
    }

    /// Reference to the 64-byte-aligned shared `AtomicU32` sentinel word at byte offset `0`.
    #[inline]
    pub fn atomic(&self) -> &AtomicU32 {
        let ptr = self.buf.contents_ptr() as *const AtomicU32;
        debug_assert!((ptr as usize).is_multiple_of(std::mem::align_of::<AtomicU32>()));
        unsafe { &*ptr }
    }

    /// Read the current sentinel value with `Acquire` ordering.
    #[inline]
    pub fn load(&self) -> u32 {
        self.atomic().load(Ordering::Acquire)
    }

    /// Write a sentinel value with `Release` ordering.
    #[inline]
    pub fn store(&self, val: u32) {
        self.atomic().store(val, Ordering::Release);
    }

    /// Reset the sentinel value to `0`.
    #[inline]
    pub fn reset(&self) {
        self.store(0);
    }

    /// Spin-wait with adaptive yield/sleep fallback until the sentinel equals `expected` or
    /// `timeout_ms` elapses. Returns `true` if `expected` was observed before timeout.
    #[inline]
    pub fn spin_wait_value(&self, expected: u32, timeout_ms: u64) -> bool {
        spin_wait_atomic_u32(self.atomic(), timeout_ms, |v| v == expected)
    }

    /// Wrap-safe monotonic spin-wait until the sentinel reaches `>= min_expected` or `timeout_ms`
    /// elapses. Returns `true` if observed before timeout.
    #[inline]
    pub fn spin_wait_at_least(&self, min_expected: u32, timeout_ms: u64) -> bool {
        spin_wait_atomic_u32(self.atomic(), timeout_ms, |v| {
            v.wrapping_sub(min_expected) < 0x8000_0000
        })
    }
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
    ///
    /// If Metal returns nil (memory pressure / OOM), invokes registered OOM reclaimers via
    /// [`try_reclaim_on_oom`] and retries once before returning an error (`oxil` #109).
    pub fn alloc(device: &ProtocolObject<dyn MTLDevice>, len_bytes: usize) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        if let Some(buf) =
            device.newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
        {
            return Ok(Self {
                inner: buf,
                byte_len: len_bytes,
            });
        }
        let reclaimed = try_reclaim_on_oom(alloc_len);
        eprintln!(
            "[pewter] Metal buffer alloc failed for {len_bytes} bytes; OOM reclaimers freed {reclaimed} bytes, retrying..."
        );
        let buf = device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                anyhow!(
                    "Failed to allocate Metal buffer of {len_bytes} bytes (after OOM reclaim of {reclaimed} bytes)"
                )
            })?;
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
        if let Some(buf) = unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        } {
            return Ok(Self {
                inner: buf,
                byte_len: bytes.len(),
            });
        }
        let reclaimed = try_reclaim_on_oom(bytes.len());
        eprintln!(
            "[pewter] Metal slice alloc failed for {} bytes; OOM reclaimers freed {reclaimed} bytes, retrying...",
            bytes.len()
        );
        let buf = unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| {
            anyhow!(
                "Failed to allocate Metal buffer from slice ({} bytes, after OOM reclaim of {reclaimed} bytes)",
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

// =============================================================================
// Lightweight Retained Global Buffer RAII Helper (`trymirai/uzu` PR #1500)
// =============================================================================

/// Lightweight RAII wrapper around a long-lived global [`MtlBuffer`] (`trymirai/uzu` PR #1500).
///
/// Retains the underlying `MTLBuffer` once at construction and caches its raw protocol pointer,
/// shared-memory host pointer, and byte capacities so hot-path decode dispatches and slice views
/// incur zero Objective-C ARC retain/release traffic and zero `objc_msgSend` overhead.
pub struct RetainedGlobalBuf {
    buf: MtlBuffer,
    raw_ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
    contents: *mut c_void,
    byte_len: usize,
    alloc_len: usize,
}

// Safety: `RetainedGlobalBuf` owns `MtlBuffer` (which is `Send + Sync`) and exposes only
// pointers derived from that owned immutable Metal allocation for the lifetime of `self`.
unsafe impl Send for RetainedGlobalBuf {}
unsafe impl Sync for RetainedGlobalBuf {}

impl RetainedGlobalBuf {
    /// Wrap an existing [`MtlBuffer`], pinning its raw handle and host pointer once.
    pub fn new(buf: MtlBuffer) -> Self {
        let raw_ptr = NonNull::from(buf.raw());
        let contents = buf.contents_ptr();
        let byte_len = buf.len();
        let alloc_len = buf.raw().length();
        Self {
            buf,
            raw_ptr,
            contents,
            byte_len,
            alloc_len,
        }
    }

    /// Allocate a new shared-memory global Metal buffer and pin it in a [`RetainedGlobalBuf`].
    pub fn alloc(device: &ProtocolObject<dyn MTLDevice>, len_bytes: usize) -> Result<Self> {
        Ok(Self::new(MtlBuffer::alloc(device, len_bytes)?))
    }

    /// Borrow the underlying `MTLBuffer` protocol object with zero ARC retain/release traffic.
    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        // SAFETY: `self.buf` keeps the `MTLBuffer` retained for at least `&self`'s lifetime.
        unsafe { self.raw_ptr.as_ref() }
    }

    /// Cached shared-memory host pointer (zero `objc_msgSend`).
    #[inline]
    pub fn contents_ptr(&self) -> *mut c_void {
        self.contents
    }

    /// Logical byte length requested when allocating this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.byte_len
    }

    /// Backing Metal allocation length in bytes.
    #[inline]
    pub fn alloc_len(&self) -> usize {
        self.alloc_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// View the first `count` elements of `T` in unified shared memory without `objc_msgSend`.
    #[inline]
    pub fn as_slice<T: Pod>(&self, count: usize) -> &[T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("RetainedGlobalBuf::as_slice byte size overflow");
        assert!(
            needed <= self.alloc_len,
            "RetainedGlobalBuf::as_slice out of bounds: need {needed} bytes, buffer has {} bytes",
            self.alloc_len
        );
        if count == 0 {
            return &[];
        }
        let ptr = self.contents as *const T;
        assert!(
            (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
            "RetainedGlobalBuf pointer {:p} not aligned for {}",
            ptr,
            std::any::type_name::<T>()
        );
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }

    /// Mutably view the first `count` elements of `T` in unified shared memory without `objc_msgSend`.
    #[inline]
    pub fn as_mut_slice<T: Pod>(&self, count: usize) -> &mut [T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("RetainedGlobalBuf::as_mut_slice byte size overflow");
        assert!(
            needed <= self.alloc_len,
            "RetainedGlobalBuf::as_mut_slice out of bounds: need {needed} bytes, buffer has {} bytes",
            self.alloc_len
        );
        if count == 0 {
            return &mut [];
        }
        let ptr = self.contents as *mut T;
        assert!(
            (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
            "RetainedGlobalBuf pointer {:p} not aligned for {}",
            ptr,
            std::any::type_name::<T>()
        );
        unsafe { std::slice::from_raw_parts_mut(ptr, count) }
    }

    /// Borrow the underlying [`MtlBuffer`] without cloning or incrementing retain count.
    #[inline]
    pub fn as_mtl_buffer(&self) -> &MtlBuffer {
        &self.buf
    }

    /// Consume the RAII guard and return the owned [`MtlBuffer`].
    #[inline]
    pub fn into_inner(self) -> MtlBuffer {
        self.buf
    }
}

impl From<MtlBuffer> for RetainedGlobalBuf {
    #[inline]
    fn from(buf: MtlBuffer) -> Self {
        Self::new(buf)
    }
}

impl std::ops::Deref for RetainedGlobalBuf {
    type Target = MtlBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

// =============================================================================
// Metal 4 Placement Sparse KV Page Pool Infrastructure (`trymirai/uzu` `sparse.rs`)
// =============================================================================

/// Minimum Apple Silicon GPU architecture generation supporting Metal 4 Placement Sparse KV
/// page pools (`Apple9` / M3 = `15`, M4 = `16`, M5 = `17`).
pub const PLACEMENT_SPARSE_KV_MIN_ARCH_GEN: u32 = 15;

/// Fine-grained `64 KiB` sparse KV physical page size.
pub const SPARSE_KV_PAGE_SIZE_64K: usize = 64 * 1024;

/// Coarse-grained `256 KiB` sparse KV physical page size (reduces page-table churn at long context).
pub const SPARSE_KV_PAGE_SIZE_256K: usize = 256 * 1024;

/// Pure capability gate for Metal 4 Placement Sparse KV page pools:
/// requires Metal 4 support, Apple9+ (`arch_gen >= 15`), and Metal 4 not demoted to Metal 3.
#[inline]
pub const fn supports_placement_sparse_kv_caps(
    metal4_supported: bool,
    arch_gen: u32,
    metal4_demoted: bool,
) -> bool {
    metal4_supported && arch_gen >= PLACEMENT_SPARSE_KV_MIN_ARCH_GEN && !metal4_demoted
}

/// Active physical backing strategy chosen by [`PlacementSparseKvPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvAllocationStrategy {
    /// Metal 4 / Apple9+ placement sparse heap: upfront virtual reservation + incremental
    /// `64 KiB` / `256 KiB` physical page commitment and tail page decommit.
    PlacementSparse,
    /// Metal 3 / Apple7–8 automatic fallback: geometric doubling contiguous allocation.
    DoublingFallback,
}

/// Supported physical page granularities for [`PlacementSparseKvPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseKvPageSize {
    KiB64 = SPARSE_KV_PAGE_SIZE_64K as isize,
    KiB256 = SPARSE_KV_PAGE_SIZE_256K as isize,
}

impl SparseKvPageSize {
    #[inline]
    pub const fn bytes(self) -> usize {
        match self {
            Self::KiB64 => SPARSE_KV_PAGE_SIZE_64K,
            Self::KiB256 => SPARSE_KV_PAGE_SIZE_256K,
        }
    }

    /// Recommend `64 KiB` pages for reservations `<= 64 MiB` and `256 KiB` pages above `64 MiB`.
    #[inline]
    pub const fn recommended_for_reservation(virtual_bytes: usize) -> Self {
        if virtual_bytes <= 64 * 1024 * 1024 {
            Self::KiB64
        } else {
            Self::KiB256
        }
    }
}

/// Capability-gated Metal 4 Placement Sparse KV Page Pool planner (`trymirai/uzu` `sparse.rs`).
///
/// - On Metal 4 + Apple9+ (`arch_gen >= 15`), reserves the full virtual KV address space up front
///   and tracks exact incremental `64 KiB` / `256 KiB` physical page commitments and tail
///   decommits via a compact bitset.
/// - On Metal 3 / Apple7–8 (or after Metal 4 demotion), falls back automatically to geometric
///   doubling allocation bounded by `virtual_reserve_bytes`.
#[derive(Debug, Clone)]
pub struct PlacementSparseKvPlan {
    strategy: KvAllocationStrategy,
    page_size: SparseKvPageSize,
    virtual_reserve_bytes: usize,
    total_pages: usize,
    committed_bitmap: Vec<u64>,
    committed_pages: usize,
    fallback_capacity_bytes: usize,
    bytes_in_use: usize,
    commit_ops: u64,
    decommit_ops: u64,
}

impl PlacementSparseKvPlan {
    /// Construct a placement sparse KV plan for `virtual_reserve_bytes` with `page_size`.
    /// Automatically selects [`KvAllocationStrategy::PlacementSparse`] when
    /// `placement_sparse_supported` is `true`, otherwise [`KvAllocationStrategy::DoublingFallback`].
    pub fn new(
        virtual_reserve_bytes: usize,
        page_size: SparseKvPageSize,
        placement_sparse_supported: bool,
    ) -> Self {
        let ps = page_size.bytes();
        let aligned_reserve = if virtual_reserve_bytes == 0 {
            0
        } else {
            virtual_reserve_bytes.div_ceil(ps).saturating_mul(ps)
        };
        let total_pages = aligned_reserve / ps;
        let strategy = if placement_sparse_supported {
            KvAllocationStrategy::PlacementSparse
        } else {
            KvAllocationStrategy::DoublingFallback
        };
        let bitmap_words = if strategy == KvAllocationStrategy::PlacementSparse {
            total_pages.div_ceil(64)
        } else {
            0
        };
        Self {
            strategy,
            page_size,
            virtual_reserve_bytes: aligned_reserve,
            total_pages,
            committed_bitmap: vec![0u64; bitmap_words],
            committed_pages: 0,
            fallback_capacity_bytes: 0,
            bytes_in_use: 0,
            commit_ops: 0,
            decommit_ops: 0,
        }
    }

    /// Construct a capability-gated plan directly from an active [`MetalContext`].
    pub fn for_context(
        ctx: &MetalContext,
        virtual_reserve_bytes: usize,
        page_size: SparseKvPageSize,
    ) -> Self {
        Self::new(
            virtual_reserve_bytes,
            page_size,
            ctx.supports_placement_sparse_kv(),
        )
    }

    #[inline]
    pub fn strategy(&self) -> KvAllocationStrategy {
        self.strategy
    }

    #[inline]
    pub fn page_size(&self) -> SparseKvPageSize {
        self.page_size
    }

    #[inline]
    pub fn page_size_bytes(&self) -> usize {
        self.page_size.bytes()
    }

    #[inline]
    pub fn virtual_reserve_bytes(&self) -> usize {
        self.virtual_reserve_bytes
    }

    #[inline]
    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    #[inline]
    pub fn committed_pages(&self) -> usize {
        match self.strategy {
            KvAllocationStrategy::PlacementSparse => self.committed_pages,
            KvAllocationStrategy::DoublingFallback => {
                self.fallback_capacity_bytes.div_ceil(self.page_size.bytes())
            }
        }
    }

    /// Total physical bytes currently committed (`committed_pages * page_size` in sparse mode,
    /// or current geometric doubling allocation in fallback mode).
    #[inline]
    pub fn committed_bytes(&self) -> usize {
        match self.strategy {
            KvAllocationStrategy::PlacementSparse => {
                self.committed_pages.saturating_mul(self.page_size.bytes())
            }
            KvAllocationStrategy::DoublingFallback => self.fallback_capacity_bytes,
        }
    }

    #[inline]
    pub fn bytes_in_use(&self) -> usize {
        self.bytes_in_use
    }

    #[inline]
    pub fn commit_ops(&self) -> u64 {
        self.commit_ops
    }

    #[inline]
    pub fn decommit_ops(&self) -> u64 {
        self.decommit_ops
    }

    /// Check whether virtual page `page_idx` is currently physically committed.
    #[inline]
    pub fn is_page_committed(&self, page_idx: usize) -> bool {
        if page_idx >= self.total_pages {
            return false;
        }
        match self.strategy {
            KvAllocationStrategy::PlacementSparse => {
                let word = page_idx / 64;
                let bit = page_idx % 64;
                (self.committed_bitmap[word] & (1u64 << bit)) != 0
            }
            KvAllocationStrategy::DoublingFallback => {
                (page_idx + 1).saturating_mul(self.page_size.bytes()) <= self.fallback_capacity_bytes
            }
        }
    }

    /// Ensure physical backing is committed for `[byte_offset .. byte_offset + byte_len)`.
    /// Returns the number of newly committed physical bytes (`0` if already committed).
    pub fn ensure_committed_range(
        &mut self,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<usize> {
        let Some(end_byte) = byte_offset.checked_add(byte_len) else {
            bail!("PlacementSparseKvPlan range overflow: {byte_offset} + {byte_len}");
        };
        if end_byte > self.virtual_reserve_bytes {
            bail!(
                "PlacementSparseKvPlan range [{}..{}) exceeds virtual reservation {} bytes",
                byte_offset,
                end_byte,
                self.virtual_reserve_bytes
            );
        }
        if byte_len == 0 {
            return Ok(0);
        }

        let ps = self.page_size.bytes();
        self.bytes_in_use = self.bytes_in_use.max(end_byte);

        match self.strategy {
            KvAllocationStrategy::PlacementSparse => {
                let start_page = byte_offset / ps;
                let end_page = end_byte.div_ceil(ps);
                let mut newly_committed_pages = 0usize;
                for page in start_page..end_page {
                    let word = page / 64;
                    let mask = 1u64 << (page % 64);
                    if (self.committed_bitmap[word] & mask) == 0 {
                        self.committed_bitmap[word] |= mask;
                        newly_committed_pages += 1;
                    }
                }
                if newly_committed_pages > 0 {
                    self.committed_pages += newly_committed_pages;
                    self.commit_ops += 1;
                }
                Ok(newly_committed_pages.saturating_mul(ps))
            }
            KvAllocationStrategy::DoublingFallback => {
                if end_byte <= self.fallback_capacity_bytes {
                    return Ok(0);
                }
                let mut cap = if self.fallback_capacity_bytes == 0 {
                    ps
                } else {
                    self.fallback_capacity_bytes
                };
                while cap < end_byte {
                    let next = cap.saturating_mul(2);
                    if next == cap {
                        cap = self.virtual_reserve_bytes;
                        break;
                    }
                    cap = next;
                }
                cap = cap.min(self.virtual_reserve_bytes);
                let added = cap.saturating_sub(self.fallback_capacity_bytes);
                if added > 0 {
                    self.fallback_capacity_bytes = cap;
                    self.commit_ops += 1;
                }
                Ok(added)
            }
        }
    }

    /// Convenience helper ensuring `[0..required_bytes)` is physically committed.
    #[inline]
    pub fn ensure_committed_bytes(&mut self, required_bytes: usize) -> Result<usize> {
        self.ensure_committed_range(0, required_bytes)
    }

    /// Decommit physical tail pages strictly above `keep_bytes` (e.g. after speculative rollback
    /// or session trim). Returns physical bytes reclaimed (`0` on `DoublingFallback` except on
    /// full `reset()`).
    pub fn decommit_tail_above(&mut self, keep_bytes: usize) -> usize {
        self.bytes_in_use = self.bytes_in_use.min(keep_bytes);
        match self.strategy {
            KvAllocationStrategy::PlacementSparse => {
                let ps = self.page_size.bytes();
                let keep_pages = keep_bytes.div_ceil(ps).min(self.total_pages);
                let mut reclaimed_pages = 0usize;
                for page in keep_pages..self.total_pages {
                    let word = page / 64;
                    let mask = 1u64 << (page % 64);
                    if (self.committed_bitmap[word] & mask) != 0 {
                        self.committed_bitmap[word] &= !mask;
                        reclaimed_pages += 1;
                    }
                }
                if reclaimed_pages > 0 {
                    self.committed_pages = self.committed_pages.saturating_sub(reclaimed_pages);
                    self.decommit_ops += 1;
                }
                reclaimed_pages.saturating_mul(ps)
            }
            KvAllocationStrategy::DoublingFallback => 0,
        }
    }

    /// Release all committed pages / reset fallback capacity to `0`.
    pub fn reset(&mut self) {
        if self.committed_bytes() > 0 {
            self.decommit_ops += 1;
        }
        for w in &mut self.committed_bitmap {
            *w = 0;
        }
        self.committed_pages = 0;
        self.fallback_capacity_bytes = 0;
        self.bytes_in_use = 0;
    }

    /// Fraction of virtual reservation saved (`0.0..=1.0`, higher = less physical RAM committed).
    #[inline]
    pub fn savings_vs_virtual_ratio(&self) -> f64 {
        if self.virtual_reserve_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.committed_bytes() as f64 / self.virtual_reserve_bytes as f64)
    }
}

/// Accounting metadata for one `MTLResidencySet` partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PartitionAccounting {
    pub(crate) bytes: usize,
    pub(crate) count: usize,
    pub(crate) sealed: bool,
    pub(crate) dirty: bool,
}

impl PartitionAccounting {
    fn new() -> Self {
        Self {
            bytes: 0,
            count: 0,
            sealed: false,
            dirty: false,
        }
    }
}

/// Pure-Rust partition planner for Pewter's partitioned `MTLResidencySet` pool
/// (`ashhart/TensorFold` PR #10424):
/// - Buffers `<= SMALL_BUFFER_RESIDENCY_THRESHOLD_BYTES` (1 MiB) -> `Small` partition.
/// - Dynamic buffers (KV/scratch `> 1 MiB`) -> `Dynamic` partition.
/// - Static weight buffers (`> 1 MiB`) -> balanced across unsealed `StaticWeight` partitions,
///   sealing any static partition once it reaches `>= STATIC_PARTITION_SEAL_BYTES` (1 GiB).
/// - Tracks per-partition `dirty` flags so only mutated partitions are committed.
#[derive(Debug, Clone)]
pub(crate) struct ResidencyPartitionPlanner {
    pub(crate) small_threshold: usize,
    pub(crate) static_seal_bytes: usize,
    pub(crate) static_partitions: Vec<PartitionAccounting>,
    pub(crate) dynamic_partition: PartitionAccounting,
    pub(crate) small_partition: PartitionAccounting,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartitionTarget {
    Static(usize),
    Dynamic,
    Small,
}

impl ResidencyPartitionPlanner {
    pub(crate) fn new(small_threshold: usize, static_seal_bytes: usize) -> Self {
        Self {
            small_threshold,
            static_seal_bytes,
            static_partitions: vec![PartitionAccounting::new()],
            dynamic_partition: PartitionAccounting::new(),
            small_partition: PartitionAccounting::new(),
        }
    }

    pub(crate) fn default_policy() -> Self {
        Self::new(
            SMALL_BUFFER_RESIDENCY_THRESHOLD_BYTES,
            STATIC_PARTITION_SEAL_BYTES,
        )
    }

    /// Assign a buffer of `byte_len` with requested `kind` to its target partition, updating
    /// byte/count accounting, sealing static partitions at `>= static_seal_bytes`, and marking
    /// only the target partition dirty.
    pub(crate) fn assign(&mut self, byte_len: usize, kind: ResidencyPartitionKind) -> PartitionTarget {
        if byte_len <= self.small_threshold || kind == ResidencyPartitionKind::Small {
            self.small_partition.bytes = self.small_partition.bytes.saturating_add(byte_len);
            self.small_partition.count += 1;
            self.small_partition.dirty = true;
            return PartitionTarget::Small;
        }
        if kind == ResidencyPartitionKind::Dynamic {
            self.dynamic_partition.bytes = self.dynamic_partition.bytes.saturating_add(byte_len);
            self.dynamic_partition.count += 1;
            self.dynamic_partition.dirty = true;
            return PartitionTarget::Dynamic;
        }

        // Balanced static weight placement: prefer an unsealed static partition with the fewest
        // bytes that still fits under `static_seal_bytes`, else the lightest unsealed partition;
        // if all static partitions are sealed, open a new static partition.
        let chosen = self
            .static_partitions
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.sealed && p.bytes.saturating_add(byte_len) <= self.static_seal_bytes)
            .min_by_key(|(_, p)| p.bytes)
            .map(|(i, _)| i)
            .or_else(|| {
                // If an empty unsealed partition exists, place the oversized buffer there.
                self.static_partitions
                    .iter()
                    .enumerate()
                    .find(|(_, p)| !p.sealed && p.count == 0)
                    .map(|(i, _)| i)
            })
            .or_else(|| {
                // If all unsealed partitions already hold data and adding `byte_len` would
                // overflow the 1 GiB cap, open a fresh partition to stay balanced.
                let has_unsealed = self.static_partitions.iter().any(|p| !p.sealed);
                if has_unsealed {
                    // Only spill into a new partition if existing unsealed ones are non-empty.
                    let idx = self.static_partitions.len();
                    self.static_partitions.push(PartitionAccounting::new());
                    Some(idx)
                } else {
                    let idx = self.static_partitions.len();
                    self.static_partitions.push(PartitionAccounting::new());
                    Some(idx)
                }
            })
            .unwrap();

        let part = &mut self.static_partitions[chosen];
        part.bytes = part.bytes.saturating_add(byte_len);
        part.count += 1;
        part.dirty = true;
        if part.bytes >= self.static_seal_bytes {
            part.sealed = true;
        }
        PartitionTarget::Static(chosen)
    }

    /// Collect all currently dirty partitions and clear their `dirty` flags.
    pub(crate) fn take_dirty(&mut self) -> Vec<PartitionTarget> {
        let mut dirty = Vec::new();
        for (i, p) in self.static_partitions.iter_mut().enumerate() {
            if p.dirty {
                p.dirty = false;
                dirty.push(PartitionTarget::Static(i));
            }
        }
        if self.dynamic_partition.dirty {
            self.dynamic_partition.dirty = false;
            dirty.push(PartitionTarget::Dynamic);
        }
        if self.small_partition.dirty {
            self.small_partition.dirty = false;
            dirty.push(PartitionTarget::Small);
        }
        dirty
    }
}

struct ResidencyPoolInner {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queues: [Retained<ProtocolObject<dyn MTLCommandQueue>>; 2],
    planner: ResidencyPartitionPlanner,
    static_sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    dynamic_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    small_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
}

impl ResidencyPoolInner {
    fn create_set(
        device: &ProtocolObject<dyn MTLDevice>,
        queues: &[Retained<ProtocolObject<dyn MTLCommandQueue>>; 2],
        label: &str,
        initial_capacity: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        let desc = MTLResidencySetDescriptor::new();
        unsafe {
            desc.setInitialCapacity(initial_capacity);
        }
        desc.setLabel(Some(&NSString::from_str(label)));
        let rs = device.newResidencySetWithDescriptor_error(&desc).ok()?;
        rs.requestResidency();
        for q in queues {
            q.addResidencySet(&rs);
        }
        Some(rs)
    }

    fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        aux_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    ) -> Option<Self> {
        let queues = [queue, aux_queue];
        let static0 = Self::create_set(&device, &queues, "pewter.residency.static.0", 128)?;
        let dynamic_set = Self::create_set(&device, &queues, "pewter.residency.dynamic", 128)?;
        let small_set = Self::create_set(&device, &queues, "pewter.residency.small", 256)?;
        Some(Self {
            device,
            queues,
            planner: ResidencyPartitionPlanner::default_policy(),
            static_sets: vec![static0],
            dynamic_set,
            small_set,
        })
    }

    fn ensure_static_set(&mut self, idx: usize) -> Option<&ProtocolObject<dyn MTLResidencySet>> {
        while self.static_sets.len() <= idx {
            let label = format!("pewter.residency.static.{}", self.static_sets.len());
            let rs = Self::create_set(&self.device, &self.queues, &label, 128)?;
            self.static_sets.push(rs);
        }
        self.static_sets.get(idx).map(|r| r.as_ref())
    }

    fn register_batch(&mut self, bufs: &[&MtlBuffer], default_kind: ResidencyPartitionKind) {
        if bufs.is_empty() {
            return;
        }
        for buf in bufs {
            let target = self.planner.assign(buf.len(), default_kind);
            let alloc: &ProtocolObject<dyn MTLAllocation> = Proto::from_ref(buf.raw());
            match target {
                PartitionTarget::Static(idx) => {
                    if let Some(rs) = self.ensure_static_set(idx) {
                        rs.addAllocation(alloc);
                    }
                }
                PartitionTarget::Dynamic => {
                    self.dynamic_set.addAllocation(alloc);
                }
                PartitionTarget::Small => {
                    self.small_set.addAllocation(alloc);
                }
            }
        }
        for target in self.planner.take_dirty() {
            match target {
                PartitionTarget::Static(idx) => {
                    if let Some(rs) = self.static_sets.get(idx) {
                        rs.commit();
                        rs.requestResidency();
                    }
                }
                PartitionTarget::Dynamic => {
                    self.dynamic_set.commit();
                    self.dynamic_set.requestResidency();
                }
                PartitionTarget::Small => {
                    self.small_set.commit();
                    self.small_set.requestResidency();
                }
            }
        }
    }

    /// Anti-eviction 1000 ms heartbeat across active static weight partitions (plus active
    /// dynamic/small partitions) so macOS never demotes resident pages on Apple7/8 M1/M2.
    fn heartbeat_request_residency(&self) {
        for (i, part) in self.planner.static_partitions.iter().enumerate() {
            if part.count > 0
                && let Some(rs) = self.static_sets.get(i)
            {
                rs.requestResidency();
            }
        }
        if self.planner.dynamic_partition.count > 0 {
            self.dynamic_set.requestResidency();
        }
        if self.planner.small_partition.count > 0 {
            self.small_set.requestResidency();
        }
    }
}

struct ResidencySetHandle {
    inner: Mutex<ResidencyPoolInner>,
}

// `ResidencyPoolInner` is serialized by `self.inner` mutex on mutations and safe to keep alive
// alongside the queues that reference its `MTLResidencySet`s across threads.
unsafe impl Send for ResidencySetHandle {}
unsafe impl Sync for ResidencySetHandle {}

struct ResidencySetGuard {
    handle: Arc<ResidencySetHandle>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    heartbeat: Option<std::thread::JoinHandle<()>>,
}

impl ResidencySetGuard {
    fn new(pool: ResidencyPoolInner) -> Self {
        let handle = Arc::new(ResidencySetHandle {
            inner: Mutex::new(pool),
        });
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let interval_ms = residency_heartbeat_ms();
        let heartbeat = if interval_ms > 0 {
            let h_bg = Arc::clone(&handle);
            let s_bg = Arc::clone(&stop);
            std::thread::Builder::new()
                .name("pewter-residency-hb".to_string())
                .spawn(move || {
                    let wait_dur = Duration::from_millis(interval_ms.clamp(100, 30_000));
                    let (mu, cv) = &*s_bg;
                    let mut stopped = mu.lock().unwrap();
                    while !*stopped {
                        let (guard, _) = cv.wait_timeout(stopped, wait_dur).unwrap();
                        stopped = guard;
                        if *stopped {
                            break;
                        }
                        if is_metal4_demoted() {
                            continue;
                        }
                        // Non-blocking heartbeat: keep calling `requestResidency()` across active
                        // static partitions so macOS doesn't demote resident pages on Apple7/8.
                        if let Ok(pool) = h_bg.inner.try_lock() {
                            pool.heartbeat_request_residency();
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
/// independent Metal 3 fallback queues (activated automatically on Metal 4 timeout/quarantine),
/// partitioned Metal 3.2/4.0 `MTLResidencySet` pool, and compiled pipelines.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub aux_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    fallback_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    fallback_aux_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    residency_set: Option<ResidencySetGuard>,
    pub lang_version: MTLLanguageVersion,
    pub lang_version_str: &'static str,
    pub metal4_supported: bool,
    pub apple10_mpp_supported: bool,
    pub arch_gen: u32,
    pub gpu_core_count: u32,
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
        // Independent Metal 3 fallback queues with zero residency sets attached so timeout
        // demotion can escape a wedged Metal 4 queue cleanly without UAF.
        let fallback_queue = device
            .newCommandQueue()
            .context("Failed to create Metal 3 fallback command queue")?;
        let fallback_aux_queue = device
            .newCommandQueue()
            .context("Failed to create Metal 3 fallback auxiliary command queue")?;

        let metal4_supported = device.supportsFamily(MTLGPUFamily::Metal4);
        let apple10_mpp_supported = supports_apple10_mpp_for_device(&device);
        let arch_gen = metal_arch_gen_for_device(&device);
        let gpu_core_count = detect_gpu_core_count(&device.name().to_string());
        let (lang_version, lang_version_str) = select_metal_language_version(&device);
        let unretained_cb = unretained_cb_enabled();

        let residency_set = if residency_set_enabled() && !is_metal4_demoted() {
            ResidencyPoolInner::new(device.clone(), queue.clone(), aux_queue.clone())
                .map(ResidencySetGuard::new)
        } else {
            None
        };

        Ok(Self {
            device,
            queue,
            aux_queue,
            fallback_queue,
            fallback_aux_queue,
            residency_set,
            lang_version,
            lang_version_str,
            metal4_supported,
            apple10_mpp_supported,
            arch_gen,
            gpu_core_count,
            unretained_cb,
            pipelines: HashMap::new(),
        })
    }

    /// Wave-Fit Split-K planner (`ashhart/HKV` PR #59) targeting `self.gpu_core_count * 2` total
    /// threadgroups without straggler tail waves.
    #[inline]
    pub fn wavefit_split_k(
        &self,
        n_heads: usize,
        kv_len: usize,
        min_kv_per_split: usize,
    ) -> usize {
        wavefit_split_k_for_cores(self.gpu_core_count, n_heads, kv_len, min_kv_per_split)
    }

    /// Returns `true` if any Metal command buffer error or timeout has been recorded.
    #[inline]
    pub fn had_gpu_error(&self) -> bool {
        had_gpu_error()
    }

    /// Returns the most recent Metal command-buffer error or timeout message, if any.
    pub fn last_gpu_error(&self) -> Option<String> {
        last_gpu_error()
    }

    /// Clear the recorded GPU error latch.
    #[inline]
    pub fn clear_gpu_error(&self) {
        clear_gpu_error();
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

    /// Whether this GPU supports Apple10 / M5+ hardware INT8 prefill matrix units (`arch_gen >= 16`).
    #[inline]
    pub fn supports_apple10_int8_prefill(&self) -> bool {
        self.metal_arch_gen() >= 16
    }

    /// Whether this GPU supports Metal 4 Placement Sparse KV Page Pools
    /// (requires Metal 4 + Apple9+ / `arch_gen >= 15` and Metal 4 not demoted; `trymirai/uzu` `sparse.rs`).
    #[inline]
    pub fn supports_placement_sparse_kv(&self) -> bool {
        supports_placement_sparse_kv_caps(
            self.metal4_supported,
            self.arch_gen,
            is_metal4_demoted(),
        )
    }

    /// Compile the built-in `shaders/int8_prefill.metal` kernel library into `self.pipelines`.
    pub fn compile_int8_prefill_library(&mut self, cache_dir: Option<&Path>) -> Result<()> {
        self.compile_library(&[("int8_prefill", INT8_PREFILL_SHADER_SOURCE)], cache_dir)
    }

    /// Whether Metal 4 has been demoted to the independent Metal 3 fallback queue.
    #[inline]
    pub fn metal4_demoted(&self) -> bool {
        is_metal4_demoted()
    }

    /// Short display tag for active Metal target (e.g. `4.0+res`, `3.1`, or `3.1-fallback`).
    pub fn metal_target_tag(&self) -> String {
        if is_metal4_demoted() {
            "3.1-fallback".to_string()
        } else if self.residency_set.is_some() {
            format!("{}+res", self.lang_version_str)
        } else {
            self.lang_version_str.to_string()
        }
    }

    /// Register long-lived static Metal buffers into the partitioned `MTLResidencySet` pool:
    /// buffers `<= 1 MiB` route to the small-buffer partition; buffers `> 1 MiB` balance across
    /// static weight partitions sealed at `>= 1 GiB`. Only dirty partitions are committed.
    pub fn register_resident(&self, bufs: &[&MtlBuffer]) {
        self.register_resident_with_kind(bufs, ResidencyPartitionKind::StaticWeight);
    }

    /// Register dynamic KV/scratch Metal buffers into the dynamic (`> 1 MiB`) or small (`<= 1 MiB`)
    /// `MTLResidencySet` partition, leaving static weight partitions untouched.
    pub fn register_dynamic_resident(&self, bufs: &[&MtlBuffer]) {
        self.register_resident_with_kind(bufs, ResidencyPartitionKind::Dynamic);
    }

    /// Register Metal buffers with an explicit [`ResidencyPartitionKind`] hint.
    pub fn register_resident_with_kind(
        &self,
        bufs: &[&MtlBuffer],
        kind: ResidencyPartitionKind,
    ) {
        if bufs.is_empty() || is_metal4_demoted() {
            return;
        }
        let Some(ref rs_guard) = self.residency_set else {
            return;
        };
        if let Ok(mut pool) = rs_guard.handle.inner.lock() {
            pool.register_batch(bufs, kind);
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

        // Automatically include `shaders/int8_prefill.metal` once per MetalContext so all
        // engines have the portable + Metal 4.0 INT8 prefill kernels available without duplicate
        // compilation or breaking Metal 3.1 shader builds.
        let mut expanded_sources: Vec<(&str, &str)> = sources.to_vec();
        let already_listed = sources
            .iter()
            .any(|&(label, _)| label == "int8_prefill" || label == "int8_prefill.metal");
        if !already_listed && !self.pipelines.contains_key("int8_pack_g64") {
            expanded_sources.push(("int8_prefill", INT8_PREFILL_SHADER_SOURCE));
        }
        let sources = expanded_sources.as_slice();

        // Optionally open or create a shader-hashed binary archive for pipeline caching,
        // enforcing the `PEWTER_BINARY_ARCHIVE_MAX_MIB` (default 64 MiB) cap on load & serialize.
        let archive_max_bytes = binary_archive_max_bytes();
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

        if archive_max_bytes > 0
            && let Some(ref path) = archive_path
        {
            let loaded = if check_existing_archive_within_cap(path, archive_max_bytes) {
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
        } else if archive_max_bytes == 0
            && let Some(ref path) = archive_path
        {
            let _ = check_existing_archive_within_cap(path, 0);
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
            && archive_max_bytes > 0
            && let (Some(arch), Some(path), Some(name)) =
                (archive, archive_path.as_deref(), archive_name.as_deref())
            && let Some(parent) = path.parent()
            && std::fs::create_dir_all(parent).is_ok()
        {
            let tmp_path = parent.join(format!("{name}.{}.tmp", std::process::id()));
            let _ = std::fs::remove_file(&tmp_path);
            let url = NSURL::fileURLWithPath(&NSString::from_str(&tmp_path.to_string_lossy()));
            if arch.serializeToURL_error(&url).is_ok() {
                let _ = commit_archive_within_cap(&tmp_path, path, archive_max_bytes);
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

    /// Allocate a new command buffer on this context's primary command queue (automatically
    /// routing to the independent Metal 3 fallback queue after a Metal 4 timeout/quarantine).
    pub fn new_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        if is_metal4_demoted() {
            return self
                .fallback_queue
                .commandBuffer()
                .expect("Metal 3 fallback commandQueue.commandBuffer() returned nil");
        }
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
    /// DFlash2 `append_and_propose` concurrently with target `rollback_async` on idle GPU cores),
    /// routing to the independent Metal 3 fallback aux queue after Metal 4 demotion.
    pub fn new_aux_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        if is_metal4_demoted() {
            return self
                .fallback_aux_queue
                .commandBuffer()
                .expect("Metal 3 fallback aux commandQueue.commandBuffer() returned nil");
        }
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

    /// Checked wait for a committed command buffer that returns `Err(String)` on
    /// `GpuWaitOutcome::Error` or `GpuWaitOutcome::TimedOut` (and latches `had_gpu_error()` /
    /// `last_gpu_error()` so checkpointing never saves poisoned state).
    #[inline]
    pub fn wait_completed_checked(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<(), String> {
        wait_command_buffer_checked(cb)
    }

    /// Resident-aware checked wait for a committed command buffer.
    #[inline]
    pub fn wait_completed_if_checked(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        is_resident: bool,
    ) -> Result<(), String> {
        wait_command_buffer_if_checked(cb, is_resident)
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
        self.register_dynamic_resident(bufs);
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

    #[test]
    fn residency_partition_planner_routes_balances_seals_and_commits_dirty_only() {
        let mut planner = ResidencyPartitionPlanner::default_policy();
        let mib = 1024 * 1024;
        let gib = 1024 * mib;

        // 1. Small buffers (<= 1 MiB) always route to Small regardless of hint.
        assert_eq!(
            planner.assign(64 * 1024, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Small
        );
        assert_eq!(
            planner.assign(mib, ResidencyPartitionKind::Dynamic),
            PartitionTarget::Small
        );
        assert_eq!(planner.small_partition.count, 2);
        assert_eq!(planner.small_partition.bytes, 64 * 1024 + mib);
        assert_eq!(planner.take_dirty(), vec![PartitionTarget::Small]);
        assert!(planner.take_dirty().is_empty(), "clean partitions must not re-commit");

        // 2. Dynamic buffers (> 1 MiB) route exclusively to Dynamic partition.
        assert_eq!(
            planner.assign(16 * mib, ResidencyPartitionKind::Dynamic),
            PartitionTarget::Dynamic
        );
        assert_eq!(planner.dynamic_partition.count, 1);
        assert_eq!(planner.take_dirty(), vec![PartitionTarget::Dynamic]);

        // 3. Static buffers (> 1 MiB) fill static partition 0 and seal once >= 1 GiB.
        assert_eq!(
            planner.assign(600 * mib, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Static(0)
        );
        assert!(!planner.static_partitions[0].sealed);
        assert_eq!(planner.take_dirty(), vec![PartitionTarget::Static(0)]);

        // Adding another 500 MiB overflows 1 GiB -> spills to a fresh balanced partition 1!
        assert_eq!(
            planner.assign(500 * mib, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Static(1)
        );
        assert!(!planner.static_partitions[1].sealed);
        // Only partition 1 is dirty; partition 0 stays clean.
        assert_eq!(planner.take_dirty(), vec![PartitionTarget::Static(1)]);

        // Adding 424 MiB fits in partition 0 (600 + 424 = 1024 MiB == 1 GiB) and seals it,
        // wait: partition 1 has fewer bytes (500 < 600) and 500 + 424 = 924 <= 1024, so balanced
        // placement picks the lighter partition 1 first!
        assert_eq!(
            planner.assign(424 * mib, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Static(1)
        );
        assert_eq!(planner.static_partitions[1].bytes, 924 * mib);

        // Next 424 MiB fits in partition 0 (600 + 424 = 1024 MiB == 1 GiB) and seals partition 0!
        assert_eq!(
            planner.assign(424 * mib, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Static(0)
        );
        assert_eq!(planner.static_partitions[0].bytes, gib);
        assert!(planner.static_partitions[0].sealed);

        // Adding 100 MiB fills partition 1 to 1024 MiB == 1 GiB and seals partition 1!
        assert_eq!(
            planner.assign(100 * mib, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Static(1)
        );
        assert_eq!(planner.static_partitions[1].bytes, gib);
        assert!(planner.static_partitions[1].sealed);

        // Both static partitions 0 and 1 are sealed -> next static weight opens partition 2!
        let _ = planner.take_dirty();
        assert_eq!(
            planner.assign(2 * mib, ResidencyPartitionKind::StaticWeight),
            PartitionTarget::Static(2)
        );
        assert_eq!(planner.static_partitions.len(), 3);
        assert_eq!(planner.take_dirty(), vec![PartitionTarget::Static(2)]);
        assert!(!planner.dynamic_partition.dirty);
        assert!(!planner.small_partition.dirty);
    }

    #[test]
    fn gpu_timeout_parser_and_demotion_quarantine_state_machine() {
        assert_eq!(parse_gpu_timeout_secs("0"), Some(None));
        assert_eq!(parse_gpu_timeout_secs(" 0 "), Some(None));
        assert_eq!(
            parse_gpu_timeout_secs("60"),
            Some(Some(Duration::from_secs(60)))
        );
        assert_eq!(
            parse_gpu_timeout_secs("15"),
            Some(Some(Duration::from_secs(15)))
        );
        assert_eq!(parse_gpu_timeout_secs(""), None);
        assert_eq!(parse_gpu_timeout_secs("-5"), None);
        assert_eq!(parse_gpu_timeout_secs("abc"), None);

        let machine: GpuTimeoutDemotionMachine<u64> = GpuTimeoutDemotionMachine::new();
        assert!(!machine.is_demoted());
        assert_eq!(machine.active_queue_gen(true), 4);
        assert_eq!(machine.active_queue_gen(false), 3);
        assert_eq!(machine.quarantined_len(), 0);
        assert_eq!(machine.timeout_count(), 0);

        // Healthy completions and non-timeout errors never demote or quarantine.
        assert_eq!(
            machine.record_wait_outcome(GpuWaitOutcome::Completed, 101),
            GpuWaitOutcome::Completed
        );
        assert_eq!(
            machine.record_wait_outcome(GpuWaitOutcome::Error, 102),
            GpuWaitOutcome::Error
        );
        assert!(!machine.is_demoted());
        assert_eq!(machine.active_queue_gen(true), 4);
        assert_eq!(machine.quarantined_len(), 0);

        // First timeout quarantines handle, increments count, and atomically demotes to Metal 3.
        assert_eq!(
            machine.record_wait_outcome(GpuWaitOutcome::TimedOut, 999),
            GpuWaitOutcome::TimedOut
        );
        assert!(machine.is_demoted());
        assert_eq!(machine.active_queue_gen(true), 3);
        assert_eq!(machine.timeout_count(), 1);
        assert_eq!(machine.quarantined_len(), 1);

        // Subsequent timeout stays demoted and preserves all quarantined handles without drop.
        assert_eq!(
            machine.record_wait_outcome(GpuWaitOutcome::TimedOut, 1000),
            GpuWaitOutcome::TimedOut
        );
        assert!(machine.is_demoted());
        assert_eq!(machine.timeout_count(), 2);
        assert_eq!(machine.quarantined_len(), 2);
    }

    #[test]
    fn metal_context_partitioned_residency_registration_smoke() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let small_buf = MtlBuffer::alloc(&ctx.device, 64 * 1024).expect("alloc 64 KiB");
        let dyn_buf = MtlBuffer::alloc(&ctx.device, 2 * 1024 * 1024).expect("alloc 2 MiB dyn");
        let static_buf =
            MtlBuffer::alloc(&ctx.device, 2 * 1024 * 1024).expect("alloc 2 MiB static");
        ctx.register_resident(&[&small_buf, &static_buf]);
        ctx.register_dynamic_resident(&[&dyn_buf]);
        let cb = ctx.new_command_buffer();
        cb.commit();
        let outcome = wait_command_buffer_with_mode_and_timeout(
            &cb,
            true,
            Some(Duration::from_secs(10)),
        );
        assert_eq!(outcome, GpuWaitOutcome::Completed);
        assert!(!ctx.metal4_demoted());
    }

    #[test]
    fn macos_major_version_parses_and_queries_live_os() {
        assert_eq!(parse_macos_major_version("26.5.1"), 26);
        assert_eq!(parse_macos_major_version("27.0"), 27);
        assert_eq!(parse_macos_major_version("15.4.1"), 15);
        assert_eq!(parse_macos_major_version(" 26 "), 26);
        assert_eq!(parse_macos_major_version(""), 0);
        assert_eq!(parse_macos_major_version("invalid"), 0);

        #[cfg(target_os = "macos")]
        {
            let major = macos_major_version();
            assert!(major >= 13, "expected macOS major version >= 13, got {major}");
            assert_eq!(major, macos_major_version());
        }
    }

    #[test]
    fn int8_prefill_shader_compiles_cleanly_on_metal_3_1_and_4_0() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };

        // 1. Verify compilation under active language version (Metal 4.0 on macOS 26+).
        ctx.compile_int8_prefill_library(None)
            .expect("int8_prefill.metal must compile cleanly under active Metal language version");
        assert!(ctx.pipeline("int8_pack_g64").is_ok());
        assert!(ctx.pipeline("int8_pack_g256").is_ok());
        assert!(ctx.pipeline("int8_matmul_q8_g64_portable").is_ok());
        if ctx.lang_version == MTLLanguageVersion::Version4_0 {
            assert!(ctx.pipeline("int8_matmul_q8_g64_m5").is_ok());
            assert!(ctx.pipeline("int8_matmul_q4_g64_m5").is_ok());
        }

        // 2. Explicitly verify Metal 3.1 compatibility (without breaking existing 3.1 targets).
        let mut ctx31 = MetalContext::new().expect("MetalContext::new");
        ctx31.lang_version = MTLLanguageVersion::Version3_1;
        ctx31.lang_version_str = METAL_LANG_VERSION_3_1;
        ctx31
            .compile_int8_prefill_library(None)
            .expect("int8_prefill.metal must compile cleanly under Metal 3.1");
        assert!(ctx31.pipeline("int8_pack_g64").is_ok());
        assert!(ctx31.pipeline("int8_pack_g256").is_ok());
        assert!(ctx31.pipeline("int8_matmul_q8_g64_portable").is_ok());
        assert!(
            ctx31.pipeline("int8_matmul_q8_g64_m5").is_err(),
            "Metal 4.0+ M5 kernels must stay guarded out under Metal 3.1"
        );
        assert!(
            ctx31.pipeline("int8_matmul_q4_g64_m5").is_err(),
            "Metal 4.0+ M5 Q4 kernel must stay guarded out under Metal 3.1"
        );
        assert_eq!(
            ctx.supports_apple10_int8_prefill(),
            ctx.metal_arch_gen() >= 16
        );
    }

    #[test]
    fn gpu_error_propagation_latches_and_wait_completed_checked_works() {
        assert!(outcome_to_checked_result(GpuWaitOutcome::Completed, None).is_ok());
        assert!(
            outcome_to_checked_result(GpuWaitOutcome::Error, Some("boom".to_string()))
                .unwrap_err()
                .contains("boom")
        );
        assert!(
            outcome_to_checked_result(GpuWaitOutcome::TimedOut, Some("timeout".to_string()))
                .unwrap_err()
                .contains("timeout")
        );

        clear_gpu_error();
        assert!(!had_gpu_error());
        assert!(last_gpu_error().is_none());

        let count_before = gpu_error_count();
        record_gpu_error("simulated Metal GPU fault".to_string());
        assert!(had_gpu_error());
        assert_eq!(
            last_gpu_error().as_deref(),
            Some("simulated Metal GPU fault")
        );
        assert!(gpu_error_count() >= count_before + 1);
        clear_gpu_error();
        assert!(!had_gpu_error());
        assert!(last_gpu_error().is_none());

        if let Ok(ctx) = MetalContext::new() {
            let cb = ctx.new_command_buffer();
            cb.commit();
            assert!(ctx.wait_completed_checked(&cb).is_ok());
            assert!(!ctx.had_gpu_error());
        }
    }

    #[test]
    fn binary_archive_size_cap_deletes_oversized_and_allows_bounded() {
        assert_eq!(parse_binary_archive_max_bytes("64"), Some(64 * 1024 * 1024));
        assert_eq!(parse_binary_archive_max_bytes(" 0 "), Some(0));
        assert_eq!(parse_binary_archive_max_bytes("bad"), None);

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("metal_archive_cap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let arch_path = dir.join("pipelines_test.binarchive");
        let tmp_path = dir.join("pipelines_test.binarchive.tmp");

        // 1. Existing file <= cap is accepted on load.
        std::fs::write(&arch_path, vec![0xAAu8; 512]).unwrap();
        assert!(check_existing_archive_within_cap(&arch_path, 1024));
        assert!(arch_path.is_file());

        // 2. Existing file > cap is deleted and rejected so caller rebuilds cleanly.
        std::fs::write(&arch_path, vec![0xBBu8; 2048]).unwrap();
        assert!(!check_existing_archive_within_cap(&arch_path, 1024));
        assert!(!arch_path.exists());

        // 3. Serialize commit succeeds when <= cap, skips & deletes when > cap.
        std::fs::write(&tmp_path, vec![0xCCu8; 512]).unwrap();
        assert!(commit_archive_within_cap(&tmp_path, &arch_path, 1024));
        assert!(arch_path.is_file());
        assert!(!tmp_path.exists());

        std::fs::write(&tmp_path, vec![0xDDu8; 2048]).unwrap();
        assert!(!commit_archive_within_cap(&tmp_path, &arch_path, 1024));
        assert!(!tmp_path.exists());
        assert!(!arch_path.exists());
    }

    #[test]
    fn oom_reclaimer_hook_runs_guards_reentrancy_and_unregisters() {
        let called_bytes = Arc::new(AtomicUsize::new(0));
        let reentrant_result = Arc::new(AtomicUsize::new(usize::MAX));
        let cb_bytes = Arc::clone(&called_bytes);
        let cb_reent = Arc::clone(&reentrant_result);

        let id = register_oom_reclaimer(move |req| {
            cb_bytes.store(req, Ordering::SeqCst);
            // Nested call on the same thread must short-circuit to 0 without deadlocking/recursing.
            cb_reent.store(try_reclaim_on_oom(128), Ordering::SeqCst);
            4096
        });

        let freed = try_reclaim_on_oom(1_048_576);
        assert_eq!(called_bytes.load(Ordering::SeqCst), 1_048_576);
        assert_eq!(reentrant_result.load(Ordering::SeqCst), 0);
        assert!(freed >= 4096);

        assert!(unregister_oom_reclaimer(id));
        assert!(!unregister_oom_reclaimer(id));
    }

    #[test]
    fn wavefit_split_k_aligns_across_7c_14c_30c_40c_chips_without_stragglers() {
        // Chip-name fallback estimates
        assert_eq!(estimate_gpu_core_count_from_name("Apple M1"), 8);
        assert_eq!(estimate_gpu_core_count_from_name("Apple M1 Pro"), 14);
        assert_eq!(estimate_gpu_core_count_from_name("Apple M2 Max"), 38);
        assert_eq!(estimate_gpu_core_count_from_name("Apple M3 Ultra"), 80);
        assert_eq!(estimate_gpu_core_count_from_name("Apple M4 Max"), 40);
        assert_eq!(estimate_gpu_core_count_from_name("Apple M5 Pro"), 20);

        // Long KV (max_splits = 64) across 7c, 14c, 30c, 40c chips:
        // 7c (target = 14 TGs):
        assert_eq!(wavefit_split_k_for_cores(7, 4, 8192, 128), 3); // 12 <= 14 (tail 5/7 >= 50%)
        assert_eq!(wavefit_split_k_for_cores(7, 8, 8192, 128), 1); // 8 <= 14 (k=2 -> 16 > 14)
        assert_eq!(wavefit_split_k_for_cores(7, 16, 8192, 128), 1); // already >= 14

        // 14c (target = 28 TGs, e.g. M1 Pro):
        assert_eq!(wavefit_split_k_for_cores(14, 4, 8192, 128), 7); // 28 == 28 exact fit
        assert_eq!(wavefit_split_k_for_cores(14, 8, 8192, 128), 3); // 24 <= 28 (tail 10/14 >= 50%)
        assert_eq!(wavefit_split_k_for_cores(14, 16, 8192, 128), 1); // 16 <= 28 (k=2 -> 32 > 28)

        // 30c (target = 60 TGs, e.g. M2 Max 30-core):
        assert_eq!(wavefit_split_k_for_cores(30, 4, 8192, 128), 15); // 60 == 60 exact fit
        assert_eq!(wavefit_split_k_for_cores(30, 8, 8192, 128), 7); // 56 <= 60 (tail 26/30)
        assert_eq!(wavefit_split_k_for_cores(30, 16, 8192, 128), 3); // 48 <= 60 (tail 18/30)

        // 40c (target = 80 TGs, e.g. M3/M4 Max 40-core):
        assert_eq!(wavefit_split_k_for_cores(40, 4, 8192, 128), 20); // 80 == 80 exact fit
        assert_eq!(wavefit_split_k_for_cores(40, 8, 8192, 128), 10); // 80 == 80 exact fit
        assert_eq!(wavefit_split_k_for_cores(40, 16, 8192, 128), 5); // 80 == 80 exact fit

        // Straggler tail wave snapping when kv_len caps max_splits into a sparse 2nd wave:
        // 14c, 8 heads, max_splits=2 -> 16 TGs = 14 + 2 (14% straggler tail) -> snaps to 1!
        assert_eq!(wavefit_split_k_for_cores(14, 8, 256, 128), 1);
        // 30c, 16 heads, max_splits=2 -> 32 TGs = 30 + 2 (6.7% straggler tail) -> snaps to 1!
        assert_eq!(wavefit_split_k_for_cores(30, 16, 256, 128), 1);
        // 14c, 2 heads, max_splits=8 -> 16 TGs = 14 + 2 -> snaps to 7 (14 TGs = 100% 1st wave)!
        assert_eq!(wavefit_split_k_for_cores(14, 2, 1024, 128), 7);

        // Edge cases: short KV or zero heads -> 1.
        assert_eq!(wavefit_split_k_for_cores(14, 0, 4096, 128), 1);
        assert_eq!(wavefit_split_k_for_cores(14, 4, 64, 128), 1);

        if let Ok(ctx) = MetalContext::new() {
            assert!(ctx.gpu_core_count >= 1);
            let k = ctx.wavefit_split_k(4, 8192, 128);
            assert!(k >= 1 && k * 4 <= (ctx.gpu_core_count as usize) * 2);
        }
    }

    #[test]
    fn uma_sentinel_spinwait_and_env_toggle() {
        assert!(!parse_uma_sentinel_value(""));
        assert!(!parse_uma_sentinel_value("0"));
        assert!(!parse_uma_sentinel_value("false"));
        assert!(parse_uma_sentinel_value("1"));
        assert!(parse_uma_sentinel_value("true"));
        assert!(parse_uma_sentinel_value("ON"));

        // Pure AtomicU32 adaptive spin-wait test (immediate, async wakeup, and timeout).
        let atom = Arc::new(AtomicU32::new(0));
        assert!(spin_wait_atomic_u32(&atom, 5, |v| v == 0));
        assert!(!spin_wait_atomic_u32(&atom, 0, |v| v == 42));
        assert!(!spin_wait_atomic_u32(&atom, 2, |v| v == 42));

        let atom_bg = Arc::clone(&atom);
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1));
            atom_bg.store(42, Ordering::Release);
        });
        assert!(spin_wait_atomic_u32(&atom, 200, |v| v == 42));
        h.join().unwrap();

        if let Ok(ctx) = MetalContext::new() {
            let sentinel = UmaSentinel::new(&ctx.device).expect("UmaSentinel::new");
            assert_eq!(sentinel.buffer().len(), UmaSentinel::SENTINEL_BYTES);
            assert_eq!(sentinel.load(), 0);
            sentinel.store(7);
            assert!(sentinel.spin_wait_value(7, 10));
            assert!(sentinel.spin_wait_at_least(5, 10));
            assert!(!sentinel.spin_wait_value(8, 2));
            sentinel.reset();
            assert_eq!(sentinel.load(), 0);
        }
    }

    #[test]
    fn placement_sparse_kv_plan_gates_metal4_apple9_and_falls_back_on_apple7() {
        // 1. Pure capability gate: requires Metal 4 + Apple9+ (arch_gen >= 15) + not demoted.
        assert!(!supports_placement_sparse_kv_caps(false, 13, false)); // Metal 3 / Apple7 (M1)
        assert!(!supports_placement_sparse_kv_caps(true, 13, false)); // Apple7 even if Metal 4 flag set
        assert!(!supports_placement_sparse_kv_caps(true, 14, false)); // Apple8 (M2)
        assert!(!supports_placement_sparse_kv_caps(false, 15, false)); // Apple9 without Metal 4
        assert!(supports_placement_sparse_kv_caps(true, 15, false)); // Apple9 (M3) + Metal 4
        assert!(supports_placement_sparse_kv_caps(true, 16, false)); // Apple9/M4 + Metal 4
        assert!(supports_placement_sparse_kv_caps(true, 17, false)); // Apple10/M5 + Metal 4
        assert!(!supports_placement_sparse_kv_caps(true, 16, true)); // Demoted Metal 4 -> fallback

        // 2. Metal 4 / Apple9+ PlacementSparse mode with 64 KiB incremental page commitment & tail decommit.
        let reserve = 16 * 1024 * 1024; // 16 MiB virtual reservation (256 x 64 KiB pages)
        let mut sparse = PlacementSparseKvPlan::new(reserve, SparseKvPageSize::KiB64, true);
        assert_eq!(sparse.strategy(), KvAllocationStrategy::PlacementSparse);
        assert_eq!(sparse.virtual_reserve_bytes(), reserve);
        assert_eq!(sparse.total_pages(), 256);
        assert_eq!(sparse.committed_pages(), 0);
        assert_eq!(sparse.committed_bytes(), 0);

        // Commit 100 KiB -> commits exactly 2 pages (128 KiB), NOT 16 MiB!
        let added1 = sparse.ensure_committed_bytes(100 * 1024).unwrap();
        assert_eq!(added1, 128 * 1024);
        assert_eq!(sparse.committed_pages(), 2);
        assert_eq!(sparse.committed_bytes(), 128 * 1024);
        assert!(sparse.is_page_committed(0));
        assert!(sparse.is_page_committed(1));
        assert!(!sparse.is_page_committed(2));
        assert!(sparse.savings_vs_virtual_ratio() > 0.99);

        // Re-requesting inside already committed range commits 0 new bytes.
        assert_eq!(sparse.ensure_committed_bytes(120 * 1024).unwrap(), 0);
        assert_eq!(sparse.commit_ops(), 1);

        // Non-contiguous sparse range commit at offset 1 MiB (page 16): commits only 1 page!
        let added_sparse = sparse
            .ensure_committed_range(1024 * 1024, 32 * 1024)
            .unwrap();
        assert_eq!(added_sparse, 64 * 1024);
        assert_eq!(sparse.committed_pages(), 3);
        assert!(sparse.is_page_committed(16));
        assert!(!sparse.is_page_committed(15));

        // Decommit tail above 64 KiB -> frees page 1 and page 16 (128 KiB reclaimed)!
        let reclaimed = sparse.decommit_tail_above(64 * 1024);
        assert_eq!(reclaimed, 128 * 1024);
        assert_eq!(sparse.committed_pages(), 1);
        assert!(sparse.is_page_committed(0));
        assert!(!sparse.is_page_committed(1));
        assert!(!sparse.is_page_committed(16));

        // Out-of-reservation range returns Err cleanly.
        assert!(sparse.ensure_committed_bytes(reserve + 1).is_err());

        // 3. 256 KiB page recommendation for > 64 MiB virtual reservations.
        assert_eq!(
            SparseKvPageSize::recommended_for_reservation(32 * 1024 * 1024),
            SparseKvPageSize::KiB64
        );
        assert_eq!(
            SparseKvPageSize::recommended_for_reservation(128 * 1024 * 1024),
            SparseKvPageSize::KiB256
        );
        let mut sparse256 =
            PlacementSparseKvPlan::new(4 * 1024 * 1024, SparseKvPageSize::KiB256, true);
        assert_eq!(
            sparse256.ensure_committed_bytes(300 * 1024).unwrap(),
            512 * 1024
        );
        assert_eq!(sparse256.committed_pages(), 2);

        // 4. Metal 3 / Apple7 automatic fallback uses geometric doubling allocation.
        let mut fb = PlacementSparseKvPlan::new(1024 * 1024, SparseKvPageSize::KiB64, false);
        assert_eq!(fb.strategy(), KvAllocationStrategy::DoublingFallback);
        assert_eq!(fb.ensure_committed_bytes(10 * 1024).unwrap(), 64 * 1024); // 64 KiB
        assert_eq!(fb.ensure_committed_bytes(70 * 1024).unwrap(), 64 * 1024); // doubles to 128 KiB
        assert_eq!(fb.committed_bytes(), 128 * 1024);
        assert_eq!(fb.ensure_committed_bytes(300 * 1024).unwrap(), 384 * 1024); // doubles to 512 KiB
        assert_eq!(fb.committed_bytes(), 512 * 1024);
        fb.reset();
        assert_eq!(fb.committed_bytes(), 0);

        // 5. RetainedGlobalBuf smoke test + live MetalContext capability parity.
        if let Ok(ctx) = MetalContext::new() {
            assert_eq!(
                ctx.supports_placement_sparse_kv(),
                supports_placement_sparse_kv_caps(
                    ctx.metal4_supported,
                    ctx.arch_gen,
                    is_metal4_demoted()
                )
            );
            let gbuf = RetainedGlobalBuf::alloc(&ctx.device, 4096).expect("RetainedGlobalBuf::alloc");
            assert_eq!(gbuf.len(), 4096);
            assert!(!gbuf.is_empty());
            assert!(gbuf.alloc_len() >= 4096);
            gbuf.as_mut_slice::<u32>(4).copy_from_slice(&[11, 22, 33, 44]);
            assert_eq!(gbuf.as_slice::<u32>(4), &[11, 22, 33, 44]);
            assert_eq!(gbuf.contents_ptr(), gbuf.as_mtl_buffer().contents_ptr());
        }
    }
}
