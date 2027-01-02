//! Expert weight storage for `Pack-of-Pups` MoE layers:
//! - `Resident`: zero-copy `mmap` (`newBufferWithBytesNoCopy`) of all 40 layers (`9.31 GB`, max speed).
//! - `BoundedSlru`: hard-bounded fixed-size Metal slab pool (`--expert-cache-mib`) streaming
//!   individual `909,312`-byte `ExpertPacked` records via `F_NOCACHE` `pread` (0 OS page-cache bloat,
//!   runs 35B MoE in `< 8 GB` total RAM!) featuring:
//!   1. **Per-Layer Partitioned Exact W-TinyLFU + 96-Slot Ping-Pong Transient Bypass Bank**:
//!      splits `slab_buf` with zero extra Metal RAM into per-layer persistent partitions
//!      (`[0..persist_cap)`) and two 48-slot ping-pong transient banks (`[persist_cap..max_slots)`,
//!      indexed by `layer & 1`), completely eliminating `T=8` burst thrashing / Belady cliffs.
//!   2. **All-`T` Router Lookahead + `QD=4` Direct-to-Slab Background Prefetch + Sorted Coalesced `pread`**:
//!      scores up to 8 token rows against `W_router[L+1]` in parallel, prefetches up to 16 uncached
//!      experts directly into `transient_bank[(L+1) & 1]` with `QD=4` (zero `memcpy` on bypassed hits!),
//!      and coalesces adjacent cold-miss `(e, slot)` pairs into contiguous multi-expert `pread` runs.
//!   3. **Double-Buffered Async Layer-`L+1` Prefill Streaming**:
//!      overlaps 4-way parallel `58.2 MB` `F_NOCACHE` NVMe reads of Layer `L+1` into ping-pong
//!      windows `[0..256)` / `[256..512)` behind Layer `L`'s GPU MoE + Layer `L+1`'s Attention/GDN,
//!      while preserving persistent slots `>= 512` untouched for hybrid skip-cached prefill.

use std::collections::VecDeque;
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use rayon::prelude::*;

use crate::format::{EXPERT_STRIDE_BYTES, LAYER_EXPERTS_BYTES, PupBinFile};
use crate::metal::MtlBuffer;

#[cfg(target_os = "macos")]
const F_NOCACHE: libc::c_int = 48;
#[cfg(target_os = "macos")]
const F_RDAHEAD: libc::c_int = 45;

/// Maximum bytes per single `libc::pread` syscall (`1 GiB`) to avoid Darwin's `> INT_MAX` `EINVAL`.
const MAX_PREAD_CHUNK_BYTES: usize = 1024 * 1024 * 1024;

/// Advise macOS VM that a retired/reclaimed host byte range can be lazily reclaimed
/// (`MADV_FREE_REUSABLE`) without unmapping or forcing immediate zero-fill page faults.
///
/// Only operates on full OS pages strictly contained inside `[ptr .. ptr + len)` so adjacent
/// live heap allocations sharing a boundary page are never touched.
#[inline]
pub(crate) fn advise_reusable_host_bytes(ptr: *mut u8, len: usize) -> bool {
    #[cfg(target_os = "macos")]
    {
        if ptr.is_null() || len == 0 {
            return false;
        }
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return false;
        }
        let ps = page_size as usize;
        let addr = ptr as usize;
        let aligned_start = addr.next_multiple_of(ps);
        let end = addr.saturating_add(len);
        let aligned_end = end & !(ps - 1);
        if aligned_end <= aligned_start {
            return false;
        }
        let aligned_len = aligned_end - aligned_start;
        let ret = unsafe {
            libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_len,
                libc::MADV_FREE_REUSABLE,
            )
        };
        ret == 0
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ptr, len);
        false
    }
}

/// Mark the interior full pages of a retired/reclaimed host `Vec<T>` as `MADV_FREE_REUSABLE`.
#[inline]
pub(crate) fn advise_reusable_vec<T>(buf: &mut Vec<T>) -> bool {
    let cap_bytes = buf.capacity().saturating_mul(std::mem::size_of::<T>());
    buf.clear();
    if cap_bytes == 0 {
        return false;
    }
    advise_reusable_host_bytes(buf.as_mut_ptr() as *mut u8, cap_bytes)
}

/// Default number of transformer layers when `BoundedExpertCache::open` is called without layer count.
const DEFAULT_NUM_LAYERS: usize = 40;

/// Number of transient bypass slots per parity bank (`2 * 48 = 96` total slots inside `slab_buf`).
const TRANSIENT_BANK_SLOTS: usize = 48;
const TRANSIENT_TOTAL_SLOTS: usize = 2 * TRANSIENT_BANK_SLOTS;

/// Default transient bypass slots retained per parity bank during `T = 1` decode (`8` per bank =
/// `16` total), absorbing up to `+80` persistent SLRU slots while preserving `T = 1` prefetch.
const DECODE_T1_TRANSIENT_RESERVE: usize = 8;
/// Default transient bypass slots retained per parity bank during `T = 2..=4` decode (`16` per
/// bank = `32` total, matching `DEFAULT_PREFETCH_MAX`), absorbing up to `+64` persistent SLRU slots.
const DECODE_T4_TRANSIENT_RESERVE: usize = 16;
/// Default transient bypass slots retained per parity bank during `T = 5..=8` decode (`24` per
/// bank = `48` total), absorbing up to `+48` persistent SLRU slots.
const DECODE_T8_TRANSIENT_RESERVE: usize = 24;

/// Sentinel entry in `PartitionPolicy::slot_owner` indicating a physical slot is currently owned
/// by the transient bypass bank rather than a persistent layer partition.
const UNOWNED_SLOT_OWNER: (u16, u16) = (u16::MAX, u16::MAX);

fn absorb_bypass_env_enabled() -> bool {
    std::env::var("PEWTER_ABSORB_BYPASS")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

/// Maximum uncached experts queued per speculative Layer-`L+1` lookahead prefetch.
const PREFETCH_MAX_EXPERTS: usize = 32;

/// Default uncached experts queued per speculative Layer-`L+1` lookahead prefetch (overridable via `PUPS_EXPERT_PREFETCH_MAX`).
const DEFAULT_PREFETCH_MAX: usize = 16;

/// Default parallel NVMe queue depth (`QD=4`) for background speculative prefetch and async prefill streaming
/// (overridable via `PUPS_EXPERT_QD`).
const PREFETCH_QD: usize = 4;

/// Cache TTL (`2 s`) for `NSProcessInfo.processInfo.thermalState` polling so hot per-layer
/// prefetch dispatches never pay Objective-C bridge overhead on every step.
const THERMAL_POLL_TTL: Duration = Duration::from_secs(2);

/// macOS thermal pressure state mapped from `NSProcessInfoThermalState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

/// Scale effective NVMe prefetch queue depth under thermal pressure:
/// - `Nominal` / `Fair` -> unchanged `base_qd`
/// - `Serious` -> `max(2, base_qd / 2)` (clamped to `<= base_qd` if user configured `base_qd == 1`)
/// - `Critical` -> `1`
#[inline]
pub(crate) fn scale_qd_for_thermal(base_qd: usize, state: ThermalState) -> usize {
    let qd = base_qd.max(1);
    match state {
        ThermalState::Nominal | ThermalState::Fair => qd,
        ThermalState::Serious => (qd / 2).max(2).min(qd),
        ThermalState::Critical => 1,
    }
}

fn thermal_qd_backoff_enabled() -> bool {
    std::env::var("PEWTER_THERMAL_QD_BACKOFF")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

#[cfg(target_os = "macos")]
fn query_os_thermal_state() -> ThermalState {
    use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
    let info = NSProcessInfo::processInfo();
    match info.thermalState() {
        NSProcessInfoThermalState::Nominal => ThermalState::Nominal,
        NSProcessInfoThermalState::Fair => ThermalState::Fair,
        NSProcessInfoThermalState::Serious => ThermalState::Serious,
        NSProcessInfoThermalState::Critical => ThermalState::Critical,
        _ => ThermalState::Nominal,
    }
}

#[cfg(not(target_os = "macos"))]
fn query_os_thermal_state() -> ThermalState {
    ThermalState::Nominal
}

/// TTL-cached thermal state sampler (`2 s` TTL by default).
pub(crate) struct ThermalStateCache {
    ttl: Duration,
    last_polled: Option<Instant>,
    cached: ThermalState,
}

impl ThermalStateCache {
    pub(crate) fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            last_polled: None,
            cached: ThermalState::Nominal,
        }
    }

    pub(crate) fn get_or_poll(&mut self, now: Instant, poll_fn: impl FnOnce() -> ThermalState) -> ThermalState {
        if let Some(ts) = self.last_polled
            && now.saturating_duration_since(ts) < self.ttl
        {
            return self.cached;
        }
        let fresh = poll_fn();
        self.cached = fresh;
        self.last_polled = Some(now);
        fresh
    }
}

pub(crate) fn cached_thermal_state() -> ThermalState {
    static CACHE: std::sync::OnceLock<Mutex<ThermalStateCache>> = std::sync::OnceLock::new();
    let mu = CACHE.get_or_init(|| Mutex::new(ThermalStateCache::new(THERMAL_POLL_TTL)));
    if let Ok(mut guard) = mu.lock() {
        guard.get_or_poll(Instant::now(), query_os_thermal_state)
    } else {
        ThermalState::Nominal
    }
}

/// Return the effective prefetch queue depth scaled by cached `NSProcessInfo.thermalState` (2 s TTL).
#[inline]
pub(crate) fn thermal_adjusted_prefetch_qd(base_qd: usize) -> usize {
    if !thermal_qd_backoff_enabled() {
        return base_qd.max(1);
    }
    scale_qd_for_thermal(base_qd, cached_thermal_state())
}

fn effective_prefetch_qd() -> usize {
    std::env::var("PUPS_EXPERT_QD")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|q| q.clamp(1, 16))
        .unwrap_or(PREFETCH_QD)
}

fn effective_prefetch_max() -> usize {
    std::env::var("PUPS_EXPERT_PREFETCH_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, PREFETCH_MAX_EXPERTS))
        .unwrap_or(DEFAULT_PREFETCH_MAX)
}

fn effective_tinylfu_decay(num_layers: usize) -> u64 {
    std::env::var("PUPS_EXPERT_DECAY")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|d| d.max(256))
        .unwrap_or_else(|| ((num_layers.max(1) as u64) * DUAL_DECAY_LAYER_STRIDE).max(256))
}

fn tight_stale_admit_enabled() -> bool {
    std::env::var("PUPS_EXPERT_STALE_ADMIT")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

fn expert_profile_enabled() -> bool {
    std::env::var("PEWTER_EXPERT_PROFILE")
        .ok()
        .or_else(|| std::env::var("PUPS_EXPERT_PROFILE").ok())
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

fn expert_coact_enabled() -> bool {
    std::env::var("PUPS_EXPERT_COACT")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

pub(crate) fn parse_post_layer_prefetch_env(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Whether post-layer-L `L+1` expert prefetch scheduling (`PEWTER_POST_LAYER_PREFETCH`,
/// opt-in default `false` on Apple7 M1 Pro after `-5.45%` prefill / `+0.74%` decode A/B;
/// set `=1` to gate speculative `L+1` background NVMe prefetch reads until current layer `L`'s
/// mandatory miss reads have drained, `AmaFloat` `24e9e5f1`).
pub fn post_layer_prefetch_enabled() -> bool {
    std::env::var("PEWTER_POST_LAYER_PREFETCH")
        .ok()
        .map(|v| parse_post_layer_prefetch_env(&v))
        .unwrap_or(false)
}

/// Upper logit-bias ceiling used by [`RouterGapBiasAuto::compute_row_biases`] (`sushi` `2050c555`).
pub const ROUTER_ROW_BIAS_SCALE_MAX: f32 = 1.0;

/// Freed-KV / workspace temporary SLRU slab loan ceiling fraction (`75%`, `RustingStrata` `0152807`).
pub const SLAB_LOAN_FRACTION_NUM: usize = 3;
pub const SLAB_LOAN_FRACTION_DEN: usize = 4;

/// Minimum prefill token count to trigger end-of-prefill SLRU expert seeding
/// (`oy-ai/konyok` `e9b00b72`).
pub const DEFAULT_PREFILL_SEED_MIN_TOKENS: usize = 512;

pub(crate) fn parse_prefill_seed_slots(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Whether end-of-prefill SLRU expert seeding (`PUPS_PREFILL_SEED_SLOTS`) is enabled
/// (opt-in default `false` — sync seeding added prefill overhead on short `pp512-tg64` runs;
/// set `PUPS_PREFILL_SEED_SLOTS=1` for long domain-specific prefills + long decode).
pub fn prefill_seed_slots_enabled() -> bool {
    std::env::var("PUPS_PREFILL_SEED_SLOTS")
        .ok()
        .map(|v| parse_prefill_seed_slots(&v))
        .unwrap_or(false)
}

/// Maximum critical flip-gap samples retained per layer by [`RouterGapBiasAuto`].
pub const ROUTER_GAP_SAMPLE_CAP: usize = 512;

/// Staggered step/layer sampling stride (`(step + layer) % 8 == 0`) for [`RouterGapBiasAuto`].
pub const ROUTER_GAP_STAGGER_STRIDE: usize = 8;

/// Lower clamp bound for per-layer normalized flip-gap ratio `r_l`.
pub const ROUTER_GAP_RATIO_MIN: f32 = 0.25;

/// Upper clamp bound for per-layer normalized flip-gap ratio `r_l`.
pub const ROUTER_GAP_RATIO_MAX: f32 = 3.0;

pub(crate) fn parse_expert_cache_bias(raw: &str) -> Option<f32> {
    let v = raw.trim().parse::<f32>().ok()?;
    if v.is_finite() && v >= 0.0 {
        Some(v)
    } else {
        None
    }
}

/// Opt-in resident expert logit bias base (`PUPS_EXPERT_CACHE_BIAS`, default `0.0` = disabled /
/// bit-exact; per `beamivalice/sushi` `bias_auto.zig`).
pub fn expert_cache_bias_from_env() -> f32 {
    std::env::var("PUPS_EXPERT_CACHE_BIAS")
        .ok()
        .and_then(|v| parse_expert_cache_bias(&v))
        .unwrap_or(0.0)
}

/// Compute the MoE top-`K` critical flip gap `l_{k-1} - l_k >= 0` (margin between the weakest
/// selected expert and the strongest unselected runner-up expert) in `O(N)` without full sorting.
pub fn compute_critical_flip_gap(logits: &[f32], top_k: usize) -> Option<f32> {
    if top_k == 0 || logits.len() <= top_k {
        return None;
    }
    if logits.len() <= 256 {
        let mut buf = [f32::NEG_INFINITY; 256];
        let n = logits.len();
        for (dst, &v) in buf[..n].iter_mut().zip(logits.iter()) {
            *dst = if v.is_finite() { v } else { f32::NEG_INFINITY };
        }
        buf[..n].select_nth_unstable_by(top_k, |a, b| b.total_cmp(a));
        let runner_up = buf[top_k];
        let weakest_selected = buf[..top_k]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        if !runner_up.is_finite() || !weakest_selected.is_finite() {
            return None;
        }
        Some((weakest_selected - runner_up).max(0.0))
    } else {
        let mut buf: Vec<f32> = logits
            .iter()
            .map(|&v| if v.is_finite() { v } else { f32::NEG_INFINITY })
            .collect();
        buf.select_nth_unstable_by(top_k, |a, b| b.total_cmp(a));
        let runner_up = buf[top_k];
        let weakest_selected = buf[..top_k]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        if !runner_up.is_finite() || !weakest_selected.is_finite() {
            return None;
        }
        Some((weakest_selected - runner_up).max(0.0))
    }
}

/// Opt-in per-layer adaptive resident-expert router logit bias (`PUPS_EXPERT_CACHE_BIAS`,
/// default `0.0` = disabled/bit-exact; per `beamivalice/sushi` `bias_auto.zig`).
///
/// Samples up to `512` critical flip gaps (`l_{k-1} - l_k`) per layer staggered by
/// `(step + layer) % 8 == 0`, computes per-layer normalized ratio
/// `r_l = clamp(median_gap[l] / mean(median_gap), 0.25, 3.0)`, and returns resident logit bias
/// `base_bias * r_l`.
#[derive(Debug, Clone)]
pub struct RouterGapBiasAuto {
    num_layers: usize,
    base_bias: f32,
    samples: Vec<Vec<f32>>,
    write_cursor: Vec<usize>,
    median_gap: Vec<f32>,
    ratios: Vec<f32>,
    dirty: bool,
}

impl RouterGapBiasAuto {
    /// Construct a new `RouterGapBiasAuto` for `num_layers` with explicit `base_bias` (`0.0` disables).
    pub fn new(num_layers: usize, base_bias: f32) -> Self {
        let n = num_layers.max(1);
        let clean_bias = if base_bias.is_finite() && base_bias > 0.0 {
            base_bias
        } else {
            0.0
        };
        Self {
            num_layers: n,
            base_bias: clean_bias,
            samples: (0..n).map(|_| Vec::new()).collect(),
            write_cursor: vec![0usize; n],
            median_gap: vec![0.0f32; n],
            ratios: vec![1.0f32; n],
            dirty: false,
        }
    }

    /// Construct from `PUPS_EXPERT_CACHE_BIAS` (default `0.0` = disabled/bit-exact).
    pub fn from_env(num_layers: usize) -> Self {
        Self::new(num_layers, expert_cache_bias_from_env())
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.base_bias > 0.0 && self.base_bias.is_finite()
    }

    #[inline]
    pub fn base_bias(&self) -> f32 {
        self.base_bias
    }

    pub fn set_base_bias(&mut self, base_bias: f32) {
        self.base_bias = if base_bias.is_finite() && base_bias > 0.0 {
            base_bias
        } else {
            0.0
        };
    }

    /// Staggered sampling cadence predicate: `true` iff `(step + layer) % 8 == 0`.
    #[inline]
    pub fn is_staggered_sample_step(step: usize, layer: usize) -> bool {
        step.wrapping_add(layer)
            .is_multiple_of(ROUTER_GAP_STAGGER_STRIDE)
    }

    /// Returns `true` if `RouterGapBiasAuto` is enabled and `(step + layer) % 8 == 0`.
    #[inline]
    pub fn should_sample(&self, step: usize, layer: usize) -> bool {
        self.is_enabled() && layer < self.num_layers && Self::is_staggered_sample_step(step, layer)
    }

    /// Record one critical flip gap for `(step, layer)` if enabled and `(step + layer) % 8 == 0`.
    /// Retains up to `ROUTER_GAP_SAMPLE_CAP` (`512`) samples per layer using a bounded ring buffer.
    pub fn record_flip_gap(&mut self, step: usize, layer: usize, gap: f32) -> bool {
        if !self.should_sample(step, layer) || !gap.is_finite() || gap < 0.0 {
            return false;
        }
        let buf = &mut self.samples[layer];
        if buf.len() < ROUTER_GAP_SAMPLE_CAP {
            if buf.is_empty() {
                buf.reserve(ROUTER_GAP_SAMPLE_CAP.min(64));
            }
            buf.push(gap);
        } else {
            let cur = self.write_cursor[layer] % ROUTER_GAP_SAMPLE_CAP;
            buf[cur] = gap;
            self.write_cursor[layer] = cur + 1;
        }
        self.dirty = true;
        true
    }

    /// Compute and record the critical flip gap directly from raw router `logits` and `top_k`
    /// when `(step + layer) % 8 == 0`.
    pub fn record_from_logits(
        &mut self,
        step: usize,
        layer: usize,
        logits: &[f32],
        top_k: usize,
    ) -> Option<f32> {
        if !self.should_sample(step, layer) {
            return None;
        }
        let gap = compute_critical_flip_gap(logits, top_k)?;
        if self.record_flip_gap(step, layer, gap) {
            Some(gap)
        } else {
            None
        }
    }

    /// Recompute per-layer median flip gaps and normalized ratios
    /// `r_l = clamp(median_gap[l] / mean(median_gap), 0.25, 3.0)`.
    pub fn recompute_ratios(&mut self) {
        let mut scratch = [0.0f32; ROUTER_GAP_SAMPLE_CAP];
        let mut sum_med = 0.0f64;
        let mut active_layers = 0usize;

        for l in 0..self.num_layers {
            let s = &self.samples[l];
            if s.is_empty() {
                self.median_gap[l] = 0.0;
                continue;
            }
            let n = s.len().min(ROUTER_GAP_SAMPLE_CAP);
            scratch[..n].copy_from_slice(&s[..n]);
            scratch[..n].sort_unstable_by(|a, b| a.total_cmp(b));
            let med = if n % 2 == 1 {
                scratch[n / 2]
            } else {
                0.5 * (scratch[n / 2 - 1] + scratch[n / 2])
            };
            self.median_gap[l] = med;
            if med > 0.0 {
                sum_med += med as f64;
                active_layers += 1;
            }
        }

        if active_layers > 0 {
            let mean_med = (sum_med / (active_layers as f64)) as f32;
            if mean_med > 1e-12 {
                for l in 0..self.num_layers {
                    let med = self.median_gap[l];
                    if med > 0.0 {
                        self.ratios[l] = (med / mean_med)
                            .clamp(ROUTER_GAP_RATIO_MIN, ROUTER_GAP_RATIO_MAX);
                    } else {
                        self.ratios[l] = 1.0;
                    }
                }
            } else {
                self.ratios.fill(1.0);
            }
        } else {
            self.ratios.fill(1.0);
        }
        self.dirty = false;
    }

    /// Return the normalized critical flip-gap ratio `r_l` in `[0.25, 3.0]` for `layer`.
    pub fn layer_ratio(&mut self, layer: usize) -> f32 {
        if layer >= self.num_layers {
            return 1.0;
        }
        if self.dirty {
            self.recompute_ratios();
        }
        self.ratios[layer]
    }

    /// Return the resident-expert logit bias `base_bias * r_l` for `layer` (`0.0` when disabled).
    pub fn layer_bias(&mut self, layer: usize) -> f32 {
        if !self.is_enabled() || layer >= self.num_layers {
            return 0.0;
        }
        self.base_bias * self.layer_ratio(layer)
    }

    /// Read-only helper returning the up-to-date normalized ratio `r_l` for `layer` without
    /// mutating `self` (matches [`Self::layer_ratio`] even if `self.dirty` is set).
    fn current_layer_ratio(&self, layer: usize) -> f32 {
        if layer >= self.num_layers {
            return 1.0;
        }
        if !self.dirty {
            return self.ratios[layer];
        }
        let mut scratch = [0.0f32; ROUTER_GAP_SAMPLE_CAP];
        let mut sum_med = 0.0f64;
        let mut active_layers = 0usize;
        let mut target_med = 0.0f32;
        for l in 0..self.num_layers {
            let s = &self.samples[l];
            if s.is_empty() {
                continue;
            }
            let n = s.len().min(ROUTER_GAP_SAMPLE_CAP);
            scratch[..n].copy_from_slice(&s[..n]);
            scratch[..n].sort_unstable_by(|a, b| a.total_cmp(b));
            let med = if n % 2 == 1 {
                scratch[n / 2]
            } else {
                0.5 * (scratch[n / 2 - 1] + scratch[n / 2])
            };
            if l == layer {
                target_med = med;
            }
            if med > 0.0 {
                sum_med += med as f64;
                active_layers += 1;
            }
        }
        if active_layers > 0 && target_med > 0.0 {
            let mean_med = (sum_med / (active_layers as f64)) as f32;
            if mean_med > 1e-12 {
                return (target_med / mean_med).clamp(ROUTER_GAP_RATIO_MIN, ROUTER_GAP_RATIO_MAX);
            }
        }
        1.0
    }

    /// Compute per-row confidence-adjusted resident-expert router biases (`sushi` `2050c555`
    /// `armRows`/`rowShift`) for a draft/verify batch with token acceptance probabilities
    /// `draft_probs`:
    /// - `open = 1.15 - p.clamp(0.0, 1.0)`
    /// - `reach[r] = prod_{i < r} p[i]`
    /// - `row_shift = 0.25 * (0.3 / (open * reach.max(0.05))).ln()`
    /// - `deltas[r] = (delta + row_shift).clamp(0.0, delta.max(ROUTER_ROW_BIAS_SCALE_MAX))`
    ///
    /// High-confidence and low-reach tail rows lean harder toward cached experts, while uncertain
    /// frontier rows drop toward `0.0`. Returns all `0.0` when disabled.
    pub fn compute_row_biases(&self, layer: usize, draft_probs: &[f32]) -> Vec<f32> {
        if draft_probs.is_empty() {
            return Vec::new();
        }
        if !self.is_enabled() || layer >= self.num_layers {
            return vec![0.0; draft_probs.len()];
        }
        let delta = self.base_bias * self.current_layer_ratio(layer);
        let hi = delta.max(ROUTER_ROW_BIAS_SCALE_MAX);
        let mut deltas = Vec::with_capacity(draft_probs.len());
        let mut reach = 1.0f32;
        for &raw_p in draft_probs {
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let open = 1.15 - p;
            let row_shift = 0.25 * (0.3 / (open * reach.max(0.05))).ln();
            deltas.push((delta + row_shift).clamp(0.0, hi));
            reach *= p;
        }
        deltas
    }

    #[inline]
    pub fn sample_count(&self, layer: usize) -> usize {
        self.samples.get(layer).map_or(0, Vec::len)
    }

    pub fn median_gap(&mut self, layer: usize) -> f32 {
        if layer >= self.num_layers {
            return 0.0;
        }
        if self.dirty {
            self.recompute_ratios();
        }
        self.median_gap[layer]
    }

    pub fn reset(&mut self) {
        for s in &mut self.samples {
            s.clear();
        }
        self.write_cursor.fill(0);
        self.median_gap.fill(0.0);
        self.ratios.fill(1.0);
        self.dirty = false;
    }
}

/// Per-(layer, expert) routing count histogram accumulated during large prefills (`>= 512` tokens)
/// for end-of-prefill SLRU seeding (`oy-ai/konyok` `e9b00b72`).
#[derive(Debug, Clone)]
pub struct PrefillRoutingHistogram {
    counts: Vec<[u32; 256]>,
    prefill_tokens: usize,
}

impl PrefillRoutingHistogram {
    pub fn new(num_layers: usize) -> Self {
        Self {
            counts: vec![[0u32; 256]; num_layers.max(1)],
            prefill_tokens: 0,
        }
    }

    pub fn reset(&mut self) {
        for row in &mut self.counts {
            row.fill(0);
        }
        self.prefill_tokens = 0;
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.counts.len()
    }

    #[inline]
    pub fn prefill_tokens(&self) -> usize {
        self.prefill_tokens
    }

    #[inline]
    pub fn set_prefill_tokens(&mut self, tokens: usize) {
        self.prefill_tokens = tokens;
    }

    #[inline]
    pub fn add_prefill_tokens(&mut self, tokens: usize) {
        self.prefill_tokens = self.prefill_tokens.saturating_add(tokens);
    }

    #[inline]
    pub fn record_expert(&mut self, layer: usize, expert: u16, count: u32) {
        if layer < self.counts.len() && (expert as usize) < 256 {
            let slot = &mut self.counts[layer][expert as usize];
            *slot = slot.saturating_add(count);
        }
    }

    /// Record per-expert token counts from counting-sort tile descriptors `(tile_e, tile_cnt)`.
    pub fn record_tiles(&mut self, layer: usize, tile_e: &[u16], tile_cnt: &[u16]) {
        if layer >= self.counts.len() {
            return;
        }
        let row = &mut self.counts[layer];
        for (&e, &cnt) in tile_e.iter().zip(tile_cnt.iter()) {
            let eu = e as usize;
            if eu < 256 && cnt > 0 {
                row[eu] = row[eu].saturating_add(cnt as u32);
            }
        }
    }

    /// Record top-K routed expert IDs for one or more tokens at `layer` (+1 per occurrence).
    pub fn record_topk(&mut self, layer: usize, expert_ids: &[u16]) {
        if layer >= self.counts.len() {
            return;
        }
        let row = &mut self.counts[layer];
        for &e in expert_ids {
            let eu = e as usize;
            if eu < 256 {
                row[eu] = row[eu].saturating_add(1);
            }
        }
    }

    #[inline]
    pub fn count(&self, layer: usize, expert: u16) -> u32 {
        if layer < self.counts.len() && (expert as usize) < 256 {
            self.counts[layer][expert as usize]
        } else {
            0
        }
    }

    #[inline]
    pub fn layer_counts(&self, layer: usize) -> Option<&[u32; 256]> {
        self.counts.get(layer)
    }
}

/// FIFO async DMA/prefetch transfer completion queue (`AmaLS367/AmaFloat` `8e2954b4`):
/// drains completed entries from the head of a `VecDeque` and stops at the first incomplete
/// transfer, avoiding O(N) rescans of still-running transfers on each poll/wakeup.
pub(crate) struct FifoTransferQueue<T> {
    queue: VecDeque<T>,
}

impl<T> FifoTransferQueue<T> {
    pub(crate) fn new() -> Self {
        Self {
            queue: VecDeque::new(),
        }
    }

    #[inline]
    pub(crate) fn push_back(&mut self, item: T) {
        self.queue.push_back(item);
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.queue.len()
    }

    /// Drain completed transfers from the front of the FIFO queue, stopping immediately at the
    /// first incomplete transfer (`is_complete(ctx, front) == false`).
    pub(crate) fn poll_completed_with<C>(
        &mut self,
        ctx: &mut C,
        mut is_complete: impl FnMut(&C, &T) -> bool,
        mut on_complete: impl FnMut(&mut C, T),
    ) -> usize {
        let mut drained = 0usize;
        while let Some(front) = self.queue.front() {
            if !is_complete(ctx, front) {
                break;
            }
            if let Some(done) = self.queue.pop_front() {
                on_complete(ctx, done);
                drained += 1;
            }
        }
        drained
    }

    #[cfg(test)]
    pub(crate) fn poll_completed(
        &mut self,
        mut is_complete: impl FnMut(&T) -> bool,
        mut on_complete: impl FnMut(T),
    ) -> usize {
        let mut unit = ();
        self.poll_completed_with(
            &mut unit,
            |_, item| is_complete(item),
            |_, item| on_complete(item),
        )
    }
}

/// Maximum token rows evaluated in parallel during all-`T` router lookahead (`1..=8`).
const LOOKAHEAD_MAX_T: usize = 8;

/// Dual-decay EMA constants inspired by `RustingStudio/RustingStrata`:
/// - `fast_ema` decays by `0.95` every `num_layers * 32` accesses (~4 tokens -> ~54-token smooth
///   half-life, matching W-TinyLFU's proven `16,384`-op halving without integer quantization cliffs).
/// - `slow_ema` decays by `0.999` on the same cadence to preserve globally hot cross-domain experts
///   and persist across sessions in a ~40 KB binary profile (`~/.cache/pewter/expert_freq_<fp>.bin`).
const DUAL_DECAY_LAYER_STRIDE: u64 = 32;
const FAST_EMA_KEEP: f32 = 0.95;
const SLOW_EMA_KEEP: f32 = 0.999;
const SLOW_EMA_SCORE_WEIGHT: f32 = 0.05;
const PROFILE_LOAD_LAYER_CAP: f32 = 8.0;
const ONE_HIT_MAX_SCORE: f32 = 1.0 + SLOW_EMA_SCORE_WEIGHT + 1e-3;
/// 2-zone `HOT + STAGE` promotion thresholds (`zach0028/oxil` `1e6be1d469`):
/// promote a resident `STAGE` slot to `HOT` on its 2nd resident hit or strong DLFU score `>= 1.8`.
const HOT_PROMOTE_SCORE: f32 = 1.8;
const HOT_PROMOTE_RESIDENT_HITS: u16 = 2;
/// Default zero-I/O `PACER/H-OPT` eviction-shield horizon (`~8` decode steps).
pub const PACER_DEFAULT_HORIZON_STEPS: u64 = 8;
const PROFILE_MIN_ACCESSES_TO_SAVE: u64 = 1024;
const PROFILE_MAGIC: &[u8; 8] = b"PWEF0001";
const PROFILE_VERSION: u32 = 1;
const PROFILE_HEADER_BYTES: usize = 36;

/// Empirical `40 × 16` (`640 B`) cold-start hot-expert prior for Apache-2.0 `LoyalAI/Pack-of-Pups`.
/// Used ONLY on a fresh install when no user `~/.cache/pewter/expert_freq_*.bin` exists yet,
/// eliminating the cold-cache penalty on Run #1 while smoothly yielding to real session EMA scores.
const DEFAULT_PUPS_COLD_PRIOR: [[u8; 16]; 40] = [
    [111, 96, 157, 103, 205, 88, 167, 222, 198, 254, 210, 109, 132, 245, 226, 46],
    [162, 113, 133, 25, 66, 228, 82, 161, 102, 246, 146, 225, 127, 99, 209, 28],
    [38, 146, 125, 112, 200, 135, 3, 99, 158, 48, 110, 229, 181, 11, 189, 76],
    [60, 251, 134, 131, 234, 227, 33, 31, 205, 7, 111, 90, 98, 225, 196, 208],
    [186, 81, 78, 253, 108, 241, 72, 189, 105, 159, 56, 19, 132, 58, 115, 66],
    [244, 146, 130, 235, 159, 84, 184, 249, 180, 38, 86, 3, 34, 160, 77, 181],
    [61, 141, 175, 57, 38, 169, 192, 115, 46, 139, 156, 32, 148, 55, 104, 160],
    [153, 21, 220, 252, 215, 168, 227, 106, 53, 212, 158, 103, 135, 82, 84, 218],
    [95, 206, 237, 144, 131, 86, 255, 210, 102, 253, 70, 61, 96, 0, 22, 192],
    [177, 60, 181, 249, 240, 180, 218, 204, 82, 126, 145, 120, 108, 243, 214, 221],
    [165, 97, 160, 91, 180, 239, 69, 25, 75, 96, 185, 89, 46, 115, 188, 186],
    [127, 10, 23, 202, 254, 119, 174, 116, 33, 12, 203, 39, 133, 128, 215, 167],
    [52, 182, 24, 123, 107, 142, 132, 91, 192, 116, 223, 59, 172, 155, 60, 89],
    [50, 220, 229, 71, 198, 183, 101, 219, 213, 190, 175, 73, 112, 96, 58, 236],
    [43, 70, 62, 231, 196, 215, 157, 36, 180, 69, 214, 109, 149, 167, 24, 127],
    [215, 74, 59, 122, 62, 233, 49, 16, 102, 250, 234, 156, 177, 183, 221, 143],
    [25, 145, 127, 141, 112, 76, 182, 212, 211, 230, 130, 84, 188, 93, 128, 149],
    [88, 212, 51, 156, 127, 165, 180, 64, 164, 171, 35, 119, 251, 95, 161, 206],
    [126, 253, 206, 129, 88, 3, 218, 20, 10, 9, 132, 40, 165, 29, 13, 155],
    [84, 138, 99, 110, 252, 45, 30, 216, 6, 119, 11, 213, 113, 187, 202, 249],
    [84, 99, 204, 226, 5, 187, 11, 155, 213, 248, 159, 18, 202, 74, 80, 129],
    [234, 48, 107, 194, 223, 185, 125, 27, 25, 20, 156, 40, 174, 114, 131, 116],
    [20, 15, 44, 110, 160, 229, 38, 170, 89, 114, 79, 156, 22, 66, 136, 7],
    [79, 213, 103, 23, 141, 95, 93, 42, 142, 242, 134, 214, 27, 64, 200, 193],
    [125, 166, 64, 247, 228, 229, 36, 179, 34, 221, 112, 0, 109, 200, 181, 130],
    [125, 149, 211, 113, 214, 42, 132, 43, 63, 251, 238, 46, 107, 197, 7, 31],
    [69, 45, 137, 26, 120, 82, 150, 92, 40, 242, 107, 160, 251, 14, 98, 58],
    [36, 134, 70, 96, 184, 120, 214, 239, 129, 33, 138, 147, 61, 182, 106, 7],
    [75, 127, 64, 2, 141, 58, 142, 132, 145, 237, 71, 225, 78, 59, 101, 169],
    [91, 172, 77, 25, 185, 193, 219, 49, 8, 121, 227, 89, 132, 15, 174, 76],
    [205, 52, 193, 229, 175, 79, 12, 142, 17, 68, 217, 89, 126, 72, 32, 202],
    [246, 146, 200, 26, 65, 179, 107, 177, 225, 60, 3, 110, 228, 178, 66, 115],
    [150, 11, 188, 14, 3, 146, 196, 230, 193, 180, 165, 95, 192, 26, 85, 37],
    [89, 16, 180, 168, 206, 142, 249, 162, 132, 105, 1, 113, 125, 130, 82, 70],
    [125, 237, 183, 156, 112, 220, 199, 191, 13, 33, 135, 233, 137, 7, 113, 154],
    [9, 41, 158, 213, 138, 73, 83, 113, 198, 123, 100, 163, 5, 12, 10, 232],
    [157, 11, 119, 214, 192, 129, 176, 135, 242, 117, 6, 210, 55, 21, 207, 45],
    [62, 91, 177, 166, 184, 245, 13, 234, 74, 227, 176, 34, 161, 165, 47, 94],
    [223, 237, 220, 243, 154, 172, 192, 206, 184, 23, 56, 163, 203, 49, 170, 145],
    [37, 66, 67, 164, 60, 208, 74, 3, 51, 100, 129, 122, 249, 47, 203, 186],
];

/// Build a `num_layers * 256` `slow_ema` vector from the embedded 640-byte Pack-of-Pups prior.
/// Returns `None` for non-40-layer models so custom layer counts are never mis-seeded.
fn default_pups_cold_start_slow_ema(num_layers: usize) -> Option<Vec<f32>> {
    if num_layers != DEFAULT_PUPS_COLD_PRIOR.len() {
        return None;
    }
    let mut slow = vec![0.0f32; num_layers * 256];
    for (l, top16) in DEFAULT_PUPS_COLD_PRIOR.iter().enumerate() {
        let base = l * 256;
        for (rank, &e) in top16.iter().enumerate() {
            // Descending scores 8.0 .. 0.5 (within PROFILE_LOAD_LAYER_CAP) so top experts
            // land in prefill-surviving `>= 512` slots while yielding smoothly to live EMA.
            slow[base + (e as usize)] = ((16 - rank) as f32) * 0.5;
        }
    }
    Some(slow)
}

/// Spin duration before parking a `SpinPool` worker on its `Condvar` (`50 µs`, inspired by
/// `LocalMaxxer/engine/src/pool.rs`). Eliminates macOS thread-wake latency jitter during tight
/// per-layer router lookahead bursts while dropping to ~0% CPU when idle.
const SPIN_POOL_SPIN_US: u64 = 50;

/// Yield step (`100 µs`) used by background NVMe prefetch & warm-start workers while foreground
/// demand I/O or high-priority NVMe I/O (Engram/PLE, SSD embeddings, HorizonKV L4) is active
/// (`HUSH` demand-priority NVMe yielding + Unified Priority NVMe Scheduler).
const HUSH_YIELD_US: u64 = 100;

/// Global count of in-flight high-priority NVMe reads (Engram/PLE, SSD token embeddings,
/// HorizonKV L4 cold-KV pages) that preempt normal-priority MoE background prefetches.
static NVME_HIGH_PRIO_INFLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Number of times a normal-priority MoE background prefetch or warm-start worker yielded
/// because a high-priority NVMe read burst was in flight.
static NVME_HIGH_PRIO_PREEMPT_COUNT: AtomicU64 = AtomicU64::new(0);

/// RAII guard marking an active high-priority NVMe read burst (`KV & Engram & Embed = High`,
/// `MoE Background Prefetch = Normal`).
///
/// Panic-safe: unwinding always decrements `NVME_HIGH_PRIO_INFLIGHT` via `Drop`.
pub struct HighPrioIoGuard {
    _private: (),
}

impl Drop for HighPrioIoGuard {
    #[inline]
    fn drop(&mut self) {
        NVME_HIGH_PRIO_INFLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Enter a high-priority NVMe I/O critical section (Engram/PLE lookup, SSD token embedding,
/// or HorizonKV L4 cold-KV page read). Normal-priority MoE background prefetch and warm-start
/// workers yield immediately until all active `HighPrioIoGuard`s are dropped.
#[inline]
pub fn enter_high_prio_nvme_io() -> HighPrioIoGuard {
    NVME_HIGH_PRIO_INFLIGHT.fetch_add(1, Ordering::AcqRel);
    HighPrioIoGuard { _private: () }
}

/// Returns `true` if any high-priority NVMe I/O burst is currently in flight.
#[inline]
pub fn is_high_prio_nvme_active() -> bool {
    NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire) > 0
}

/// Total number of normal-priority MoE background yield episodes triggered by high-priority NVMe I/O.
#[inline]
pub fn high_prio_nvme_preempt_count() -> u64 {
    NVME_HIGH_PRIO_PREEMPT_COUNT.load(Ordering::Relaxed)
}

/// Post-layer-L mandatory miss drain gate (`PEWTER_POST_LAYER_PREFETCH`, `AmaFloat` `24e9e5f1`):
/// holds speculative `L+1` background NVMe prefetch dispatches until current layer `L`'s mandatory
/// miss reads (`to_load` + `inflight_queue` + `fallback_loads`) have completely drained, eliminating
/// NVMe queue contention with zero busy-spin.
struct LayerMissGate {
    pending: AtomicU32,
    mu: Mutex<u32>,
    cv: Condvar,
    waits: AtomicU64,
}

impl LayerMissGate {
    fn new() -> Self {
        Self {
            pending: AtomicU32::new(0),
            mu: Mutex::new(0),
            cv: Condvar::new(),
            waits: AtomicU64::new(0),
        }
    }

    fn enter(self: &Arc<Self>) -> LayerMissGateGuard {
        let mut count = self.mu.lock().unwrap();
        *count = count.saturating_add(1);
        self.pending.store(*count, Ordering::Release);
        LayerMissGateGuard {
            gate: Arc::clone(self),
        }
    }

    #[inline]
    fn notify_all(&self) {
        let _guard = self.mu.lock().unwrap();
        self.cv.notify_all();
    }

    /// Block on `cv` until all mandatory miss guards for layer `L` have dropped or `should_abort()`
    /// becomes true. Returns `true` if aborted.
    fn wait_drained(&self, should_abort: impl Fn() -> bool) -> bool {
        if self.pending.load(Ordering::Acquire) == 0 {
            return should_abort();
        }
        let mut count = self.mu.lock().unwrap();
        let mut recorded = false;
        while *count > 0 {
            if should_abort() {
                return true;
            }
            if !recorded {
                self.waits.fetch_add(1, Ordering::Relaxed);
                recorded = true;
            }
            count = self.cv.wait(count).unwrap();
        }
        should_abort()
    }

    #[inline]
    fn waits(&self) -> u64 {
        self.waits.load(Ordering::Relaxed)
    }
}

struct LayerMissGateGuard {
    gate: Arc<LayerMissGate>,
}

impl Drop for LayerMissGateGuard {
    fn drop(&mut self) {
        let mut count = self.gate.mu.lock().unwrap();
        *count = count.saturating_sub(1);
        self.gate.pending.store(*count, Ordering::Release);
        if *count == 0 {
            self.gate.cv.notify_all();
        }
    }
}

/// RAII guard marking active foreground demand NVMe reads so background speculative prefetchers
/// and warm-start threads yield immediately and never contend with the critical decode path.
struct DemandIoGuard {
    active: Arc<AtomicU32>,
}

impl DemandIoGuard {
    #[inline]
    fn enter(active: &Arc<AtomicU32>) -> Self {
        active.fetch_add(1, Ordering::AcqRel);
        Self {
            active: Arc::clone(active),
        }
    }
}

impl Drop for DemandIoGuard {
    #[inline]
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Yield in `100 µs` slices whenever foreground demand I/O OR high-priority NVMe I/O (Engram/PLE,
/// SSD embeddings, HorizonKV L4 cold-KV pages) is in flight.
/// Returns `true` if `should_abort()` became true (caller should stop immediately).
#[inline]
fn yield_while_demand_active(demand: &AtomicU32, should_abort: impl Fn() -> bool) -> bool {
    let mut counted_high_prio = false;
    loop {
        let hp = is_high_prio_nvme_active();
        let fg = demand.load(Ordering::Acquire) > 0;
        if !hp && !fg {
            break;
        }
        if hp && !counted_high_prio {
            NVME_HIGH_PRIO_PREEMPT_COUNT.fetch_add(1, Ordering::Relaxed);
            counted_high_prio = true;
        }
        if should_abort() {
            return true;
        }
        thread::sleep(Duration::from_micros(HUSH_YIELD_US));
    }
    should_abort()
}

// =============================================================================
// 50 µs Hybrid Spin-Wait Worker Pool for Low-Jitter Router Lookahead Scoring
// =============================================================================

type SpinTaskFn = fn(usize, usize, usize);

struct SpinDispatch {
    generation: u64,
    shutdown: bool,
    func: Option<SpinTaskFn>,
    ctx_ptr: usize,
    total_chunks: usize,
}

struct SpinPoolShared {
    mu: Mutex<SpinDispatch>,
    wake_cv: Condvar,
    done_mu: Mutex<usize>,
    done_cv: Condvar,
    gen_atomic: AtomicU64,
    next_chunk: AtomicUsize,
}

/// Dedicated 4-thread hybrid spin-wait pool (`50 µs` spin -> `Condvar` park) for CPU router
/// lookahead scoring, decoupling lookahead math from blocking `F_NOCACHE` NVMe `io_pool` threads.
struct SpinPool {
    shared: Arc<SpinPoolShared>,
    num_threads: usize,
    handles: Vec<JoinHandle<()>>,
}

impl SpinPool {
    fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.clamp(1, 8);
        let shared = Arc::new(SpinPoolShared {
            mu: Mutex::new(SpinDispatch {
                generation: 0,
                shutdown: false,
                func: None,
                ctx_ptr: 0,
                total_chunks: 0,
            }),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(0),
            done_cv: Condvar::new(),
            gen_atomic: AtomicU64::new(0),
            next_chunk: AtomicUsize::new(0),
        });

        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let s = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("pup-spin-{tid}"))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        // Fast path: spin up to 50 µs waiting for the next layer's lookahead burst.
                        let mut cur_gen = s.gen_atomic.load(Ordering::Acquire);
                        if cur_gen == seen_gen {
                            let spin_start = Instant::now();
                            while cur_gen == seen_gen
                                && spin_start.elapsed() < Duration::from_micros(SPIN_POOL_SPIN_US)
                            {
                                std::hint::spin_loop();
                                cur_gen = s.gen_atomic.load(Ordering::Acquire);
                            }
                        }

                        let (func, ctx_ptr, total_chunks, new_gen) = {
                            let mut st = s.mu.lock().unwrap();
                            while st.generation == seen_gen && !st.shutdown {
                                st = s.wake_cv.wait(st).unwrap();
                            }
                            if st.shutdown {
                                return;
                            }
                            (st.func, st.ctx_ptr, st.total_chunks, st.generation)
                        };
                        seen_gen = new_gen;

                        if let Some(f) = func {
                            loop {
                                let idx = s.next_chunk.fetch_add(1, Ordering::Relaxed);
                                if idx >= total_chunks {
                                    break;
                                }
                                f(ctx_ptr, idx, total_chunks);
                            }
                        }

                        let mut remaining = s.done_mu.lock().unwrap();
                        *remaining = remaining.saturating_sub(1);
                        if *remaining == 0 {
                            s.done_cv.notify_one();
                        }
                    }
                })
                .expect("Failed to spawn pup-spin worker");
            handles.push(h);
        }

        Self {
            shared,
            num_threads,
            handles,
        }
    }

    /// Execute `f(chunk_idx)` across `0..total_chunks` in parallel and block until all chunks finish.
    fn parallel_for<F>(&self, total_chunks: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_chunks == 0 {
            return;
        }
        if total_chunks == 1 || self.num_threads <= 1 {
            for idx in 0..total_chunks {
                f(idx);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(ctx_ptr: usize, idx: usize, _total: usize) {
            let f_ref = unsafe { &*(ctx_ptr as *const F) };
            f_ref(idx);
        }

        let ctx_ptr = (&f as *const F) as usize;
        {
            let mut rem = self.shared.done_mu.lock().unwrap();
            *rem = self.num_threads;
        }
        self.shared.next_chunk.store(0, Ordering::Release);

        let next_gen = {
            let mut st = self.shared.mu.lock().unwrap();
            st.func = Some(trampoline::<F>);
            st.ctx_ptr = ctx_ptr;
            st.total_chunks = total_chunks;
            st.generation = st.generation.wrapping_add(1);
            st.generation
        };
        self.shared.gen_atomic.store(next_gen, Ordering::Release);
        self.shared.wake_cv.notify_all();

        let mut rem = self.shared.done_mu.lock().unwrap();
        while *rem > 0 {
            rem = self.shared.done_cv.wait(rem).unwrap();
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.shutdown = true;
            st.func = None;
            st.generation = st.generation.wrapping_add(1);
            self.shared
                .gen_atomic
                .store(st.generation, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Hidden dimension of the MoE router projection `[256, 2048]` BF16.
const ROUTER_HIDDEN_DIM: usize = 2048;

/// Sentinel slot index for unmapped persistent experts (and skipped experts in Split-Pass MoE).
pub const UNMAPPED_SLOT: u32 = u32::MAX;

/// Number of slots reserved as ping-pong `[0..256)` / `[256..512)` windows during `T >= 64` prefill.
const PREFILL_STREAM_SLOTS: u32 = 512;

/// Minimum total cache slots to trigger hybrid skip-cached prefill for persistent slots `>= 512`
/// (overridable via `PUPS_PREFILL_HYBRID_MIN_SLOTS`). Set to `1024` so both `1024 MiB` (`1180`
/// slots) and `1536 MiB` (`1771` slots) presets skip warm-started `>= 512` experts during `pp512`.
const PREFILL_HYBRID_MIN_SLOTS: usize = 1024;

fn effective_prefill_hybrid_min_slots() -> usize {
    std::env::var("PUPS_PREFILL_HYBRID_MIN_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.max(PREFILL_STREAM_SLOTS as usize + 64))
        .unwrap_or(PREFILL_HYBRID_MIN_SLOTS)
}

#[inline]
fn pack_key(layer: u16, expert: u16) -> u32 {
    ((layer as u32) << 16) | (expert as u32)
}

#[inline]
fn unpack_layer(packed: u32) -> u16 {
    (packed >> 16) as u16
}

fn pread_expert_run(
    fd: libc::c_int,
    experts_base_offset: u64,
    layer: u16,
    start_expert: u16,
    count: usize,
    dst: &mut [u8],
) -> Result<()> {
    let total_bytes = count * EXPERT_STRIDE_BYTES;
    debug_assert_eq!(dst.len(), total_bytes);
    let file_off = experts_base_offset
        + (layer as u64) * (LAYER_EXPERTS_BYTES as u64)
        + (start_expert as u64) * (EXPERT_STRIDE_BYTES as u64);
    if crate::gguf::aligned_nocache_enabled() {
        return crate::gguf::pread_aligned_nocache(fd, file_off, dst).map_err(|err| {
            anyhow!(
                "pread_aligned_nocache failed for layer={layer} expert={start_expert}..{}: {err}",
                (start_expert as usize) + count
            )
        });
    }
    let mut done = 0usize;
    while done < total_bytes {
        let to_read = (total_bytes - done).min(MAX_PREAD_CHUNK_BYTES);
        let n = unsafe {
            libc::pread(
                fd,
                dst.as_mut_ptr().add(done) as *mut libc::c_void,
                to_read,
                (file_off as libc::off_t) + (done as libc::off_t),
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!(
                "pread failed for layer={layer} expert={start_expert}..{}: {err}",
                (start_expert as usize) + count
            );
        }
        if n == 0 {
            bail!(
                "Unexpected EOF on pread for layer={layer} expert={start_expert}..{}",
                (start_expert as usize) + count
            );
        }
        done += n as usize;
    }
    Ok(())
}

#[inline]
fn pread_expert(
    fd: libc::c_int,
    experts_base_offset: u64,
    layer: u16,
    expert: u16,
    dst: &mut [u8],
) -> Result<()> {
    pread_expert_run(fd, experts_base_offset, layer, expert, 1, dst)
}

/// Byte size of the contiguous `gate_up` weight prefix (`gu_lo + gu_hi + gu_sc`) inside one
/// `909,312`-byte `ExpertPacked` record (`524,288 + 65,536 + 16,384 = 606,208 B = 148 * 4096 B`).
pub const EXPERT_GU_BYTES: usize = 606_208;

/// Byte size of the contiguous `down_proj` weight suffix (`dn_lo + dn_hi + dn_sc`) inside one
/// `909,312`-byte `ExpertPacked` record (`262,144 + 32,768 + 8,192 = 303,104 B = 74 * 4096 B`).
pub const EXPERT_DN_BYTES: usize = EXPERT_STRIDE_BYTES - EXPERT_GU_BYTES;

fn pread_expert_slice(
    fd: libc::c_int,
    experts_base_offset: u64,
    layer: u16,
    expert: u16,
    slice_off: usize,
    dst: &mut [u8],
) -> Result<()> {
    let total_bytes = dst.len();
    debug_assert!(slice_off + total_bytes <= EXPERT_STRIDE_BYTES);
    let file_off = experts_base_offset
        + (layer as u64) * (LAYER_EXPERTS_BYTES as u64)
        + (expert as u64) * (EXPERT_STRIDE_BYTES as u64)
        + (slice_off as u64);
    if crate::gguf::aligned_nocache_enabled() {
        return crate::gguf::pread_aligned_nocache(fd, file_off, dst).map_err(|err| {
            anyhow!(
                "pread_aligned_nocache slice failed for layer={layer} expert={expert} off={slice_off} len={total_bytes}: {err}"
            )
        });
    }
    let mut done = 0usize;
    while done < total_bytes {
        let to_read = (total_bytes - done).min(MAX_PREAD_CHUNK_BYTES);
        let n = unsafe {
            libc::pread(
                fd,
                dst.as_mut_ptr().add(done) as *mut libc::c_void,
                to_read,
                (file_off as libc::off_t) + (done as libc::off_t),
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!(
                "pread slice failed for layer={layer} expert={expert} off={slice_off} len={total_bytes}: {err}"
            );
        }
        if n == 0 {
            bail!(
                "Unexpected EOF on pread slice for layer={layer} expert={expert} off={slice_off} len={total_bytes}"
            );
        }
        done += n as usize;
    }
    Ok(())
}

// =============================================================================
// Shared Backing Handle for Direct-to-Slab Background I/O (Zero Extra RAM)
// =============================================================================

enum SlabBacking {
    Metal(MtlBuffer),
    #[cfg(test)]
    Host(std::cell::UnsafeCell<Vec<u8>>),
}

// Safety: `MtlBuffer` is `Send + Sync`; disjoint slot byte ranges are synchronized
// via per-bank `Mutex<BankSlots>` state transitions and GPU command-buffer barriers.
unsafe impl Send for SlabBacking {}
unsafe impl Sync for SlabBacking {}

impl SlabBacking {
    #[inline]
    fn base_ptr(&self) -> *mut u8 {
        match self {
            Self::Metal(buf) => buf.contents_ptr() as *mut u8,
            #[cfg(test)]
            Self::Host(buf) => unsafe { (*buf.get()).as_mut_ptr() },
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Metal(buf) => buf.len(),
            #[cfg(test)]
            Self::Host(buf) => unsafe { (*buf.get()).len() },
        }
    }
}

// =============================================================================
// Lightweight Online Layer-L -> Layer-(L+1) Transition Predictor (< 100 KB RAM)
// =============================================================================

/// Compact top-2 transition counters for a single `(layer, src_expert)` key (`8` bytes).
#[derive(Debug, Clone, Copy)]
struct TransEntry {
    ids: [u16; 2],
    counts: [u16; 2],
}

impl Default for TransEntry {
    fn default() -> Self {
        Self {
            ids: [u16::MAX, u16::MAX],
            counts: [0, 0],
        }
    }
}

impl TransEntry {
    #[inline]
    fn record(&mut self, next_e: u16) {
        if self.ids[0] == next_e {
            if self.counts[0] == u16::MAX {
                self.counts[0] >>= 1;
                self.counts[1] >>= 1;
            }
            self.counts[0] = self.counts[0].saturating_add(1);
        } else if self.ids[1] == next_e {
            if self.counts[1] == u16::MAX {
                self.counts[0] >>= 1;
                self.counts[1] >>= 1;
            }
            self.counts[1] = self.counts[1].saturating_add(1);
            if self.counts[1] > self.counts[0] {
                self.ids.swap(0, 1);
                self.counts.swap(0, 1);
            }
        } else if self.ids[0] == u16::MAX {
            self.ids[0] = next_e;
            self.counts[0] = 1;
        } else if self.ids[1] == u16::MAX {
            self.ids[1] = next_e;
            self.counts[1] = 1;
        } else if self.counts[1] <= 1 {
            self.ids[1] = next_e;
            self.counts[1] = 1;
        } else {
            self.counts[1] -= 1;
        }
    }
}

/// Online `[num_layers - 1][256]` top-2 next-layer expert predictor (`~78 KB` for 40 layers).
struct TransitionPredictor {
    co_next: Vec<[TransEntry; 256]>,
}

impl TransitionPredictor {
    fn new(num_layers: usize) -> Self {
        let n_trans = num_layers.saturating_sub(1);
        Self {
            co_next: vec![[TransEntry::default(); 256]; n_trans],
        }
    }

    fn ensure_layer(&mut self, prev_layer: usize) {
        if prev_layer >= self.co_next.len() {
            self.co_next
                .resize(prev_layer + 1, [TransEntry::default(); 256]);
        }
    }

    /// Record `(prev_layer, prev_top1) -> (prev_layer + 1, next_top2)`.
    fn observe(&mut self, prev_layer: u16, prev_top1: u16, next_experts: &[u16]) {
        if prev_top1 >= 256 || next_experts.is_empty() {
            return;
        }
        let pl = prev_layer as usize;
        self.ensure_layer(pl);
        let entry = &mut self.co_next[pl][prev_top1 as usize];
        for &ne in next_experts.iter().take(2) {
            if ne < 256 {
                entry.record(ne);
            }
        }
    }

    /// Predict up to 4 uncached expert IDs for `layer + 1` given `active_experts` at `layer`.
    fn predict(
        &self,
        layer: u16,
        active_experts: &[u16],
        is_cached: impl Fn(u16, u16) -> bool,
    ) -> ([u16; 4], usize) {
        let mut out = [0u16; 4];
        let mut count = 0usize;
        let l = layer as usize;
        if l >= self.co_next.len() || active_experts.is_empty() {
            return (out, 0);
        }
        let next_layer = layer + 1;
        let row = &self.co_next[l];

        // Query top-1 and top-2 active experts from Layer `layer` (each yields up to 2 candidates -> max 4).
        for &src_e in active_experts.iter().take(2) {
            if src_e >= 256 {
                continue;
            }
            let ent = &row[src_e as usize];
            for &cand in &ent.ids {
                if cand == u16::MAX || cand >= 256 {
                    continue;
                }
                if is_cached(next_layer, cand) {
                    continue;
                }
                if out[..count].contains(&cand) {
                    continue;
                }
                out[count] = cand;
                count += 1;
                if count == 4 {
                    return (out, count);
                }
            }
        }
        (out, count)
    }

    #[cfg(test)]
    fn host_bytes(&self) -> usize {
        self.co_next.len() * std::mem::size_of::<[TransEntry; 256]>()
    }
}

// =============================================================================
// Online L -> L+1 Expert Co-Activation Table (~240 KB L2-Resident, Zero Alloc)
// =============================================================================

/// Inline top-`K` destination experts tracked per `(layer, src_expert)` transition row.
const COACT_TOP_K: usize = 8;

/// Score bump added on each observed `(src_expert -> dst_expert)` co-activation (`15/16` decay ->
/// steady-state fixed point `4096`, half-life ~10.7 observations).
const COACT_BUMP: u16 = 256;

/// Maximum extra co-activation candidates appended after router lookahead misses.
const COACT_EXTRA_PREFETCH_CAP: usize = 8;

/// Fixed 24-byte (zero-padding SOA) top-8 co-activation entry for one `(layer, src_expert)`.
/// `score[i] == 0` marks an empty slot so all `0..=255` expert IDs fit cleanly in `u8`.
#[derive(Debug, Clone, Copy, Default)]
struct CoActRow {
    dst: [u8; COACT_TOP_K],
    score: [u16; COACT_TOP_K],
}

impl CoActRow {
    /// Decay all 8 slots by `15/16` (`(score * 15) >> 4`), bump matching `e_dst` by `+256`,
    /// and insert/replace the lowest untouched slot when full (preventing intra-batch clobbering
    /// and single-token noise wipeouts while adapting to workload shifts in ~8–10 steps).
    #[inline]
    fn observe_batch(&mut self, dst_experts: &[u8]) {
        for sc in &mut self.score {
            *sc = (((*sc as u32) * 15) >> 4) as u16;
        }

        let mut touched_mask: u8 = 0;
        for &dst_e in dst_experts {
            let mut found = None;
            for i in 0..COACT_TOP_K {
                if self.score[i] > 0 && self.dst[i] == dst_e {
                    found = Some(i);
                    break;
                }
            }
            if let Some(i) = found {
                self.score[i] = self.score[i].saturating_add(COACT_BUMP);
                touched_mask |= 1u8 << i;
                continue;
            }

            // Pick lowest-score untouched slot (empty slots with score == 0 naturally win).
            let mut best_idx = None;
            let mut best_score = u16::MAX;
            for i in 0..COACT_TOP_K {
                if (touched_mask & (1u8 << i)) != 0 {
                    continue;
                }
                let sc = self.score[i];
                if best_idx.is_none() || sc < best_score {
                    best_score = sc;
                    best_idx = Some(i);
                    if sc == 0 {
                        break;
                    }
                }
            }
            if let Some(i) = best_idx {
                if best_score == 0 || best_score <= COACT_BUMP {
                    self.dst[i] = dst_e;
                    self.score[i] = COACT_BUMP;
                } else {
                    let decayed = best_score.saturating_sub(COACT_BUMP);
                    if decayed <= COACT_BUMP {
                        self.dst[i] = dst_e;
                        self.score[i] = COACT_BUMP;
                    } else {
                        self.score[i] = decayed;
                    }
                }
                touched_mask |= 1u8 << i;
            }
        }
    }
}

/// Zero-allocation, fixed-size online `L -> L+1` expert co-activation transition table.
///
/// For 40 layers (`39 * 256 = 9,984` entries × `24 B` = `239,616 B` ≈ `234 KiB`), fits completely
/// inside Apple Silicon L2 cache and predicts next-layer experts in `< 1 µs` with zero matmul.
pub struct CoActivationTable {
    rows: Vec<[CoActRow; 256]>,
}

impl CoActivationTable {
    /// Allocate a zeroed transition table for `num_layers - 1` layer transitions.
    pub fn new(num_layers: usize) -> Self {
        let n_trans = num_layers.saturating_sub(1);
        Self {
            rows: vec![[CoActRow::default(); 256]; n_trans],
        }
    }

    /// Fixed host RAM footprint in bytes (`239,616 B` for 40 layers).
    #[inline]
    pub fn host_bytes(&self) -> usize {
        self.rows.len() * std::mem::size_of::<[CoActRow; 256]>()
    }

    /// Observe an empirical `layer -> layer + 1` transition between active expert sets `src_experts`
    /// (`<= 8` experts at `layer`) and `dst_experts` (`<= 8` experts at `layer + 1`).
    /// Returns `true` if at least one transition row was updated.
    pub fn observe(&mut self, layer: usize, src_experts: &[u16], dst_experts: &[u16]) -> bool {
        if layer >= self.rows.len() || src_experts.is_empty() || dst_experts.is_empty() {
            return false;
        }
        let mut dst_u8 = [0u8; COACT_TOP_K];
        let mut n_dst = 0usize;
        for &d in dst_experts {
            if d >= 256 {
                continue;
            }
            let du = d as u8;
            if !dst_u8[..n_dst].contains(&du) {
                dst_u8[n_dst] = du;
                n_dst += 1;
                if n_dst == COACT_TOP_K {
                    break;
                }
            }
        }
        if n_dst == 0 {
            return false;
        }

        let mut src_seen = [0u8; COACT_TOP_K];
        let mut n_src = 0usize;
        let layer_rows = &mut self.rows[layer];
        for &s in src_experts {
            if s >= 256 {
                continue;
            }
            let su = s as u8;
            if src_seen[..n_src].contains(&su) {
                continue;
            }
            src_seen[n_src] = su;
            n_src += 1;
            layer_rows[su as usize].observe_batch(&dst_u8[..n_dst]);
            if n_src == COACT_TOP_K {
                break;
            }
        }
        n_src > 0
    }

    /// Aggregate `layer -> layer + 1` transition scores across all `active_experts` at `layer`,
    /// writing top-ranked `(dst_expert, aggregated_score)` pairs descending into `out`.
    /// Returns the number of entries written (`<= out.len()`). Zero heap allocations, `< 2 µs`.
    pub fn predict_next_layer(
        &self,
        layer: usize,
        active_experts: &[u16],
        out: &mut [(u16, u32)],
    ) -> usize {
        if out.is_empty() || layer >= self.rows.len() || active_experts.is_empty() {
            return 0;
        }
        let layer_rows = &self.rows[layer];
        let mut agg = [0u32; 256];
        let mut touched_mask = [0u64; 4];

        for &src in active_experts {
            let su = src as usize;
            if su >= 256 {
                continue;
            }
            let row = &layer_rows[su];
            for k in 0..COACT_TOP_K {
                let sc = row.score[k];
                if sc == 0 {
                    continue;
                }
                let d = row.dst[k] as usize;
                agg[d] = agg[d].saturating_add(sc as u32);
                touched_mask[d >> 6] |= 1u64 << (d & 63);
            }
        }

        Self::extract_top_k(&agg, &touched_mask, out)
    }

    /// Zero-matmul chained `layer -> layer + 1 -> layer + 2` prediction using top-8 `L+1`
    /// co-activation candidates weighted by their `L -> L+1` scores.
    pub fn predict_chained_l2(
        &self,
        layer: usize,
        active_experts: &[u16],
        out: &mut [(u16, u32)],
    ) -> usize {
        if out.is_empty() || layer + 1 >= self.rows.len() || active_experts.is_empty() {
            return 0;
        }
        let mut l1 = [(0u16, 0u32); 8];
        let n1 = self.predict_next_layer(layer, active_experts, &mut l1);
        if n1 == 0 {
            return 0;
        }

        let layer_rows = &self.rows[layer + 1];
        let mut agg = [0u32; 256];
        let mut touched_mask = [0u64; 4];

        for &(mid_e, mid_sc) in &l1[..n1] {
            let weight = (mid_sc >> 8).max(1);
            let row = &layer_rows[mid_e as usize];
            for k in 0..COACT_TOP_K {
                let sc = row.score[k];
                if sc == 0 {
                    continue;
                }
                let d = row.dst[k] as usize;
                let contrib = weight.saturating_mul(sc as u32);
                agg[d] = agg[d].saturating_add(contrib);
                touched_mask[d >> 6] |= 1u64 << (d & 63);
            }
        }

        Self::extract_top_k(&agg, &touched_mask, out)
    }

    #[inline]
    fn extract_top_k(agg: &[u32; 256], touched_mask: &[u64; 4], out: &mut [(u16, u32)]) -> usize {
        let mut buf = [(0u16, 0u32); 256];
        let mut cnt = 0usize;
        for (w, &word_bits) in touched_mask.iter().enumerate() {
            let mut bits = word_bits;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let e = (w << 6) | tz;
                buf[cnt] = (e as u16, agg[e]);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return 0;
        }
        let cmp = |a: &(u16, u32), b: &(u16, u32)| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        let take = cnt.min(out.len());
        if cnt > take {
            buf[..cnt].select_nth_unstable_by(take, cmp);
            buf[..take].sort_unstable_by(cmp);
        } else {
            buf[..cnt].sort_unstable_by(cmp);
        }
        out[..take].copy_from_slice(&buf[..take]);
        take
    }
}

// =============================================================================
// Persistent ~40 KB Expert Frequency Profile (RustingStrata-style Warm-Start)
// =============================================================================

fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(0xcbf2_9ce4_8422_2325, bytes)
}

/// Compute a stable 64-bit model fingerprint from filename, byte size, experts offset, and layer count.
fn compute_model_fingerprint(
    pupbin_path: &Path,
    experts_base_offset: u64,
    num_layers: usize,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    if let Some(name) = pupbin_path.file_name() {
        h = fnv1a64_update(h, name.as_bytes());
    }
    let file_len = fs::metadata(pupbin_path).map(|m| m.len()).unwrap_or(0);
    h = fnv1a64_update(h, &file_len.to_le_bytes());
    h = fnv1a64_update(h, &experts_base_offset.to_le_bytes());
    h = fnv1a64_update(h, &(num_layers as u64).to_le_bytes());
    h
}

fn default_expert_profile_path(fingerprint: u64) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("PEWTER_EXPERT_PROFILE_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("pewter")
            .join(format!("expert_freq_{fingerprint:016x}.bin")),
    )
}

#[derive(Debug, Clone)]
struct ExpertFreqProfile {
    num_layers: usize,
    fingerprint: u64,
    slow_ema: Vec<f32>,
}

impl ExpertFreqProfile {
    fn to_bytes(&self) -> Vec<u8> {
        let count = self.num_layers * 256;
        let payload_len = count * 4;
        let mut payload = Vec::with_capacity(payload_len);
        for i in 0..count {
            let v = self.slow_ema.get(i).copied().unwrap_or(0.0);
            let clean = if v.is_finite() && v > 0.0 { v } else { 0.0 };
            payload.extend_from_slice(&clean.to_le_bytes());
        }
        let checksum = fnv1a64(&payload);
        let mut out = Vec::with_capacity(PROFILE_HEADER_BYTES + payload_len);
        out.extend_from_slice(PROFILE_MAGIC);
        out.extend_from_slice(&PROFILE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        out.extend_from_slice(&256u32.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn from_bytes(bytes: &[u8], expected_layers: usize, expected_fingerprint: u64) -> Option<Self> {
        if bytes.len() < PROFILE_HEADER_BYTES {
            return None;
        }
        if &bytes[0..8] != PROFILE_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        let num_layers = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let num_experts = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
        let fingerprint = u64::from_le_bytes(bytes[20..28].try_into().ok()?);
        let expected_checksum = u64::from_le_bytes(bytes[28..36].try_into().ok()?);
        if version != PROFILE_VERSION
            || num_layers != expected_layers
            || num_experts != 256
            || fingerprint != expected_fingerprint
        {
            return None;
        }
        let payload = &bytes[PROFILE_HEADER_BYTES..];
        let count = num_layers * 256;
        if payload.len() != count * 4 {
            return None;
        }
        if fnv1a64(payload) != expected_checksum {
            return None;
        }
        let mut slow_ema = Vec::with_capacity(count);
        for chunk in payload.chunks_exact(4) {
            let v = f32::from_le_bytes(chunk.try_into().ok()?);
            slow_ema.push(if v.is_finite() && v > 0.0 { v } else { 0.0 });
        }
        Some(Self {
            num_layers,
            fingerprint,
            slow_ema,
        })
    }

    fn load_from_path(
        path: &Path,
        expected_layers: usize,
        expected_fingerprint: u64,
    ) -> Option<Self> {
        let mut f = fs::File::open(path).ok()?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).ok()?;
        let parsed = Self::from_bytes(&buf, expected_layers, expected_fingerprint);
        advise_reusable_vec(&mut buf);
        parsed
    }

    fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(
            "{}.tmp.{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("expert_freq"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let mut data = self.to_bytes();
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp_path)?;
            f.write_all(&data)?;
            f.flush()?;
        }
        advise_reusable_vec(&mut data);
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

// =============================================================================
// Per-Layer Partitioned 2-Zone (HOT + STAGE) W-TinyLFU + PACER/H-OPT Policy
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotZone {
    Stage,
    Hot,
}

#[derive(Debug, Clone, Copy)]
struct PersistSlot {
    slot: u32,
    expert: u16, // `u16::MAX` when free
    last_epoch: u64,
    zone: SlotZone,
    resident_hits: u16,
}

struct PartitionAccessPlan {
    hits: u64,
    misses: u64,
    /// `(expert_id, persistent_slot)` newly admitted into `layer_slots[layer]` (needs data loaded).
    admitted_misses: Vec<(u16, u32)>,
    /// `expert_id` bypassed by W-TinyLFU (routes to `transient_bank[layer & 1]`).
    bypassed_misses: Vec<u16>,
}

/// Exact per-layer partitioned dual-decay 2-zone (`HOT + STAGE`) W-TinyLFU metadata with
/// zero-I/O `PACER/H-OPT` future-hint eviction shielding, covering `[0..base_persist_cap)`
/// plus any dynamically absorbed tail bypass slots in `[base_persist_cap..max_slots)`.
struct PartitionPolicy {
    num_layers: usize,
    max_slots: usize,
    base_persist_cap: usize,
    persist_cap: usize,
    layer_slots: Vec<Vec<PersistSlot>>,
    /// `O(1)` physical slot -> `(owner_layer, local_idx)` table (`max_slots * 4 B`), or
    /// `UNOWNED_SLOT_OWNER` when the slot belongs to the transient bypass pool.
    slot_owner: Vec<(u16, u16)>,
    /// `O(1)` `(layer, expert) -> persistent_slot` lookup (`40 * 256 * 4 B = 40 KB`).
    layer_exp_to_slot: Vec<[u32; 256]>,
    /// `O(1)` per-layer 256-bit residency mask (`40 * 32 B = 1.28 KB`) for router lookahead.
    layer_cached_mask: Vec<[u64; 4]>,
    /// Short-term EMA frequency (`[num_layers * 256]` = `40 KB`), decayed by `0.95` every ~8 tokens.
    fast_ema: Vec<f32>,
    /// Long-term EMA frequency (`[num_layers * 256]` = `40 KB`), decayed by `0.999` on the same cadence.
    slow_ema: Vec<f32>,
    /// Per-session raw access counts (`[num_layers * 256]` = `20 KB`) to guard tight stale-victim admission.
    raw_hits: Vec<u16>,
    /// Per-layer decode step counter for `PACER/H-OPT` hint expiry.
    layer_step: Vec<u64>,
    /// Zero-I/O `PACER/H-OPT` eviction-shield deadline (`[num_layers][256]` = `80 KB`):
    /// resident expert `e` at `layer` is shielded while `hint_until_step[layer][e] >= cur_step`.
    hint_until_step: Vec<[u64; 256]>,
    /// Opt-in 2-zone `HOT + STAGE` & `PACER/H-OPT` eviction priority (`PEWTER_SLRU_PACER=1`,
    /// default `false` — A/B verified on 1536 MiB SLRU where pure dual-decay W-TinyLFU wins).
    pacer_enabled: bool,
    decay_cadence: u64,
    freq_ops: u64,
    epoch: u64,
}

impl PartitionPolicy {
    fn new(num_layers: usize, max_slots: usize) -> Self {
        let num_layers = num_layers.max(1);
        assert!(
            max_slots > TRANSIENT_TOTAL_SLOTS,
            "max_slots ({max_slots}) must exceed transient bypass bank ({TRANSIENT_TOTAL_SLOTS})"
        );
        let persist_cap = max_slots - TRANSIENT_TOTAL_SLOTS;
        let base_per_layer = persist_cap / num_layers;
        let rem = persist_cap % num_layers;

        // Interleave (stripe) slot indices `slot = i * num_layers + l` across all layers so
        // `invalidate_slots_below(512)` during prefill streaming touches only ~13 slots/layer
        // instead of wiping Layers 0..4 completely cold!
        let mut layer_slots = Vec::with_capacity(num_layers);
        let mut slot_owner = vec![UNOWNED_SLOT_OWNER; max_slots];
        let mut total_assigned = 0usize;
        for l in 0..num_layers {
            let cap_l = base_per_layer + usize::from(l < rem);
            let mut entries = Vec::with_capacity(cap_l);
            for i in 0..cap_l {
                let slot = i * num_layers + l;
                debug_assert!(slot < persist_cap);
                entries.push(PersistSlot {
                    slot: slot as u32,
                    expert: u16::MAX,
                    last_epoch: 0,
                    zone: SlotZone::Stage,
                    resident_hits: 0,
                });
                slot_owner[slot] = (l as u16, i as u16);
            }
            layer_slots.push(entries);
            total_assigned += cap_l;
        }
        debug_assert_eq!(total_assigned, persist_cap);

        let decay_cadence = effective_tinylfu_decay(num_layers);
        let pacer_enabled = std::env::var("PEWTER_SLRU_PACER")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        Self {
            num_layers,
            max_slots,
            base_persist_cap: persist_cap,
            persist_cap,
            layer_slots,
            slot_owner,
            layer_exp_to_slot: vec![[UNMAPPED_SLOT; 256]; num_layers],
            layer_cached_mask: vec![[0u64; 4]; num_layers],
            fast_ema: vec![0.0f32; num_layers * 256],
            slow_ema: vec![0.0f32; num_layers * 256],
            raw_hits: vec![0u16; num_layers * 256],
            layer_step: vec![0u64; num_layers],
            hint_until_step: vec![[0u64; 256]; num_layers],
            pacer_enabled,
            decay_cadence,
            freq_ops: 0,
            epoch: 0,
        }
    }

    #[inline]
    fn hot_quota_for_cap(cap_l: usize) -> usize {
        if cap_l <= 1 {
            cap_l
        } else {
            ((cap_l * 3) / 4).max(1).min(cap_l - 1)
        }
    }

    /// Record zero-I/O `PACER/H-OPT` eviction-shield hints for `eids` at `layer` valid for
    /// `horizon_steps` future layer accesses. Returns the count of currently-resident experts
    /// at `layer` shielded by this call.
    fn hint_future_experts(&mut self, layer: u16, eids: &[u16], horizon_steps: u64) -> usize {
        let l = layer as usize;
        if l >= self.num_layers || horizon_steps == 0 || eids.is_empty() {
            return 0;
        }
        let expiry = self.layer_step[l].saturating_add(horizon_steps);
        let mut shielded_resident = 0usize;
        let mut seen = [0u64; 4];
        for &e in eids {
            let eu = e as usize;
            if eu >= 256 {
                continue;
            }
            let w = eu >> 6;
            let bit = 1u64 << (eu & 63);
            if (seen[w] & bit) != 0 {
                continue;
            }
            seen[w] |= bit;
            if self.hint_until_step[l][eu] < expiry {
                self.hint_until_step[l][eu] = expiry;
            }
            if self.layer_exp_to_slot[l][eu] != UNMAPPED_SLOT {
                shielded_resident += 1;
            }
        }
        shielded_resident
    }

    /// Returns `true` if `(layer, expert)` has an active `PACER/H-OPT` future-hint shield
    /// that will protect it on the next access step.
    #[inline]
    fn is_hint_protected(&self, layer: u16, expert: u16) -> bool {
        let l = layer as usize;
        let eu = expert as usize;
        l < self.num_layers && eu < 256 && self.hint_until_step[l][eu] > self.layer_step[l]
    }

    /// Inspect the current 2-zone status (`Some(SlotZone::Hot | SlotZone::Stage)`) of a resident expert.
    #[cfg(test)]
    fn slot_zone_of(&self, layer: u16, expert: u16) -> Option<SlotZone> {
        let l = layer as usize;
        let eu = expert as usize;
        if l >= self.num_layers || eu >= 256 {
            return None;
        }
        let slot = self.layer_exp_to_slot[l][eu];
        if slot == UNMAPPED_SLOT {
            return None;
        }
        let (owner_l, local_idx) = self.slot_owner[slot as usize];
        if owner_l as usize == l && (local_idx as usize) < self.layer_slots[l].len() {
            Some(self.layer_slots[l][local_idx as usize].zone)
        } else {
            None
        }
    }

    /// Promote `layer_slots[l][local_idx]` from `STAGE` to `HOT` when it has either reached
    /// `HOT_PROMOTE_RESIDENT_HITS` resident hits (`2nd` resident hit) or strong DLFU score
    /// `>= HOT_PROMOTE_SCORE` (`1.8`), while enforcing the per-layer 75% `HOT` quota cap by
    /// demoting the coldest unhinted `HOT` slot back to `STAGE` if needed.
    fn maybe_promote_to_hot(&mut self, l: usize, local_idx: usize, score: f32, cur_step: u64) {
        if l >= self.num_layers || local_idx >= self.layer_slots[l].len() {
            return;
        }
        let ent = self.layer_slots[l][local_idx];
        if ent.expert == u16::MAX || ent.zone == SlotZone::Hot {
            return;
        }
        if ent.resident_hits < HOT_PROMOTE_RESIDENT_HITS && score < HOT_PROMOTE_SCORE {
            return;
        }
        let cap_l = self.layer_slots[l].len();
        let hot_quota = Self::hot_quota_for_cap(cap_l);
        if hot_quota == 0 {
            return;
        }
        let mut hot_count = 0usize;
        let mut demote_unhinted: Option<(usize, f32, u64)> = None;
        for (idx, cand) in self.layer_slots[l].iter().enumerate() {
            if cand.expert == u16::MAX || cand.zone != SlotZone::Hot {
                continue;
            }
            hot_count += 1;
            if idx == local_idx {
                continue;
            }
            let ce = cand.expert as usize;
            if ce < 256 && self.hint_until_step[l][ce] >= cur_step {
                continue;
            }
            let cf = self.score_of(l as u16, cand.expert);
            let is_colder = match demote_unhinted {
                None => true,
                Some((_, bf, bep)) => {
                    cf < bf - 1e-5 || ((cf - bf).abs() <= 1e-5 && cand.last_epoch < bep)
                }
            };
            if is_colder {
                demote_unhinted = Some((idx, cf, cand.last_epoch));
            }
        }
        if hot_count < hot_quota {
            self.layer_slots[l][local_idx].zone = SlotZone::Hot;
        } else if let Some((demote_idx, demote_score, _)) = demote_unhinted
            && score >= demote_score - 1e-5
        {
            self.layer_slots[l][demote_idx].zone = SlotZone::Stage;
            self.layer_slots[l][local_idx].zone = SlotZone::Hot;
        }
    }

    #[inline]
    fn absorbed_count(&self) -> usize {
        self.persist_cap.saturating_sub(self.base_persist_cap)
    }

    /// Dynamically absorb tail bypass slots (`phys_slot in base_persist_cap..max_slots`) into
    /// persistent per-layer partitions, balancing evenly across layers with the fewest slots.
    /// Returns the number of newly absorbed slots.
    fn absorb_slots(&mut self, phys_slots: &[u32]) -> usize {
        let mut added = 0usize;
        for &phys_slot in phys_slots {
            let ps = phys_slot as usize;
            if ps < self.base_persist_cap || ps >= self.max_slots {
                continue;
            }
            if self.slot_owner[ps] != UNOWNED_SLOT_OWNER {
                continue;
            }
            let mut best_l = 0usize;
            let mut best_len = self.layer_slots[0].len();
            for (l, slots_l) in self.layer_slots.iter().enumerate().skip(1) {
                let len = slots_l.len();
                if len < best_len {
                    best_len = len;
                    best_l = l;
                }
            }
            let local_idx = self.layer_slots[best_l].len();
            self.layer_slots[best_l].push(PersistSlot {
                slot: phys_slot,
                expert: u16::MAX,
                last_epoch: 0,
                zone: SlotZone::Stage,
                resident_hits: 0,
            });
            self.slot_owner[ps] = (best_l as u16, local_idx as u16);
            self.persist_cap += 1;
            added += 1;
        }
        added
    }

    /// Cleanly evict and reclaim ONLY the specified tail bypass slots (`>= base_persist_cap`)
    /// back out of persistent SLRU, preserving all base persistent slots, EMA counters, and
    /// exact `slot_owner` mappings. Returns the number of reclaimed slots.
    fn reclaim_slots(&mut self, phys_slots: &[u32]) -> usize {
        let mut reclaimed = 0usize;
        for &phys_slot in phys_slots {
            let ps = phys_slot as usize;
            if ps < self.base_persist_cap || ps >= self.max_slots {
                continue;
            }
            let (owner_l, local_idx) = self.slot_owner[ps];
            if (owner_l, local_idx) == UNOWNED_SLOT_OWNER {
                continue;
            }
            let l = owner_l as usize;
            let idx = local_idx as usize;
            if l >= self.num_layers || idx >= self.layer_slots[l].len() {
                self.slot_owner[ps] = UNOWNED_SLOT_OWNER;
                continue;
            }
            let removed = self.layer_slots[l].swap_remove(idx);
            debug_assert_eq!(removed.slot, phys_slot);
            if removed.expert != u16::MAX {
                let e = removed.expert as usize;
                if e < 256 {
                    self.layer_exp_to_slot[l][e] = UNMAPPED_SLOT;
                    self.layer_cached_mask[l][e >> 6] &= !(1u64 << (e & 63));
                }
            }
            self.slot_owner[ps] = UNOWNED_SLOT_OWNER;
            if idx < self.layer_slots[l].len() {
                let moved_ps = self.layer_slots[l][idx].slot as usize;
                self.slot_owner[moved_ps] = (owner_l, idx as u16);
            }
            self.persist_cap = self.persist_cap.saturating_sub(1);
            reclaimed += 1;
        }
        reclaimed
    }

    #[inline]
    fn score_of(&self, layer: u16, expert: u16) -> f32 {
        let idx = (layer as usize) * 256 + (expert as usize);
        let f = self.fast_ema.get(idx).copied().unwrap_or(0.0);
        let s = self.slow_ema.get(idx).copied().unwrap_or(0.0);
        f + SLOW_EMA_SCORE_WEIGHT * s
    }

    #[inline]
    fn bump_freq(&mut self, layer: u16, expert: u16) -> (f32, u16) {
        let idx = (layer as usize) * 256 + (expert as usize);
        if idx >= self.fast_ema.len() {
            let new_len = ((layer as usize) + 1) * 256;
            self.fast_ema.resize(new_len, 0.0);
            self.slow_ema.resize(new_len, 0.0);
            self.raw_hits.resize(new_len, 0);
        }
        self.fast_ema[idx] += 1.0;
        self.slow_ema[idx] += 1.0;
        self.raw_hits[idx] = self.raw_hits[idx].saturating_add(1);
        let score = self.fast_ema[idx] + SLOW_EMA_SCORE_WEIGHT * self.slow_ema[idx];
        let raw = self.raw_hits[idx];
        self.freq_ops += 1;
        if self.freq_ops.is_multiple_of(self.decay_cadence) {
            for f in &mut self.fast_ema {
                *f *= FAST_EMA_KEEP;
            }
            for s in &mut self.slow_ema {
                *s *= SLOW_EMA_KEEP;
            }
        }
        (score, raw)
    }

    /// Seed dual-decay counters from a persisted `slow_ema` profile and assign each layer's top
    /// `cap_l` experts into persistent slots, placing the hottest experts into slots `>= 512`
    /// first so they survive `T >= 64` prefill streaming windows untouched!
    ///
    /// Returns `(layer, expert, persistent_slot)` assignments ready to be `pread` into `slab_buf`.
    fn seed_from_profile(&mut self, loaded_slow: &[f32]) -> Vec<(u16, u16, u32)> {
        let mut assignments = Vec::with_capacity(self.persist_cap);
        for l in 0..self.num_layers {
            let base = l * 256;
            if base + 256 > loaded_slow.len() {
                break;
            }
            let layer_slice = &loaded_slow[base..base + 256];
            let max_v = layer_slice
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(0.0f32, f32::max);
            if max_v <= 0.0 {
                continue;
            }
            let scale = if max_v > PROFILE_LOAD_LAYER_CAP {
                PROFILE_LOAD_LAYER_CAP / max_v
            } else {
                1.0
            };

            let mut ranked: Vec<(u16, f32)> = Vec::with_capacity(256);
            for (e, &raw_v) in layer_slice.iter().enumerate() {
                let v = if raw_v.is_finite() && raw_v > 0.0 {
                    raw_v * scale
                } else {
                    0.0
                };
                self.slow_ema[base + e] = v;
                self.fast_ema[base + e] = 0.5 * v;
                if v > 0.0 {
                    ranked.push((e as u16, v));
                }
            }
            ranked.sort_unstable_by(|a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });

            // Place the hottest experts into the highest slot indices (`>= PREFILL_STREAM_SLOTS`
            // first) so prefill streaming `[0..512)` never evicts the warmest per-layer core!
            let cap_l = self.layer_slots[l].len();
            let take = ranked.len().min(cap_l);
            for (rank_i, &(e, _)) in ranked.iter().take(take).enumerate() {
                let local_idx = cap_l - 1 - rank_i;
                let eu = e as usize;
                let p_slot = self.layer_slots[l][local_idx].slot;
                self.epoch += 1;
                self.layer_slots[l][local_idx].expert = e;
                self.layer_slots[l][local_idx].last_epoch = self.epoch;
                self.layer_slots[l][local_idx].zone = SlotZone::Stage;
                self.layer_slots[l][local_idx].resident_hits = 0;
                self.layer_exp_to_slot[l][eu] = p_slot;
                self.layer_cached_mask[l][eu >> 6] |= 1u64 << (eu & 63);
                let sc = self.score_of(l as u16, e);
                let cur_step = self.layer_step[l];
                self.maybe_promote_to_hot(l, local_idx, sc, cur_step);
                assignments.push((l as u16, e, p_slot));
            }
        }
        assignments
    }

    /// Two-stage warm-start seeding from a persisted `slow_ema` profile:
    /// - Populates `slow_ema` and `fast_ema` scores for all layers.
    /// - Marks ONLY the hottest core slots (`p_slot >= PREFILL_STREAM_SLOTS`) resident immediately
    ///   (returned in `sync_core`), cutting synchronous startup load time in half while keeping
    ///   100% of prefill-surviving hot experts ready on token #1.
    /// - Leaves the remaining `< PREFILL_STREAM_SLOTS` slots unmapped (returned in `bg_tail`) so a
    ///   background thread can stream them into `slab_buf` and [`Self::commit_warm_slots`] marks
    ///   them resident only once loaded, guaranteeing zero data races with `ensure_experts`!
    fn seed_from_profile_split(
        &mut self,
        loaded_slow: &[f32],
    ) -> (Vec<(u16, u16, u32)>, Vec<(u16, u16, u32)>) {
        let mut sync_core = Vec::with_capacity(self.persist_cap);
        let mut bg_tail = Vec::with_capacity(PREFILL_STREAM_SLOTS as usize);
        for l in 0..self.num_layers {
            let base = l * 256;
            if base + 256 > loaded_slow.len() {
                break;
            }
            let layer_slice = &loaded_slow[base..base + 256];
            let max_v = layer_slice
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(0.0f32, f32::max);
            if max_v <= 0.0 {
                continue;
            }
            let scale = if max_v > PROFILE_LOAD_LAYER_CAP {
                PROFILE_LOAD_LAYER_CAP / max_v
            } else {
                1.0
            };

            let mut ranked: Vec<(u16, f32)> = Vec::with_capacity(256);
            for (e, &raw_v) in layer_slice.iter().enumerate() {
                let v = if raw_v.is_finite() && raw_v > 0.0 {
                    raw_v * scale
                } else {
                    0.0
                };
                self.slow_ema[base + e] = v;
                self.fast_ema[base + e] = 0.5 * v;
                if v > 0.0 {
                    ranked.push((e as u16, v));
                }
            }
            ranked.sort_unstable_by(|a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });

            let cap_l = self.layer_slots[l].len();
            let take = ranked.len().min(cap_l);
            for (rank_i, &(e, _)) in ranked.iter().take(take).enumerate() {
                let local_idx = cap_l - 1 - rank_i;
                let eu = e as usize;
                let p_slot = self.layer_slots[l][local_idx].slot;
                if p_slot >= PREFILL_STREAM_SLOTS {
                    self.epoch += 1;
                    self.layer_slots[l][local_idx].expert = e;
                    self.layer_slots[l][local_idx].last_epoch = self.epoch;
                    self.layer_slots[l][local_idx].zone = SlotZone::Stage;
                    self.layer_slots[l][local_idx].resident_hits = 0;
                    self.layer_exp_to_slot[l][eu] = p_slot;
                    self.layer_cached_mask[l][eu >> 6] |= 1u64 << (eu & 63);
                    let sc = self.score_of(l as u16, e);
                    let cur_step = self.layer_step[l];
                    self.maybe_promote_to_hot(l, local_idx, sc, cur_step);
                    sync_core.push((l as u16, e, p_slot));
                } else {
                    // Leave unmapped until background warm-start finishes loading bytes into `p_slot`.
                    bg_tail.push((l as u16, e, p_slot));
                }
            }
        }
        (sync_core, bg_tail)
    }

    /// Commit background-warmed `(layer, expert, p_slot)` entries once their bytes are safely
    /// resident in `slab_buf`. Returns the number of newly committed slots.
    fn commit_warm_slots(&mut self, loaded: &[(u16, u16, u32)]) -> usize {
        let mut committed = 0usize;
        for &(layer, expert, p_slot) in loaded {
            let l = layer as usize;
            let eu = expert as usize;
            let ps = p_slot as usize;
            if l >= self.num_layers || eu >= 256 || ps >= self.max_slots {
                continue;
            }
            let (owner_l, local_idx) = self.slot_owner[ps];
            if owner_l as usize != l || (local_idx as usize) >= self.layer_slots[l].len() {
                continue;
            }
            let ent = &mut self.layer_slots[l][local_idx as usize];
            if ent.slot != p_slot || ent.expert != u16::MAX {
                continue;
            }
            if self.layer_exp_to_slot[l][eu] != UNMAPPED_SLOT {
                continue;
            }
            self.epoch += 1;
            ent.expert = expert;
            ent.last_epoch = self.epoch;
            ent.zone = SlotZone::Stage;
            ent.resident_hits = 0;
            self.layer_exp_to_slot[l][eu] = p_slot;
            self.layer_cached_mask[l][eu >> 6] |= 1u64 << (eu & 63);
            let sc = self.score_of(layer, expert);
            let cur_step = self.layer_step[l];
            self.maybe_promote_to_hot(l, local_idx as usize, sc, cur_step);
            committed += 1;
        }
        committed
    }

    /// Plan end-of-prefill SLRU seeding from a [`PrefillRoutingHistogram`] (`oy-ai/konyok`
    /// `e9b00b72`):
    /// - Ranks each layer's prompt-routed experts by `prompt_count` descending, tie-breaking by
    ///   persisted `slow_ema` descending (then ascending expert ID).
    /// - Seeds up to `slots[layer]` hottest prompt experts into persistent SLRU slots, filling
    ///   surviving `>= PREFILL_STREAM_SLOTS` (`>= 512`) slots first, promoting & locking them
    ///   into `SlotZone::Hot` + `PACER/H-OPT` shielding, and preserving already-resident top
    ///   prompt experts with zero redundant NVMe reads.
    ///
    /// Returns `(to_load_from_disk, already_resident_locked)`.
    fn plan_prefill_seed(
        &mut self,
        hist: &PrefillRoutingHistogram,
    ) -> (Vec<(u16, u16, u32)>, usize) {
        let mut to_load = Vec::new();
        let mut already_resident_locked = 0usize;
        let layers = self.num_layers.min(hist.num_layers());

        for l in 0..layers {
            let Some(counts) = hist.layer_counts(l) else {
                continue;
            };
            let cap_l = self.layer_slots[l].len();
            if cap_l == 0 {
                continue;
            }

            let base = l * 256;
            let mut ranked: Vec<(u16, u32, f32)> = Vec::with_capacity(64);
            for (e, &cnt) in counts.iter().enumerate() {
                if cnt > 0 {
                    let slow = self.slow_ema.get(base + e).copied().unwrap_or(0.0);
                    ranked.push((e as u16, cnt, slow));
                }
            }
            if ranked.is_empty() {
                continue;
            }
            ranked.sort_unstable_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });

            let take = ranked.len().min(cap_l);
            let top = &ranked[..take];
            let max_cnt = top[0].1.max(1) as f32;

            let mut target_mask = [0u64; 4];
            let mut target_ids: Vec<u16> = Vec::with_capacity(take);
            for &(e, _, _) in top {
                let eu = e as usize;
                target_mask[eu >> 6] |= 1u64 << (eu & 63);
                target_ids.push(e);
            }

            // Collect all slots in this layer not currently occupied by a `target` expert,
            // ordered so surviving `>= PREFILL_STREAM_SLOTS` (`>= 512`) slots are assigned first.
            let mut avail_local: Vec<usize> = (0..cap_l)
                .filter(|&li| {
                    let occ = self.layer_slots[l][li].expert;
                    if occ == u16::MAX {
                        return true;
                    }
                    let ou = occ as usize;
                    ou >= 256 || (target_mask[ou >> 6] & (1u64 << (ou & 63))) == 0
                })
                .collect();
            avail_local.sort_unstable_by(|&a, &b| {
                let sa = self.layer_slots[l][a].slot;
                let sb = self.layer_slots[l][b].slot;
                (sb >= PREFILL_STREAM_SLOTS)
                    .cmp(&(sa >= PREFILL_STREAM_SLOTS))
                    .then_with(|| sb.cmp(&sa))
            });
            let mut avail_cursor = 0usize;

            for &(e, cnt, _) in top {
                let eu = e as usize;
                let boosted_fast = ((cnt as f32) / max_cnt) * PROFILE_LOAD_LAYER_CAP;
                if base + eu < self.fast_ema.len() {
                    self.fast_ema[base + eu] = self.fast_ema[base + eu].max(boosted_fast);
                    self.raw_hits[base + eu] = self.raw_hits[base + eu].max(2);
                }

                let existing = self.layer_exp_to_slot[l][eu];
                if existing != UNMAPPED_SLOT {
                    let (owner_l, local_idx) = self.slot_owner[existing as usize];
                    if owner_l as usize == l && (local_idx as usize) < cap_l {
                        self.epoch += 1;
                        let ent = &mut self.layer_slots[l][local_idx as usize];
                        ent.last_epoch = self.epoch;
                        ent.zone = SlotZone::Hot;
                        ent.resident_hits = ent.resident_hits.max(HOT_PROMOTE_RESIDENT_HITS);
                        already_resident_locked += 1;
                        continue;
                    }
                }

                if avail_cursor >= avail_local.len() {
                    break;
                }
                let local_idx = avail_local[avail_cursor];
                avail_cursor += 1;

                let old_e = self.layer_slots[l][local_idx].expert;
                if old_e != u16::MAX && (old_e as usize) < 256 {
                    let oe = old_e as usize;
                    self.layer_exp_to_slot[l][oe] = UNMAPPED_SLOT;
                    self.layer_cached_mask[l][oe >> 6] &= !(1u64 << (oe & 63));
                }

                let p_slot = self.layer_slots[l][local_idx].slot;
                self.epoch += 1;
                let ent = &mut self.layer_slots[l][local_idx];
                ent.expert = e;
                ent.last_epoch = self.epoch;
                ent.zone = SlotZone::Hot;
                ent.resident_hits = HOT_PROMOTE_RESIDENT_HITS;
                self.layer_exp_to_slot[l][eu] = p_slot;
                self.layer_cached_mask[l][eu >> 6] |= 1u64 << (eu & 63);
                to_load.push((l as u16, e, p_slot));
            }

            self.hint_future_experts(l as u16, &target_ids, PACER_DEFAULT_HORIZON_STEPS);
        }

        (to_load, already_resident_locked)
    }

    #[inline]
    fn is_cached(&self, layer: u16, expert: u16) -> bool {
        let l = layer as usize;
        let e = expert as usize;
        l < self.layer_exp_to_slot.len() && e < 256 && self.layer_exp_to_slot[l][e] != UNMAPPED_SLOT
    }

    #[inline]
    fn persistent_slot_of(&self, layer: u16, expert: u16) -> u32 {
        let l = layer as usize;
        let e = expert as usize;
        if l < self.layer_exp_to_slot.len() && e < 256 {
            self.layer_exp_to_slot[l][e]
        } else {
            UNMAPPED_SLOT
        }
    }

    #[inline]
    fn cached_mask(&self, layer: u16) -> [u64; 4] {
        self.layer_cached_mask
            .get(layer as usize)
            .copied()
            .unwrap_or([0u64; 4])
    }

    /// Resolve persistent hits, 2-zone (`HOT + STAGE`) promotion, `PACER/H-OPT` eviction-hint
    /// shielding, exact W-TinyLFU admissions, and transient bypasses for `layer`.
    fn plan_access(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> PartitionAccessPlan {
        let l = layer as usize;
        let cur_step = if l < self.num_layers {
            self.layer_step[l] = self.layer_step[l].saturating_add(1);
            self.layer_step[l]
        } else {
            0
        };
        let mut pinned_mask = [0u64; 4];
        for &e in unique_experts {
            if e < 256 {
                pinned_mask[(e as usize) >> 6] |= 1u64 << (e & 63);
            }
        }

        let mut seen_mask = [0u64; 4];
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut admitted_misses = Vec::new();
        let mut bypassed_misses = Vec::new();

        for &e in unique_experts {
            let eu = e as usize;
            if eu >= 256 {
                continue;
            }
            let word = eu >> 6;
            let bit = 1u64 << (eu & 63);
            if (seen_mask[word] & bit) != 0 {
                continue;
            }
            seen_mask[word] |= bit;

            let (f_new, raw_new) = self.bump_freq(layer, e);
            if l >= self.num_layers {
                misses += 1;
                bypassed_misses.push(e);
                continue;
            }

            let existing = self.layer_exp_to_slot[l][eu];
            if existing != UNMAPPED_SLOT {
                hits += 1;
                self.epoch += 1;
                let (owner_l, local_idx) = self.slot_owner[existing as usize];
                debug_assert_eq!(owner_l as usize, l);
                let li = local_idx as usize;
                self.layer_slots[l][li].last_epoch = self.epoch;
                self.layer_slots[l][li].resident_hits =
                    self.layer_slots[l][li].resident_hits.saturating_add(1);
                self.maybe_promote_to_hot(l, li, f_new, cur_step);
                slot_map[eu] = existing;
                continue;
            }

            misses += 1;

            // 1. Free persistent slot available in this layer's partition?
            if let Some(free_idx) = self.layer_slots[l]
                .iter()
                .position(|ent| ent.expert == u16::MAX)
            {
                self.epoch += 1;
                let p_slot = self.layer_slots[l][free_idx].slot;
                self.layer_slots[l][free_idx].expert = e;
                self.layer_slots[l][free_idx].last_epoch = self.epoch;
                self.layer_slots[l][free_idx].zone = SlotZone::Stage;
                self.layer_slots[l][free_idx].resident_hits = 0;
                self.layer_exp_to_slot[l][eu] = p_slot;
                self.layer_cached_mask[l][word] |= bit;
                self.maybe_promote_to_hot(l, free_idx, f_new, cur_step);
                slot_map[eu] = p_slot;
                admitted_misses.push((e, p_slot));
                continue;
            }

            // 2. Partition full: exact 2-zone (`HOT + STAGE`) + `PACER/H-OPT` victim scan:
            //    - Priority 0: unhinted `STAGE` slot (lowest score, oldest epoch)
            //    - Priority 1: unhinted `HOT` slot (lowest score, oldest epoch)
            //    - Stale fallback: stale unhinted `STAGE` before stale unhinted `HOT`
            //    - Priority 2/3 (`hinted STAGE` / `hinted HOT`): NEVER evicted while ANY unhinted
            //      victim exists; only considered if 100% of non-pinned slots are future-hinted!
            let cap_l = self.layer_slots[l].len();
            let stale_threshold = if cap_l >= 64 {
                (cap_l as u64) * 16
            } else {
                (self.num_layers as u64) * (cap_l as u64) * 6
            };
            let mut stage_unhinted: Option<(usize, f32, u64)> = None;
            let mut hot_unhinted: Option<(usize, f32, u64)> = None;
            let mut stage_hinted: Option<(usize, f32, u64)> = None;
            let mut hot_hinted: Option<(usize, f32, u64)> = None;
            let mut stale_stage_unhinted: Option<(usize, f32, u64)> = None;
            let mut stale_hot_unhinted: Option<(usize, f32, u64)> = None;

            #[inline]
            fn update_min(
                slot: &mut Option<(usize, f32, u64)>,
                idx: usize,
                vf: f32,
                last_epoch: u64,
            ) {
                let is_better = match *slot {
                    None => true,
                    Some((_, bf, bep)) => {
                        vf < bf - 1e-5 || ((vf - bf).abs() <= 1e-5 && last_epoch < bep)
                    }
                };
                if is_better {
                    *slot = Some((idx, vf, last_epoch));
                }
            }

            for (idx, ent) in self.layer_slots[l].iter().enumerate() {
                let ve = ent.expert as usize;
                if ve >= 256 {
                    continue;
                }
                if (pinned_mask[ve >> 6] & (1u64 << (ve & 63))) != 0 {
                    continue;
                }
                let vf = self.score_of(layer, ent.expert);
                let is_hinted = self.pacer_enabled && self.hint_until_step[l][ve] >= cur_step;
                let is_hot = self.pacer_enabled && ent.zone == SlotZone::Hot;
                match (is_hinted, is_hot) {
                    (false, false) => {
                        update_min(&mut stage_unhinted, idx, vf, ent.last_epoch);
                        if self.epoch.saturating_sub(ent.last_epoch) > stale_threshold {
                            update_min(&mut stale_stage_unhinted, idx, vf, ent.last_epoch);
                        }
                    }
                    (false, true) => {
                        update_min(&mut hot_unhinted, idx, vf, ent.last_epoch);
                        if self.epoch.saturating_sub(ent.last_epoch) > stale_threshold {
                            update_min(&mut stale_hot_unhinted, idx, vf, ent.last_epoch);
                        }
                    }
                    (true, false) => update_min(&mut stage_hinted, idx, vf, ent.last_epoch),
                    (true, true) => update_min(&mut hot_hinted, idx, vf, ent.last_epoch),
                }
            }

            // 3. Dual-decay W-TinyLFU + 2-zone `HOT + STAGE` + `PACER/H-OPT` admission gate:
            let has_admit_evidence = raw_new >= 2 || f_new > ONE_HIT_MAX_SCORE;
            let roomy = cap_l >= 64;
            let beats = |f_victim: f32| -> bool {
                if roomy {
                    f_new >= f_victim - 1e-5
                } else {
                    f_new > f_victim + 1e-5
                }
            };
            let has_any_unhinted = stage_unhinted.is_some() || hot_unhinted.is_some();

            let admit = if !roomy && !has_admit_evidence {
                None
            } else if let Some((victim_idx, f_victim, _)) = stage_unhinted
                && beats(f_victim)
            {
                Some(victim_idx)
            } else if let Some((victim_idx, f_victim, _)) = hot_unhinted
                && beats(f_victim)
            {
                Some(victim_idx)
            } else if (roomy || tight_stale_admit_enabled()) && stale_stage_unhinted.is_some() {
                stale_stage_unhinted.map(|(idx, _, _)| idx)
            } else if (roomy || tight_stale_admit_enabled()) && stale_hot_unhinted.is_some() {
                stale_hot_unhinted.map(|(idx, _, _)| idx)
            } else if !has_any_unhinted {
                if let Some((victim_idx, f_victim, _)) = stage_hinted
                    && beats(f_victim)
                {
                    Some(victim_idx)
                } else if let Some((victim_idx, f_victim, _)) = hot_hinted
                    && f_new > f_victim + 1e-5
                {
                    Some(victim_idx)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(victim_idx) = admit {
                let victim_e = self.layer_slots[l][victim_idx].expert as usize;
                let victim_slot = self.layer_slots[l][victim_idx].slot;
                self.layer_exp_to_slot[l][victim_e] = UNMAPPED_SLOT;
                self.layer_cached_mask[l][victim_e >> 6] &= !(1u64 << (victim_e & 63));

                self.epoch += 1;
                self.layer_slots[l][victim_idx].expert = e;
                self.layer_slots[l][victim_idx].last_epoch = self.epoch;
                self.layer_slots[l][victim_idx].zone = SlotZone::Stage;
                self.layer_slots[l][victim_idx].resident_hits = 0;
                self.layer_exp_to_slot[l][eu] = victim_slot;
                self.layer_cached_mask[l][word] |= bit;
                self.maybe_promote_to_hot(l, victim_idx, f_new, cur_step);
                slot_map[eu] = victim_slot;
                admitted_misses.push((e, victim_slot));
            } else {
                bypassed_misses.push(e);
            }
        }

        PartitionAccessPlan {
            hits,
            misses,
            admitted_misses,
            bypassed_misses,
        }
    }

    /// Overflow fallback when a single layer has `> 48` cold bypassed misses (e.g. `T = 16..63` or
    /// fallback `pp512`): cleanly borrows a free or lowest-`(freq, last_epoch)` persistent slot
    /// from another layer (safe because prior layers have already completed on the GPU).
    fn borrow_other_layer_slot(&mut self, current_layer: u16, already_borrowed: &[u32]) -> Result<u32> {
        let cur = current_layer as usize;
        if self.num_layers <= 1 {
            bail!("BoundedExpertCache exhausted: cannot borrow slot with num_layers <= 1");
        }
        let start_other = (cur + self.num_layers / 2) % self.num_layers;

        // Pass 1: prefer an already-free slot in another layer.
        for step in 0..self.num_layers {
            let ol = (start_other + step) % self.num_layers;
            if ol == cur {
                continue;
            }
            for ent in &self.layer_slots[ol] {
                if ent.expert == u16::MAX && !already_borrowed.contains(&ent.slot) {
                    return Ok(ent.slot);
                }
            }
        }

        // Pass 2: evict the global lowest-`(tier, score, last_epoch)` slot across all other layers,
        // preferring unhinted `STAGE` < unhinted `HOT` < hinted `STAGE` < hinted `HOT`.
        let mut best: Option<(usize, usize, u8, f32, u64)> = None;
        for step in 0..self.num_layers {
            let ol = (start_other + step) % self.num_layers;
            if ol == cur {
                continue;
            }
            let ol_step = self.layer_step[ol];
            for (idx, ent) in self.layer_slots[ol].iter().enumerate() {
                if already_borrowed.contains(&ent.slot) {
                    continue;
                }
                let ve = ent.expert as usize;
                let is_hinted = self.pacer_enabled && ve < 256 && self.hint_until_step[ol][ve] > ol_step;
                let is_hot = self.pacer_enabled && ent.zone == SlotZone::Hot;
                let tier = ((is_hinted as u8) << 1) | (is_hot as u8);
                let vf = self.score_of(ol as u16, ent.expert);
                let is_better = match best {
                    None => true,
                    Some((_, _, bt, bf, bep)) => {
                        tier < bt
                            || (tier == bt
                                && (vf < bf - 1e-5
                                    || ((vf - bf).abs() <= 1e-5 && ent.last_epoch < bep)))
                    }
                };
                if is_better {
                    best = Some((ol, idx, tier, vf, ent.last_epoch));
                }
            }
        }

        if let Some((ol, idx, _, _, _)) = best {
            let ent = &mut self.layer_slots[ol][idx];
            let old_e = ent.expert as usize;
            let slot = ent.slot;
            if old_e < 256 {
                self.layer_exp_to_slot[ol][old_e] = UNMAPPED_SLOT;
                self.layer_cached_mask[ol][old_e >> 6] &= !(1u64 << (old_e & 63));
            }
            ent.expert = u16::MAX;
            ent.last_epoch = 0;
            ent.zone = SlotZone::Stage;
            ent.resident_hits = 0;
            return Ok(slot);
        }

        Err(anyhow!(
            "BoundedExpertCache exhausted: no borrowable persistent slots left"
        ))
    }

    /// Invalidate persistent metadata for any slot `< threshold` (used when `[0..512)` becomes
    /// the double-buffered prefill streaming window), leaving all slots `>= threshold` untouched.
    fn invalidate_slots_below(&mut self, threshold: u32) {
        for l in 0..self.num_layers {
            for ent in &mut self.layer_slots[l] {
                if ent.slot < threshold && ent.expert != u16::MAX {
                    let e = ent.expert as usize;
                    if e < 256 {
                        self.layer_exp_to_slot[l][e] = UNMAPPED_SLOT;
                        self.layer_cached_mask[l][e >> 6] &= !(1u64 << (e & 63));
                    }
                    ent.expert = u16::MAX;
                    ent.last_epoch = 0;
                    ent.zone = SlotZone::Stage;
                    ent.resident_hits = 0;
                }
            }
        }
    }
}

// =============================================================================
// Direct-to-Slab Ping-Pong Transient Bank + All-T QD=4 Background Prefetcher
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BankSlotState {
    Empty,
    Loading(u32), // packed (layer, expert), owned exclusively by one PrefetchEngine worker
    Ready(u32),   // packed (layer, expert), valid immutable bytes in `slab_buf`
    Pinned(u32),  // packed (layer, expert), claimed by main thread / GPU for current layer
    Absorbed,     // dynamically absorbed into persistent SLRU; off-limits to transient bank/prefetch
}

struct TransientBank {
    slots: Mutex<[BankSlotState; TRANSIENT_BANK_SLOTS]>,
    /// Bitmask (`bit s == 1`) tracking which transient slots were populated by `CoActivationTable`
    /// (consensus-boosted or co-activation-predicted) for accurate `coact_hits` telemetry.
    coact_mask: AtomicU64,
    cv: Condvar,
}

impl TransientBank {
    fn new() -> Self {
        Self {
            slots: Mutex::new([BankSlotState::Empty; TRANSIENT_BANK_SLOTS]),
            coact_mask: AtomicU64::new(0),
            cv: Condvar::new(),
        }
    }
}

enum PrefetchKind {
    Explicit {
        experts: [u16; PREFETCH_MAX_EXPERTS],
        count: usize,
        from_coact: bool,
    },
    RouterLookahead {
        x_bf16: Vec<u16>,
        rows: usize,
        router_buf: MtlBuffer,
        router_byte_off: usize,
        cached_mask: [u64; 4],
        coact_cands: [(u16, u32); PREFETCH_MAX_EXPERTS],
        coact_count: usize,
        l2_cands: [(u16, u32); COACT_EXTRA_PREFETCH_CAP],
        l2_count: usize,
    },
}

struct PrefetchRequest {
    next_layer: u16,
    kind: PrefetchKind,
    gen_id: u64,
}

/// Blend uncached router lookahead candidates `(hit_count, max_logit, expert_id)` with
/// `CoActivationTable` candidates `(expert_id, coact_score)`:
/// - When `coact_cands` is empty (`PUPS_EXPERT_COACT=0` or cold table), preserves 100% exact
///   original router-only ordering (`from_coact = false`).
/// - When `coact_cands` is non-empty, boosts router misses agreed upon by co-activation (fetching
///   consensus misses first and breaking equal-`hit_count` ties in `T=8`), then fills remaining
///   `prefetch_max` budget (up to `COACT_EXTRA_PREFETCH_CAP`) with top uncached co-activation
///   misses not picked by the approximate router!
fn blend_router_and_coact(
    ranked_router: &[(u16, f32, u16)],
    coact_cands: &[(u16, u32)],
    prefetch_max: usize,
) -> ([(u16, bool); PREFETCH_MAX_EXPERTS], usize) {
    let cap = prefetch_max.min(PREFETCH_MAX_EXPERTS);
    let mut out = [(0u16, false); PREFETCH_MAX_EXPERTS];

    if coact_cands.is_empty() {
        let mut ranked = ranked_router.to_vec();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
        let count = ranked.len().min(cap);
        for (dst, &(_, _, e)) in out.iter_mut().zip(ranked.iter().take(count)) {
            *dst = (e, false);
        }
        return (out, count);
    }

    // Build fast O(1) lookup table for co-activation scores.
    let mut coact_scores = [0u32; 256];
    for &(e, sc) in coact_cands {
        if (e as usize) < 256 && sc >= COACT_BUMP as u32 {
            coact_scores[e as usize] = sc;
        }
    }

    let mut ranked: Vec<(u16, u32, f32, u16)> = Vec::with_capacity(ranked_router.len());
    for &(hc, ml, e) in ranked_router {
        let cs = if (e as usize) < 256 {
            coact_scores[e as usize]
        } else {
            0
        };
        ranked.push((hc, cs, ml, e));
    }
    // Primary: exact token hit count from router; Secondary: co-activation consensus score;
    // Tertiary: router max logit.
    ranked.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.total_cmp(&a.2))
    });

    let mut count = 0usize;
    let mut selected_mask = [0u64; 4];
    for &(_, cs, _, e) in ranked.iter().take(cap) {
        let eu = e as usize;
        out[count] = (e, cs > 0);
        count += 1;
        if eu < 256 {
            selected_mask[eu >> 6] |= 1u64 << (eu & 63);
        }
    }

    // Fill at most 2 high-confidence co-activation misses (`sc >= 2 * COACT_BUMP`) when
    // remaining `cap - count` budget permits, avoiding speculative NVMe bandwidth waste.
    let extra_cap = 2usize.min(COACT_EXTRA_PREFETCH_CAP);
    let extra_min_score = (COACT_BUMP as u32) * 2;
    let mut extra_added = 0usize;
    for &(e, sc) in coact_cands {
        if count >= cap || extra_added >= extra_cap {
            break;
        }
        let eu = e as usize;
        if eu >= 256 || sc < extra_min_score {
            continue;
        }
        if (selected_mask[eu >> 6] & (1u64 << (eu & 63))) != 0 {
            continue;
        }
        selected_mask[eu >> 6] |= 1u64 << (eu & 63);
        out[count] = (e, true);
        count += 1;
        extra_added += 1;
    }

    (out, count)
}

/// Fast CPU BF16 weight-stationary `router_w [256, 2048] @ x [rows, 2048]` lookahead scorer.
/// Scores `1 <= rows <= 8` tokens in parallel on the `50 µs` hybrid [`SpinPool`], takes top-8
/// experts per token, records already-cached predicted experts into a zero-I/O `PACER/H-OPT`
/// hint bitmask, filters out cached Layer-`L+1` experts, blends with `coact_cands` (when
/// `PUPS_EXPERT_COACT=1`), and ranks up to `prefetch_max` uncached experts.
fn score_router_lookahead_batch(
    x_bf16: &[u16],
    rows: usize,
    router_w: &[u16],
    cached_mask: &[u64; 4],
    coact_cands: &[(u16, u32)],
    spin_pool: &SpinPool,
    x_f32: &mut Vec<f32>,
) -> ([(u16, bool); PREFETCH_MAX_EXPERTS], usize, [u64; 4]) {
    let rows = rows.clamp(1, LOOKAHEAD_MAX_T);
    debug_assert!(x_bf16.len() >= rows * ROUTER_HIDDEN_DIM);
    debug_assert!(router_w.len() >= 256 * ROUTER_HIDDEN_DIM);

    let need_elems = rows * ROUTER_HIDDEN_DIM;
    x_f32.clear();
    x_f32.reserve(need_elems);
    for &b in &x_bf16[..need_elems] {
        x_f32.push(f32::from_bits((b as u32) << 16));
    }

    // Weight-stationary pass: read `router_w` (1 MB) ONCE across all `rows` tokens on 4 spin threads.
    let mut exp_logits = [[0.0f32; LOOKAHEAD_MAX_T]; 256];
    let exp_logits_addr = exp_logits.as_mut_ptr() as usize;
    let x_f32_slice: &[f32] = x_f32.as_slice();
    spin_pool.parallel_for(4, |chunk_idx| {
        let base_e = chunk_idx * 64;
        // Safety: chunks `0..4` own strictly disjoint `[base_e..base_e+64]` rows of `exp_logits`.
        let chunk = unsafe {
            std::slice::from_raw_parts_mut(
                (exp_logits_addr as *mut [f32; LOOKAHEAD_MAX_T]).add(base_e),
                64,
            )
        };
        if rows == 1 {
            let x0 = &x_f32_slice[..ROUTER_HIDDEN_DIM];
            for (local_e, out_row) in chunk.iter_mut().enumerate() {
                let e = base_e + local_e;
                let w = &router_w[e * ROUTER_HIDDEN_DIM..(e + 1) * ROUTER_HIDDEN_DIM];
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                let mut k = 0usize;
                while k < ROUTER_HIDDEN_DIM {
                    s0 += f32::from_bits((w[k] as u32) << 16) * x0[k];
                    s1 += f32::from_bits((w[k + 1] as u32) << 16) * x0[k + 1];
                    s2 += f32::from_bits((w[k + 2] as u32) << 16) * x0[k + 2];
                    s3 += f32::from_bits((w[k + 3] as u32) << 16) * x0[k + 3];
                    k += 4;
                }
                out_row[0] = (s0 + s1) + (s2 + s3);
            }
        } else {
            for (local_e, out_row) in chunk.iter_mut().enumerate() {
                let e = base_e + local_e;
                let w = &router_w[e * ROUTER_HIDDEN_DIM..(e + 1) * ROUTER_HIDDEN_DIM];
                let mut acc = [0.0f32; LOOKAHEAD_MAX_T];
                let mut k = 0usize;
                while k < ROUTER_HIDDEN_DIM {
                    let w0 = f32::from_bits((w[k] as u32) << 16);
                    let w1 = f32::from_bits((w[k + 1] as u32) << 16);
                    let w2 = f32::from_bits((w[k + 2] as u32) << 16);
                    let w3 = f32::from_bits((w[k + 3] as u32) << 16);
                    for t in 0..rows {
                        let xr = &x_f32_slice[t * ROUTER_HIDDEN_DIM..];
                        acc[t] += (w0 * xr[k] + w1 * xr[k + 1])
                            + (w2 * xr[k + 2] + w3 * xr[k + 3]);
                    }
                    k += 4;
                }
                *out_row = acc;
            }
        }
    });

    // Top-8 per token, aggregate `(token_hit_count, max_logit)` across uncached experts and
    // record predicted-resident experts in `cached_hit_mask` for zero-I/O `PACER/H-OPT` shielding.
    let mut hit_counts = [0u16; 256];
    let mut max_logits = [f32::NEG_INFINITY; 256];
    let mut cached_hit_mask = [0u64; 4];
    for t in 0..rows {
        let mut scores = [(f32::NEG_INFINITY, 0u16); 256];
        for (e, slot) in scores.iter_mut().enumerate() {
            *slot = (exp_logits[e][t], e as u16);
        }
        scores.select_nth_unstable_by(7, |a, b| b.0.total_cmp(&a.0));
        for &(logit, e) in &scores[..8] {
            let eu = e as usize;
            let bit = 1u64 << (eu & 63);
            let is_cached = (cached_mask[eu >> 6] & bit) != 0;
            if is_cached {
                cached_hit_mask[eu >> 6] |= bit;
            } else {
                hit_counts[eu] += 1;
                if logit > max_logits[eu] {
                    max_logits[eu] = logit;
                }
            }
        }
    }

    let mut ranked: Vec<(u16, f32, u16)> = Vec::with_capacity(64);
    for (e, (&hc, &ml)) in hit_counts.iter().zip(max_logits.iter()).enumerate() {
        if hc > 0 {
            ranked.push((hc, ml, e as u16));
        }
    }

    let (out, cnt) = blend_router_and_coact(&ranked, coact_cands, effective_prefetch_max());
    (out, cnt, cached_hit_mask)
}

/// Pure medium-prompt (`9 <= T < 64`) frequency-ordered next-layer prefetch ranker
/// (`incoai/splash` `359368b898`):
/// - Filters out experts already resident in `cached_mask`.
/// - Orders uncached candidates by:
///   1. `prompt_loads_next[e]` descending (exact per-layer medium-prompt activation frequency)
///   2. `coact_scores[e]` descending (online `L -> L+1` co-activation consensus)
///   3. `ema_scores[e]` descending (dual-decay warm-start / session EMA score)
///   4. ascending expert ID `e` (deterministic tie-break & sequential NVMe locality)
fn rank_medium_prompt_prefetch_order(
    prompt_loads_next: &[u32; 256],
    cached_mask: &[u64; 4],
    coact_scores: &[u32; 256],
    ema_scores: &[f32; 256],
    cap: usize,
) -> Vec<u16> {
    let cap = cap.min(PREFETCH_MAX_EXPERTS);
    if cap == 0 {
        return Vec::new();
    }
    let mut cands: Vec<(u32, u32, f32, u16)> = Vec::with_capacity(64);
    for e in 0..256usize {
        if (cached_mask[e >> 6] & (1u64 << (e & 63))) != 0 {
            continue;
        }
        let pl = prompt_loads_next[e];
        let cs = coact_scores[e];
        let em = ema_scores[e];
        if pl > 0 || cs >= COACT_BUMP as u32 || em > 0.0 {
            cands.push((pl, cs, em, e as u16));
        }
    }
    cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    cands.into_iter().take(cap).map(|(_, _, _, e)| e).collect()
}

struct PrefetchJobState {
    pending: Option<PrefetchRequest>,
    recycle_x_bf16: Option<Vec<u16>>,
    busy: bool,
    shutdown: bool,
}

struct PrefetchShared {
    slab: Arc<SlabBacking>,
    bank_bases: [usize; 2],
    banks: [TransientBank; 2],
    /// Lock-free per-layer 256-bit hint masks populated by background `RouterLookahead` for
    /// predicted-resident experts so `plan_split_experts` shields them with zero extra SSD I/O.
    router_hint_masks: Vec<[AtomicU64; 4]>,
    latest_gen: AtomicU64,
    demand_io_active: Arc<AtomicU32>,
    layer_miss_gate: Arc<LayerMissGate>,
    post_layer_prefetch: Arc<AtomicBool>,
    coact_prefetches: Arc<AtomicU64>,
    job_mu: Mutex<PrefetchJobState>,
    job_cv: Condvar,
}

struct PrefetchEngine {
    shared: Arc<PrefetchShared>,
    handle: Option<JoinHandle<()>>,
}

impl PrefetchEngine {
    #[allow(clippy::too_many_arguments)]
    fn start(
        fd: libc::c_int,
        experts_base_offset: u64,
        num_layers: usize,
        slab: Arc<SlabBacking>,
        bank_bases: [usize; 2],
        io_pool: Arc<rayon::ThreadPool>,
        demand_io_active: Arc<AtomicU32>,
        layer_miss_gate: Arc<LayerMissGate>,
        post_layer_prefetch: Arc<AtomicBool>,
        coact_prefetches: Arc<AtomicU64>,
    ) -> Self {
        assert!(
            (bank_bases[1] + TRANSIENT_BANK_SLOTS) * EXPERT_STRIDE_BYTES <= slab.len(),
            "Transient bypass banks exceed slab_buf capacity"
        );
        let router_hint_masks: Vec<[AtomicU64; 4]> = (0..num_layers.max(1))
            .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
            .collect();
        let shared = Arc::new(PrefetchShared {
            slab,
            bank_bases,
            banks: [TransientBank::new(), TransientBank::new()],
            router_hint_masks,
            latest_gen: AtomicU64::new(0),
            demand_io_active,
            layer_miss_gate,
            post_layer_prefetch,
            coact_prefetches,
            job_mu: Mutex::new(PrefetchJobState {
                pending: None,
                recycle_x_bf16: Some(Vec::with_capacity(LOOKAHEAD_MAX_T * ROUTER_HIDDEN_DIM)),
                busy: false,
                shutdown: false,
            }),
            job_cv: Condvar::new(),
        });

        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("pup-expert-prefetch".to_string())
            .spawn(move || {
                // Pin SpinPool worker count to Apple Silicon P-cores (`hw.perflevel0.physicalcpu`)
                // capped at 4 so router lookahead never spills onto slower E-cores.
                let p_threads = crate::sysmon::apple_perf_core_count().clamp(2, 4);
                let spin_pool = SpinPool::new(p_threads);
                let mut x_f32_scratch: Vec<f32> =
                    Vec::with_capacity(LOOKAHEAD_MAX_T * ROUTER_HIDDEN_DIM);

                // Helper to fetch a list of `(expert, from_coact)` into `transient_bank[target_layer & 1]`.
                let run_prefetch_batch = |target_layer: u16,
                                          to_fetch: &[(u16, bool)],
                                          gen_id: u64| {
                    if to_fetch.is_empty() {
                        return;
                    }
                    let bank_idx = (target_layer as usize) & 1;
                    let bank = &worker_shared.banks[bank_idx];
                    let bank_base = worker_shared.bank_bases[bank_idx];
                    let next_idx = AtomicUsize::new(0);
                    let active_qd = thermal_adjusted_prefetch_qd(io_pool.current_num_threads());
                    let n_workers = to_fetch.len().min(active_qd);
                    let base_addr = worker_shared.slab.base_ptr() as usize;

                    io_pool.install(|| {
                        (0..n_workers).into_par_iter().for_each(|_| {
                            loop {
                                // HUSH demand-priority + HighPrio NVMe yielding: never compete with
                                // foreground demand reads, Engram/PLE, SSD embeds, or cold-KV pages.
                                if yield_while_demand_active(
                                    &worker_shared.demand_io_active,
                                    || worker_shared.latest_gen.load(Ordering::Acquire) != gen_id,
                                ) {
                                    break;
                                }
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= to_fetch.len() {
                                    break;
                                }
                                let (e, from_coact) = to_fetch[idx];
                                let key = pack_key(target_layer, e);

                                // Claim an `Empty` slot in `bank_idx` -> `Loading(key)`.
                                let claimed_slot = {
                                    let mut slots = bank.slots.lock().unwrap();
                                    if worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                                        None
                                    } else if slots.iter().any(|&st| {
                                        matches!(
                                            st,
                                            BankSlotState::Loading(k)
                                                | BankSlotState::Ready(k)
                                                | BankSlotState::Pinned(k)
                                                if k == key
                                        )
                                    }) {
                                        Some(usize::MAX) // sentinel: skip duplicate
                                    } else if let Some(s) = slots
                                        .iter()
                                        .position(|&st| st == BankSlotState::Empty)
                                    {
                                        slots[s] = BankSlotState::Loading(key);
                                        if from_coact {
                                            bank.coact_mask.fetch_or(1u64 << s, Ordering::Relaxed);
                                        } else {
                                            bank.coact_mask
                                                .fetch_and(!(1u64 << s), Ordering::Relaxed);
                                        }
                                        Some(s)
                                    } else {
                                        None
                                    }
                                };

                                let Some(s) = claimed_slot else {
                                    break;
                                };
                                if s == usize::MAX {
                                    continue;
                                }
                                if from_coact {
                                    worker_shared
                                        .coact_prefetches
                                        .fetch_add(1, Ordering::Relaxed);
                                }

                                let phys_slot = bank_base + s;
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + phys_slot * EXPERT_STRIDE_BYTES) as *mut u8,
                                        EXPERT_STRIDE_BYTES,
                                    )
                                };
                                let ok = pread_expert(
                                    fd,
                                    experts_base_offset,
                                    target_layer,
                                    e,
                                    dst,
                                )
                                .is_ok();

                                let mut slots = bank.slots.lock().unwrap();
                                if ok {
                                    slots[s] = BankSlotState::Ready(key);
                                } else {
                                    slots[s] = BankSlotState::Empty;
                                    bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                                }
                                bank.cv.notify_all();
                            }
                        });
                    });
                };

                loop {
                    let req = {
                        let mut st = worker_shared.job_mu.lock().unwrap();
                        while st.pending.is_none() && !st.shutdown {
                            st.busy = false;
                            worker_shared.job_cv.notify_all();
                            st = worker_shared.job_cv.wait(st).unwrap();
                        }
                        if st.shutdown {
                            st.busy = false;
                            worker_shared.job_cv.notify_all();
                            return;
                        }
                        st.busy = true;
                        st.pending.take().unwrap()
                    };

                    let gen_id = req.gen_id;
                    let next_layer = req.next_layer;
                    if worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                        if let PrefetchKind::RouterLookahead { mut x_bf16, .. } = req.kind {
                            x_bf16.clear();
                            worker_shared.job_mu.lock().unwrap().recycle_x_bf16 = Some(x_bf16);
                        }
                        continue;
                    }

                    let (experts, count, l2_cands, l2_count) = match req.kind {
                        PrefetchKind::Explicit {
                            experts,
                            count,
                            from_coact,
                        } => {
                            let mut tagged = [(0u16, false); PREFETCH_MAX_EXPERTS];
                            for i in 0..count.min(PREFETCH_MAX_EXPERTS) {
                                tagged[i] = (experts[i], from_coact);
                            }
                            (
                                tagged,
                                count,
                                [(0u16, 0u32); COACT_EXTRA_PREFETCH_CAP],
                                0usize,
                            )
                        }
                        PrefetchKind::RouterLookahead {
                            mut x_bf16,
                            rows,
                            router_buf,
                            router_byte_off,
                            cached_mask,
                            coact_cands,
                            coact_count,
                            l2_cands,
                            l2_count,
                        } => {
                            let need_bytes = 256 * ROUTER_HIDDEN_DIM * 2;
                            if router_byte_off + need_bytes > router_buf.len() {
                                x_bf16.clear();
                                worker_shared.job_mu.lock().unwrap().recycle_x_bf16 = Some(x_bf16);
                                continue;
                            }
                            let router_w = unsafe {
                                std::slice::from_raw_parts(
                                    (router_buf.contents_ptr() as *const u8).add(router_byte_off)
                                        as *const u16,
                                    256 * ROUTER_HIDDEN_DIM,
                                )
                            };
                            let (tagged, cnt, cached_hit_mask) = score_router_lookahead_batch(
                                &x_bf16,
                                rows,
                                router_w,
                                &cached_mask,
                                &coact_cands[..coact_count.min(PREFETCH_MAX_EXPERTS)],
                                &spin_pool,
                                &mut x_f32_scratch,
                            );
                            if let Some(layer_hints) =
                                worker_shared.router_hint_masks.get(next_layer as usize)
                            {
                                for (dst, &bits) in layer_hints.iter().zip(cached_hit_mask.iter()) {
                                    if bits != 0 {
                                        dst.fetch_or(bits, Ordering::Relaxed);
                                    }
                                }
                            }
                            x_bf16.clear();
                            worker_shared.job_mu.lock().unwrap().recycle_x_bf16 = Some(x_bf16);
                            (tagged, cnt, l2_cands, l2_count)
                        }
                    };

                    if worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                        continue;
                    }

                    // Post-layer-L scheduling gate (`PEWTER_POST_LAYER_PREFETCH`, `AmaFloat` `24e9e5f1`):
                    // CPU router lookahead scoring above already overlapped with Layer L, while
                    // speculative L+1 NVMe reads wait here until Layer L's mandatory miss reads
                    // have completely drained (zero NVMe queue contention!).
                    if worker_shared.post_layer_prefetch.load(Ordering::Acquire)
                        && worker_shared
                            .layer_miss_gate
                            .wait_drained(|| worker_shared.latest_gen.load(Ordering::Acquire) != gen_id)
                    {
                        continue;
                    }

                    // 1. Prefetch Layer L+1 (`next_layer`) into `transient_bank[next_layer & 1]`.
                    if count > 0 {
                        let bank_idx = (next_layer as usize) & 1;
                        let bank = &worker_shared.banks[bank_idx];
                        let to_fetch: Vec<(u16, bool)> = {
                            let mut slots = bank.slots.lock().unwrap();
                            if worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                                continue;
                            }
                            for (s, st) in slots.iter_mut().enumerate() {
                                match *st {
                                    BankSlotState::Ready(k) | BankSlotState::Pinned(k)
                                        if unpack_layer(k) != next_layer =>
                                    {
                                        *st = BankSlotState::Empty;
                                        bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                                    }
                                    _ => {}
                                }
                            }
                            let mut filtered = Vec::with_capacity(count);
                            for &(e, from_coact) in &experts[..count.min(PREFETCH_MAX_EXPERTS)] {
                                if e >= 256 {
                                    continue;
                                }
                                let key = pack_key(next_layer, e);
                                let already = slots.iter().any(|&st| {
                                    matches!(
                                        st,
                                        BankSlotState::Loading(k)
                                            | BankSlotState::Ready(k)
                                            | BankSlotState::Pinned(k)
                                            if k == key
                                    )
                                });
                                if !already && !filtered.iter().any(|&(fe, _)| fe == e) {
                                    filtered.push((e, from_coact));
                                }
                            }
                            filtered
                        };
                        run_prefetch_batch(next_layer, &to_fetch, gen_id);
                    }

                    // Note: Do NOT write L+2 into `transient_bank[(next_layer + 1) & 1]` here —
                    // `L+2` shares parity with `cur_layer = next_layer - 1`, whose GPU MoE command
                    // buffer may still be reading `Ready`/`Pinned` transient slots in that bank.
                    let _ = (&l2_cands, l2_count);
                }
            })
            .expect("Failed to spawn pup-expert-prefetch thread");

        Self {
            shared,
            handle: Some(handle),
        }
    }

    /// Lock-free preemption: stops background workers from starting any further `pread`s.
    #[inline]
    fn cancel_pending(&self) {
        self.shared.latest_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.layer_miss_gate.notify_all();
    }

    /// Cancel any pending work, wait for all in-flight `QD=4` workers to go idle, and clear both
    /// transient banks to `Empty` (used before double-buffered prefill streaming).
    fn cancel_and_drain(&self) {
        self.shared.latest_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.layer_miss_gate.notify_all();
        {
            let mut st = self.shared.job_mu.lock().unwrap();
            st.pending = None;
            while st.busy {
                st = self.shared.job_cv.wait(st).unwrap();
            }
        }
        for bank in &self.shared.banks {
            let mut slots = bank.slots.lock().unwrap();
            for (s, st) in slots.iter_mut().enumerate() {
                if *st != BankSlotState::Absorbed {
                    *st = BankSlotState::Empty;
                    bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                }
            }
            bank.cv.notify_all();
        }
    }

    /// Enqueue a speculative prefetch request for `next_layer` (overwrites any unstarted stale request).
    fn submit(&self, next_layer: u16, experts: [u16; 4], count: usize) {
        if count == 0 {
            return;
        }
        let mut arr = [0u16; PREFETCH_MAX_EXPERTS];
        let n = count.min(4);
        arr[..n].copy_from_slice(&experts[..n]);
        self.submit_list(next_layer, &arr[..n], false);
    }

    /// Enqueue an explicit speculative prefetch list (up to `PREFETCH_MAX_EXPERTS`) for `next_layer`.
    fn submit_list(&self, next_layer: u16, experts: &[u16], from_coact: bool) {
        let n = experts.len().min(PREFETCH_MAX_EXPERTS);
        if n == 0 {
            return;
        }
        let mut arr = [0u16; PREFETCH_MAX_EXPERTS];
        arr[..n].copy_from_slice(&experts[..n]);
        let gen_id = self.shared.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let mut st = self.shared.job_mu.lock().unwrap();
        st.pending = Some(PrefetchRequest {
            next_layer,
            kind: PrefetchKind::Explicit {
                experts: arr,
                count: n,
                from_coact,
            },
            gen_id,
        });
        st.busy = true;
        self.shared.job_cv.notify_one();
    }

    /// Enqueue a zero-main-thread-cost all-`T` router-guided lookahead prefetch for `next_layer`,
    /// optionally blended with `CoActivationTable` `L+1` & chained `L+2` candidates,
    /// reusing the recycled `x_bf16` scratch buffer to avoid per-layer heap & `madvise` churn.
    #[allow(clippy::too_many_arguments)]
    fn submit_router_lookahead_batch(
        &self,
        next_layer: u16,
        x_slice: &[u16],
        rows: usize,
        router_buf: MtlBuffer,
        router_byte_off: usize,
        cached_mask: [u64; 4],
        coact_cands: [(u16, u32); PREFETCH_MAX_EXPERTS],
        coact_count: usize,
        l2_cands: [(u16, u32); COACT_EXTRA_PREFETCH_CAP],
        l2_count: usize,
    ) {
        let gen_id = self.shared.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let mut st = self.shared.job_mu.lock().unwrap();
        let mut x_bf16 = if let Some(PrefetchRequest {
            kind: PrefetchKind::RouterLookahead { mut x_bf16, .. },
            ..
        }) = st.pending.take()
        {
            x_bf16.clear();
            x_bf16
        } else if let Some(mut v) = st.recycle_x_bf16.take() {
            v.clear();
            v
        } else {
            Vec::with_capacity(LOOKAHEAD_MAX_T * ROUTER_HIDDEN_DIM)
        };
        x_bf16.extend_from_slice(x_slice);
        st.pending = Some(PrefetchRequest {
            next_layer,
            kind: PrefetchKind::RouterLookahead {
                x_bf16,
                rows,
                router_buf,
                router_byte_off,
                cached_mask,
                coact_cands,
                coact_count,
                l2_cands,
                l2_count,
            },
            gen_id,
        });
        st.busy = true;
        self.shared.job_cv.notify_one();
    }

    /// Drain any lock-free `PACER/H-OPT` router-lookahead hint bits recorded for `layer`.
    #[inline]
    fn take_router_hints(&self, layer: u16) -> [u64; 4] {
        let Some(mask) = self.shared.router_hint_masks.get(layer as usize) else {
            return [0u64; 4];
        };
        [
            mask[0].swap(0, Ordering::Relaxed),
            mask[1].swap(0, Ordering::Relaxed),
            mask[2].swap(0, Ordering::Relaxed),
            mask[3].swap(0, Ordering::Relaxed),
        ]
    }

    #[cfg(test)]
    fn wait_idle(&self) {
        let mut st = self.shared.job_mu.lock().unwrap();
        while st.pending.is_some() || st.busy {
            st = self.shared.job_cv.wait(st).unwrap();
        }
    }
}

impl Drop for PrefetchEngine {
    fn drop(&mut self) {
        self.shared.latest_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.layer_miss_gate.notify_all();
        {
            let mut st = self.shared.job_mu.lock().unwrap();
            st.shutdown = true;
            st.pending = None;
            self.shared.job_cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// =============================================================================
// Double-Buffered Async Prefill Stream Job Handle
// =============================================================================

struct InflightPrefill {
    layer: u16,
    slot_map: [u32; 256],
    resident_hits: u64,
    streamed_misses: u64,
    handle: JoinHandle<Result<()>>,
}

/// Non-blocking background warm-start worker streaming secondary `< PREFILL_STREAM_SLOTS`
/// profile slots while engine startup continues. Always joined before `ensure_experts`,
/// `begin_prefill_stream`, or `Drop` so there is zero data race on `slab_buf` or `fd`.
struct BackgroundWarmStart {
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    handle: JoinHandle<Vec<(u16, u16, u32)>>,
}

impl BackgroundWarmStart {
    fn spawn(
        fd: libc::c_int,
        experts_base_offset: u64,
        slab: Arc<SlabBacking>,
        io_pool: Arc<rayon::ThreadPool>,
        demand_io_active: Arc<AtomicU32>,
        mut bg_tail: Vec<(u16, u16, u32)>,
    ) -> Self {
        bg_tail.sort_unstable_by_key(|&(l, e, _)| (l, e));
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let w_cancel = Arc::clone(&cancel);
        let w_done = Arc::clone(&done);

        let handle = thread::Builder::new()
            .name("pup-warm-bg".to_string())
            .spawn(move || {
                let loaded_mu: Mutex<Vec<(u16, u16, u32)>> =
                    Mutex::new(Vec::with_capacity(bg_tail.len()));
                let base_addr = slab.base_ptr() as usize;
                io_pool.install(|| {
                    bg_tail.par_iter().for_each(|&(layer, expert, p_slot)| {
                        // HUSH demand-priority NVMe yielding: pause background warm-start while
                        // foreground demand I/O is active, aborting immediately if cancelled.
                        if yield_while_demand_active(&demand_io_active, || {
                            w_cancel.load(Ordering::Acquire)
                        }) {
                            return;
                        }
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (base_addr + (p_slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                                EXPERT_STRIDE_BYTES,
                            )
                        };
                        if pread_expert_run(fd, experts_base_offset, layer, expert, 1, dst).is_ok()
                        {
                            loaded_mu.lock().unwrap().push((layer, expert, p_slot));
                        }
                    });
                });
                w_done.store(true, Ordering::Release);
                loaded_mu.into_inner().unwrap()
            })
            .expect("Failed to spawn pup-warm-bg thread");

        Self {
            cancel,
            done,
            handle,
        }
    }

    fn finish(self) -> Vec<(u16, u16, u32)> {
        self.handle.join().unwrap_or_default()
    }

    fn cancel_and_join(self) {
        self.cancel.store(true, Ordering::Release);
        let _ = self.handle.join();
    }
}

// =============================================================================
// Bounded Per-Layer W-TinyLFU + Ping-Pong Bypass + Prefetch + Async Prefill Cache
// =============================================================================

enum InflightTransfer {
    Bypassed {
        expert: u16,
        bank_slot: usize,
    },
    Admitted {
        expert: u16,
        bank_slot: usize,
        persist_slot: u32,
    },
}

impl InflightTransfer {
    #[inline]
    fn bank_slot(&self) -> usize {
        match *self {
            Self::Bypassed { bank_slot, .. } | Self::Admitted { bank_slot, .. } => bank_slot,
        }
    }
}

/// Result of Phase 1 ([`BoundedExpertCache::plan_split_experts`]) for Split-Pass MoE overlap.
///
/// GPU Pass 1 executes using `slot_map_hit` (already-resident persistent hits and `Ready`
/// prefetched experts) while CPU/NVMe Phase 2 ([`BoundedExpertCache::load_split_misses`])
/// loads cold and in-flight misses into strictly disjoint physical slots in `slab_buf`.
/// GPU Pass 2 then executes on the same serial queue using `slot_map_miss`.
pub struct ColdMissPlan {
    pub layer: u16,
    to_load: Vec<(u16, u32)>,
    inflight_queue: FifoTransferQueue<InflightTransfer>,
    pub slot_map_miss: [u32; 256],
    pub has_hits: bool,
    pub has_misses: bool,
    bank_idx: usize,
    bank_base: usize,
    last_top1: Option<u16>,
    last_active_experts: [u16; 64],
    last_active_len: usize,
    _miss_gate_guard: Option<LayerMissGateGuard>,
}

impl ColdMissPlan {
    /// Returns `true` when there is at least one cold NVMe demand-load expert (`to_load`)
    /// eligible for progressive `gate+up` early GPU wakeup (`PUPS_PROGRESSIVE_SSD_MOE`).
    #[inline]
    pub fn has_cold_to_load(&self) -> bool {
        !self.to_load.is_empty()
    }

    /// Returns `true` when at least one missing expert is currently in-flight on a background
    /// prefetch thread (`inflight_queue`).
    #[inline]
    pub fn has_inflight(&self) -> bool {
        !self.inflight_queue.is_empty()
    }

    /// Build a slot map containing ONLY cold `to_load` experts (disjoint from Pass 1 hits and
    /// `inflight_queue` entries) for early Pass 2a `gate+up` GPU submission.
    pub fn slot_map_to_load(&self) -> [u32; 256] {
        let mut map = [UNMAPPED_SLOT; 256];
        for &(e, slot) in &self.to_load {
            let eu = e as usize;
            if eu < 256 {
                map[eu] = slot;
            }
        }
        map
    }

    /// Build a slot map containing ONLY `inflight_queue` experts (strictly complementary to
    /// [`Self::slot_map_to_load`] inside `slot_map_miss`).
    pub fn slot_map_inflight(&self) -> [u32; 256] {
        let mut map = self.slot_map_miss;
        for &(e, _) in &self.to_load {
            let eu = e as usize;
            if eu < 256 {
                map[eu] = UNMAPPED_SLOT;
            }
        }
        map
    }
}

/// Continuation handle returned by [`BoundedExpertCache::load_split_misses_gu`] after reading
/// the `606,208`-byte 4 KB-aligned `gate+up` prefix of all cold misses.
///
/// While GPU Pass 2a executes `gate+up` on `[0..EXPERT_GU_BYTES)`, [`BoundedExpertCache::load_split_misses_dn`]
/// concurrently streams the strictly disjoint `[EXPERT_GU_BYTES..EXPERT_STRIDE_BYTES)` `down_proj`
/// suffix and drains any in-flight prefetch transfers.
pub struct ColdMissDnStage {
    layer: u16,
    to_load: Vec<(u16, u32)>,
    inflight_queue: FifoTransferQueue<InflightTransfer>,
    bank_idx: usize,
    bank_base: usize,
    last_top1: Option<u16>,
    last_active_experts: [u16; 64],
    last_active_len: usize,
    _miss_gate_guard: Option<LayerMissGateGuard>,
}

/// Hard-bounded fixed-RAM Metal slab pool (`--expert-cache-mib`) with per-layer partitioned
/// exact W-TinyLFU persistent slots, 96-slot ping-pong transient bypass banks, all-`T` `QD=4`
/// direct-to-slab router lookahead + online `L -> L+1` co-activation prefetching, and
/// double-buffered async prefill streaming.
pub struct BoundedExpertCache {
    fd: libc::c_int,
    experts_base_offset: u64,
    num_layers: usize,
    slab_buf: MtlBuffer,
    slab_backing: Arc<SlabBacking>,
    max_slots: usize,
    base_budget_bytes: usize,
    loaned_budget_bytes: usize,
    loan_absorbed_active: bool,
    bank_bases: [usize; 2],
    policy: PartitionPolicy,
    predictor: TransitionPredictor,
    coact: CoActivationTable,
    coact_enabled: bool,
    prefill_seed_enabled: bool,
    router_gap_bias: RouterGapBiasAuto,
    /// Per-layer expert activation frequency table (`[num_layers][256]` = `40 KB`) for
    /// medium-prompt (`9 <= t_len < 64`) frequency-ordered next-layer prefetch (`incoai/splash`).
    prompt_loads: Vec<[u32; 256]>,
    last_layer: Option<u16>,
    last_top1: Option<u16>,
    last_active_experts: [u16; 64],
    last_active_len: usize,
    has_router_lookahead: AtomicBool,
    io_pool: Arc<rayon::ThreadPool>,
    demand_io_pool: rayon::ThreadPool,
    demand_io_active: Arc<AtomicU32>,
    layer_miss_gate: Arc<LayerMissGate>,
    post_layer_prefetch: Arc<AtomicBool>,
    prefetch: Option<PrefetchEngine>,
    bg_warm: Option<BackgroundWarmStart>,
    absorb_bypass_enabled: bool,
    prefill_stream_active: bool,
    inflight_prefill: Option<InflightPrefill>,
    model_fingerprint: u64,
    profile_path: Option<PathBuf>,
    warm_started_slots: usize,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub prefetch_hits: AtomicU64,
    pub coact_updates: AtomicU64,
    pub coact_prefetches: Arc<AtomicU64>,
    pub coact_hits: AtomicU64,
}

/// Alias for `BoundedExpertCache` matching Wave-2 naming.
pub type BoundedSlruExpertCache = BoundedExpertCache;

impl BoundedExpertCache {
    /// Open a bounded expert cache with default layer count (`40`).
    pub fn open(
        pupbin_path: &Path,
        experts_base_offset: u64,
        cache_mib: usize,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        Self::open_with_layers(
            pupbin_path,
            experts_base_offset,
            DEFAULT_NUM_LAYERS,
            cache_mib,
            device,
        )
    }

    /// Open a bounded expert cache sized for `num_layers` transformer layers.
    pub fn open_with_layers(
        pupbin_path: &Path,
        experts_base_offset: u64,
        num_layers: usize,
        cache_mib: usize,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        let min_slots = 512usize; // At least 2 full layers (465 MB) for double-buffered prefill streaming
        let requested_slots = (cache_mib * 1024 * 1024) / EXPERT_STRIDE_BYTES;
        let max_slots = requested_slots.max(min_slots);
        let slab_bytes = max_slots * EXPERT_STRIDE_BYTES;

        let c_path = CString::new(pupbin_path.as_os_str().as_bytes())?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            bail!(
                "Failed to open {} for F_NOCACHE expert streaming: {}",
                pupbin_path.display(),
                std::io::Error::last_os_error()
            );
        }
        #[cfg(target_os = "macos")]
        unsafe {
            libc::fcntl(fd, F_NOCACHE, 1);
            libc::fcntl(fd, F_RDAHEAD, 0);
        }

        let slab_buf = MtlBuffer::alloc(device, slab_bytes)?;
        let slab_backing = Arc::new(SlabBacking::Metal(slab_buf.clone()));
        let mut policy = PartitionPolicy::new(num_layers, max_slots);
        let bank_bases = [policy.persist_cap, policy.persist_cap + TRANSIENT_BANK_SLOTS];

        let io_pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(effective_prefetch_qd())
                .thread_name(|i| format!("pup-nvme-io-{i}"))
                .build()
                .map_err(|e| anyhow!("Failed to create NVMe I/O thread pool: {e}"))?,
        );
        // Dedicated P-core-bounded pool for foreground Step 5 cold misses so critical demand
        // `pread` runs never spill onto E-cores via the global rayon pool and never contend
        // or deadlock with HUSH-yielding background workers on `io_pool`.
        let demand_threads = effective_prefetch_qd()
            .min(crate::sysmon::apple_perf_core_count().clamp(2, 8))
            .max(2);
        let demand_io_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(demand_threads)
            .thread_name(|i| format!("pup-demand-io-{i}"))
            .build()
            .map_err(|e| anyhow!("Failed to create demand NVMe I/O thread pool: {e}"))?;

        let model_fingerprint =
            compute_model_fingerprint(pupbin_path, experts_base_offset, num_layers.max(1));
        let profile_path = if expert_profile_enabled() {
            default_expert_profile_path(model_fingerprint)
        } else {
            None
        };

        let demand_io_active = Arc::new(AtomicU32::new(0));
        let layer_miss_gate = Arc::new(LayerMissGate::new());
        let post_layer_prefetch = Arc::new(AtomicBool::new(post_layer_prefetch_enabled()));
        let mut warm_started_slots = 0usize;
        let mut bg_warm: Option<BackgroundWarmStart> = None;
        let warm_source: Option<(Vec<f32>, String)> = if let Some(ref ppath) = profile_path {
            if let Some(prof) =
                ExpertFreqProfile::load_from_path(ppath, num_layers.max(1), model_fingerprint)
            {
                let label = ppath
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("profile")
                    .to_string();
                Some((prof.slow_ema, label))
            } else {
                default_pups_cold_start_slow_ema(num_layers.max(1))
                    .map(|slow| (slow, "built-in 640B cold-start prior".to_string()))
            }
        } else {
            None
        };

        if let Some((warm_slow_ema, warm_label)) = warm_source {
            let t0 = Instant::now();
            let (mut sync_core, bg_tail) = policy.seed_from_profile_split(&warm_slow_ema);
            let mut sync_ok = true;
            if !sync_core.is_empty() {
                // Sort by `(layer, expert)` so NVMe sequential locality is maximized across QD=4 workers.
                sync_core.sort_unstable_by_key(|&(l, e, _)| (l, e));
                let base_addr = slab_backing.base_ptr() as usize;
                let warm_res: Result<()> = io_pool.install(|| {
                    sync_core
                        .par_iter()
                        .try_for_each(|&(layer, expert, p_slot)| -> Result<()> {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + (p_slot as usize) * EXPERT_STRIDE_BYTES)
                                        as *mut u8,
                                    EXPERT_STRIDE_BYTES,
                                )
                            };
                            pread_expert_run(fd, experts_base_offset, layer, expert, 1, dst)
                        })
                });
                if warm_res.is_ok() {
                    warm_started_slots = sync_core.len();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[pewter] Warm-started SLRU core: {}/{} slots (+{} async bg) from {} in {:.1} ms",
                        warm_started_slots,
                        policy.persist_cap,
                        bg_tail.len(),
                        warm_label,
                        ms
                    );
                } else {
                    // Roll back policy cleanly if disk read failed for any reason.
                    policy = PartitionPolicy::new(num_layers, max_slots);
                    sync_ok = false;
                }
            }
            if sync_ok && !bg_tail.is_empty() {
                bg_warm = Some(BackgroundWarmStart::spawn(
                    fd,
                    experts_base_offset,
                    Arc::clone(&slab_backing),
                    Arc::clone(&io_pool),
                    Arc::clone(&demand_io_active),
                    bg_tail,
                ));
            }
        }

        let coact_prefetches = Arc::new(AtomicU64::new(0));
        let eff_layers = num_layers.max(1);
        let prefetch = Some(PrefetchEngine::start(
            fd,
            experts_base_offset,
            eff_layers,
            Arc::clone(&slab_backing),
            bank_bases,
            Arc::clone(&io_pool),
            Arc::clone(&demand_io_active),
            Arc::clone(&layer_miss_gate),
            Arc::clone(&post_layer_prefetch),
            Arc::clone(&coact_prefetches),
        ));

        Ok(Self {
            fd,
            experts_base_offset,
            num_layers: eff_layers,
            slab_buf,
            slab_backing,
            max_slots,
            base_budget_bytes: slab_bytes,
            loaned_budget_bytes: 0,
            loan_absorbed_active: false,
            bank_bases,
            policy,
            predictor: TransitionPredictor::new(eff_layers),
            coact: CoActivationTable::new(eff_layers),
            coact_enabled: expert_coact_enabled(),
            prefill_seed_enabled: prefill_seed_slots_enabled(),
            router_gap_bias: RouterGapBiasAuto::from_env(eff_layers),
            prompt_loads: vec![[0u32; 256]; eff_layers],
            last_layer: None,
            last_top1: None,
            last_active_experts: [0u16; 64],
            last_active_len: 0,
            has_router_lookahead: AtomicBool::new(false),
            io_pool,
            demand_io_pool,
            demand_io_active,
            layer_miss_gate,
            post_layer_prefetch,
            prefetch,
            bg_warm,
            absorb_bypass_enabled: absorb_bypass_env_enabled(),
            prefill_stream_active: false,
            inflight_prefill: None,
            model_fingerprint,
            profile_path,
            warm_started_slots,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            coact_updates: AtomicU64::new(0),
            coact_prefetches,
            coact_hits: AtomicU64::new(0),
        })
    }

    pub fn slab_buf(&self) -> &MtlBuffer {
        &self.slab_buf
    }

    pub fn capacity_bytes(&self) -> usize {
        self.max_slots * EXPERT_STRIDE_BYTES
    }

    /// Base SLRU slab budget in bytes configured at open time (excluding temporary freed-KV loans).
    #[inline]
    pub fn base_budget_bytes(&self) -> usize {
        self.base_budget_bytes
    }

    /// Currently active temporary freed-KV/workspace slab loan ceiling in bytes (`<= 75%` of freed).
    #[inline]
    pub fn loaned_budget_bytes(&self) -> usize {
        self.loaned_budget_bytes
    }

    /// Effective SLRU slab budget ceiling (`base_budget_bytes() + loaned_budget_bytes()`).
    #[inline]
    pub fn effective_budget_bytes(&self) -> usize {
        self.base_budget_bytes
            .saturating_add(self.loaned_budget_bytes)
    }

    /// Whole expert slots covered by the active temporary freed-KV/workspace slab loan ceiling.
    #[inline]
    pub fn loaned_slot_ceiling(&self) -> usize {
        self.loaned_budget_bytes / EXPERT_STRIDE_BYTES
    }

    /// Temporarily loan up to `75%` of `freed_bytes` (e.g., freed KV cache or ephemeral prefill
    /// workspace) into the SLRU slab budget ceiling (`RustingStrata` `0152807`), quantized down to
    /// whole `EXPERT_STRIDE_BYTES` expert slots. When bypass absorption is enabled and prefill
    /// streaming is inactive, opportunistically absorbs idle bypass slots up to the loaned slot
    /// count while retaining `DECODE_T1_TRANSIENT_RESERVE` slots per bank for prefetching.
    ///
    /// Returns the exact newly loaned byte ceiling (`<= freed_bytes * 3 / 4`, multiple of
    /// `EXPERT_STRIDE_BYTES`). Call [`Self::restore_base_budget`] when the loaned memory is needed back.
    pub fn loan_freed_bytes(&mut self, freed_bytes: usize) -> usize {
        let ceiling_bytes = ((freed_bytes as u128)
            .saturating_mul(SLAB_LOAN_FRACTION_NUM as u128)
            / (SLAB_LOAN_FRACTION_DEN as u128)) as usize;
        let loan_slots = ceiling_bytes / EXPERT_STRIDE_BYTES;
        let loan_bytes = loan_slots.saturating_mul(EXPERT_STRIDE_BYTES);
        if loan_bytes == 0 {
            return 0;
        }
        self.loaned_budget_bytes = self.loaned_budget_bytes.saturating_add(loan_bytes);

        if self.absorb_bypass_enabled && !self.prefill_stream_active {
            let total_loan_slots = self.loaned_budget_bytes / EXPERT_STRIDE_BYTES;
            let max_absorbable_per_bank =
                TRANSIENT_BANK_SLOTS.saturating_sub(DECODE_T1_TRANSIENT_RESERVE);
            let want_per_bank = total_loan_slots.div_ceil(2).min(max_absorbable_per_bank);
            let reserve = TRANSIENT_BANK_SLOTS.saturating_sub(want_per_bank);
            if self.enter_decode_mode_with_reserve(reserve) > 0 {
                self.loan_absorbed_active = true;
            }
        }
        loan_bytes
    }

    /// Revoke all temporary freed-KV/workspace slab loans (`RustingStrata` `0152807`), restoring
    /// the effective budget back to [`Self::base_budget_bytes`] and reclaiming any loan-absorbed
    /// tail bypass slots back to the transient pool.
    pub fn restore_base_budget(&mut self) {
        self.loaned_budget_bytes = 0;
        if self.loan_absorbed_active {
            self.loan_absorbed_active = false;
            self.enter_prefill_mode();
        }
    }

    /// Returns `true` when post-layer-L `L+1` prefetch gating (`PEWTER_POST_LAYER_PREFETCH`) is ON.
    #[inline]
    pub fn post_layer_prefetch_enabled(&self) -> bool {
        self.post_layer_prefetch.load(Ordering::Acquire)
    }

    /// Enable or disable post-layer-L `L+1` prefetch gating at runtime (for paired A/B testing).
    pub fn set_post_layer_prefetch_enabled(&self, enabled: bool) {
        self.post_layer_prefetch.store(enabled, Ordering::Release);
        self.layer_miss_gate.notify_all();
    }

    /// Number of times speculative `L+1` background prefetch waited for Layer `L`'s mandatory miss
    /// reads to drain before starting NVMe reads (`PEWTER_POST_LAYER_PREFETCH`).
    #[inline]
    pub fn post_layer_prefetch_waits(&self) -> u64 {
        self.layer_miss_gate.waits()
    }

    /// Returns `true` if dynamic decode-time absorption of prefill bypass slots is enabled
    /// (controlled by `PEWTER_ABSORB_BYPASS`, default `1`).
    #[inline]
    pub fn absorb_bypass_enabled(&self) -> bool {
        self.absorb_bypass_enabled
    }

    /// Enable or disable dynamic decode-time bypass absorption at runtime (useful for A/B tests).
    /// Disabling immediately reclaims any currently absorbed tail slots back to the bypass pool.
    pub fn set_absorb_bypass_enabled(&mut self, enabled: bool) {
        self.absorb_bypass_enabled = enabled;
        if !enabled {
            self.enter_prefill_mode();
        }
    }

    /// Base persistent SLRU slot count (`max_slots - 96`, excluding absorbed bypass slots).
    #[inline]
    pub fn base_persistent_capacity(&self) -> usize {
        self.policy.base_persist_cap
    }

    /// Current active persistent SLRU slot count (`base_persistent_capacity() + absorbed_bypass_slots()`).
    #[inline]
    pub fn persistent_capacity(&self) -> usize {
        self.policy.persist_cap
    }

    /// Number of bypass bank slots currently absorbed into persistent SLRU (`0..=96`).
    #[inline]
    pub fn absorbed_bypass_slots(&self) -> usize {
        self.policy.absorbed_count()
    }

    /// Returns `true` when at least one prefill bypass slot is currently absorbed into persistent SLRU.
    #[inline]
    pub fn is_decode_bypass_absorbed(&self) -> bool {
        self.policy.absorbed_count() > 0
    }

    /// Dynamically absorb available non-pinned, non-loading prefill bypass slots into persistent
    /// SLRU capacity (`0` extra Metal RAM, up to `+96` slots = `~83.25 MiB`).
    ///
    /// Gated by `PEWTER_ABSORB_BYPASS` (default `1`, `0` disables). Returns the total number of
    /// bypass slots currently absorbed into persistent SLRU.
    pub fn enter_decode_mode(&mut self) -> usize {
        self.enter_decode_mode_with_reserve(0)
    }

    /// Dynamically adjust decode-time bypass absorption while retaining `reserve_per_bank`
    /// (`0..=48`) active transient/prefetch slots at the head of each parity bank and absorbing
    /// the tail `[reserve_per_bank..48)` into persistent SLRU (`0` extra Metal RAM).
    ///
    /// - Never touches `Loading` (in-flight prefetch) or `Pinned` (active GPU) slots.
    /// - Reclaims only absorbed slots `< reserve_per_bank` if shrinking absorption, keeping all
    ///   higher absorbed slots warm and resident in persistent SLRU.
    /// - Returns the total number of bypass slots currently absorbed.
    pub fn enter_decode_mode_with_reserve(&mut self, reserve_per_bank: usize) -> usize {
        if !self.absorb_bypass_enabled {
            return 0;
        }
        if self.prefill_stream_active {
            self.end_prefill_stream();
        }
        let reserve = reserve_per_bank.min(TRANSIENT_BANK_SLOTS);
        let Some(ref pf) = self.prefetch else {
            return 0;
        };

        // 1. If moving to a larger transient reserve, cleanly reclaim ONLY absorbed slots in
        //    `0..reserve` back to the bypass bank while leaving `reserve..48` warm in SLRU!
        if reserve > 0 && self.policy.absorbed_count() > 0 {
            let mut to_reclaim_meta: Vec<(usize, usize, u32)> = Vec::new();
            for bank_idx in 0..2 {
                let bank = &pf.shared.banks[bank_idx];
                let slots = bank.slots.lock().unwrap();
                for (s, &st) in slots.iter().enumerate().take(reserve) {
                    if st == BankSlotState::Absorbed {
                        to_reclaim_meta.push((bank_idx, s, (self.bank_bases[bank_idx] + s) as u32));
                    }
                }
            }
            if !to_reclaim_meta.is_empty() {
                let phys_reclaim: Vec<u32> = to_reclaim_meta.iter().map(|&(_, _, p)| p).collect();
                self.policy.reclaim_slots(&phys_reclaim);
                for (bank_idx, bank) in pf.shared.banks.iter().enumerate() {
                    let mut slots = bank.slots.lock().unwrap();
                    let mut released = false;
                    for &(b_idx, s, _) in &to_reclaim_meta {
                        if b_idx == bank_idx && slots[s] == BankSlotState::Absorbed {
                            slots[s] = BankSlotState::Empty;
                            bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                            released = true;
                        }
                    }
                    if released {
                        bank.cv.notify_all();
                    }
                }
            }
        }

        // 2. Absorb free (`Empty` or unclaimed `Ready`) tail slots in `reserve..48` into SLRU.
        //    Transition `BankSlotState` -> `Absorbed` BEFORE registering in `PartitionPolicy` so
        //    background prefetch workers can never race on a newly absorbed slot.
        let mut newly_absorbed: Vec<u32> = Vec::new();
        for bank_idx in 0..2 {
            let bank = &pf.shared.banks[bank_idx];
            let mut slots = bank.slots.lock().unwrap();
            for (s, st) in slots.iter_mut().enumerate().skip(reserve) {
                match *st {
                    BankSlotState::Empty | BankSlotState::Ready(_) => {
                        *st = BankSlotState::Absorbed;
                        bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                        newly_absorbed.push((self.bank_bases[bank_idx] + s) as u32);
                    }
                    BankSlotState::Loading(_)
                    | BankSlotState::Pinned(_)
                    | BankSlotState::Absorbed => {}
                }
            }
        }
        if !newly_absorbed.is_empty() {
            self.policy.absorb_slots(&newly_absorbed);
        }

        self.policy.absorbed_count()
    }

    /// Batch-size-aware wrapper over [`Self::enter_decode_mode_with_reserve`] /
    /// [`Self::enter_prefill_mode`]:
    /// - `batch_tokens == 1`: retains 8 transient slots/bank, absorbs up to `+80` SLRU slots.
    /// - `2..=4`: retains 16 transient slots/bank, absorbs up to `+64` SLRU slots.
    /// - `5..=8`: retains 24 transient slots/bank, absorbs up to `+48` SLRU slots.
    /// - `0` or `> 8` (large-`T` prefill): reclaims all absorbed tail slots back to bypass pool.
    pub fn enter_decode_mode_for_batch(&mut self, batch_tokens: usize) -> usize {
        if batch_tokens == 0 || batch_tokens > 8 {
            self.enter_prefill_mode();
            0
        } else if batch_tokens == 1 {
            self.enter_decode_mode_with_reserve(DECODE_T1_TRANSIENT_RESERVE)
        } else if batch_tokens <= 4 {
            self.enter_decode_mode_with_reserve(DECODE_T4_TRANSIENT_RESERVE)
        } else {
            self.enter_decode_mode_with_reserve(DECODE_T8_TRANSIENT_RESERVE)
        }
    }

    /// Cleanly evict and reclaim all dynamically absorbed tail slots back into the ping-pong
    /// bypass pool when large-`T` prefill arrives (`T > 8`).
    ///
    /// Never touches `Loading` or `Pinned` bank slots, leaves all base persistent slots
    /// `[0..base_persist_cap)` and warm-start EMA profiles 100% intact, and returns the number
    /// of slots reclaimed back to the bypass pool.
    pub fn enter_prefill_mode(&mut self) -> usize {
        let Some(ref pf) = self.prefetch else {
            return 0;
        };
        let mut to_reclaim_meta: Vec<(usize, usize, u32)> = Vec::new();
        for bank_idx in 0..2 {
            let bank = &pf.shared.banks[bank_idx];
            let slots = bank.slots.lock().unwrap();
            for (s, &st) in slots.iter().enumerate() {
                if st == BankSlotState::Absorbed {
                    to_reclaim_meta.push((bank_idx, s, (self.bank_bases[bank_idx] + s) as u32));
                }
            }
        }
        if to_reclaim_meta.is_empty() {
            return 0;
        }
        // 1. Disown & evict ONLY those tail slots from `PartitionPolicy` first so no lookup can
        //    resolve them while they transition back to `Empty` in the bypass bank.
        let phys_reclaim: Vec<u32> = to_reclaim_meta.iter().map(|&(_, _, p)| p).collect();
        let reclaimed = self.policy.reclaim_slots(&phys_reclaim);

        // 2. Return those exact slots to `BankSlotState::Empty` (leaving `Loading`/`Pinned` untouched).
        for (bank_idx, bank) in pf.shared.banks.iter().enumerate() {
            let mut slots = bank.slots.lock().unwrap();
            let mut released = false;
            for &(b_idx, s, _) in &to_reclaim_meta {
                if b_idx == bank_idx && slots[s] == BankSlotState::Absorbed {
                    slots[s] = BankSlotState::Empty;
                    bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                    released = true;
                }
            }
            if released {
                bank.cv.notify_all();
            }
        }
        reclaimed
    }

    /// Submit a zero-stall all-`T` router-guided lookahead prefetch for `next_layer`:
    /// scores up to `t_len.min(8)` token rows against `W_router[next_layer]` on 4 worker threads,
    /// ranks uncached experts by `(token_hit_count, coact_score, max_logit)` (blended with the
    /// online `CoActivationTable` when `PUPS_EXPERT_COACT=1`, plus opportunistic race-free `L+2`
    /// chained prediction), and prefetches up to `prefetch_max` experts with `QD=4` directly into
    /// `transient_bank[next_layer & 1]` inside `slab_buf`.
    pub fn trigger_router_lookahead_batch(
        &self,
        next_layer: u16,
        x_mixed_bf16: &[u16],
        t_len: usize,
        shared_buf: &MtlBuffer,
        next_router_byte_off: usize,
    ) {
        if (next_layer as usize) >= self.num_layers {
            return;
        }
        let max_rows_in_slice = x_mixed_bf16.len() / ROUTER_HIDDEN_DIM;
        let rows = t_len.clamp(1, LOOKAHEAD_MAX_T).min(max_rows_in_slice);
        if rows == 0 {
            return;
        }
        self.has_router_lookahead.store(true, Ordering::Relaxed);
        let Some(ref pf) = self.prefetch else {
            return;
        };
        let cached_mask = self.policy.cached_mask(next_layer);

        let mut coact_cands = [(0u16, 0u32); PREFETCH_MAX_EXPERTS];
        let mut coact_count = 0usize;
        let mut l2_cands = [(0u16, 0u32); COACT_EXTRA_PREFETCH_CAP];
        let mut l2_count = 0usize;

        if self.coact_enabled
            && next_layer > 0
            && self.last_layer == Some(next_layer - 1)
            && self.last_active_len > 0
        {
            let cur_layer = (next_layer - 1) as usize;
            let active = &self.last_active_experts[..self.last_active_len];

            let mut raw = [(0u16, 0u32); PREFETCH_MAX_EXPERTS];
            let n_raw = self.coact.predict_next_layer(cur_layer, active, &mut raw);
            for &(e, sc) in &raw[..n_raw] {
                let eu = e as usize;
                if eu < 256
                    && sc >= COACT_BUMP as u32
                    && (cached_mask[eu >> 6] & (1u64 << (eu & 63))) == 0
                {
                    coact_cands[coact_count] = (e, sc);
                    coact_count += 1;
                }
            }
            let _ = (&mut l2_cands, &mut l2_count);
        }

        pf.submit_router_lookahead_batch(
            next_layer,
            &x_mixed_bf16[..rows * ROUTER_HIDDEN_DIM],
            rows,
            shared_buf.clone(),
            next_router_byte_off,
            cached_mask,
            coact_cands,
            coact_count,
            l2_cands,
            l2_count,
        );
    }

    /// Single-token compatibility wrapper over [`Self::trigger_router_lookahead_batch`].
    pub fn trigger_router_lookahead(
        &self,
        next_layer: u16,
        x_mixed_bf16: &[u16],
        shared_buf: &MtlBuffer,
        next_router_byte_off: usize,
    ) {
        self.trigger_router_lookahead_batch(
            next_layer,
            x_mixed_bf16,
            1,
            shared_buf,
            next_router_byte_off,
        );
    }

    /// Predict up to 4 uncached expert IDs for `layer + 1` given `active_experts` resolved at `layer`.
    pub fn predict_next_experts(&self, layer: u16, active_experts: &[u16]) -> ([u16; 4], usize) {
        self.predictor
            .predict(layer, active_experts, |nl, e| self.policy.is_cached(nl, e))
    }

    /// Query the online `CoActivationTable` for `layer -> layer + 1` predictions (zero matmul).
    pub fn predict_next_layer_coact(
        &self,
        layer: usize,
        active_experts: &[u16],
        out: &mut [(u16, u32)],
    ) -> usize {
        self.coact.predict_next_layer(layer, active_experts, out)
    }

    /// Query chained `layer -> layer + 1 -> layer + 2` predictions from `CoActivationTable` (zero matmul).
    pub fn predict_chained_l2_coact(
        &self,
        layer: usize,
        active_experts: &[u16],
        out: &mut [(u16, u32)],
    ) -> usize {
        self.coact.predict_chained_l2(layer, active_experts, out)
    }

    /// Submit a zero-matmul co-activation prefetch for `layer + 1` using `active_experts` at `layer`
    /// (useful when router lookahead is skipped). Returns the number of uncached experts queued.
    pub fn trigger_coact_prefetch(&self, layer: u16, active_experts: &[u16]) -> usize {
        if !self.coact_enabled || ((layer as usize) + 1) >= self.num_layers {
            return 0;
        }
        let Some(ref pf) = self.prefetch else {
            return 0;
        };
        let next_layer = layer + 1;
        let cached_mask = self.policy.cached_mask(next_layer);
        let cap = effective_prefetch_max().min(PREFETCH_MAX_EXPERTS);
        let mut raw = [(0u16, 0u32); PREFETCH_MAX_EXPERTS];
        let n_raw = self
            .coact
            .predict_next_layer(layer as usize, active_experts, &mut raw);
        let mut filtered = [0u16; PREFETCH_MAX_EXPERTS];
        let mut count = 0usize;
        for &(e, sc) in &raw[..n_raw] {
            if count >= cap {
                break;
            }
            let eu = e as usize;
            if eu < 256
                && sc >= COACT_BUMP as u32
                && (cached_mask[eu >> 6] & (1u64 << (eu & 63))) == 0
            {
                filtered[count] = e;
                count += 1;
            }
        }
        if count > 0 {
            pf.submit_list(next_layer, &filtered[..count], true);
        }
        count
    }

    /// Submit a speculative background prefetch for up to 4 predicted `next_layer` experts.
    pub fn trigger_prefetch(&self, next_layer: u16, experts: [u16; 4], count: usize) {
        if let Some(ref pf) = self.prefetch {
            pf.submit(next_layer, experts, count);
        }
    }

    /// Zero-I/O `PACER/H-OPT` eviction-hint protection (`zach0028/oxil` `1e6be1d469`):
    /// shields `eids` at `layer` from eviction for `horizon_steps` future decode steps
    /// without issuing any extra SSD reads. Returns the number of currently-resident experts
    /// at `layer` shielded by this call.
    pub fn hint_future_experts(&mut self, layer: u16, eids: &[u16], horizon_steps: u64) -> usize {
        self.policy.hint_future_experts(layer, eids, horizon_steps)
    }

    /// Whether end-of-prefill SLRU expert seeding (`PUPS_PREFILL_SEED_SLOTS`) is enabled.
    #[inline]
    pub fn prefill_seed_enabled(&self) -> bool {
        self.prefill_seed_enabled
    }

    /// Enable or disable end-of-prefill SLRU expert seeding at runtime (for A/B testing).
    #[inline]
    pub fn set_prefill_seed_enabled(&mut self, enabled: bool) {
        self.prefill_seed_enabled = enabled;
    }

    /// Seed each layer's top-`slots[layer]` hottest prompt experts from `hist` into persistent
    /// SLRU slots (`>= 512` surviving slots first, tie-breaking by persisted `slow_ema` rank)
    /// when `hist.prefill_tokens() >= min_prefill_tokens` (`oy-ai/konyok` `e9b00b72`, gated by
    /// `PUPS_PREFILL_SEED_SLOTS`, default `true` ON).
    ///
    /// Returns the total number of prompt experts seeded/locked into persistent SLRU slots
    /// (`0` if disabled or below `min_prefill_tokens`).
    pub fn seed_from_prefill_histogram(
        &mut self,
        hist: &PrefillRoutingHistogram,
        min_prefill_tokens: usize,
    ) -> usize {
        if !self.prefill_seed_enabled || hist.prefill_tokens() < min_prefill_tokens {
            return 0;
        }
        if self.prefill_stream_active {
            self.end_prefill_stream();
        }
        self.finish_bg_warm_start();

        let (mut to_load, already_resident_locked) = self.policy.plan_prefill_seed(hist);
        if to_load.is_empty() {
            return already_resident_locked;
        }
        to_load.sort_unstable_by_key(|&(l, e, _)| (l, e));

        let _demand_guard = DemandIoGuard::enter(&self.demand_io_active);
        let fd = self.fd;
        let experts_base = self.experts_base_offset;
        let base_addr = self.slab_backing.base_ptr() as usize;
        let failed: Mutex<Vec<(u16, u16, u32)>> = Mutex::new(Vec::new());

        self.io_pool.install(|| {
            to_load.par_iter().for_each(|&(layer, expert, p_slot)| {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base_addr + (p_slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                        EXPERT_STRIDE_BYTES,
                    )
                };
                if pread_expert_run(fd, experts_base, layer, expert, 1, dst).is_err()
                    && let Ok(mut guard) = failed.lock()
                {
                    guard.push((layer, expert, p_slot));
                }
            });
        });

        let failed_list = failed.into_inner().unwrap_or_default();
        if !failed_list.is_empty() {
            for &(layer, expert, p_slot) in &failed_list {
                let l = layer as usize;
                let eu = expert as usize;
                if l < self.policy.num_layers && eu < 256 && self.policy.layer_exp_to_slot[l][eu] == p_slot {
                    self.policy.layer_exp_to_slot[l][eu] = UNMAPPED_SLOT;
                    self.policy.layer_cached_mask[l][eu >> 6] &= !(1u64 << (eu & 63));
                    let (owner_l, local_idx) = self.policy.slot_owner[p_slot as usize];
                    if owner_l as usize == l && (local_idx as usize) < self.policy.layer_slots[l].len() {
                        let ent = &mut self.policy.layer_slots[l][local_idx as usize];
                        ent.expert = u16::MAX;
                        ent.last_epoch = 0;
                        ent.zone = SlotZone::Stage;
                        ent.resident_hits = 0;
                    }
                }
            }
        }

        let loaded_ok = to_load.len().saturating_sub(failed_list.len());
        already_resident_locked.saturating_add(loaded_ok)
    }

    /// Borrow the opt-in per-layer [`RouterGapBiasAuto`] controller (`PUPS_EXPERT_CACHE_BIAS`).
    #[inline]
    pub fn router_gap_bias(&self) -> &RouterGapBiasAuto {
        &self.router_gap_bias
    }

    /// Mutably borrow the opt-in per-layer [`RouterGapBiasAuto`] controller (`PUPS_EXPERT_CACHE_BIAS`).
    #[inline]
    pub fn router_gap_bias_mut(&mut self) -> &mut RouterGapBiasAuto {
        &mut self.router_gap_bias
    }

    /// Return the resident-expert logit bias for `layer` (`0.0` when `PUPS_EXPERT_CACHE_BIAS=0`).
    #[inline]
    pub fn resident_logit_bias_for_layer(&mut self, layer: usize) -> f32 {
        self.router_gap_bias.layer_bias(layer)
    }

    /// Return the 256-bit persistent residency mask for `layer`.
    #[inline]
    pub fn cached_mask_for_layer(&self, layer: u16) -> [u64; 4] {
        self.policy.cached_mask(layer)
    }

    /// Accumulate per-layer expert activation frequencies for medium prompts (`9 <= t_len < 64`)
    /// from `(tile_e, tile_cnt)` tile descriptors produced by `pup_moe_prefill_counting_sort_tiles`.
    pub fn record_prompt_loads(&mut self, layer: u16, tile_e: &[u16], tile_cnt: &[u16]) {
        let l = layer as usize;
        if l >= self.prompt_loads.len() {
            return;
        }
        let loads = &mut self.prompt_loads[l];
        for (&e, &cnt) in tile_e.iter().zip(tile_cnt.iter()) {
            let eu = e as usize;
            if eu < 256 && cnt > 0 {
                loads[eu] = loads[eu].saturating_add(cnt as u32);
            }
        }
    }

    /// Inspect accumulated medium-prompt activation counts (`[256]`) for `layer`.
    #[inline]
    pub fn prompt_loads_for_layer(&self, layer: u16) -> Option<&[u32; 256]> {
        self.prompt_loads.get(layer as usize)
    }

    /// Reset per-layer medium-prompt activation frequency counters (`[num_layers][256]`).
    pub fn reset_prompt_loads(&mut self) {
        for row in &mut self.prompt_loads {
            row.fill(0);
        }
    }

    /// Frequency-ordered next-layer (`cur_layer + 1`) expert prefetch for medium prompts
    /// (`9 <= t_len < 64`, `incoai/splash` `359368b898`), respecting `HighPrioIoGuard` / `HUSH`:
    /// - Shields top resident next-layer experts via zero-I/O `hint_future_experts`.
    /// - Orders uncached next-layer experts by `(prompt_loads[L+1], coact_score, ema_score)`
    ///   and submits them to the HUSH-yielding background `PrefetchEngine`.
    /// - Returns the number of uncached next-layer experts queued for background prefetch.
    pub fn trigger_medium_prompt_prefetch(
        &mut self,
        cur_layer: u16,
        cur_layer_active: &[u16],
    ) -> usize {
        let next_l = (cur_layer as usize) + 1;
        if next_l >= self.num_layers {
            return 0;
        }
        let next_layer = next_l as u16;
        let cached_mask = self.policy.cached_mask(next_layer);

        let mut coact_scores = [0u32; 256];
        if self.coact_enabled && !cur_layer_active.is_empty() {
            let mut raw = [(0u16, 0u32); PREFETCH_MAX_EXPERTS];
            let n_raw = self
                .coact
                .predict_next_layer(cur_layer as usize, cur_layer_active, &mut raw);
            for &(e, sc) in &raw[..n_raw] {
                if (e as usize) < 256 && sc >= COACT_BUMP as u32 {
                    coact_scores[e as usize] = sc;
                }
            }
        }

        let mut ema_scores = [0.0f32; 256];
        for (e, slot) in ema_scores.iter_mut().enumerate() {
            *slot = self.policy.score_of(next_layer, e as u16);
        }

        // Shield top already-resident high-frequency experts for `next_layer` (zero SSD I/O).
        let loads_next = self.prompt_loads[next_l];
        let mut resident_hot = [0u16; 16];
        let mut n_res_hot = 0usize;
        let mut res_ranked: Vec<(u32, u16)> = Vec::new();
        for (e, &cnt) in loads_next.iter().enumerate() {
            if cnt > 0 && (cached_mask[e >> 6] & (1u64 << (e & 63))) != 0 {
                res_ranked.push((cnt, e as u16));
            }
        }
        if !res_ranked.is_empty() {
            res_ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, e) in res_ranked.iter().take(resident_hot.len()) {
                resident_hot[n_res_hot] = e;
                n_res_hot += 1;
            }
            self.policy.hint_future_experts(
                next_layer,
                &resident_hot[..n_res_hot],
                PACER_DEFAULT_HORIZON_STEPS,
            );
        }

        // Respect `HighPrioIoGuard` / `HUSH`: background `PrefetchEngine` yields immediately
        // whenever `is_high_prio_nvme_active()` or `demand_io_active > 0`; if high-prio NVMe I/O
        // is already in flight right now, avoid waking prefetch workers unnecessarily.
        if is_high_prio_nvme_active() {
            NVME_HIGH_PRIO_PREEMPT_COUNT.fetch_add(1, Ordering::Relaxed);
            return 0;
        }

        let cap = effective_prefetch_max().min(PREFETCH_MAX_EXPERTS);
        let ordered = rank_medium_prompt_prefetch_order(
            &loads_next,
            &cached_mask,
            &coact_scores,
            &ema_scores,
            cap,
        );
        if ordered.is_empty() {
            return 0;
        }
        if let Some(ref pf) = self.prefetch {
            pf.submit_list(next_layer, &ordered, false);
        }
        ordered.len()
    }

    /// Ensure every expert in `unique_experts` for `layer` is resident in `slab_buf`
    /// without kicking off a redundant `TransitionPredictor` prefetch (use when the caller
    /// immediately invokes [`Self::trigger_router_lookahead_batch`] for `layer + 1`).
    pub fn ensure_experts_no_auto_prefetch(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> Result<()> {
        self.ensure_experts_inner(layer, unique_experts, slot_map, false)
    }

    /// Ensure every expert in `unique_experts` for `layer` is resident in `slab_buf`:
    /// - Persistent hits resolve in `O(1)` (`layer_exp_to_slot`).
    /// - Misses are gated by per-layer exact W-TinyLFU (`f_new > f_victim`) into persistent slots
    ///   or bypassed into the 48-slot ping-pong `transient_bank[layer & 1]`.
    /// - Bypassed experts already prefetched into `transient_bank[layer & 1]` require ZERO `memcpy`
    ///   and ZERO `pread`; in-flight `LOADING` experts are awaited without duplicate `pread`s.
    /// - Remaining cold misses are sorted by expert ID, assigned contiguous transient slots, and
    ///   loaded via coalesced `F_NOCACHE` `pread` runs.
    pub fn ensure_experts(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> Result<()> {
        let run_transition_fallback = !self.has_router_lookahead.load(Ordering::Relaxed);
        self.ensure_experts_inner(layer, unique_experts, slot_map, run_transition_fallback)
    }

    /// Alias for [`Self::ensure_experts`].
    pub fn ensure_resident(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> Result<()> {
        self.ensure_experts(layer, unique_experts, slot_map)
    }

    /// Join any in-flight non-blocking `< 512` background warm-start and commit its loaded slots
    /// into `self.policy` so subsequent `ensure_experts` calls see 100% consistent metadata with
    /// zero data races.
    fn finish_bg_warm_start(&mut self) {
        if let Some(bg) = self.bg_warm.take() {
            let loaded = bg.finish();
            let committed = self.policy.commit_warm_slots(&loaded);
            self.warm_started_slots += committed;
        }
    }

    /// Preempt and join any in-flight `< 512` background warm-start (used before prefill streaming
    /// overwrites `[0..512)` or before `Drop` closes `self.fd`).
    fn cancel_bg_warm_start(&mut self) {
        if let Some(bg) = self.bg_warm.take() {
            bg.cancel_and_join();
        }
    }

    /// Returns `true` while the non-blocking `< 512` background warm-start thread is still running.
    pub fn is_bg_warm_start_pending(&self) -> bool {
        self.bg_warm
            .as_ref()
            .is_some_and(|bg| !bg.done.load(Ordering::Acquire))
    }

    /// Phase 1 of Split-Pass Resident/Miss MoE overlap:
    /// - Runs metadata planning (Steps 1–4c): cancels unstarted prefetch, updates transition
    ///   predictor, resolves per-layer W-TinyLFU hits/admissions/bypasses, matches `Ready` &
    ///   `Loading` prefetched slots, synchronously promotes `Ready` admitted hits into persistent
    ///   slots, and reserves strictly disjoint destination slots for all cold/in-flight misses.
    /// - Populates `slot_map_hit` with valid physical slots for experts ALREADY resident in
    ///   `slab_buf` (`plan.hits` + `Ready` prefetch hits) and `UNMAPPED_SLOT` (`0xFFFFFFFF`) for
    ///   every cold/in-flight miss.
    /// - Populates `ColdMissPlan.slot_map_miss` with the exact complementary mapping so Pass 1
    ///   GPU reads (`slot_map_hit`) and Phase 2 CPU `pread`s (`load_split_misses`) touch strictly
    ///   disjoint byte ranges of `slab_buf`.
    pub fn plan_split_experts(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map_hit: &mut [u32; 256],
    ) -> Result<ColdMissPlan> {
        if self.prefill_stream_active {
            self.end_prefill_stream();
        }
        // Large-T prefill (`T > 8` -> `> 64` unique experts) automatically reclaims absorbed tail
        // bypass slots back into the ping-pong bypass pool before planning.
        if unique_experts.len() > 64 && self.absorbed_bypass_slots() > 0 {
            self.enter_prefill_mode();
        }
        // Join & commit any background `< 512` warm-start before touching persistent slots.
        self.finish_bg_warm_start();

        // 1. Preempt any unstarted prefetch reads so workers stop claiming new slots in `bank`,
        //    and drain any zero-I/O `PACER/H-OPT` router-lookahead hints recorded for `layer`.
        if let Some(ref pf) = self.prefetch {
            pf.cancel_pending();
            let hint_mask = pf.take_router_hints(layer);
            if hint_mask.iter().any(|&w| w != 0) {
                let mut hinted = [0u16; 64];
                let mut n_hinted = 0usize;
                for (w, &bits_orig) in hint_mask.iter().enumerate() {
                    let mut bits = bits_orig;
                    while bits != 0 && n_hinted < hinted.len() {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        hinted[n_hinted] = ((w << 6) | tz) as u16;
                        n_hinted += 1;
                    }
                }
                if n_hinted > 0 {
                    self.policy.hint_future_experts(
                        layer,
                        &hinted[..n_hinted],
                        PACER_DEFAULT_HORIZON_STEPS,
                    );
                }
            }
        }

        // 2. Update online transition predictors for `prev_layer -> layer`, and apply zero-I/O
        //    `PACER/H-OPT` eviction-shield hints to predicted `layer + 1` co-activated experts.
        if let (Some(prev_l), Some(prev_e)) = (self.last_layer, self.last_top1)
            && layer == prev_l.saturating_add(1)
            && !unique_experts.is_empty()
        {
            self.predictor.observe(prev_l, prev_e, unique_experts);
            if self.coact_enabled
                && self.last_active_len > 0
                && self.last_active_len <= COACT_TOP_K
                && unique_experts.len() <= COACT_TOP_K
                && self.coact.observe(
                    prev_l as usize,
                    &self.last_active_experts[..self.last_active_len],
                    unique_experts,
                )
            {
                self.coact_updates.fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.coact_enabled
            && ((layer as usize) + 1) < self.num_layers
            && !unique_experts.is_empty()
            && unique_experts.len() <= COACT_TOP_K
        {
            let mut raw = [(0u16, 0u32); COACT_TOP_K];
            let n_raw = self
                .coact
                .predict_next_layer(layer as usize, unique_experts, &mut raw);
            if n_raw > 0 {
                let mut coact_hint_ids = [0u16; COACT_TOP_K];
                let mut n_h = 0usize;
                for &(e, sc) in &raw[..n_raw] {
                    if sc >= COACT_BUMP as u32 {
                        coact_hint_ids[n_h] = e;
                        n_h += 1;
                    }
                }
                if n_h > 0 {
                    self.policy.hint_future_experts(
                        layer + 1,
                        &coact_hint_ids[..n_h],
                        PACER_DEFAULT_HORIZON_STEPS,
                    );
                }
            }
        }

        // 3. Per-layer exact W-TinyLFU hit/admit/bypass planning.
        slot_map_hit.fill(UNMAPPED_SLOT);
        let mut slot_map_miss = [UNMAPPED_SLOT; 256];
        let plan = self.policy.plan_access(layer, unique_experts, slot_map_hit);
        self.hits.fetch_add(plan.hits, Ordering::Relaxed);
        self.misses.fetch_add(plan.misses, Ordering::Relaxed);

        let base_ptr = self.slab_buf.contents_ptr() as *mut u8;
        let bank_idx = (layer as usize) & 1;
        let bank_base = self.bank_bases[bank_idx];

        let mut to_load: Vec<(u16, u32)> = Vec::new();
        let mut inflight_queue: FifoTransferQueue<InflightTransfer> = FifoTransferQueue::new();

        if !plan.admitted_misses.is_empty() || !plan.bypassed_misses.is_empty() {
            let mut ready_promote_copies: Vec<(usize, u32)> = Vec::new();
            let mut cold_bypassed: Vec<u16> = Vec::new();
            let mut inflight_slot_mask = [false; TRANSIENT_BANK_SLOTS];

            // 4a. Match misses against `READY` / `LOADING` prefetched slots in `transient_bank[layer & 1]`.
            if let Some(ref pf) = self.prefetch {
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();

                // Reclaim stale slots from older layers; demote same-layer `Pinned` -> `Ready`.
                for (s, st) in slots.iter_mut().enumerate() {
                    match *st {
                        BankSlotState::Ready(k) | BankSlotState::Pinned(k)
                            if unpack_layer(k) != layer =>
                        {
                            *st = BankSlotState::Empty;
                            bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                        }
                        BankSlotState::Pinned(k) => {
                            *st = BankSlotState::Ready(k);
                        }
                        _ => {}
                    }
                }

                // Admitted misses (persistent destination `p_slot`):
                for &(e, p_slot) in &plan.admitted_misses {
                    let key = pack_key(layer, e);
                    if let Some(s) = slots.iter().position(|&st| st == BankSlotState::Ready(key)) {
                        // Promoted synchronously in Step 4b -> ready for Pass 1 (`slot_map_hit[e] == p_slot`).
                        slots[s] = BankSlotState::Pinned(key);
                        ready_promote_copies.push((s, p_slot));
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        if (bank.coact_mask.load(Ordering::Relaxed) & (1u64 << s)) != 0 {
                            self.coact_hits.fetch_add(1, Ordering::Relaxed);
                        }
                    } else if let Some(s) = slots
                        .iter()
                        .position(|&st| st == BankSlotState::Loading(key))
                    {
                        inflight_slot_mask[s] = true;
                        slot_map_hit[e as usize] = UNMAPPED_SLOT;
                        slot_map_miss[e as usize] = p_slot;
                        inflight_queue.push_back(InflightTransfer::Admitted {
                            expert: e,
                            bank_slot: s,
                            persist_slot: p_slot,
                        });
                    } else {
                        slot_map_hit[e as usize] = UNMAPPED_SLOT;
                        slot_map_miss[e as usize] = p_slot;
                        to_load.push((e, p_slot));
                    }
                }

                // Bypassed misses (point directly at transient slot: ZERO `memcpy` on prefetch hit!):
                for &e in &plan.bypassed_misses {
                    let key = pack_key(layer, e);
                    if let Some(s) = slots.iter().position(|&st| st == BankSlotState::Ready(key)) {
                        slots[s] = BankSlotState::Pinned(key);
                        slot_map_hit[e as usize] = (bank_base + s) as u32;
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        if (bank.coact_mask.load(Ordering::Relaxed) & (1u64 << s)) != 0 {
                            self.coact_hits.fetch_add(1, Ordering::Relaxed);
                        }
                    } else if let Some(s) = slots
                        .iter()
                        .position(|&st| st == BankSlotState::Loading(key))
                    {
                        inflight_slot_mask[s] = true;
                        slot_map_miss[e as usize] = (bank_base + s) as u32;
                        inflight_queue.push_back(InflightTransfer::Bypassed {
                            expert: e,
                            bank_slot: s,
                        });
                    } else {
                        cold_bypassed.push(e);
                    }
                }

                // Reclaim any remaining unneeded `Ready` slots in `bank` to maximize contiguous `Empty` runs.
                for (s, st) in slots.iter_mut().enumerate() {
                    if !inflight_slot_mask[s] && matches!(*st, BankSlotState::Ready(_)) {
                        *st = BankSlotState::Empty;
                        bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                    }
                }
            } else {
                for &(e, p_slot) in &plan.admitted_misses {
                    slot_map_hit[e as usize] = UNMAPPED_SLOT;
                    slot_map_miss[e as usize] = p_slot;
                    to_load.push((e, p_slot));
                }
                cold_bypassed.extend_from_slice(&plan.bypassed_misses);
            }

            // 4b. Promote `READY` admitted misses (`memcpy` transient -> persistent) and release
            //     their transient slots back to `Empty` before allocating `cold_bypassed`.
            if !ready_promote_copies.is_empty() {
                for &(s, p_slot) in &ready_promote_copies {
                    unsafe {
                        let src = base_ptr.add((bank_base + s) * EXPERT_STRIDE_BYTES);
                        let dst = base_ptr.add((p_slot as usize) * EXPERT_STRIDE_BYTES);
                        std::ptr::copy_nonoverlapping(src, dst, EXPERT_STRIDE_BYTES);
                    }
                }
                if let Some(ref pf) = self.prefetch {
                    let bank = &pf.shared.banks[bank_idx];
                    let mut slots = bank.slots.lock().unwrap();
                    for &(s, _) in &ready_promote_copies {
                        slots[s] = BankSlotState::Empty;
                        bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                    }
                }
            }

            // 4c. Sort `cold_bypassed` by ascending expert ID and assign consecutive transient slots
            //     so adjacent expert IDs `(e, e+1, ...)` coalesce into ONE single `pread`!
            let mut overflow_bypassed: Vec<u16> = Vec::new();
            if !cold_bypassed.is_empty() {
                cold_bypassed.sort_unstable();
                if let Some(ref pf) = self.prefetch {
                    let bank = &pf.shared.banks[bank_idx];
                    let mut slots = bank.slots.lock().unwrap();

                    // Decompose `cold_bypassed` into contiguous expert-ID runs.
                    let mut idx = 0usize;
                    let mut bank_full = false;
                    while idx < cold_bypassed.len() {
                        if bank_full {
                            overflow_bypassed.extend_from_slice(&cold_bypassed[idx..]);
                            break;
                        }
                        let mut run_end = idx + 1;
                        while run_end < cold_bypassed.len()
                            && cold_bypassed[run_end] == cold_bypassed[run_end - 1] + 1
                        {
                            run_end += 1;
                        }

                        let mut cur = idx;
                        while cur < run_end {
                            let need = run_end - cur;

                            // Find first-fit contiguous `Empty` block of length >= `need`,
                            // else longest available contiguous `Empty` block.
                            let (best_start, best_len) = find_empty_run(&slots, need);
                            if best_len > 0 {
                                let take = best_len.min(need);
                                for k in 0..take {
                                    let e = cold_bypassed[cur + k];
                                    let s = best_start + k;
                                    let phys = (bank_base + s) as u32;
                                    slots[s] = BankSlotState::Pinned(pack_key(layer, e));
                                    slot_map_miss[e as usize] = phys;
                                    to_load.push((e, phys));
                                }
                                cur += take;
                                continue;
                            }

                            // No `Empty` slots right now: wait if any unneeded `Loading` worker is still finishing.
                            let has_unneeded_loading = (0..TRANSIENT_BANK_SLOTS).any(|s| {
                                !inflight_slot_mask[s] && matches!(slots[s], BankSlotState::Loading(_))
                            });
                            if has_unneeded_loading {
                                slots = bank.cv.wait(slots).unwrap();
                                for (s, st) in slots.iter_mut().enumerate() {
                                    if !inflight_slot_mask[s]
                                        && matches!(*st, BankSlotState::Ready(_))
                                    {
                                        *st = BankSlotState::Empty;
                                    }
                                }
                            } else {
                                // All 48 transient slots are in use for this layer (`unique_experts > 48`):
                                // fall back to borrowing persistent slots from other layers!
                                overflow_bypassed.extend_from_slice(&cold_bypassed[cur..run_end]);
                                bank_full = true;
                                break;
                            }
                        }
                        idx = run_end;
                    }
                } else {
                    overflow_bypassed.extend_from_slice(&cold_bypassed);
                }
            }

            if !overflow_bypassed.is_empty() {
                let mut borrowed: Vec<u32> = Vec::with_capacity(overflow_bypassed.len());
                for &e in &overflow_bypassed {
                    let b_slot = self.policy.borrow_other_layer_slot(layer, &borrowed)?;
                    borrowed.push(b_slot);
                    slot_map_miss[e as usize] = b_slot;
                    to_load.push((e, b_slot));
                }
            }
        }

        let has_hits = unique_experts
            .iter()
            .any(|&e| (e as usize) < 256 && slot_map_hit[e as usize] != UNMAPPED_SLOT);
        let has_misses = !to_load.is_empty() || !inflight_queue.is_empty();
        let last_top1 = unique_experts.first().copied();
        let mut last_active_experts = [0u16; 64];
        let last_active_len = unique_experts.len().min(last_active_experts.len());
        last_active_experts[..last_active_len]
            .copy_from_slice(&unique_experts[..last_active_len]);

        // CRITICAL SAFETY INVARIANT: Pass 1 GPU reads (`slot_map_hit`) and Phase 2 CPU `pread`s
        // (`to_load`, `inflight_queue`) MUST touch strictly disjoint
        // physical slots in `slab_buf`, and every active expert must belong to exactly one pass.
        #[cfg(debug_assertions)]
        {
            let mut hit_slots: Vec<u32> = Vec::with_capacity(unique_experts.len());
            for &e in unique_experts {
                let eu = e as usize;
                if eu >= 256 {
                    continue;
                }
                let h = slot_map_hit[eu];
                let m = slot_map_miss[eu];
                assert!(
                    (h != UNMAPPED_SLOT) ^ (m != UNMAPPED_SLOT),
                    "Split MoE partition invariant violated: layer={layer} expert={e} hit={h:#x} miss={m:#x}"
                );
                if h != UNMAPPED_SLOT {
                    hit_slots.push(h);
                }
            }
            for &(e, dst_slot) in &to_load {
                assert!(
                    !hit_slots.contains(&dst_slot),
                    "Split MoE data-race hazard: to_load expert={e} dst_slot={dst_slot} overlaps Pass 1 hit_slots"
                );
            }
            for tx in &inflight_queue.queue {
                match *tx {
                    InflightTransfer::Admitted {
                        expert,
                        bank_slot,
                        persist_slot,
                    } => {
                        let t_slot = (bank_base + bank_slot) as u32;
                        assert!(
                            !hit_slots.contains(&persist_slot) && !hit_slots.contains(&t_slot),
                            "Split MoE data-race hazard: inflight_admitted expert={expert} p_slot={persist_slot} t_slot={t_slot} overlaps Pass 1 hit_slots"
                        );
                    }
                    InflightTransfer::Bypassed { expert, bank_slot } => {
                        let t_slot = (bank_base + bank_slot) as u32;
                        assert!(
                            !hit_slots.contains(&t_slot),
                            "Split MoE data-race hazard: inflight_bypassed expert={expert} t_slot={t_slot} overlaps Pass 1 hit_slots"
                        );
                    }
                }
            }
        }

        if !has_misses {
            self.last_layer = Some(layer);
            self.last_top1 = last_top1;
            self.last_active_experts = last_active_experts;
            self.last_active_len = last_active_len;
        }

        let miss_gate_guard = if has_misses {
            Some(self.layer_miss_gate.enter())
        } else {
            None
        };

        Ok(ColdMissPlan {
            layer,
            to_load,
            inflight_queue,
            slot_map_miss,
            has_hits,
            has_misses,
            bank_idx,
            bank_base,
            last_top1,
            last_active_experts,
            last_active_len,
            _miss_gate_guard: miss_gate_guard,
        })
    }

    /// Phase 2 of Split-Pass Resident/Miss MoE overlap:
    /// Runs Steps 5 & 6 (`demand_io_pool` coalesced `pread`s under `DemandIoGuard` + awaiting
    /// in-flight `Loading` prefetch hits via FIFO `VecDeque` polling + `post_copies` +
    /// `fallback_loads`) into the disjoint destination slots planned by [`Self::plan_split_experts`],
    /// concurrently with GPU Pass 1!
    pub fn load_split_misses(&mut self, plan: ColdMissPlan) -> Result<()> {
        let ColdMissPlan {
            layer,
            mut to_load,
            mut inflight_queue,
            bank_idx,
            bank_base,
            last_top1,
            last_active_experts,
            last_active_len,
            _miss_gate_guard,
            ..
        } = plan;
        let base_ptr = self.slab_buf.contents_ptr() as *mut u8;

        // 5. Sort remaining cold `to_load` by ascending expert ID, coalesce adjacent `(e, slot)`
        //    runs into multi-expert `pread`s, and run single-run directly on calling thread.
        if !to_load.is_empty() {
            let _demand_guard = DemandIoGuard::enter(&self.demand_io_active);
            to_load.sort_unstable_by_key(|&(e, _)| e);
            let mut runs: Vec<(u16, u32, usize)> = Vec::with_capacity(to_load.len());
            for &(e, slot) in &to_load {
                if let Some(last) = runs.last_mut()
                    && (e as usize) == (last.0 as usize) + last.2
                    && (slot as usize) == (last.1 as usize) + last.2
                {
                    last.2 += 1;
                } else {
                    runs.push((e, slot, 1));
                }
            }

            let fd = self.fd;
            let experts_base = self.experts_base_offset;
            let base_addr = base_ptr as usize;
            if runs.len() == 1 {
                let (start_e, start_slot, cnt) = runs[0];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base_addr + (start_slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                        cnt * EXPERT_STRIDE_BYTES,
                    )
                };
                pread_expert_run(fd, experts_base, layer, start_e, cnt, dst)?;
            } else {
                self.demand_io_pool.install(|| {
                    runs.par_iter()
                        .try_for_each(|&(start_e, start_slot, cnt)| -> Result<()> {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + (start_slot as usize) * EXPERT_STRIDE_BYTES)
                                        as *mut u8,
                                    cnt * EXPERT_STRIDE_BYTES,
                                )
                            };
                            pread_expert_run(fd, experts_base, layer, start_e, cnt, dst)
                        })
                })?;
            }
        }

        // 6. Drain in-flight `LOADING` prefetch hits via FIFO `VecDeque` polling (stopping at
        //    the first incomplete transfer on each wakeup, overlapped with Step 5 cold reads).
        if !inflight_queue.is_empty()
            && let Some(ref pf) = self.prefetch
        {
            let mut post_copies: Vec<(usize, u32)> = Vec::new();
            let mut fallback_loads: Vec<(u16, u32)> = Vec::new();
            {
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();
                loop {
                    inflight_queue.poll_completed_with(
                        &mut *slots,
                        |cur_slots, tx| !matches!(cur_slots[tx.bank_slot()], BankSlotState::Loading(_)),
                        |cur_slots, tx| match tx {
                            InflightTransfer::Bypassed { expert, bank_slot } => {
                                let key = pack_key(layer, expert);
                                if cur_slots[bank_slot] == BankSlotState::Ready(key) {
                                    cur_slots[bank_slot] = BankSlotState::Pinned(key);
                                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                    if (bank.coact_mask.load(Ordering::Relaxed)
                                        & (1u64 << bank_slot))
                                        != 0
                                    {
                                        self.coact_hits.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    cur_slots[bank_slot] = BankSlotState::Pinned(key);
                                    bank.coact_mask
                                        .fetch_and(!(1u64 << bank_slot), Ordering::Relaxed);
                                    fallback_loads.push((expert, (bank_base + bank_slot) as u32));
                                }
                            }
                            InflightTransfer::Admitted {
                                expert,
                                bank_slot,
                                persist_slot,
                            } => {
                                let key = pack_key(layer, expert);
                                if cur_slots[bank_slot] == BankSlotState::Ready(key) {
                                    cur_slots[bank_slot] = BankSlotState::Pinned(key);
                                    post_copies.push((bank_slot, persist_slot));
                                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                    if (bank.coact_mask.load(Ordering::Relaxed)
                                        & (1u64 << bank_slot))
                                        != 0
                                    {
                                        self.coact_hits.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    fallback_loads.push((expert, persist_slot));
                                }
                            }
                        },
                    );
                    if inflight_queue.is_empty() {
                        break;
                    }
                    slots = bank.cv.wait(slots).unwrap();
                }
            }

            if !post_copies.is_empty() {
                for &(s, p_slot) in &post_copies {
                    unsafe {
                        let src = base_ptr.add((bank_base + s) * EXPERT_STRIDE_BYTES);
                        let dst = base_ptr.add((p_slot as usize) * EXPERT_STRIDE_BYTES);
                        std::ptr::copy_nonoverlapping(src, dst, EXPERT_STRIDE_BYTES);
                    }
                }
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();
                for &(s, _) in &post_copies {
                    slots[s] = BankSlotState::Empty;
                    bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                }
            }

            if !fallback_loads.is_empty() {
                let _demand_guard = DemandIoGuard::enter(&self.demand_io_active);
                for (e, dst_slot) in fallback_loads {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            base_ptr.add((dst_slot as usize) * EXPERT_STRIDE_BYTES),
                            EXPERT_STRIDE_BYTES,
                        )
                    };
                    pread_expert(self.fd, self.experts_base_offset, layer, e, dst)?;
                }
            }
        }

        // 7a. Record current layer state.
        self.last_layer = Some(layer);
        self.last_top1 = last_top1;
        self.last_active_experts = last_active_experts;
        self.last_active_len = last_active_len;
        Ok(())
    }

    /// Progressive SSD MoE Stage 1 (`PUPS_PROGRESSIVE_SSD_MOE`, `antirez/ds4` `a8047900`):
    /// reads ONLY the `606,208`-byte 4 KB-aligned `gate+up` prefix (`[0..EXPERT_GU_BYTES)`) for
    /// every cold miss in `plan.to_load`, enabling immediate GPU Pass 2a `gate+up` wakeup while
    /// [`Self::load_split_misses_dn`] streams the remaining `303,104`-byte `down_proj` suffix in
    /// parallel!
    pub fn load_split_misses_gu(&mut self, plan: ColdMissPlan) -> Result<ColdMissDnStage> {
        let ColdMissPlan {
            layer,
            mut to_load,
            inflight_queue,
            bank_idx,
            bank_base,
            last_top1,
            last_active_experts,
            last_active_len,
            _miss_gate_guard,
            ..
        } = plan;
        let base_ptr = self.slab_buf.contents_ptr() as *mut u8;

        if !to_load.is_empty() {
            let _demand_guard = DemandIoGuard::enter(&self.demand_io_active);
            to_load.sort_unstable_by_key(|&(e, _)| e);
            let fd = self.fd;
            let experts_base = self.experts_base_offset;
            let base_addr = base_ptr as usize;
            if to_load.len() == 1 {
                let (e, slot) = to_load[0];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base_addr + (slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                        EXPERT_GU_BYTES,
                    )
                };
                pread_expert_slice(fd, experts_base, layer, e, 0, dst)?;
            } else {
                self.demand_io_pool.install(|| {
                    to_load
                        .par_iter()
                        .try_for_each(|&(e, slot)| -> Result<()> {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr + (slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                                    EXPERT_GU_BYTES,
                                )
                            };
                            pread_expert_slice(fd, experts_base, layer, e, 0, dst)
                        })
                })?;
            }
        }

        Ok(ColdMissDnStage {
            layer,
            to_load,
            inflight_queue,
            bank_idx,
            bank_base,
            last_top1,
            last_active_experts,
            last_active_len,
            _miss_gate_guard,
        })
    }

    /// Progressive SSD MoE Stage 2 (`PUPS_PROGRESSIVE_SSD_MOE`, `antirez/ds4` `a8047900`):
    /// concurrently streams the strictly disjoint `[EXPERT_GU_BYTES..EXPERT_STRIDE_BYTES)`
    /// `down_proj` suffix (`303,104` bytes, 4 KB-aligned) for `stage.to_load` while GPU Pass 2a
    /// runs `gate+up`, then drains any remaining `inflight_queue` prefetch transfers.
    pub fn load_split_misses_dn(&mut self, stage: ColdMissDnStage) -> Result<()> {
        let ColdMissDnStage {
            layer,
            to_load,
            mut inflight_queue,
            bank_idx,
            bank_base,
            last_top1,
            last_active_experts,
            last_active_len,
            _miss_gate_guard,
        } = stage;
        let base_ptr = self.slab_buf.contents_ptr() as *mut u8;

        if !to_load.is_empty() {
            let _demand_guard = DemandIoGuard::enter(&self.demand_io_active);
            let fd = self.fd;
            let experts_base = self.experts_base_offset;
            let base_addr = base_ptr as usize;
            if to_load.len() == 1 {
                let (e, slot) = to_load[0];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base_addr + (slot as usize) * EXPERT_STRIDE_BYTES + EXPERT_GU_BYTES)
                            as *mut u8,
                        EXPERT_DN_BYTES,
                    )
                };
                pread_expert_slice(fd, experts_base, layer, e, EXPERT_GU_BYTES, dst)?;
            } else {
                self.demand_io_pool.install(|| {
                    to_load
                        .par_iter()
                        .try_for_each(|&(e, slot)| -> Result<()> {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_addr
                                        + (slot as usize) * EXPERT_STRIDE_BYTES
                                        + EXPERT_GU_BYTES)
                                        as *mut u8,
                                    EXPERT_DN_BYTES,
                                )
                            };
                            pread_expert_slice(fd, experts_base, layer, e, EXPERT_GU_BYTES, dst)
                        })
                })?;
            }
        }

        if !inflight_queue.is_empty()
            && let Some(ref pf) = self.prefetch
        {
            let mut post_copies: Vec<(usize, u32)> = Vec::new();
            let mut fallback_loads: Vec<(u16, u32)> = Vec::new();
            {
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();
                loop {
                    inflight_queue.poll_completed_with(
                        &mut *slots,
                        |cur_slots, tx| {
                            !matches!(cur_slots[tx.bank_slot()], BankSlotState::Loading(_))
                        },
                        |cur_slots, tx| match tx {
                            InflightTransfer::Bypassed { expert, bank_slot } => {
                                let key = pack_key(layer, expert);
                                if cur_slots[bank_slot] == BankSlotState::Ready(key) {
                                    cur_slots[bank_slot] = BankSlotState::Pinned(key);
                                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                    if (bank.coact_mask.load(Ordering::Relaxed)
                                        & (1u64 << bank_slot))
                                        != 0
                                    {
                                        self.coact_hits.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    cur_slots[bank_slot] = BankSlotState::Pinned(key);
                                    bank.coact_mask
                                        .fetch_and(!(1u64 << bank_slot), Ordering::Relaxed);
                                    fallback_loads.push((expert, (bank_base + bank_slot) as u32));
                                }
                            }
                            InflightTransfer::Admitted {
                                expert,
                                bank_slot,
                                persist_slot,
                            } => {
                                let key = pack_key(layer, expert);
                                if cur_slots[bank_slot] == BankSlotState::Ready(key) {
                                    cur_slots[bank_slot] = BankSlotState::Pinned(key);
                                    post_copies.push((bank_slot, persist_slot));
                                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                    if (bank.coact_mask.load(Ordering::Relaxed)
                                        & (1u64 << bank_slot))
                                        != 0
                                    {
                                        self.coact_hits.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    fallback_loads.push((expert, persist_slot));
                                }
                            }
                        },
                    );
                    if inflight_queue.is_empty() {
                        break;
                    }
                    slots = bank.cv.wait(slots).unwrap();
                }
            }

            if !post_copies.is_empty() {
                for &(s, p_slot) in &post_copies {
                    unsafe {
                        let src = base_ptr.add((bank_base + s) * EXPERT_STRIDE_BYTES);
                        let dst = base_ptr.add((p_slot as usize) * EXPERT_STRIDE_BYTES);
                        std::ptr::copy_nonoverlapping(src, dst, EXPERT_STRIDE_BYTES);
                    }
                }
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();
                for &(s, _) in &post_copies {
                    slots[s] = BankSlotState::Empty;
                    bank.coact_mask.fetch_and(!(1u64 << s), Ordering::Relaxed);
                }
            }

            if !fallback_loads.is_empty() {
                let _demand_guard = DemandIoGuard::enter(&self.demand_io_active);
                for (e, dst_slot) in fallback_loads {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            base_ptr.add((dst_slot as usize) * EXPERT_STRIDE_BYTES),
                            EXPERT_STRIDE_BYTES,
                        )
                    };
                    pread_expert(self.fd, self.experts_base_offset, layer, e, dst)?;
                }
            }
        }

        self.last_layer = Some(layer);
        self.last_top1 = last_top1;
        self.last_active_experts = last_active_experts;
        self.last_active_len = last_active_len;
        Ok(())
    }

    fn ensure_experts_inner(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
        run_transition_fallback: bool,
    ) -> Result<()> {
        let miss_plan = self.plan_split_experts(layer, unique_experts, slot_map)?;
        for &e in unique_experts {
            let eu = e as usize;
            if eu < 256 && miss_plan.slot_map_miss[eu] != UNMAPPED_SLOT {
                slot_map[eu] = miss_plan.slot_map_miss[eu];
            }
        }
        if miss_plan.has_misses {
            self.load_split_misses(miss_plan)?;
        }

        if run_transition_fallback
            && ((layer as usize) + 1) < self.num_layers
            && !unique_experts.is_empty()
            && unique_experts.len() <= 64
        {
            let queued = if self.coact_enabled {
                self.trigger_coact_prefetch(layer, unique_experts)
            } else {
                0
            };
            if queued == 0 {
                let (preds, count) = self.predict_next_experts(layer, unique_experts);
                if count > 0 {
                    self.trigger_prefetch(layer + 1, preds, count);
                }
            }
        }

        Ok(())
    }

    // =========================================================================
    // Double-Buffered Async Layer-(L+1) Prefill Streaming (`T >= 64` / `pp512`)
    // =========================================================================

    /// Prepare `slab_buf` for double-buffered async prefill streaming over windows `[0..256)`
    /// (even layers) and `[256..512)` (odd layers):
    /// - Quiesces the background decode prefetcher and clears transient banks.
    /// - Invalidates persistent metadata pointing into `[0..512)` while preserving all persistent
    ///   slots `>= 512` untouched!
    pub fn begin_prefill_stream(&mut self) {
        // Cancel `< 512` background warm-start immediately since `[0..512)` is about to become
        // the double-buffered prefill streaming window.
        self.cancel_bg_warm_start();
        if let Some(prev) = self.inflight_prefill.take() {
            let _ = prev.handle.join();
        }
        // Reclaim any decode-absorbed tail slots back into the bypass pool before prefill.
        self.enter_prefill_mode();
        if let Some(ref pf) = self.prefetch {
            pf.cancel_and_drain();
        }
        self.policy.invalidate_slots_below(PREFILL_STREAM_SLOTS);
        self.prefill_stream_active = true;
    }

    /// Launch an asynchronous 4-way parallel `F_NOCACHE` NVMe read of `layer`'s uncached experts
    /// into streaming window `((layer & 1) * 256) .. ((layer & 1) * 256 + 256)`.
    ///
    /// At `max_slots >= 2048` (e.g. `4096 MiB`), experts already resident in persistent slots
    /// `>= 512` are kept untouched and skipped from disk I/O!
    pub fn start_prefill_layer_async(&mut self, layer: u16) {
        if (layer as usize) >= self.num_layers {
            return;
        }
        if !self.prefill_stream_active {
            self.begin_prefill_stream();
        }
        if let Some(prev) = self.inflight_prefill.take() {
            let _ = prev.handle.join();
        }

        let win_base = ((layer & 1) as u32) * 256;
        let mut slot_map = [0u32; 256];
        let mut resident_hits = 0u64;
        let mut streamed_misses = 0u64;
        let mut runs: Vec<(u16, u32, usize)> = Vec::new();

        if self.max_slots >= effective_prefill_hybrid_min_slots() {
            for (e, slot_dst) in slot_map.iter_mut().enumerate() {
                let p_slot = self.policy.persistent_slot_of(layer, e as u16);
                if p_slot != UNMAPPED_SLOT && p_slot >= PREFILL_STREAM_SLOTS {
                    *slot_dst = p_slot;
                    resident_hits += 1;
                } else {
                    let dst_slot = win_base + (e as u32);
                    *slot_dst = dst_slot;
                    streamed_misses += 1;
                    if let Some(last) = runs.last_mut()
                        && e == (last.0 as usize) + last.2
                        && last.2 < 64
                    {
                        last.2 += 1;
                    } else {
                        runs.push((e as u16, dst_slot, 1));
                    }
                }
            }
        } else {
            for (e, slot_dst) in slot_map.iter_mut().enumerate() {
                *slot_dst = win_base + (e as u32);
            }
            streamed_misses = 256;
            for chunk in 0..4u16 {
                runs.push((chunk * 64, win_base + (chunk as u32) * 64, 64));
            }
        }

        let fd = self.fd;
        let experts_base = self.experts_base_offset;
        let slab = Arc::clone(&self.slab_backing);
        let io_pool = Arc::clone(&self.io_pool);
        let demand_io = Arc::clone(&self.demand_io_active);

        let handle = thread::Builder::new()
            .name(format!("pup-prefill-l{layer}"))
            .spawn(move || -> Result<()> {
                if runs.is_empty() {
                    return Ok(());
                }
                let _demand_guard = DemandIoGuard::enter(&demand_io);
                let base_addr = slab.base_ptr() as usize;
                let active_qd = thermal_adjusted_prefetch_qd(io_pool.current_num_threads());
                let n_workers = runs.len().min(active_qd).max(1);
                let next_run = AtomicUsize::new(0);
                io_pool.install(|| {
                    (0..n_workers)
                        .into_par_iter()
                        .try_for_each(|_| -> Result<()> {
                            loop {
                                let i = next_run.fetch_add(1, Ordering::Relaxed);
                                if i >= runs.len() {
                                    break;
                                }
                                let (start_e, start_slot, cnt) = runs[i];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + (start_slot as usize) * EXPERT_STRIDE_BYTES)
                                            as *mut u8,
                                        cnt * EXPERT_STRIDE_BYTES,
                                    )
                                };
                                pread_expert_run(fd, experts_base, layer, start_e, cnt, dst)?;
                            }
                            Ok(())
                        })
                })
            })
            .expect("Failed to spawn pup-prefill stream thread");

        self.inflight_prefill = Some(InflightPrefill {
            layer,
            slot_map,
            resident_hits,
            streamed_misses,
            handle,
        });
    }

    /// Wait for `layer`'s asynchronous streaming read to complete and populate `slot_map`.
    /// If [`Self::start_prefill_layer_async`] was not called beforehand for `layer`, starts it now.
    pub fn wait_prefill_layer(&mut self, layer: u16, slot_map: &mut [u32; 256]) -> Result<()> {
        if self.inflight_prefill.as_ref().is_none_or(|j| j.layer != layer) {
            self.start_prefill_layer_async(layer);
        }
        let job = self
            .inflight_prefill
            .take()
            .ok_or_else(|| anyhow!("Prefill stream job missing for layer {layer}"))?;
        match job.handle.join() {
            Ok(res) => res?,
            Err(_) => bail!("Prefill stream worker panicked for layer {layer}"),
        }
        *slot_map = job.slot_map;
        self.hits.fetch_add(job.resident_hits, Ordering::Relaxed);
        self.misses.fetch_add(job.streamed_misses, Ordering::Relaxed);
        Ok(())
    }

    /// Finish any in-flight async prefill job and return to normal decode cache mode.
    pub fn end_prefill_stream(&mut self) {
        if let Some(job) = self.inflight_prefill.take() {
            let _ = job.handle.join();
        }
        self.prefill_stream_active = false;
    }

    /// Cache hit rate (`hits / (hits + misses)`).
    pub fn hit_rate(&self) -> f64 {
        let h = self.hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let tot = h + m;
        if tot == 0 {
            1.0
        } else {
            (h as f64) / (tot as f64)
        }
    }

    /// Total cold misses satisfied from the background prefetch transient bank.
    pub fn prefetch_hits(&self) -> u64 {
        self.prefetch_hits.load(Ordering::Relaxed)
    }

    /// Raw `(hits, misses, prefetch_hits)` counters for live telemetry.
    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.prefetch_hits.load(Ordering::Relaxed),
        )
    }

    /// Raw `(coact_updates, coact_prefetches, coact_hits)` counters for `PUPS_EXPERT_COACT` A/B telemetry.
    pub fn coact_stats(&self) -> (u64, u64, u64) {
        (
            self.coact_updates.load(Ordering::Relaxed),
            self.coact_prefetches.load(Ordering::Relaxed),
            self.coact_hits.load(Ordering::Relaxed),
        )
    }

    /// Returns `true` if `PUPS_EXPERT_COACT` online `L -> L+1` co-activation prefetching is enabled.
    pub fn coact_enabled(&self) -> bool {
        self.coact_enabled
    }

    /// Fraction of misses satisfied by speculative Layer-`L+1` prefetch (`prefetch_hits / misses`).
    pub fn prefetch_hit_rate(&self) -> f64 {
        let m = self.misses.load(Ordering::Relaxed);
        if m == 0 {
            0.0
        } else {
            (self.prefetch_hits.load(Ordering::Relaxed) as f64) / (m as f64)
        }
    }
    /// Number of SLRU persistent slots warm-started from a persisted expert profile on open.
    pub fn warm_started_slots(&self) -> usize {
        self.warm_started_slots
    }

    /// Persist the current `slow_ema` expert frequency profile atomically to disk (if enabled).
    pub fn save_profile(&self) -> Result<()> {
        let Some(ref path) = self.profile_path else {
            return Ok(());
        };
        let prof = ExpertFreqProfile {
            num_layers: self.num_layers,
            fingerprint: self.model_fingerprint,
            slow_ema: self.policy.slow_ema.clone(),
        };
        prof.save_atomic(path)
    }
}

/// Find the first contiguous run of `Empty` slots of length `>= need` in `slots`,
/// or if none is that long, the longest contiguous run of `Empty` slots available.
fn find_empty_run(slots: &[BankSlotState; TRANSIENT_BANK_SLOTS], need: usize) -> (usize, usize) {
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut cur_start = 0usize;
    let mut cur_len = 0usize;
    for (s, &st) in slots.iter().enumerate() {
        if st == BankSlotState::Empty {
            if cur_len == 0 {
                cur_start = s;
            }
            cur_len += 1;
            if cur_len >= need {
                return (cur_start, cur_len);
            }
            if cur_len > best_len {
                best_start = cur_start;
                best_len = cur_len;
            }
        } else {
            cur_len = 0;
        }
    }
    (best_start, best_len)
}

impl Drop for BoundedExpertCache {
    fn drop(&mut self) {
        // Persist the ~40 KB long-term expert frequency profile when real inference occurred.
        let total_ops = self.hits.load(Ordering::Relaxed) + self.misses.load(Ordering::Relaxed);
        if total_ops >= PROFILE_MIN_ACCESSES_TO_SAVE {
            let _ = self.save_profile();
        }
        // Join background warm-start, async prefill stream, and background prefetch workers BEFORE closing `self.fd`.
        self.cancel_bg_warm_start();
        self.end_prefill_stream();
        self.prefetch.take();
        // Advise macOS VM that retired host metadata buffers can be lazily reclaimed.
        advise_reusable_vec(&mut self.policy.fast_ema);
        advise_reusable_vec(&mut self.policy.slow_ema);
        advise_reusable_vec(&mut self.policy.raw_hits);
        advise_reusable_vec(&mut self.policy.slot_owner);
        advise_reusable_vec(&mut self.policy.layer_step);
        advise_reusable_vec(&mut self.policy.hint_until_step);
        advise_reusable_vec(&mut self.prompt_loads);
        advise_reusable_vec(&mut self.predictor.co_next);
        advise_reusable_vec(&mut self.coact.rows);
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

/// Unified expert weight backing: either all-resident zero-copy mmap or bounded slab pool.
pub enum ExpertStore {
    Resident {
        layer_bufs: Vec<MtlBuffer>,
    },
    BoundedSlru(BoundedExpertCache),
}

impl ExpertStore {
    pub fn open_resident(file: &PupBinFile, device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let mut layer_bufs = Vec::with_capacity(file.manifest.num_layers);
        for l in 0..file.manifest.num_layers {
            layer_bufs.push(file.layer_experts_metal_buf(device, l)?);
        }
        Ok(Self::Resident { layer_bufs })
    }

    pub fn open_bounded(
        pupbin_path: &Path,
        file: &PupBinFile,
        cache_mib: usize,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        let cache = BoundedExpertCache::open_with_layers(
            pupbin_path,
            file.manifest.experts_section_offset,
            file.manifest.num_layers,
            cache_mib,
            device,
        )?;
        Ok(Self::BoundedSlru(cache))
    }

    pub fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident { layer_bufs } => layer_bufs.iter().map(|b| b.len()).sum(),
            Self::BoundedSlru(c) => c.capacity_bytes(),
        }
    }

    pub fn is_resident(&self) -> bool {
        matches!(self, Self::Resident { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::UnsafeCell;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};

    #[test]
    fn transition_predictor_learns_top2_under_100kb() {
        let mut pred = TransitionPredictor::new(40);
        assert!(
            pred.host_bytes() < 100 * 1024,
            "TransitionPredictor uses {} bytes (>= 100 KB)",
            pred.host_bytes()
        );

        // Observe repeated (layer 0, expert 12) -> (layer 1, [42, 77])
        for _ in 0..5 {
            pred.observe(0, 12, &[42, 77, 99]);
        }
        // Observe (layer 0, expert 15) -> (layer 1, [77, 108])
        for _ in 0..3 {
            pred.observe(0, 15, &[77, 108]);
        }

        // Predict when expert 42 is already cached -> should return [77, 108] (deduplicated!).
        let (ids, count) = pred.predict(0, &[12, 15], |nl, e| nl == 1 && e == 42);
        assert_eq!(count, 2);
        assert_eq!(&ids[..count], &[77, 108]);
    }

    #[test]
    fn prefetch_engine_stages_and_delivers_exact_expert_bytes() {
        let tmp_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bench_tmp");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let tmp = tmp_dir.join(format!("pups_prefetch_test_{}.bin", std::process::id()));

        // Create a sparse file with 2 layers (only populate layer 1 expert 3 and expert 5).
        let e3_off = (LAYER_EXPERTS_BYTES as u64) + 3 * (EXPERT_STRIDE_BYTES as u64);
        let e5_off = (LAYER_EXPERTS_BYTES as u64) + 5 * (EXPERT_STRIDE_BYTES as u64);
        let mut pat3 = vec![0u8; EXPERT_STRIDE_BYTES];
        let mut pat5 = vec![0u8; EXPERT_STRIDE_BYTES];
        for (i, b) in pat3.iter_mut().enumerate() {
            *b = ((i * 7 + 3) & 0xFF) as u8;
        }
        for (i, b) in pat5.iter_mut().enumerate() {
            *b = ((i * 11 + 5) & 0xFF) as u8;
        }
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            f.seek(SeekFrom::Start(e3_off)).unwrap();
            f.write_all(&pat3).unwrap();
            f.seek(SeekFrom::Start(e5_off)).unwrap();
            f.write_all(&pat5).unwrap();
            f.flush().unwrap();
        }

        let c_path = CString::new(tmp.as_os_str().as_bytes()).unwrap();
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        assert!(fd >= 0);

        {
            let slab = Arc::new(SlabBacking::Host(UnsafeCell::new(vec![
                0u8;
                TRANSIENT_TOTAL_SLOTS * EXPERT_STRIDE_BYTES
            ])));
            let bank_bases = [0usize, TRANSIENT_BANK_SLOTS];
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(PREFETCH_QD)
                    .build()
                    .unwrap(),
            );
            let engine = PrefetchEngine::start(
                fd,
                0,
                2,
                Arc::clone(&slab),
                bank_bases,
                pool,
                Arc::new(AtomicU32::new(0)),
                Arc::new(LayerMissGate::new()),
                Arc::new(AtomicBool::new(true)),
                Arc::new(AtomicU64::new(0)),
            );
            engine.submit(1, [3, 5, 0, 0], 2);
            engine.wait_idle();

            // Layer 1 uses bank 1; bank 0 must remain completely empty.
            {
                let bank0 = engine.shared.banks[0].slots.lock().unwrap();
                assert!(bank0.iter().all(|&st| st == BankSlotState::Empty));
            }
            let (s3, s5) = {
                let bank1 = engine.shared.banks[1].slots.lock().unwrap();
                let s3 = bank1
                    .iter()
                    .position(|&st| st == BankSlotState::Ready(pack_key(1, 3)))
                    .expect("layer 1 expert 3 not prefetched into bank 1");
                let s5 = bank1
                    .iter()
                    .position(|&st| st == BankSlotState::Ready(pack_key(1, 5)))
                    .expect("layer 1 expert 5 not prefetched into bank 1");
                (s3, s5)
            };

            let base_ptr = slab.base_ptr();
            let got3 = unsafe {
                std::slice::from_raw_parts(
                    base_ptr.add((bank_bases[1] + s3) * EXPERT_STRIDE_BYTES),
                    EXPERT_STRIDE_BYTES,
                )
            };
            let got5 = unsafe {
                std::slice::from_raw_parts(
                    base_ptr.add((bank_bases[1] + s5) * EXPERT_STRIDE_BYTES),
                    EXPERT_STRIDE_BYTES,
                )
            };
            assert_eq!(got3, pat3.as_slice());
            assert_eq!(got5, pat5.as_slice());
        }

        unsafe {
            libc::close(fd);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn per_layer_wtinylfu_resists_t8_burst_thrashing() {
        // 40 layers, 1024 MiB proportion: 1,180 total slots -> 1,084 persistent (~27/layer) + 96 transient.
        let num_layers = 40usize;
        let max_slots = (1024 * 1024 * 1024) / EXPERT_STRIDE_BYTES; // 1,180 slots
        let mut policy = PartitionPolicy::new(num_layers, max_slots);
        assert_eq!(policy.persist_cap, max_slots - TRANSIENT_TOTAL_SLOTS);
        assert_eq!(policy.layer_slots[0].len(), 28);
        assert_eq!(policy.layer_slots[39].len(), 27);

        // Precompute Zipfian CDF (s = 1.15) over 256 experts.
        let mut cdf = [0.0f64; 256];
        let mut sum = 0.0f64;
        for (i, c) in cdf.iter_mut().enumerate() {
            sum += 1.0 / ((i + 1) as f64).powf(1.15);
            *c = sum;
        }
        for c in &mut cdf {
            *c /= sum;
        }

        // Deterministic xorshift64 RNG.
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f64 = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let mut steady_hits = 0u64;
        let mut steady_misses = 0u64;
        let mut oracle_hits = 0u64;
        let mut slot_map = [0u32; 256];

        // Simulate 45 T=8 verify steps across all 40 layers (43 unique experts per layer per step!).
        for step in 0..45usize {
            for layer in 0..num_layers {
                let cap_l = policy.layer_slots[layer].len();
                let mut seen = [false; 256];
                let mut uniq = Vec::with_capacity(43);
                let mut step_oracle = 0u64;
                while uniq.len() < 43 {
                    let u = next_f64();
                    let rank = cdf.partition_point(|&p| p < u).min(255);
                    // Per-layer shifted permutation so every layer has distinct hot experts.
                    let e = ((rank + layer * 13) & 255) as u16;
                    if !seen[e as usize] {
                        seen[e as usize] = true;
                        uniq.push(e);
                        if rank < cap_l {
                            step_oracle += 1;
                        }
                    }
                }
                let plan = policy.plan_access(layer as u16, &uniq, &mut slot_map);
                assert!(
                    plan.bypassed_misses.len() <= TRANSIENT_BANK_SLOTS,
                    "T=8 burst bypassed {} > {} transient bank slots",
                    plan.bypassed_misses.len(),
                    TRANSIENT_BANK_SLOTS
                );
                if step >= 5 {
                    steady_hits += plan.hits;
                    steady_misses += plan.misses;
                    oracle_hits += step_oracle;
                }
            }
        }

        let hit_rate = (steady_hits as f64) / ((steady_hits + steady_misses) as f64);
        let oracle_rate = (oracle_hits as f64) / ((steady_hits + steady_misses) as f64);
        let oracle_efficiency = hit_rate / oracle_rate.max(1e-9);
        assert!(
            hit_rate > 0.40 && oracle_efficiency >= 0.90,
            "Expected per-layer W-TinyLFU steady-state T=8 hit rate > 40% and >= 90% of Zipf oracle ({:.1}%), got {:.1}% ({:.1}% of oracle; hits={steady_hits}, misses={steady_misses})",
            oracle_rate * 100.0,
            hit_rate * 100.0,
            oracle_efficiency * 100.0
        );

        // Verify metadata consistency across all 40 layers.
        for l in 0..num_layers {
            let mut expected_mask = [0u64; 4];
            for ent in &policy.layer_slots[l] {
                if ent.expert != u16::MAX {
                    let eu = ent.expert as usize;
                    assert_eq!(policy.layer_exp_to_slot[l][eu], ent.slot);
                    expected_mask[eu >> 6] |= 1u64 << (eu & 63);
                }
            }
            assert_eq!(policy.layer_cached_mask[l], expected_mask);
        }

        // Verify `invalidate_slots_below(512)` clears `< 512` cleanly and preserves `>= 512`.
        let kept_before: usize = (0..num_layers)
            .flat_map(|l| policy.layer_slots[l].iter())
            .filter(|ent| ent.slot >= PREFILL_STREAM_SLOTS && ent.expert != u16::MAX)
            .count();
        policy.invalidate_slots_below(PREFILL_STREAM_SLOTS);
        for l in 0..num_layers {
            for ent in &policy.layer_slots[l] {
                if ent.slot < PREFILL_STREAM_SLOTS {
                    assert_eq!(ent.expert, u16::MAX);
                }
            }
        }
        let kept_after: usize = (0..num_layers)
            .flat_map(|l| policy.layer_slots[l].iter())
            .filter(|ent| ent.slot >= PREFILL_STREAM_SLOTS && ent.expert != u16::MAX)
            .count();
        assert_eq!(kept_before, kept_after);
        assert!(kept_after > 500);
    }

    #[test]
    fn expert_freq_profile_roundtrip_and_checksum_validation() {
        let mut slow = vec![0.0f32; 40 * 256];
        for l in 0..40usize {
            for e in 0..256usize {
                slow[l * 256 + e] = ((l * 17 + e * 3) % 97) as f32 * 0.5;
            }
        }
        let prof = ExpertFreqProfile {
            num_layers: 40,
            fingerprint: 0xDEAD_BEEF_CAFE_BABEu64,
            slow_ema: slow.clone(),
        };
        let bytes = prof.to_bytes();
        assert_eq!(bytes.len(), PROFILE_HEADER_BYTES + 40 * 256 * 4);

        let parsed =
            ExpertFreqProfile::from_bytes(&bytes, 40, 0xDEAD_BEEF_CAFE_BABEu64).expect("valid");
        assert_eq!(parsed.slow_ema, slow);

        // Wrong fingerprint or layer count must reject.
        assert!(ExpertFreqProfile::from_bytes(&bytes, 40, 0x1234).is_none());
        assert!(ExpertFreqProfile::from_bytes(&bytes, 36, 0xDEAD_BEEF_CAFE_BABEu64).is_none());

        // Single flipped payload byte must fail checksum.
        let mut corrupt = bytes.clone();
        corrupt[PROFILE_HEADER_BYTES + 123] ^= 0x01;
        assert!(ExpertFreqProfile::from_bytes(&corrupt, 40, 0xDEAD_BEEF_CAFE_BABEu64).is_none());

        // Atomic save + reload inside target/scratch (never /tmp).
        let scratch = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bench_tmp");
        std::fs::create_dir_all(&scratch).unwrap();
        let path = scratch.join(format!("profile_rt_{}.bin", std::process::id()));
        prof.save_atomic(&path).unwrap();
        let disk = ExpertFreqProfile::load_from_path(&path, 40, 0xDEAD_BEEF_CAFE_BABEu64)
            .expect("disk reload");
        assert_eq!(disk.slow_ema, slow);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dual_decay_warm_start_preserves_hot_core_across_prefill_and_domain_shift() {
        let num_layers = 40usize;
        let max_slots = (1024 * 1024 * 1024) / EXPERT_STRIDE_BYTES; // 1,180 slots -> ~27/layer
        let mut policy = PartitionPolicy::new(num_layers, max_slots);

        // Build a synthetic profile where experts 0..10 are universally hottest, 10..27 are warm.
        let mut slow = vec![0.0f32; num_layers * 256];
        for l in 0..num_layers {
            for e in 0..10usize {
                slow[l * 256 + e] = 100.0 - (e as f32);
            }
            for e in 10..27usize {
                slow[l * 256 + e] = 40.0 - (e as f32);
            }
        }
        let assignments = policy.seed_from_profile(&slow);
        assert_eq!(assignments.len(), policy.persist_cap.min(num_layers * 27));

        // Verify hottest experts (0..10) were placed in slots >= PREFILL_STREAM_SLOTS so
        // prefill streaming invalidation `[0..512)` leaves the hot core 100% resident!
        policy.invalidate_slots_below(PREFILL_STREAM_SLOTS);
        for l in 0..num_layers {
            for e in 0..10u16 {
                assert!(
                    policy.is_cached(l as u16, e),
                    "hot core expert ({l}, {e}) should survive prefill invalidation"
                );
            }
        }

        // Verify domain shift: hammering new experts 200..215 eventually admits them while
        // keeping universally hit experts 0..5 resident via fast+slow EMA.
        let mut slot_map = [0u32; 256];
        let mut domain_b: Vec<u16> = (0..5u16).chain(200..215u16).collect();
        domain_b.sort_unstable();
        for _ in 0..30 {
            for l in 0..num_layers {
                let _ = policy.plan_access(l as u16, &domain_b, &mut slot_map);
            }
        }
        let mut admitted_new = 0usize;
        for e in 200..215u16 {
            if policy.is_cached(0, e) {
                admitted_new += 1;
            }
        }
        assert!(
            admitted_new >= 12,
            "Expected domain-B hot experts to be admitted after shift, got {admitted_new}/15"
        );
        for e in 0..5u16 {
            assert!(
                policy.is_cached(0, e),
                "Universally hot expert (0, {e}) must stay resident across shift"
            );
        }
    }

    #[test]
    fn split_profile_warm_start_streams_bg_tail_and_commits_cleanly() {
        let num_layers = 40usize;
        let max_slots = (1024 * 1024 * 1024) / EXPERT_STRIDE_BYTES; // 1,180 slots -> 1,084 persist
        let mut policy = PartitionPolicy::new(num_layers, max_slots);

        let mut slow = vec![0.0f32; num_layers * 256];
        for l in 0..num_layers {
            for e in 0..27usize {
                slow[l * 256 + e] = 100.0 - (e as f32);
            }
        }
        let (sync_core, bg_tail) = policy.seed_from_profile_split(&slow);
        assert!(!sync_core.is_empty(), "expected sync core slots >= 512");
        assert!(!bg_tail.is_empty(), "expected bg tail slots < 512");
        assert_eq!(
            sync_core.len() + bg_tail.len(),
            policy.persist_cap.min(num_layers * 27)
        );

        // Sync core (>= 512) is already resident; bg_tail (< 512) MUST remain unmapped until loaded!
        for &(l, e, slot) in &sync_core {
            assert!(slot >= PREFILL_STREAM_SLOTS);
            assert!(policy.is_cached(l, e));
        }
        for &(l, e, slot) in &bg_tail {
            assert!(slot < PREFILL_STREAM_SLOTS);
            assert!(
                !policy.is_cached(l, e),
                "bg slot ({l}, {e}) must not be marked cached before background load finishes"
            );
        }

        // Run a real BackgroundWarmStart worker over a small subset of bg_tail on a synthetic sparse file.
        let sample_bg: Vec<(u16, u16, u32)> = bg_tail
            .iter()
            .copied()
            .filter(|&(l, _, _)| l < 2)
            .take(4)
            .collect();
        assert!(!sample_bg.is_empty());

        let scratch_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let tmp = scratch_dir.join(format!("bg_warm_test_{}.bin", std::process::id()));
        let mut expected_pats: Vec<(u16, u16, u32, Vec<u8>)> = Vec::new();
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            for (idx, &(l, e, slot)) in sample_bg.iter().enumerate() {
                let off = (l as u64) * (LAYER_EXPERTS_BYTES as u64)
                    + (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                let pat = vec![((idx * 37 + 11) & 0xFF) as u8; EXPERT_STRIDE_BYTES];
                f.seek(SeekFrom::Start(off)).unwrap();
                f.write_all(&pat).unwrap();
                expected_pats.push((l, e, slot, pat));
            }
            f.flush().unwrap();
        }

        let c_path = CString::new(tmp.as_os_str().as_bytes()).unwrap();
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        assert!(fd >= 0);

        let max_slot_used = sample_bg.iter().map(|&(_, _, s)| s as usize).max().unwrap() + 1;
        let slab = Arc::new(SlabBacking::Host(UnsafeCell::new(vec![
            0u8;
            max_slot_used * EXPERT_STRIDE_BYTES
        ])));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        let bg = BackgroundWarmStart::spawn(
            fd,
            0,
            Arc::clone(&slab),
            pool,
            Arc::new(AtomicU32::new(0)),
            sample_bg.clone(),
        );
        let loaded = bg.finish();
        assert_eq!(loaded.len(), sample_bg.len());

        let committed = policy.commit_warm_slots(&loaded);
        assert_eq!(committed, sample_bg.len());
        // Re-committing the same entries is idempotent (0 new commits).
        assert_eq!(policy.commit_warm_slots(&loaded), 0);

        let base_ptr = slab.base_ptr();
        for (l, e, slot, pat) in &expected_pats {
            assert!(policy.is_cached(*l, *e));
            assert_eq!(policy.persistent_slot_of(*l, *e), *slot);
            let got = unsafe {
                std::slice::from_raw_parts(
                    base_ptr.add((*slot as usize) * EXPERT_STRIDE_BYTES),
                    EXPERT_STRIDE_BYTES,
                )
            };
            assert_eq!(got, pat.as_slice());
        }

        unsafe {
            libc::close(fd);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn madvise_free_reusable_succeeds_on_multipage_host_buffer_and_ignores_tiny() {
        let mut tiny = vec![1u8; 16];
        assert!(
            !advise_reusable_vec(&mut tiny),
            "sub-page buffer must safely no-op without touching neighboring heap objects"
        );
        assert!(tiny.is_empty());

        // 64 KiB spans multiple 16 KiB Apple Silicon pages -> interior full pages succeed on macOS.
        let mut big = vec![0xABu8; 64 * 1024];
        let ok = advise_reusable_vec(&mut big);
        assert!(big.is_empty());
        #[cfg(target_os = "macos")]
        assert!(ok, "MADV_FREE_REUSABLE should succeed on 64 KiB host buffer on macOS");
        #[cfg(not(target_os = "macos"))]
        let _ = ok;
    }

    #[test]
    fn spin_pool_executes_parallel_chunks_and_drops_cleanly() {
        let pool = SpinPool::new(4);
        for round in 1..=32usize {
            let results = [
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ];
            pool.parallel_for(4, |idx| {
                results[idx].store((idx + 1) * round * 17, Ordering::Relaxed);
            });
            for (idx, slot) in results.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), (idx + 1) * round * 17);
            }
        }
    }

    #[test]
    fn hush_demand_io_guard_yields_and_resumes_cleanly() {
        let demand = Arc::new(AtomicU32::new(0));
        assert!(!yield_while_demand_active(&demand, || false));

        // While a foreground guard is active, abort flag must short-circuit immediately.
        {
            let _guard = DemandIoGuard::enter(&demand);
            assert_eq!(demand.load(Ordering::Acquire), 1);
            assert!(yield_while_demand_active(&demand, || true));
        }
        assert_eq!(demand.load(Ordering::Acquire), 0);

        // Background thread must wait until foreground DemandIoGuard drops.
        let guard = DemandIoGuard::enter(&demand);
        let d_bg = Arc::clone(&demand);
        let resumed = Arc::new(AtomicBool::new(false));
        let r_bg = Arc::clone(&resumed);
        let h = thread::spawn(move || {
            let aborted = yield_while_demand_active(&d_bg, || false);
            assert!(!aborted);
            r_bg.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(2));
        assert!(
            !resumed.load(Ordering::Acquire),
            "background worker should remain yielded while foreground DemandIoGuard is held"
        );
        drop(guard);
        h.join().unwrap();
        assert!(resumed.load(Ordering::Acquire));
    }

    #[test]
    fn cold_start_prior_seeds_40_layers_without_disk_profile() {
        assert!(default_pups_cold_start_slow_ema(12).is_none());
        let slow = default_pups_cold_start_slow_ema(40).expect("40-layer prior");
        assert_eq!(slow.len(), 40 * 256);

        let max_slots = (1536 * 1024 * 1024) / EXPERT_STRIDE_BYTES; // 1.5 GiB SLRU
        let mut policy = PartitionPolicy::new(40, max_slots);
        let (sync_core, bg_tail) = policy.seed_from_profile_split(&slow);
        // All 40 × 16 = 640 prior entries fit cleanly inside 1.5 GiB's ~1,674 persistent slots,
        // and because they are placed highest-slot-first, 100% land in `>= 512` sync_core!
        assert_eq!(sync_core.len() + bg_tail.len(), 40 * 16);
        assert_eq!(sync_core.len(), 40 * 16);
        for (l, top16) in DEFAULT_PUPS_COLD_PRIOR.iter().enumerate() {
            for &e in top16 {
                assert!(
                    policy.is_cached(l as u16, e as u16),
                    "prior expert ({l}, {e}) should be immediately cached"
                );
            }
        }
    }

    #[test]
    fn split_experts_plan_and_load_disjoint_slots_and_exact_bytes() {
        let Ok(ctx) = crate::metal::MetalContext::new() else {
            return;
        };
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let tmp = scratch_dir.join(format!("split_moe_cache_test_{}.bin", std::process::id()));

        let l1_experts: [u16; 7] = [2, 3, 5, 10, 11, 20, 40];
        let l2_experts: [u16; 4] = [7, 8, 9, 100];
        let make_pat = |layer: u16, exp: u16| -> Vec<u8> {
            let mut v = vec![0u8; EXPERT_STRIDE_BYTES];
            let seed = ((layer as usize) * 31 + (exp as usize) * 13 + 7) & 0xFF;
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(17).wrapping_add(seed)) & 0xFF) as u8;
            }
            v
        };

        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            for &e in &l1_experts {
                let off = (LAYER_EXPERTS_BYTES as u64) + (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                f.seek(SeekFrom::Start(off)).unwrap();
                f.write_all(&make_pat(1, e)).unwrap();
            }
            for &e in &l2_experts {
                let off =
                    2 * (LAYER_EXPERTS_BYTES as u64) + (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                f.seek(SeekFrom::Start(off)).unwrap();
                f.write_all(&make_pat(2, e)).unwrap();
            }
            f.flush().unwrap();
        }

        {
            let mut cache =
                BoundedExpertCache::open_with_layers(&tmp, 0, 4, 1, &ctx.device).unwrap();

            // Warm persistent hits [2, 5, 10] on layer 1.
            let mut sm_warm = [UNMAPPED_SLOT; 256];
            cache
                .ensure_experts_no_auto_prefetch(1, &[2, 5, 10], &mut sm_warm)
                .unwrap();

            // Stage a Ready prefetch hit for expert 20 on layer 1.
            cache.trigger_prefetch(1, [20, 0, 0, 0], 1);
            if let Some(ref pf) = cache.prefetch {
                pf.wait_idle();
            }

            // Phase 1: split plan over persistent hits [2, 5, 10], Ready prefetch [20],
            // and cold misses [3, 11, 40].
            let mut slot_map_hit = [0u32; 256];
            let miss_plan = cache
                .plan_split_experts(1, &l1_experts, &mut slot_map_hit)
                .unwrap();
            assert!(miss_plan.has_hits, "expected persistent + prefetch hits");
            assert!(miss_plan.has_misses, "expected cold misses [3, 11, 40]");

            let mut hit_phys_slots = Vec::new();
            let mut miss_phys_slots = Vec::new();
            let mut union_experts = Vec::new();
            for &e in &l1_experts {
                let eu = e as usize;
                let h = slot_map_hit[eu];
                let m = miss_plan.slot_map_miss[eu];
                assert!(
                    (h != UNMAPPED_SLOT) ^ (m != UNMAPPED_SLOT),
                    "expert {e} must be in exactly one of hit/miss"
                );
                union_experts.push(e);
                if h != UNMAPPED_SLOT {
                    hit_phys_slots.push(h);
                } else {
                    miss_phys_slots.push(m);
                }
            }
            assert_eq!(union_experts, l1_experts.to_vec());
            // Verify persistent + ready prefetch landed in Pass 1 and cold misses in Pass 2.
            for &e in &[2u16, 5, 10, 20] {
                assert_ne!(slot_map_hit[e as usize], UNMAPPED_SLOT);
                assert_eq!(miss_plan.slot_map_miss[e as usize], UNMAPPED_SLOT);
            }
            for &e in &[3u16, 11, 40] {
                assert_eq!(slot_map_hit[e as usize], UNMAPPED_SLOT);
                assert_ne!(miss_plan.slot_map_miss[e as usize], UNMAPPED_SLOT);
            }
            for &ms in &miss_phys_slots {
                assert!(
                    !hit_phys_slots.contains(&ms),
                    "miss slot {ms} must be strictly disjoint from hit slots {hit_phys_slots:?}"
                );
            }

            // Verify Pass 1 hit slots ALREADY contain exact bytes BEFORE `load_split_misses`.
            let slab_ptr = cache.slab_buf().contents_ptr() as *const u8;
            for &e in &[2u16, 5, 10, 20] {
                let slot = slot_map_hit[e as usize] as usize;
                let got = unsafe {
                    std::slice::from_raw_parts(
                        slab_ptr.add(slot * EXPERT_STRIDE_BYTES),
                        EXPERT_STRIDE_BYTES,
                    )
                };
                assert_eq!(got, make_pat(1, e).as_slice());
            }

            // Phase 2: load cold misses and verify ALL 7 experts (Pass 1 hits untouched + Pass 2 misses loaded).
            let slot_map_miss = miss_plan.slot_map_miss;
            cache.load_split_misses(miss_plan).unwrap();
            for &e in &l1_experts {
                let eu = e as usize;
                let slot = if slot_map_hit[eu] != UNMAPPED_SLOT {
                    slot_map_hit[eu]
                } else {
                    slot_map_miss[eu]
                } as usize;
                let got = unsafe {
                    std::slice::from_raw_parts(
                        slab_ptr.add(slot * EXPERT_STRIDE_BYTES),
                        EXPERT_STRIDE_BYTES,
                    )
                };
                assert_eq!(got, make_pat(1, e).as_slice());
            }

            // 100%-hit case on layer 1: all 7 experts are now resident -> !has_misses!
            let mut sm_all_hit = [0u32; 256];
            let all_hit_plan = cache
                .plan_split_experts(1, &l1_experts, &mut sm_all_hit)
                .unwrap();
            assert!(all_hit_plan.has_hits);
            assert!(!all_hit_plan.has_misses);

            // 0%-hit all-miss case on cold layer 2: !has_hits && has_misses!
            let mut sm_all_miss = [0u32; 256];
            let all_miss_plan = cache
                .plan_split_experts(2, &l2_experts, &mut sm_all_miss)
                .unwrap();
            assert!(!all_miss_plan.has_hits);
            assert!(all_miss_plan.has_misses);
            let l2_miss_map = all_miss_plan.slot_map_miss;
            cache.load_split_misses(all_miss_plan).unwrap();
            for &e in &l2_experts {
                let slot = l2_miss_map[e as usize] as usize;
                let got = unsafe {
                    std::slice::from_raw_parts(
                        slab_ptr.add(slot * EXPERT_STRIDE_BYTES),
                        EXPERT_STRIDE_BYTES,
                    )
                };
                assert_eq!(got, make_pat(2, e).as_slice());
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn high_prio_nvme_io_guard_refcounts_nested_panic_safe_and_preempts() {
        assert!(!is_high_prio_nvme_active());

        // 1. Nested RAII refcounting: 0 -> 1 -> 2 -> 1 -> 0.
        {
            let g1 = enter_high_prio_nvme_io();
            assert!(is_high_prio_nvme_active());
            assert_eq!(NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire), 1);
            {
                let g2 = enter_high_prio_nvme_io();
                assert!(is_high_prio_nvme_active());
                assert_eq!(NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire), 2);
                drop(g2);
            }
            assert!(is_high_prio_nvme_active());
            assert_eq!(NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire), 1);
            drop(g1);
        }
        assert!(!is_high_prio_nvme_active());
        assert_eq!(NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire), 0);

        // 2. Panic-safety: unwinding inside a guarded scope MUST release the refcount cleanly.
        let panicked = std::panic::catch_unwind(|| {
            let _g_outer = enter_high_prio_nvme_io();
            let _g_inner = enter_high_prio_nvme_io();
            assert_eq!(NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire), 2);
            panic!("simulated I/O panic while holding HighPrioIoGuard");
        });
        assert!(panicked.is_err());
        assert!(!is_high_prio_nvme_active());
        assert_eq!(NVME_HIGH_PRIO_INFLIGHT.load(Ordering::Acquire), 0);

        // 3. Background MoE HUSH yielder MUST pause while HighPrioIoGuard is active,
        //    increment high_prio_nvme_preempt_count(), and resume cleanly upon drop.
        let demand = Arc::new(AtomicU32::new(0));
        let preempts_before = high_prio_nvme_preempt_count();
        let guard = enter_high_prio_nvme_io();
        assert!(is_high_prio_nvme_active());

        // Abort short-circuit also counts preemption and returns true immediately.
        assert!(yield_while_demand_active(&demand, || true));
        assert!(high_prio_nvme_preempt_count() >= preempts_before + 1);

        let preempts_before_bg = high_prio_nvme_preempt_count();
        let d_bg = Arc::clone(&demand);
        let resumed = Arc::new(AtomicBool::new(false));
        let r_bg = Arc::clone(&resumed);
        let h = thread::spawn(move || {
            let aborted = yield_while_demand_active(&d_bg, || false);
            assert!(!aborted);
            r_bg.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(2));
        assert!(
            !resumed.load(Ordering::Acquire),
            "normal-priority MoE background worker should remain yielded while HighPrioIoGuard is held"
        );
        drop(guard);
        h.join().unwrap();
        assert!(resumed.load(Ordering::Acquire));
        assert!(!is_high_prio_nvme_active());
        assert!(
            high_prio_nvme_preempt_count() >= preempts_before_bg + 1,
            "expected high_prio_nvme_preempt_count to increment on background yield"
        );
    }

    #[test]
    fn coactivation_table_learns_adapts_chains_and_runs_under_5us() {
        let mut tbl = CoActivationTable::new(40);
        // Fixed compact footprint: 39 * 256 * 24 B = 239,616 B (~234 KiB, fits in L2 cache).
        assert_eq!(std::mem::size_of::<CoActRow>(), 24);
        assert_eq!(tbl.host_bytes(), 39 * 256 * 24);
        assert!(tbl.host_bytes() < 250 * 1024);

        // 1. Learn repeating prose L=4 -> L=5 -> L=6 co-activation pattern.
        let prose_l4: [u16; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let prose_l5: [u16; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
        let prose_l6: [u16; 8] = [30, 31, 32, 33, 34, 35, 36, 37];
        for _ in 0..20 {
            assert!(tbl.observe(4, &prose_l4, &prose_l5));
            assert!(tbl.observe(5, &prose_l5, &prose_l6));
        }

        let mut out = [(0u16, 0u32); 8];
        let n = tbl.predict_next_layer(4, &prose_l4, &mut out);
        assert_eq!(n, 8);
        let predicted_l5: Vec<u16> = out[..n].iter().map(|&(e, _)| e).collect();
        for &e in &prose_l5 {
            assert!(
                predicted_l5.contains(&e),
                "expected prose L5 expert {e} in {predicted_l5:?}"
            );
        }

        // 2. Single-token noise resilience: 1 outlier token does NOT wipe established prose transitions.
        let noise_l5: [u16; 8] = [10, 11, 12, 13, 14, 15, 16, 250];
        assert!(tbl.observe(4, &prose_l4, &noise_l5));
        let n_after_noise = tbl.predict_next_layer(4, &prose_l4, &mut out);
        assert_eq!(n_after_noise, 8);
        assert!(
            out[..n_after_noise].iter().any(|&(e, _)| e == 17),
            "established prose expert 17 should survive single-token noise"
        );

        // 3. Chained L -> L+1 -> L+2 zero-matmul prediction.
        let mut out_l6 = [(0u16, 0u32); 8];
        let n_l6 = tbl.predict_chained_l2(4, &prose_l4, &mut out_l6);
        assert_eq!(n_l6, 8);
        let predicted_l6: Vec<u16> = out_l6[..n_l6].iter().map(|&(e, _)| e).collect();
        for &e in &prose_l6 {
            assert!(
                predicted_l6.contains(&e),
                "expected chained L6 expert {e} in {predicted_l6:?}"
            );
        }

        // 4. Decay & adaptation on workload shift: prose -> Rust code experts `[100..108]`.
        let rust_l5: [u16; 8] = [100, 101, 102, 103, 104, 105, 106, 107];
        for _ in 0..16 {
            assert!(tbl.observe(4, &prose_l4, &rust_l5));
        }
        let n_shift = tbl.predict_next_layer(4, &prose_l4, &mut out);
        assert_eq!(n_shift, 8);
        let shifted_l5: Vec<u16> = out[..n_shift].iter().map(|&(e, _)| e).collect();
        for &e in &rust_l5 {
            assert!(
                shifted_l5.contains(&e),
                "expected Rust L5 expert {e} after workload shift, got {shifted_l5:?}"
            );
        }

        // 5. Latency benchmark: `predict_next_layer` must average well under 5 µs.
        let iters = 2_000usize;
        let t0 = Instant::now();
        let mut checksum = 0u64;
        for _ in 0..iters {
            let k = tbl.predict_next_layer(4, &prose_l4, &mut out);
            checksum = checksum.wrapping_add(out[0].1 as u64 + k as u64);
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);
        assert!(checksum > 0);
        assert!(
            avg_us < 5.0,
            "CoActivationTable::predict_next_layer averaged {avg_us:.3} µs (expected < 5 µs)"
        );
    }

    #[test]
    fn coactivation_router_blending_boosts_consensus_and_preserves_disable_parity() {
        // Router candidates: (token_hit_count, max_logit, expert_id)
        let router_cands = vec![(1u16, 3.0f32, 10u16), (1, 2.5, 20), (2, 1.8, 30), (1, 2.0, 40)];

        // Disabled (empty coact_cands, matching PUPS_EXPERT_COACT=0): pure router order, all false.
        let (off_out, off_cnt) = blend_router_and_coact(&router_cands, &[], 6);
        assert_eq!(off_cnt, 4);
        assert_eq!(
            &off_out[..off_cnt],
            &[(30, false), (10, false), (20, false), (40, false)]
        );

        // Enabled: co-activation agrees on 40 (score 1024) and adds unseen misses 55 & 66.
        let coact_cands = [(40u16, 1024u32), (55, 768), (66, 512), (77, 100)]; // 77 < COACT_BUMP ignored
        let (on_out, on_cnt) = blend_router_and_coact(&router_cands, &coact_cands, 6);
        assert_eq!(on_cnt, 6);
        // 30 stays first (hit_count=2), 40 jumps ahead of 10/20 due to co-activation consensus,
        // and remaining budget (2 slots) fills with unseen co-activation misses 55 & 66.
        assert_eq!(
            &on_out[..on_cnt],
            &[
                (30, false),
                (40, true),
                (10, false),
                (20, false),
                (55, true),
                (66, true),
            ]
        );
    }

    #[test]
    fn partition_policy_absorb_and_reclaim_preserves_base_slots_and_ema() {
        let num_layers = 40usize;
        let max_slots = (1024 * 1024 * 1024) / EXPERT_STRIDE_BYTES; // 1,180 slots
        let mut policy = PartitionPolicy::new(num_layers, max_slots);
        let base_cap = policy.base_persist_cap;
        assert_eq!(base_cap, max_slots - TRANSIENT_TOTAL_SLOTS);
        assert_eq!(policy.absorbed_count(), 0);

        // Seed base slots via warm-start profile
        let mut slow = vec![0.0f32; num_layers * 256];
        for l in 0..num_layers {
            for e in 0..20usize {
                slow[l * 256 + e] = 50.0 - (e as f32);
            }
        }
        let seeded = policy.seed_from_profile(&slow);
        assert_eq!(seeded.len(), num_layers * 20);
        let slow_snapshot = policy.slow_ema.clone();

        // Absorb all 96 tail bypass slots [base_cap..max_slots)
        let tail_slots: Vec<u32> = (base_cap..max_slots).map(|s| s as u32).collect();
        assert_eq!(tail_slots.len(), TRANSIENT_TOTAL_SLOTS);
        let added = policy.absorb_slots(&tail_slots);
        assert_eq!(added, TRANSIENT_TOTAL_SLOTS);
        assert_eq!(policy.persist_cap, max_slots);
        assert_eq!(policy.absorbed_count(), TRANSIENT_TOTAL_SLOTS);

        // Idempotent re-absorb must add 0
        assert_eq!(policy.absorb_slots(&tail_slots), 0);

        // Fill newly absorbed tail slots across layers and verify hits resolve cleanly
        let mut slot_map = [UNMAPPED_SLOT; 256];
        let mut absorbed_experts_loaded = 0usize;
        for l in 0..num_layers {
            let new_exps: Vec<u16> = (100..115u16).collect();
            let plan = policy.plan_access(l as u16, &new_exps, &mut slot_map);
            for &(_, s) in &plan.admitted_misses {
                if (s as usize) >= base_cap {
                    absorbed_experts_loaded += 1;
                }
            }
            // Immediate second access must hit all newly admitted experts including absorbed slots!
            let plan2 = policy.plan_access(l as u16, &new_exps, &mut slot_map);
            assert!(plan2.hits >= plan.admitted_misses.len() as u64);
        }
        assert!(
            absorbed_experts_loaded > 0,
            "Expected misses to populate absorbed tail slots"
        );

        // Verify exact slot_owner & layer_exp_to_slot invariants before reclaim
        for l in 0..num_layers {
            for (idx, ent) in policy.layer_slots[l].iter().enumerate() {
                assert_eq!(policy.slot_owner[ent.slot as usize], (l as u16, idx as u16));
                if ent.expert != u16::MAX {
                    assert_eq!(policy.layer_exp_to_slot[l][ent.expert as usize], ent.slot);
                }
            }
        }

        // Reclaim all 96 tail slots back to bypass pool
        let reclaimed = policy.reclaim_slots(&tail_slots);
        assert_eq!(reclaimed, TRANSIENT_TOTAL_SLOTS);
        assert_eq!(policy.persist_cap, base_cap);
        assert_eq!(policy.absorbed_count(), 0);

        // Every tail slot must now be UNOWNED and unmapped; all base seeded experts remain intact!
        for &ps in &tail_slots {
            assert_eq!(policy.slot_owner[ps as usize], UNOWNED_SLOT_OWNER);
        }
        for l in 0..num_layers {
            for e in 0..20u16 {
                assert!(
                    policy.is_cached(l as u16, e),
                    "Base expert ({l}, {e}) must survive tail reclaim untouched"
                );
                assert!(
                    (policy.persistent_slot_of(l as u16, e) as usize) < base_cap,
                    "Base expert ({l}, {e}) must remain in base slot range"
                );
            }
            let mut expected_mask = [0u64; 4];
            for (idx, ent) in policy.layer_slots[l].iter().enumerate() {
                assert!((ent.slot as usize) < base_cap);
                assert_eq!(policy.slot_owner[ent.slot as usize], (l as u16, idx as u16));
                if ent.expert != u16::MAX {
                    let eu = ent.expert as usize;
                    assert_eq!(policy.layer_exp_to_slot[l][eu], ent.slot);
                    expected_mask[eu >> 6] |= 1u64 << (eu & 63);
                }
            }
            assert_eq!(policy.layer_cached_mask[l], expected_mask);
        }
        // Warm-start slow_ema must never have been wiped by reclaim
        for i in 0..slow_snapshot.len() {
            assert!(policy.slow_ema[i] >= slow_snapshot[i] * 0.9);
        }
    }

    #[test]
    fn decode_bypass_absorption_roundtrip_decode_prefill_decode_zero_corruption() {
        let Ok(ctx) = crate::metal::MetalContext::new() else {
            return;
        };
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let tmp = scratch_dir.join(format!("bypass_absorb_rt_{}.bin", std::process::id()));

        let num_layers = 4usize;
        let make_pat = |layer: u16, exp: u16| -> Vec<u8> {
            let mut v = vec![0u8; EXPERT_STRIDE_BYTES];
            let seed = ((layer as usize) * 41 + (exp as usize) * 19 + 3) & 0xFF;
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(13).wrapping_add(seed)) & 0xFF) as u8;
            }
            v
        };

        // Write experts 0..140 for layer 0 (enough to overflow base 104 slots/layer into absorbed slots!)
        // and 0..16 for layers 1..3.
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            for e in 0..140u16 {
                let off = (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                f.seek(SeekFrom::Start(off)).unwrap();
                f.write_all(&make_pat(0, e)).unwrap();
            }
            for l in 1..num_layers as u16 {
                for e in 0..16u16 {
                    let off = (l as u64) * (LAYER_EXPERTS_BYTES as u64)
                        + (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                    f.seek(SeekFrom::Start(off)).unwrap();
                    f.write_all(&make_pat(l, e)).unwrap();
                }
            }
            f.flush().unwrap();
        }

        {
            let mut cache =
                BoundedExpertCache::open_with_layers(&tmp, 0, num_layers, 1, &ctx.device).unwrap();
            cache.set_absorb_bypass_enabled(true);
            let slab_bytes_initial = cache.capacity_bytes();
            let base_cap = cache.base_persistent_capacity();
            assert_eq!(base_cap, cache.max_slots - TRANSIENT_TOTAL_SLOTS);
            assert_eq!(cache.persistent_capacity(), base_cap);
            assert_eq!(cache.absorbed_bypass_slots(), 0);

            // 1. Mark one slot Pinned (bank 0 slot 0) and one slot Loading (bank 1 slot 5):
            //    enter_decode_mode() MUST NOT touch pinned or in-flight slots!
            {
                let pf = cache.prefetch.as_ref().unwrap();
                pf.shared.banks[0].slots.lock().unwrap()[0] =
                    BankSlotState::Pinned(pack_key(0, 1));
                pf.shared.banks[1].slots.lock().unwrap()[5] =
                    BankSlotState::Loading(pack_key(1, 2));
            }
            let absorbed_partial = cache.enter_decode_mode();
            assert_eq!(absorbed_partial, TRANSIENT_TOTAL_SLOTS - 2);
            assert_eq!(cache.persistent_capacity(), base_cap + TRANSIENT_TOTAL_SLOTS - 2);
            assert_eq!(cache.capacity_bytes(), slab_bytes_initial); // 0 extra Metal RAM!
            {
                let pf = cache.prefetch.as_ref().unwrap();
                assert_eq!(
                    pf.shared.banks[0].slots.lock().unwrap()[0],
                    BankSlotState::Pinned(pack_key(0, 1))
                );
                assert_eq!(
                    pf.shared.banks[1].slots.lock().unwrap()[5],
                    BankSlotState::Loading(pack_key(1, 2))
                );
                // Release those 2 simulated slots and finish full absorption -> +96 slots!
                pf.shared.banks[0].slots.lock().unwrap()[0] = BankSlotState::Empty;
                pf.shared.banks[1].slots.lock().unwrap()[5] = BankSlotState::Empty;
            }

            let absorbed_full = cache.enter_decode_mode();
            assert_eq!(absorbed_full, TRANSIENT_TOTAL_SLOTS);
            assert_eq!(cache.persistent_capacity(), cache.max_slots);
            assert!(cache.is_decode_bypass_absorbed());

            // 2. Populate layer 0 across base + absorbed slots (104 base + 24 absorbed = 128 slots!)
            //    in small decode-sized batches of 8 experts.
            let mut sm = [UNMAPPED_SLOT; 256];
            let mut base_verified: Vec<(u16, u32)> = Vec::new();
            let mut tail_verified: Vec<(u16, u32)> = Vec::new();
            for chunk_start in (0..128u16).step_by(8) {
                let batch: Vec<u16> = (chunk_start..chunk_start + 8).collect();
                cache
                    .ensure_experts_no_auto_prefetch(0, &batch, &mut sm)
                    .unwrap();
                for &e in &batch {
                    let s = sm[e as usize];
                    assert_ne!(s, UNMAPPED_SLOT);
                    if (s as usize) < base_cap {
                        base_verified.push((e, s));
                    } else {
                        tail_verified.push((e, s));
                    }
                }
            }
            assert!(
                !base_verified.is_empty() && !tail_verified.is_empty(),
                "Expected experts in both base ({}) and absorbed tail ({}) slots",
                base_verified.len(),
                tail_verified.len()
            );

            // Verify exact bytes in slab_buf for both base and absorbed tail experts
            let slab_ptr = cache.slab_buf().contents_ptr() as *const u8;
            for &(e, s) in base_verified.iter().chain(tail_verified.iter()) {
                let got = unsafe {
                    std::slice::from_raw_parts(
                        slab_ptr.add((s as usize) * EXPERT_STRIDE_BYTES),
                        EXPERT_STRIDE_BYTES,
                    )
                };
                assert_eq!(got, make_pat(0, e).as_slice(), "Mismatch on expert {e} slot {s}");
            }

            // 3. Transition decode -> prefill: cleanly reclaims all 96 tail slots while keeping
            //    all base persistent experts and their exact bytes 100% intact!
            let reclaimed = cache.enter_prefill_mode();
            assert_eq!(reclaimed, TRANSIENT_TOTAL_SLOTS);
            assert_eq!(cache.absorbed_bypass_slots(), 0);
            assert!(!cache.is_decode_bypass_absorbed());
            assert_eq!(cache.persistent_capacity(), base_cap);

            // Transient banks must all be Empty and ready for prefill/prefetch
            {
                let pf = cache.prefetch.as_ref().unwrap();
                for bank in &pf.shared.banks {
                    let slots = bank.slots.lock().unwrap();
                    assert!(slots.iter().all(|&st| st == BankSlotState::Empty));
                }
            }
            // Tail experts evicted; base experts STILL resident with exact bytes!
            for &(e, _) in &tail_verified {
                assert!(!cache.policy.is_cached(0, e));
            }
            for &(e, s) in &base_verified {
                assert_eq!(cache.policy.persistent_slot_of(0, e), s);
                let got = unsafe {
                    std::slice::from_raw_parts(
                        slab_ptr.add((s as usize) * EXPERT_STRIDE_BYTES),
                        EXPERT_STRIDE_BYTES,
                    )
                };
                assert_eq!(
                    got,
                    make_pat(0, e).as_slice(),
                    "Base expert {e} slot {s} corrupted across prefill reclaim"
                );
            }

            // 4. Prefill -> decode round-trip with batch-size-aware reserves (T=1 -> T=4 -> T=8 -> T=16)
            assert_eq!(
                cache.enter_decode_mode_for_batch(1),
                TRANSIENT_TOTAL_SLOTS - 2 * DECODE_T1_TRANSIENT_RESERVE
            );
            assert_eq!(
                cache.enter_decode_mode_for_batch(4),
                TRANSIENT_TOTAL_SLOTS - 2 * DECODE_T4_TRANSIENT_RESERVE
            );
            assert_eq!(
                cache.enter_decode_mode_for_batch(8),
                TRANSIENT_TOTAL_SLOTS - 2 * DECODE_T8_TRANSIENT_RESERVE
            );
            // Large-T prefill (T = 16 > 8) reclaims everything back to 0!
            assert_eq!(cache.enter_decode_mode_for_batch(16), 0);
            assert_eq!(cache.persistent_capacity(), base_cap);

            // 5. Re-absorb for decode, then verify begin_prefill_stream() auto-reclaims cleanly
            assert_eq!(cache.enter_decode_mode(), TRANSIENT_TOTAL_SLOTS);
            cache.begin_prefill_stream();
            assert_eq!(cache.absorbed_bypass_slots(), 0);
            assert_eq!(cache.persistent_capacity(), base_cap);
            cache.end_prefill_stream();

            // 6. Disabling toggle (PEWTER_ABSORB_BYPASS=0 equivalent) makes absorption a no-op
            assert_eq!(cache.enter_decode_mode(), TRANSIENT_TOTAL_SLOTS);
            cache.set_absorb_bypass_enabled(false);
            assert_eq!(cache.absorbed_bypass_slots(), 0);
            assert_eq!(cache.enter_decode_mode(), 0);
            assert_eq!(cache.enter_decode_mode_for_batch(1), 0);
            assert_eq!(cache.capacity_bytes(), slab_bytes_initial);
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn thermal_qd_backoff_scales_and_caches_with_2s_ttl() {
        // 1. Scaling rules across Nominal / Fair / Serious / Critical
        assert_eq!(scale_qd_for_thermal(4, ThermalState::Nominal), 4);
        assert_eq!(scale_qd_for_thermal(4, ThermalState::Fair), 4);
        assert_eq!(scale_qd_for_thermal(4, ThermalState::Serious), 2);
        assert_eq!(scale_qd_for_thermal(4, ThermalState::Critical), 1);

        assert_eq!(scale_qd_for_thermal(8, ThermalState::Nominal), 8);
        assert_eq!(scale_qd_for_thermal(8, ThermalState::Serious), 4);
        assert_eq!(scale_qd_for_thermal(8, ThermalState::Critical), 1);

        assert_eq!(scale_qd_for_thermal(3, ThermalState::Serious), 2);
        assert_eq!(scale_qd_for_thermal(2, ThermalState::Serious), 2);
        assert_eq!(scale_qd_for_thermal(1, ThermalState::Serious), 1);
        assert_eq!(scale_qd_for_thermal(1, ThermalState::Critical), 1);

        // 2. 2-second TTL cache avoids redundant OS polling within TTL and refreshes after TTL
        let mut cache = ThermalStateCache::new(THERMAL_POLL_TTL);
        let t0 = Instant::now();
        let mut polls = 0usize;

        let s0 = cache.get_or_poll(t0, || {
            polls += 1;
            ThermalState::Nominal
        });
        assert_eq!(s0, ThermalState::Nominal);
        assert_eq!(polls, 1);

        // Within 2s TTL: must return cached value without invoking poll_fn
        let s1 = cache.get_or_poll(t0 + Duration::from_millis(1500), || {
            polls += 1;
            ThermalState::Serious
        });
        assert_eq!(s1, ThermalState::Nominal);
        assert_eq!(polls, 1);

        // At/after 2s TTL: must refresh from poll_fn
        let s2 = cache.get_or_poll(t0 + Duration::from_secs(2), || {
            polls += 1;
            ThermalState::Serious
        });
        assert_eq!(s2, ThermalState::Serious);
        assert_eq!(polls, 2);

        let s3 = cache.get_or_poll(t0 + Duration::from_secs(5), || {
            polls += 1;
            ThermalState::Critical
        });
        assert_eq!(s3, ThermalState::Critical);
        assert_eq!(polls, 3);

        // 3. Smoke-test live OS thermal state poll (never panics and returns valid QD >= 1)
        let live_qd = thermal_adjusted_prefetch_qd(PREFETCH_QD);
        assert!((1..=PREFETCH_QD).contains(&live_qd));
    }

    #[test]
    fn hot_stage_two_zone_promotion_on_second_hit_and_dlfu_threshold() {
        // 4 layers, 112 total slots -> 16 persistent slots = 4 slots/layer (`hot_quota = 3`, `stage >= 1`).
        let num_layers = 4usize;
        let max_slots = TRANSIENT_TOTAL_SLOTS + 16;
        let mut policy = PartitionPolicy::new(num_layers, max_slots);
        assert_eq!(policy.layer_slots[0].len(), 4);
        assert_eq!(PartitionPolicy::hot_quota_for_cap(4), 3);

        let mut slot_map = [UNMAPPED_SLOT; 256];

        // 1. Admit 4 experts [10, 11, 12, 13] into free slots -> all start in `STAGE` (score ~1.05 < 1.8).
        let p0 = policy.plan_access(0, &[10, 11, 12, 13], &mut slot_map);
        assert_eq!(p0.admitted_misses.len(), 4);
        for &e in &[10u16, 11, 12, 13] {
            assert_eq!(
                policy.slot_zone_of(0, e),
                Some(SlotZone::Stage),
                "newly admitted expert {e} should enter STAGE"
            );
        }

        // 2. Strong DLFU (`>= 1.8`) promotion: artificially decay expert 10 slightly below 1.8 then hit once
        //    so score crosses `>= 1.8` on its 1st resident hit -> promotes to `HOT` immediately!
        policy.fast_ema[10] = 0.85;
        policy.slow_ema[10] = 0.85;
        let _ = policy.plan_access(0, &[10], &mut slot_map);
        assert!(policy.score_of(0, 10) >= HOT_PROMOTE_SCORE);
        assert_eq!(
            policy.slot_zone_of(0, 10),
            Some(SlotZone::Hot),
            "strong DLFU >= 1.8 must promote directly to HOT"
        );

        // 3. 2nd resident hit promotion (even when decayed score < 1.8):
        //    Reset expert 11's EMA low so its 1st resident hit stays < 1.8 (remains STAGE),
        //    then lower slightly again so 2nd resident hit also has score < 1.8 -> promotes via 2nd hit!
        policy.fast_ema[11] = 0.2;
        policy.slow_ema[11] = 0.0;
        let _ = policy.plan_access(0, &[11], &mut slot_map); // 1st resident hit (score ~1.25 < 1.8)
        assert_eq!(
            policy.slot_zone_of(0, 11),
            Some(SlotZone::Stage),
            "1st resident hit with score < 1.8 must stay in STAGE"
        );
        policy.fast_ema[11] = 0.2;
        policy.slow_ema[11] = 0.0;
        let _ = policy.plan_access(0, &[11], &mut slot_map); // 2nd resident hit -> promotes to HOT!
        assert_eq!(
            policy.slot_zone_of(0, 11),
            Some(SlotZone::Hot),
            "2nd resident hit must promote STAGE -> HOT"
        );

        // 4. Quota cap enforcement: promote expert 12 (fills 3/3 HOT quota), then promote expert 13
        //    with higher score than expert 11 -> must demote coldest unhinted HOT (11) to keep HOT <= 3!
        let _ = policy.plan_access(0, &[12], &mut slot_map);
        let _ = policy.plan_access(0, &[12], &mut slot_map);
        assert_eq!(policy.slot_zone_of(0, 12), Some(SlotZone::Hot));

        for _ in 0..4 {
            let _ = policy.plan_access(0, &[13], &mut slot_map);
        }
        assert_eq!(policy.slot_zone_of(0, 13), Some(SlotZone::Hot));
        let hot_cnt = policy.layer_slots[0]
            .iter()
            .filter(|ent| ent.zone == SlotZone::Hot)
            .count();
        assert_eq!(hot_cnt, 3, "HOT count must respect 75% quota cap (3/4)");
        assert_eq!(
            policy.slot_zone_of(0, 11),
            Some(SlotZone::Stage),
            "coldest unhinted HOT slot (11) should be demoted to STAGE when HOT quota is full"
        );
    }

    #[test]
    fn pacer_hopt_eviction_hint_shields_hot_slots_for_horizon_without_extra_io() {
        // 4 layers, 112 total slots -> 16 persistent slots = 4 slots/layer.
        let num_layers = 4usize;
        let max_slots = TRANSIENT_TOTAL_SLOTS + 16;
        let mut policy = PartitionPolicy::new(num_layers, max_slots);
        policy.pacer_enabled = true;
        let mut slot_map = [UNMAPPED_SLOT; 256];

        // Fill layer 0 with [1, 2, 3, 4]. Promote [1, 2] to HOT, keep [3, 4] in STAGE.
        let _ = policy.plan_access(0, &[1, 2, 3, 4], &mut slot_map);
        let _ = policy.plan_access(0, &[1, 2], &mut slot_map);
        let _ = policy.plan_access(0, &[1, 2], &mut slot_map);
        assert_eq!(policy.slot_zone_of(0, 1), Some(SlotZone::Hot));
        assert_eq!(policy.slot_zone_of(0, 2), Some(SlotZone::Hot));
        assert_eq!(policy.slot_zone_of(0, 3), Some(SlotZone::Stage));
        assert_eq!(policy.slot_zone_of(0, 4), Some(SlotZone::Stage));

        // Deliberately lower HOT expert 1's score BELOW STAGE experts 3 & 4 so score-only LRU/LFU
        // would evict expert 1! Then shield expert 1 with PACER/H-OPT for 8 decode steps.
        policy.fast_ema[1] = 0.5;
        policy.slow_ema[1] = 0.0;
        policy.fast_ema[3] = 1.4;
        policy.slow_ema[3] = 0.0;
        policy.fast_ema[4] = 1.5;
        policy.slow_ema[4] = 0.0;

        let shielded = policy.hint_future_experts(0, &[1, 99], PACER_DEFAULT_HORIZON_STEPS);
        assert_eq!(
            shielded, 1,
            "only resident expert 1 should count as currently-resident shielded"
        );
        assert!(policy.is_hint_protected(0, 1));

        // Build repeat evidence for incoming candidates [50..58] with rising scores and hammer
        // layer 0 for 8 steps: hinted HOT expert 1 (score 0.5) MUST survive all 8 steps while
        // unhinted STAGE victims absorb every eviction!
        for step_i in 0..PACER_DEFAULT_HORIZON_STEPS {
            let cand = 50u16 + (step_i as u16);
            policy.fast_ema[cand as usize] = 3.0 + (step_i as f32);
            policy.raw_hits[cand as usize] = 2;
            let plan = policy.plan_access(0, &[cand], &mut slot_map);
            assert_eq!(
                plan.admitted_misses.len(),
                1,
                "step {}: high-score candidate {cand} should evict an unhinted STAGE victim",
                step_i + 1
            );
            assert!(
                policy.is_cached(0, 1),
                "step {}: PACER/H-OPT hinted HOT expert 1 must NOT be evicted while unhinted victims exist",
                step_i + 1
            );
        }

        // After 8 decode steps, the hint expires on step 9!
        assert!(
            !policy.is_hint_protected(0, 1),
            "PACER/H-OPT hint must expire cleanly after horizon_steps=8"
        );
        // Make all other resident slots have high scores so expired expert 1 (score 0.5) is now evicted.
        for ent in &policy.layer_slots[0] {
            if ent.expert != 1 && ent.expert < 256 {
                policy.fast_ema[ent.expert as usize] = 20.0;
            }
        }
        policy.fast_ema[80] = 5.0;
        policy.raw_hits[80] = 3;
        let p_after = policy.plan_access(0, &[80], &mut slot_map);
        assert_eq!(p_after.admitted_misses.len(), 1);
        assert!(
            !policy.is_cached(0, 1),
            "once PACER/H-OPT horizon expires, cold expert 1 becomes evictable again"
        );
    }

    #[test]
    fn medium_prompt_frequency_ordering_and_high_prio_io_guard_respect() {
        // 1. Pure frequency-ordering check (`rank_medium_prompt_prefetch_order`):
        let mut prompt_loads = [0u32; 256];
        prompt_loads[5] = 40; // already cached -> must be skipped!
        prompt_loads[12] = 32;
        prompt_loads[7] = 18;
        prompt_loads[20] = 18; // tied with 7 on prompt_loads -> broken by coact score!
        prompt_loads[3] = 9;

        let mut cached_mask = [0u64; 4];
        cached_mask[5 >> 6] |= 1u64 << (5 & 63); // mark expert 5 resident

        let mut coact_scores = [0u32; 256];
        coact_scores[20] = 1024; // breaks 18-vs-18 tie ahead of expert 7
        coact_scores[99] = 512; // coact-only candidate (prompt_loads == 0)

        let mut ema_scores = [0.0f32; 256];
        ema_scores[44] = 4.5; // EMA-only fallback candidate
        ema_scores[45] = 2.0;

        let ordered = rank_medium_prompt_prefetch_order(
            &prompt_loads,
            &cached_mask,
            &coact_scores,
            &ema_scores,
            6,
        );
        assert_eq!(
            ordered,
            vec![12, 20, 7, 3, 99, 44],
            "medium-prompt prefetch must skip cached experts and order by (prompt_loads, coact, ema)"
        );

        // 2. End-to-end `BoundedExpertCache` test: record_prompt_loads + trigger_medium_prompt_prefetch
        //    respecting `HighPrioIoGuard` / HUSH and prefetching exact ordered experts on drop!
        let Ok(ctx) = crate::metal::MetalContext::new() else {
            return;
        };
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let tmp = scratch_dir.join(format!("med_prompt_pf_test_{}.bin", std::process::id()));

        let l1_targets: [u16; 3] = [14, 27, 63];
        let make_pat = |exp: u16| -> Vec<u8> {
            let mut v = vec![0u8; EXPERT_STRIDE_BYTES];
            for (i, b) in v.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(29).wrapping_add(exp as usize)) & 0xFF) as u8;
            }
            v
        };
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            for &e in &l1_targets {
                let off = (LAYER_EXPERTS_BYTES as u64) + (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                f.seek(SeekFrom::Start(off)).unwrap();
                f.write_all(&make_pat(e)).unwrap();
            }
            f.flush().unwrap();
        }

        {
            let mut cache =
                BoundedExpertCache::open_with_layers(&tmp, 0, 4, 1, &ctx.device).unwrap();

            // Record medium-prompt tile loads for layer 1: expert 63 (24 toks) > 14 (12 toks) > 27 (6 toks).
            cache.record_prompt_loads(1, &[14, 27, 63, 63], &[12, 6, 16, 8]);
            let loads = cache.prompt_loads_for_layer(1).unwrap();
            assert_eq!(loads[63], 24);
            assert_eq!(loads[14], 12);
            assert_eq!(loads[27], 6);

            // While HighPrioIoGuard is held, medium-prompt prefetch MUST yield/defer (0 queued, preempt count++).
            let preempt_before = high_prio_nvme_preempt_count();
            {
                let _hp = enter_high_prio_nvme_io();
                let queued_blocked = cache.trigger_medium_prompt_prefetch(0, &[1, 2, 3]);
                assert_eq!(
                    queued_blocked, 0,
                    "medium-prompt prefetch must respect active HighPrioIoGuard"
                );
            }
            assert!(high_prio_nvme_preempt_count() >= preempt_before + 1);

            // Once HighPrioIoGuard drops, medium-prompt prefetch queues all 3 uncached layer-1 experts!
            let queued = cache.trigger_medium_prompt_prefetch(0, &[1, 2, 3]);
            assert_eq!(queued, 3);
            if let Some(ref pf) = cache.prefetch {
                pf.wait_idle();
                let bank1 = pf.shared.banks[1].slots.lock().unwrap();
                for &e in &l1_targets {
                    assert!(
                        bank1
                            .iter()
                            .any(|&st| st == BankSlotState::Ready(pack_key(1, e))),
                        "expected medium-prompt prefetched layer-1 expert {e} Ready in transient bank 1"
                    );
                }
            }

            // Zero-I/O `BoundedExpertCache::hint_future_experts` works without increasing misses.
            let (_, misses_before, _) = cache.stats();
            let mut sm = [UNMAPPED_SLOT; 256];
            cache
                .ensure_experts_no_auto_prefetch(1, &[63], &mut sm)
                .unwrap();
            let (_, misses_after_load, _) = cache.stats();
            assert_eq!(misses_after_load, misses_before + 1);
            let shielded = cache.hint_future_experts(1, &[63, 14], PACER_DEFAULT_HORIZON_STEPS);
            assert_eq!(shielded, 1, "expert 63 is resident in persistent SLRU");
            let (_, misses_after_hint, _) = cache.stats();
            assert_eq!(
                misses_after_hint, misses_after_load,
                "hint_future_experts must perform zero SSD I/O"
            );
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn fifo_transfer_queue_stops_at_first_incomplete_and_drains_in_order() {
        let mut q: FifoTransferQueue<u32> = FifoTransferQueue::new();
        let mut done = [false; 5];
        assert_eq!(q.poll_completed(|&id| done[id as usize], |_| {}), 0);

        for id in 0..4u32 {
            q.push_back(id);
        }
        // Transfers 0 and 2 and 3 are complete, but transfer 1 is still in-flight!
        done[0] = true;
        done[2] = true;
        done[3] = true;

        let mut polled = Vec::new();
        let mut checked = 0usize;
        let drained = q.poll_completed(
            |&id| {
                checked += 1;
                done[id as usize]
            },
            |id| polled.push(id),
        );
        // Must drain 0, inspect 1 (incomplete -> STOP immediately without inspecting 2 or 3!).
        assert_eq!(drained, 1);
        assert_eq!(polled, vec![0]);
        assert_eq!(checked, 2, "FIFO poll must stop at first incomplete transfer");
        assert_eq!(q.len(), 3);

        // Next poll while 1 is still incomplete inspects only 1 and drains 0.
        checked = 0;
        let drained2 = q.poll_completed(
            |&id| {
                checked += 1;
                done[id as usize]
            },
            |id| polled.push(id),
        );
        assert_eq!(drained2, 0);
        assert_eq!(checked, 1);

        // Once transfer 1 completes, next poll drains 1, 2, 3 in strict FIFO order.
        done[1] = true;
        let drained3 = q.poll_completed(|&id| done[id as usize], |id| polled.push(id));
        assert_eq!(drained3, 3);
        assert_eq!(polled, vec![0, 1, 2, 3]);
        assert!(q.is_empty());
    }

    #[test]
    fn prefill_routing_histogram_seeds_top_experts_with_slow_ema_tiebreak_and_slru_lock() {
        assert!(parse_prefill_seed_slots("1"));
        assert!(parse_prefill_seed_slots("true"));
        assert!(!parse_prefill_seed_slots("0"));
        assert!(!parse_prefill_seed_slots("false"));

        // 40 layers, 1024 MiB proportion (1,180 slots -> 1,084 persistent, ~27/layer, slots >= 512 survive).
        let num_layers = 40usize;
        let max_slots = (1024 * 1024 * 1024) / EXPERT_STRIDE_BYTES;
        let mut policy = PartitionPolicy::new(num_layers, max_slots);
        let cap_l0 = policy.layer_slots[0].len(); // 28 slots in layer 0
        assert!(cap_l0 >= 20);

        // Set persisted slow_ema ranks for tie-breaking on layer 0:
        // Experts 50 and 51 will tie on prompt routing count (both 40), with expert 51 having higher slow_ema!
        policy.slow_ema[50] = 2.0;
        policy.slow_ema[51] = 7.5;

        let mut hist = PrefillRoutingHistogram::new(num_layers);
        hist.set_prefill_tokens(DEFAULT_PREFILL_SEED_MIN_TOKENS);
        // Layer 0: 35 distinct prompt experts routed; top `cap_l0` should win!
        // Make experts 100..(100 + cap_l0 - 1) strictly hottest (count 100..), then tie experts 50 & 51 at count 40
        // for the final boundary slot, plus cold noise experts 1..10 at count 5.
        for i in 0..(cap_l0 - 1) {
            hist.record_expert(0, (100 + i) as u16, 200 - (i as u32));
        }
        hist.record_expert(0, 50, 40);
        hist.record_expert(0, 51, 40); // higher slow_ema -> MUST win the boundary tie-break!
        for cold in 1..=10u16 {
            hist.record_expert(0, cold, 5);
        }

        // Simulate end-of-prefill state where `[0..512)` was cleared by streaming.
        policy.invalidate_slots_below(PREFILL_STREAM_SLOTS);
        let (to_load, already_res) = policy.plan_prefill_seed(&hist);
        assert_eq!(already_res, 0);
        assert_eq!(to_load.len(), cap_l0);

        // 1. Tie-break verification: expert 51 won over tied expert 50!
        assert!(
            policy.is_cached(0, 51),
            "tied expert 51 with higher slow_ema must win boundary SLRU slot"
        );
        assert!(
            !policy.is_cached(0, 50),
            "tied expert 50 with lower slow_ema must lose boundary SLRU slot"
        );
        for cold in 1..=10u16 {
            assert!(!policy.is_cached(0, cold));
        }

        // 2. Hottest prompt experts land in surviving `>= 512` slots and are locked in `SlotZone::Hot`!
        let surviving_l0 = policy.layer_slots[0]
            .iter()
            .filter(|ent| ent.slot >= PREFILL_STREAM_SLOTS)
            .count();
        assert!(surviving_l0 > 0);
        for i in 0..surviving_l0 {
            let e = (100 + i) as u16;
            let p_slot = policy.persistent_slot_of(0, e);
            assert!(
                p_slot >= PREFILL_STREAM_SLOTS,
                "hottest prompt expert {e} should land in surviving >= 512 slot (got {p_slot})"
            );
            assert_eq!(
                policy.slot_zone_of(0, e),
                Some(SlotZone::Hot),
                "seeded prompt expert {e} must be locked in SLRU Hot zone"
            );
            assert!(policy.is_hint_protected(0, e));
        }

        // 3. End-to-end BoundedExpertCache gating check (min_prefill_tokens & disable toggle).
        let Ok(ctx) = crate::metal::MetalContext::new() else {
            return;
        };
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let tmp = scratch_dir.join(format!("prefill_seed_test_{}.bin", std::process::id()));
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            let pat = vec![0x5Au8; EXPERT_STRIDE_BYTES];
            for e in [7u16, 12, 19] {
                f.seek(SeekFrom::Start((e as u64) * (EXPERT_STRIDE_BYTES as u64)))
                    .unwrap();
                f.write_all(&pat).unwrap();
            }
            f.flush().unwrap();
        }
        {
            let mut cache =
                BoundedExpertCache::open_with_layers(&tmp, 0, 4, 1, &ctx.device).unwrap();
            let mut small_hist = PrefillRoutingHistogram::new(4);
            small_hist.set_prefill_tokens(256); // < 512 threshold -> must skip!
            small_hist.record_tiles(0, &[7, 12, 19], &[30, 20, 10]);
            assert_eq!(
                cache.seed_from_prefill_histogram(&small_hist, DEFAULT_PREFILL_SEED_MIN_TOKENS),
                0
            );

            // Disabled via toggle (PUPS_PREFILL_SEED_SLOTS=0) -> returns 0 even at 512 tokens.
            small_hist.set_prefill_tokens(DEFAULT_PREFILL_SEED_MIN_TOKENS);
            cache.set_prefill_seed_enabled(false);
            assert_eq!(
                cache.seed_from_prefill_histogram(&small_hist, DEFAULT_PREFILL_SEED_MIN_TOKENS),
                0
            );

            // Enabled at >= 512 tokens -> seeds and loads all 3 experts cleanly!
            cache.set_prefill_seed_enabled(true);
            let seeded =
                cache.seed_from_prefill_histogram(&small_hist, DEFAULT_PREFILL_SEED_MIN_TOKENS);
            assert_eq!(seeded, 3);
            for e in [7u16, 12, 19] {
                assert!(cache.policy.is_cached(0, e));
                assert_eq!(cache.policy.slot_zone_of(0, e), Some(SlotZone::Hot));
            }
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn router_gap_bias_auto_default_zero_staggered_sampling_and_ratio_clamping() {
        assert_eq!(parse_expert_cache_bias("0.0"), Some(0.0));
        assert_eq!(parse_expert_cache_bias("0.25"), Some(0.25));
        assert_eq!(parse_expert_cache_bias("-0.5"), None);
        assert_eq!(parse_expert_cache_bias("nan"), None);

        // 1. Default 0.0 is disabled -> always returns 0.0 bias (100% bit-exact) and records nothing.
        let mut disabled = RouterGapBiasAuto::new(8, 0.0);
        assert!(!disabled.is_enabled());
        for step in 0..16 {
            for l in 0..8 {
                assert!(!disabled.record_flip_gap(step, l, 1.5));
                assert_eq!(disabled.layer_bias(l), 0.0);
            }
        }

        // 2. Staggered sampling triggers strictly every 8 steps where `(step + layer) % 8 == 0`.
        let mut bias = RouterGapBiasAuto::new(4, 0.2);
        assert!(bias.is_enabled());
        let mut recorded_steps_l0 = Vec::new();
        let mut recorded_steps_l3 = Vec::new();
        for step in 0..24 {
            if bias.record_flip_gap(step, 0, 1.0) {
                recorded_steps_l0.push(step);
            }
            if bias.record_flip_gap(step, 3, 1.0) {
                recorded_steps_l3.push(step);
            }
        }
        assert_eq!(recorded_steps_l0, vec![0, 8, 16]);
        assert_eq!(recorded_steps_l3, vec![5, 13, 21]);

        // 3. Per-layer ratio clamping to `[0.25, 3.0]` & exact `base_bias * r_l`:
        //    L0=0.1, L1=4.0, L2=4.0, L3=30.0 -> mean = 9.525:
        //    L0: 0.1 / 9.525 = 0.0105 -> clamps to 0.25
        //    L1, L2: 4.0 / 9.525 = 0.4199 -> unclamped interior
        //    L3: 30.0 / 9.525 = 3.1496 -> clamps to 3.0
        bias.reset();
        assert!(bias.record_flip_gap(0, 0, 0.1));
        assert!(bias.record_flip_gap(7, 1, 4.0));
        assert!(bias.record_flip_gap(6, 2, 4.0));
        assert!(bias.record_flip_gap(5, 3, 30.0));

        let r0 = bias.layer_ratio(0);
        let r1 = bias.layer_ratio(1);
        let r2 = bias.layer_ratio(2);
        let r3 = bias.layer_ratio(3);
        let expected_mean = (0.1f32 + 4.0 + 4.0 + 30.0) / 4.0;
        let expected_r1 = (4.0 / expected_mean).clamp(ROUTER_GAP_RATIO_MIN, ROUTER_GAP_RATIO_MAX);

        assert!((r0 - ROUTER_GAP_RATIO_MIN).abs() < 1e-6, "r0={r0}");
        assert!((r1 - expected_r1).abs() < 1e-5, "r1={r1} vs {expected_r1}");
        assert!((r2 - expected_r1).abs() < 1e-5, "r2={r2} vs {expected_r1}");
        assert!((r3 - ROUTER_GAP_RATIO_MAX).abs() < 1e-6, "r3={r3}");

        assert!((bias.layer_bias(0) - 0.2 * ROUTER_GAP_RATIO_MIN).abs() < 1e-6);
        assert!((bias.layer_bias(1) - 0.2 * expected_r1).abs() < 1e-6);
        assert!((bias.layer_bias(3) - 0.2 * ROUTER_GAP_RATIO_MAX).abs() < 1e-6);

        // 4. Critical flip gap computation (`l_{k-1} - l_k`) and 512-sample cap.
        let logits = [1.0f32, 9.0, 4.5, 8.0, 3.0, 7.25, 2.0, 6.0];
        // Sorted desc: 9.0, 8.0, 7.25, 6.0, 4.5, 3.0, 2.0, 1.0 -> top_k=3 => 7.25 - 6.0 = 1.25.
        let gap = compute_critical_flip_gap(&logits, 3).unwrap();
        assert!((gap - 1.25).abs() < 1e-6);

        bias.reset();
        for k in 0..600usize {
            let step = k * ROUTER_GAP_STAGGER_STRIDE; // (step + 0) % 8 == 0
            assert!(bias.record_from_logits(step, 0, &logits, 3).is_some());
        }
        assert_eq!(bias.sample_count(0), ROUTER_GAP_SAMPLE_CAP);
        assert!((bias.median_gap(0) - 1.25).abs() < 1e-6);
    }

    #[test]
    fn progressive_split_gu_dn_alignment_and_disjoint_slices() {
        assert_eq!(EXPERT_GU_BYTES, 606_208);
        assert_eq!(EXPERT_DN_BYTES, 303_104);
        assert_eq!(EXPERT_GU_BYTES + EXPERT_DN_BYTES, EXPERT_STRIDE_BYTES);
        assert_eq!(EXPERT_GU_BYTES % 4096, 0, "GU prefix must be 4KB page aligned");
        assert_eq!(EXPERT_DN_BYTES % 4096, 0, "DN suffix must be 4KB page aligned");
    }

    #[test]
    fn router_gap_bias_auto_compute_row_biases_arm_rows_and_row_shift() {
        // 1. Disabled controller always returns zeros.
        let disabled = RouterGapBiasAuto::new(4, 0.0);
        assert_eq!(
            disabled.compute_row_biases(0, &[0.95, 0.8, 0.2]),
            vec![0.0, 0.0, 0.0]
        );

        // 2. Enabled controller: verify exact armRows/rowShift formula & directional invariants.
        let mut bias = RouterGapBiasAuto::new(4, 0.2);
        assert!(bias.record_flip_gap(0, 0, 2.0));
        assert!(bias.record_flip_gap(7, 1, 2.0));
        // Unrecomputed `dirty == true` must still yield exact ratio 1.0 -> delta = 0.2.
        let probs = [0.20f32, 0.98, 0.95, 0.85, 0.80];
        let row_biases = bias.compute_row_biases(0, &probs);
        assert_eq!(row_biases.len(), probs.len());

        // Verify exact formula at every row.
        let delta = 0.2f32;
        let hi = delta.max(ROUTER_ROW_BIAS_SCALE_MAX);
        let mut reach = 1.0f32;
        for (r, &p) in probs.iter().enumerate() {
            let open = 1.15 - p.clamp(0.0, 1.0);
            let row_shift = 0.25 * (0.3 / (open * reach.max(0.05))).ln();
            let expected = (delta + row_shift).clamp(0.0, hi);
            assert!(
                (row_biases[r] - expected).abs() < 1e-6,
                "row {r}: got {} expected {expected}",
                row_biases[r]
            );
            reach *= p;
        }

        // Uncertain frontier row (r=0, p=0.20, reach=1.0) drops to 0.0!
        assert_eq!(row_biases[0], 0.0, "uncertain frontier row must drop toward 0");

        // High-confidence row (r=0, p=0.98) leans harder than base delta (0.2).
        let confident_first = bias.compute_row_biases(0, &[0.98, 0.98, 0.98]);
        assert!(
            confident_first[0] > delta,
            "high-confidence row must lean harder than delta ({} <= {delta})",
            confident_first[0]
        );

        // Tail row with low reach leans harder than an identical-probability frontier row.
        let tail_curve = bias.compute_row_biases(0, &[0.6, 0.6, 0.6, 0.6, 0.6, 0.6]);
        assert!(
            tail_curve[5] > tail_curve[0],
            "low-reach tail row ({}) must lean harder than frontier row ({})",
            tail_curve[5],
            tail_curve[0]
        );
    }

    #[test]
    fn post_layer_prefetch_gate_waits_for_layer_l_misses_and_freed_kv_slab_loan() {
        assert!(parse_post_layer_prefetch_env("1"));
        assert!(parse_post_layer_prefetch_env("true"));
        assert!(!parse_post_layer_prefetch_env("0"));
        assert!(!parse_post_layer_prefetch_env("false"));

        let Ok(ctx) = crate::metal::MetalContext::new() else {
            return;
        };
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let tmp = scratch_dir.join(format!("wave1_post_loan_{}.bin", std::process::id()));
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .unwrap();
            for l in 0..2u64 {
                for e in [1u64, 3, 5, 7] {
                    let off = l * (LAYER_EXPERTS_BYTES as u64) + e * (EXPERT_STRIDE_BYTES as u64);
                    f.seek(SeekFrom::Start(off)).unwrap();
                    let pat = vec![((l * 17 + e * 13 + 1) & 0xFF) as u8; EXPERT_STRIDE_BYTES];
                    f.write_all(&pat).unwrap();
                }
            }
            f.flush().unwrap();
        }

        {
            let mut cache =
                BoundedExpertCache::open_with_layers(&tmp, 0, 4, 1, &ctx.device).unwrap();
            cache.set_post_layer_prefetch_enabled(true);

            // 1. Freed-KV SLRU slab loan ceiling (75% of freed_bytes, whole expert slots).
            let base_bytes = cache.base_budget_bytes();
            let base_persist = cache.base_persistent_capacity();
            assert_eq!(cache.effective_budget_bytes(), base_bytes);
            assert_eq!(cache.loaned_budget_bytes(), 0);
            // Tiny freed amount (< 4/3 * EXPERT_STRIDE_BYTES) loans 0 bytes.
            assert_eq!(cache.loan_freed_bytes(500_000), 0);

            let freed = 64 * 1024 * 1024; // 64 MiB -> 75% ceiling = 48 MiB -> 55 expert slots
            let loaned = cache.loan_freed_bytes(freed);
            let max_allowed = (freed * SLAB_LOAN_FRACTION_NUM) / SLAB_LOAN_FRACTION_DEN;
            assert!(loaned > 0 && loaned <= max_allowed);
            assert_eq!(loaned % EXPERT_STRIDE_BYTES, 0);
            assert_eq!(cache.loaned_budget_bytes(), loaned);
            assert_eq!(cache.effective_budget_bytes(), base_bytes + loaned);
            assert_eq!(cache.loaned_slot_ceiling(), loaned / EXPERT_STRIDE_BYTES);
            if cache.absorb_bypass_enabled() {
                assert!(cache.persistent_capacity() > base_persist);
            }

            cache.restore_base_budget();
            assert_eq!(cache.loaned_budget_bytes(), 0);
            assert_eq!(cache.effective_budget_bytes(), base_bytes);
            assert_eq!(cache.persistent_capacity(), base_persist);

            // 2. Post-layer-L L+1 prefetch scheduling: while Layer 0's ColdMissPlan is in flight,
            //    a speculative Layer 1 prefetch waits on `layer_miss_gate` until `load_split_misses`
            //    drains Layer 0's mandatory misses, then loads Layer 1 cleanly!
            let mut sm_hit = [UNMAPPED_SLOT; 256];
            let miss_plan = cache.plan_split_experts(0, &[1, 3], &mut sm_hit).unwrap();
            assert!(miss_plan.has_misses);

            let waits_before = cache.post_layer_prefetch_waits();
            cache.trigger_prefetch(1, [5, 7, 0, 0], 2);
            // Give the background prefetch worker time to hit the gate while Layer 0 is pending.
            thread::sleep(Duration::from_millis(20));
            assert!(
                cache.post_layer_prefetch_waits() > waits_before,
                "L+1 speculative prefetch must wait on Layer L miss drain gate"
            );

            // Drain Layer 0 mandatory misses -> gate opens -> Layer 1 prefetch completes!
            cache.load_split_misses(miss_plan).unwrap();
            if let Some(ref pf) = cache.prefetch {
                pf.wait_idle();
                let bank1 = &pf.shared.banks[1];
                let slots1 = bank1.slots.lock().unwrap();
                for e in [5u16, 7] {
                    assert!(
                        slots1.contains(&BankSlotState::Ready(pack_key(1, e))),
                        "expected Layer 1 expert {e} Ready after Layer 0 miss gate drained"
                    );
                }
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }
}
