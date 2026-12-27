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

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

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

/// Default number of transformer layers when `BoundedExpertCache::open` is called without layer count.
const DEFAULT_NUM_LAYERS: usize = 40;

/// Number of transient bypass slots per parity bank (`2 * 48 = 96` total slots inside `slab_buf`).
const TRANSIENT_BANK_SLOTS: usize = 48;
const TRANSIENT_TOTAL_SLOTS: usize = 2 * TRANSIENT_BANK_SLOTS;

/// Maximum uncached experts queued per speculative Layer-`L+1` lookahead prefetch.
const PREFETCH_MAX_EXPERTS: usize = 32;

/// Default uncached experts queued per speculative Layer-`L+1` lookahead prefetch (overridable via `PUPS_EXPERT_PREFETCH_MAX`).
const DEFAULT_PREFETCH_MAX: usize = 16;

/// Default parallel NVMe queue depth (`QD=4`) for background speculative prefetch and async prefill streaming
/// (overridable via `PUPS_EXPERT_QD`).
const PREFETCH_QD: usize = 4;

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

fn effective_tinylfu_decay() -> u64 {
    std::env::var("PUPS_EXPERT_DECAY")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|d| d.max(512))
        .unwrap_or(TINYLFU_DECAY_INTERVAL)
}

fn tight_stale_admit_enabled() -> bool {
    std::env::var("PUPS_EXPERT_STALE_ADMIT")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true)
}

/// Maximum token rows evaluated in parallel during all-`T` router lookahead (`1..=8`).
const LOOKAHEAD_MAX_T: usize = 8;

/// Interval (in expert accesses) at which TinyLFU frequency counters are halved (`>>= 1`) to stay adaptive.
const TINYLFU_DECAY_INTERVAL: u64 = 16_384;

/// Hidden dimension of the MoE router projection `[256, 2048]` BF16.
const ROUTER_HIDDEN_DIM: usize = 2048;

/// Sentinel slot index for unmapped persistent experts.
const UNMAPPED_SLOT: u32 = u32::MAX;

/// Number of slots reserved as ping-pong `[0..256)` / `[256..512)` windows during `T >= 64` prefill.
const PREFILL_STREAM_SLOTS: u32 = 512;

/// Minimum total cache slots to trigger hybrid skip-cached prefill for persistent slots `>= 512`.
const PREFILL_HYBRID_MIN_SLOTS: usize = 2048;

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
    let mut done = 0usize;
    while done < total_bytes {
        let n = unsafe {
            libc::pread(
                fd,
                dst.as_mut_ptr().add(done) as *mut libc::c_void,
                total_bytes - done,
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
// Per-Layer Partitioned Exact W-TinyLFU Persistent Cache Policy
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct PersistSlot {
    slot: u32,
    expert: u16, // `u16::MAX` when free
    last_epoch: u64,
}

struct PartitionAccessPlan {
    hits: u64,
    misses: u64,
    /// `(expert_id, persistent_slot)` newly admitted into `layer_slots[layer]` (needs data loaded).
    admitted_misses: Vec<(u16, u32)>,
    /// `expert_id` bypassed by W-TinyLFU (routes to `transient_bank[layer & 1]`).
    bypassed_misses: Vec<u16>,
}

/// Exact per-layer partitioned W-TinyLFU metadata covering `[0..persist_cap)` of `slab_buf`.
struct PartitionPolicy {
    num_layers: usize,
    persist_cap: usize,
    layer_slots: Vec<Vec<PersistSlot>>,
    /// `O(1)` `(layer, expert) -> persistent_slot` lookup (`40 * 256 * 4 B = 40 KB`).
    layer_exp_to_slot: Vec<[u32; 256]>,
    /// `O(1)` per-layer 256-bit residency mask (`40 * 32 B = 1.28 KB`) for router lookahead.
    layer_cached_mask: Vec<[u64; 4]>,
    /// Decaying access frequency counters (`[num_layers * 256]` = `20 KB`), halved every `16,384` ops.
    freq: Vec<u16>,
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
                });
            }
            layer_slots.push(entries);
            total_assigned += cap_l;
        }
        debug_assert_eq!(total_assigned, persist_cap);

        Self {
            num_layers,
            persist_cap,
            layer_slots,
            layer_exp_to_slot: vec![[UNMAPPED_SLOT; 256]; num_layers],
            layer_cached_mask: vec![[0u64; 4]; num_layers],
            freq: vec![0u16; num_layers * 256],
            freq_ops: 0,
            epoch: 0,
        }
    }

    #[inline]
    fn freq_of(&self, layer: u16, expert: u16) -> u16 {
        let idx = (layer as usize) * 256 + (expert as usize);
        self.freq.get(idx).copied().unwrap_or(0)
    }

    #[inline]
    fn bump_freq(&mut self, layer: u16, expert: u16) -> u16 {
        let idx = (layer as usize) * 256 + (expert as usize);
        if idx >= self.freq.len() {
            self.freq.resize(((layer as usize) + 1) * 256, 0);
        }
        self.freq[idx] = self.freq[idx].saturating_add(1);
        let val = self.freq[idx];
        self.freq_ops += 1;
        if self.freq_ops.is_multiple_of(effective_tinylfu_decay()) {
            for c in &mut self.freq {
                *c >>= 1;
            }
        }
        val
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

    /// Resolve persistent hits, exact W-TinyLFU admissions, and transient bypasses for `layer`.
    fn plan_access(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> PartitionAccessPlan {
        let l = layer as usize;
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

            let f_new = self.bump_freq(layer, e);
            if l >= self.num_layers {
                misses += 1;
                bypassed_misses.push(e);
                continue;
            }

            let existing = self.layer_exp_to_slot[l][eu];
            if existing != UNMAPPED_SLOT {
                hits += 1;
                self.epoch += 1;
                let local_idx = (existing as usize) / self.num_layers;
                self.layer_slots[l][local_idx].last_epoch = self.epoch;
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
                self.layer_exp_to_slot[l][eu] = p_slot;
                self.layer_cached_mask[l][word] |= bit;
                slot_map[eu] = p_slot;
                admitted_misses.push((e, p_slot));
                continue;
            }

            // 2. Partition full: exact scan (27..115 entries, < 80 ns) for minimum `(freq, last_epoch)`
            //    non-pinned victim.
            let mut best_victim: Option<(usize, u16, u64)> = None;
            for (idx, ent) in self.layer_slots[l].iter().enumerate() {
                let ve = ent.expert as usize;
                if ve >= 256 {
                    continue;
                }
                if (pinned_mask[ve >> 6] & (1u64 << (ve & 63))) != 0 {
                    continue;
                }
                let vf = self.freq_of(layer, ent.expert);
                let is_better = match best_victim {
                    None => true,
                    Some((_, bf, bep)) => (vf, ent.last_epoch) < (bf, bep),
                };
                if is_better {
                    best_victim = Some((idx, vf, ent.last_epoch));
                }
            }

            // 3. W-TinyLFU admission gate:
            //    - Tight caches (`cap_l < 64`, e.g. 1024/1536 MiB): strict `f_new > f_victim`
            //      eliminates Belady cyclic thrashing under 43-expert T=8 verify bursts.
            //    - Roomy caches (`cap_l >= 64`, e.g. 4096 MiB = 115 slots/layer >> 43 experts):
            //      allow `f_new >= f_victim` or stale-epoch aging so domain shifts (code -> math -> prose)
            //      warm immediately without getting locked out by stale frequencies!
            let cap_l = self.layer_slots[l].len();
            let admit = if let Some((victim_idx, f_victim, v_epoch)) = best_victim {
                let stale_age = (cap_l as u64) * 16;
                let tight_stale_age = (self.num_layers as u64) * (cap_l as u64) * 6;
                let allow = if cap_l >= 64 {
                    f_new >= f_victim || self.epoch.saturating_sub(v_epoch) > stale_age
                } else if tight_stale_admit_enabled() {
                    f_new > f_victim
                        || (f_new >= 2 && self.epoch.saturating_sub(v_epoch) > tight_stale_age)
                } else {
                    f_new > f_victim
                };
                if allow { Some(victim_idx) } else { None }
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
                self.layer_exp_to_slot[l][eu] = victim_slot;
                self.layer_cached_mask[l][word] |= bit;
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

        // Pass 2: evict the global lowest-`(freq, last_epoch)` slot across all other layers.
        let mut best: Option<(usize, usize, u16, u64)> = None;
        for step in 0..self.num_layers {
            let ol = (start_other + step) % self.num_layers;
            if ol == cur {
                continue;
            }
            for (idx, ent) in self.layer_slots[ol].iter().enumerate() {
                if already_borrowed.contains(&ent.slot) {
                    continue;
                }
                let vf = self.freq_of(ol as u16, ent.expert);
                let is_better = match best {
                    None => true,
                    Some((_, _, bf, bep)) => (vf, ent.last_epoch) < (bf, bep),
                };
                if is_better {
                    best = Some((ol, idx, vf, ent.last_epoch));
                }
            }
        }

        if let Some((ol, idx, _, _)) = best {
            let ent = &mut self.layer_slots[ol][idx];
            let old_e = ent.expert as usize;
            let slot = ent.slot;
            if old_e < 256 {
                self.layer_exp_to_slot[ol][old_e] = UNMAPPED_SLOT;
                self.layer_cached_mask[ol][old_e >> 6] &= !(1u64 << (old_e & 63));
            }
            ent.expert = u16::MAX;
            ent.last_epoch = 0;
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
                if ent.slot >= threshold {
                    break;
                }
                if ent.expert != u16::MAX {
                    let e = ent.expert as usize;
                    if e < 256 {
                        self.layer_exp_to_slot[l][e] = UNMAPPED_SLOT;
                        self.layer_cached_mask[l][e >> 6] &= !(1u64 << (e & 63));
                    }
                    ent.expert = u16::MAX;
                    ent.last_epoch = 0;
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
}

struct TransientBank {
    slots: Mutex<[BankSlotState; TRANSIENT_BANK_SLOTS]>,
    cv: Condvar,
}

impl TransientBank {
    fn new() -> Self {
        Self {
            slots: Mutex::new([BankSlotState::Empty; TRANSIENT_BANK_SLOTS]),
            cv: Condvar::new(),
        }
    }
}

enum PrefetchKind {
    Explicit {
        experts: [u16; PREFETCH_MAX_EXPERTS],
        count: usize,
    },
    RouterLookahead {
        x_bf16: Vec<u16>,
        rows: usize,
        router_buf: MtlBuffer,
        router_byte_off: usize,
        cached_mask: [u64; 4],
    },
}

struct PrefetchRequest {
    next_layer: u16,
    kind: PrefetchKind,
    gen_id: u64,
}

/// Fast CPU BF16 weight-stationary `router_w [256, 2048] @ x [rows, 2048]` lookahead scorer.
/// Scores `1 <= rows <= 8` tokens in parallel, takes top-8 experts per token, filters out
/// cached Layer-`L+1` experts, and ranks up to 16 uncached experts by `(token_hit_count, max_logit)`.
fn score_router_lookahead_batch(
    x_bf16: &[u16],
    rows: usize,
    router_w: &[u16],
    cached_mask: &[u64; 4],
    pool: &rayon::ThreadPool,
) -> ([u16; PREFETCH_MAX_EXPERTS], usize) {
    let rows = rows.clamp(1, LOOKAHEAD_MAX_T);
    debug_assert!(x_bf16.len() >= rows * ROUTER_HIDDEN_DIM);
    debug_assert!(router_w.len() >= 256 * ROUTER_HIDDEN_DIM);

    let mut x_f32 = vec![0.0f32; rows * ROUTER_HIDDEN_DIM];
    for (dst, &b) in x_f32.iter_mut().zip(x_bf16[..rows * ROUTER_HIDDEN_DIM].iter()) {
        *dst = f32::from_bits((b as u32) << 16);
    }

    // Weight-stationary pass: read `router_w` (1 MB) ONCE across all `rows` tokens on 4 threads.
    let mut exp_logits = [[0.0f32; LOOKAHEAD_MAX_T]; 256];
    pool.install(|| {
        exp_logits
            .par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base_e = chunk_idx * 64;
                if rows == 1 {
                    let x0 = &x_f32[..ROUTER_HIDDEN_DIM];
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
                                let xr = &x_f32[t * ROUTER_HIDDEN_DIM..];
                                acc[t] += (w0 * xr[k] + w1 * xr[k + 1])
                                    + (w2 * xr[k + 2] + w3 * xr[k + 3]);
                            }
                            k += 4;
                        }
                        *out_row = acc;
                    }
                }
            });
    });

    // Top-8 per token, aggregate `(token_hit_count, max_logit)` across all uncached experts.
    let mut hit_counts = [0u16; 256];
    let mut max_logits = [f32::NEG_INFINITY; 256];
    for t in 0..rows {
        let mut scores = [(f32::NEG_INFINITY, 0u16); 256];
        for (e, slot) in scores.iter_mut().enumerate() {
            *slot = (exp_logits[e][t], e as u16);
        }
        scores.select_nth_unstable_by(7, |a, b| b.0.total_cmp(&a.0));
        for &(logit, e) in &scores[..8] {
            let eu = e as usize;
            let is_cached = (cached_mask[eu >> 6] & (1u64 << (eu & 63))) != 0;
            if !is_cached {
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
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));

    let mut out = [0u16; PREFETCH_MAX_EXPERTS];
    let count = ranked.len().min(effective_prefetch_max());
    for (dst, &(_, _, e)) in out.iter_mut().zip(ranked.iter().take(count)) {
        *dst = e;
    }
    (out, count)
}

struct PrefetchJobState {
    pending: Option<PrefetchRequest>,
    busy: bool,
    shutdown: bool,
}

struct PrefetchShared {
    slab: Arc<SlabBacking>,
    bank_bases: [usize; 2],
    banks: [TransientBank; 2],
    latest_gen: AtomicU64,
    job_mu: Mutex<PrefetchJobState>,
    job_cv: Condvar,
}

struct PrefetchEngine {
    shared: Arc<PrefetchShared>,
    handle: Option<JoinHandle<()>>,
}

impl PrefetchEngine {
    fn start(
        fd: libc::c_int,
        experts_base_offset: u64,
        slab: Arc<SlabBacking>,
        bank_bases: [usize; 2],
        io_pool: Arc<rayon::ThreadPool>,
    ) -> Self {
        assert!(
            (bank_bases[1] + TRANSIENT_BANK_SLOTS) * EXPERT_STRIDE_BYTES <= slab.len(),
            "Transient bypass banks exceed slab_buf capacity"
        );
        let shared = Arc::new(PrefetchShared {
            slab,
            bank_bases,
            banks: [TransientBank::new(), TransientBank::new()],
            latest_gen: AtomicU64::new(0),
            job_mu: Mutex::new(PrefetchJobState {
                pending: None,
                busy: false,
                shutdown: false,
            }),
            job_cv: Condvar::new(),
        });

        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("pup-expert-prefetch".to_string())
            .spawn(move || {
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
                        continue;
                    }

                    let (experts, count) = match req.kind {
                        PrefetchKind::Explicit { experts, count } => (experts, count),
                        PrefetchKind::RouterLookahead {
                            x_bf16,
                            rows,
                            router_buf,
                            router_byte_off,
                            cached_mask,
                        } => {
                            let need_bytes = 256 * ROUTER_HIDDEN_DIM * 2;
                            if router_byte_off + need_bytes > router_buf.len() {
                                continue;
                            }
                            let router_w = unsafe {
                                std::slice::from_raw_parts(
                                    (router_buf.contents_ptr() as *const u8).add(router_byte_off)
                                        as *const u16,
                                    256 * ROUTER_HIDDEN_DIM,
                                )
                            };
                            score_router_lookahead_batch(
                                &x_bf16,
                                rows,
                                router_w,
                                &cached_mask,
                                &io_pool,
                            )
                        }
                    };

                    if count == 0 || worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                        continue;
                    }

                    let bank_idx = (next_layer as usize) & 1;
                    let bank = &worker_shared.banks[bank_idx];
                    let bank_base = worker_shared.bank_bases[bank_idx];

                    // Reclaim stale slots from older layers in `bank_idx` and deduplicate against
                    // anything already `Loading`, `Ready`, or `Pinned` for `next_layer`.
                    let to_fetch: Vec<u16> = {
                        let mut slots = bank.slots.lock().unwrap();
                        if worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                            continue;
                        }
                        for st in slots.iter_mut() {
                            match *st {
                                BankSlotState::Ready(k) | BankSlotState::Pinned(k)
                                    if unpack_layer(k) != next_layer =>
                                {
                                    *st = BankSlotState::Empty;
                                }
                                _ => {}
                            }
                        }
                        let mut filtered = Vec::with_capacity(count);
                        for &e in &experts[..count.min(PREFETCH_MAX_EXPERTS)] {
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
                            if !already && !filtered.contains(&e) {
                                filtered.push(e);
                            }
                        }
                        filtered
                    };

                    if to_fetch.is_empty() {
                        continue;
                    }

                    // QD=4 parallel direct-to-slab `F_NOCACHE` pread into `transient_bank[next_layer & 1]`.
                    let next_idx = AtomicUsize::new(0);
                    let n_workers = to_fetch.len().min(PREFETCH_QD);
                    let base_addr = worker_shared.slab.base_ptr() as usize;

                    io_pool.install(|| {
                        (0..n_workers).into_par_iter().for_each(|_| {
                            loop {
                                if worker_shared.latest_gen.load(Ordering::Acquire) != gen_id {
                                    break;
                                }
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= to_fetch.len() {
                                    break;
                                }
                                let e = to_fetch[idx];
                                let key = pack_key(next_layer, e);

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
                                    next_layer,
                                    e,
                                    dst,
                                )
                                .is_ok();

                                let mut slots = bank.slots.lock().unwrap();
                                slots[s] = if ok {
                                    BankSlotState::Ready(key)
                                } else {
                                    BankSlotState::Empty
                                };
                                bank.cv.notify_all();
                            }
                        });
                    });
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
    }

    /// Cancel any pending work, wait for all in-flight `QD=4` workers to go idle, and clear both
    /// transient banks to `Empty` (used before double-buffered prefill streaming).
    fn cancel_and_drain(&self) {
        self.shared.latest_gen.fetch_add(1, Ordering::AcqRel);
        {
            let mut st = self.shared.job_mu.lock().unwrap();
            st.pending = None;
            while st.busy {
                st = self.shared.job_cv.wait(st).unwrap();
            }
        }
        for bank in &self.shared.banks {
            let mut slots = bank.slots.lock().unwrap();
            *slots = [BankSlotState::Empty; TRANSIENT_BANK_SLOTS];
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
        let gen_id = self.shared.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let mut st = self.shared.job_mu.lock().unwrap();
        st.pending = Some(PrefetchRequest {
            next_layer,
            kind: PrefetchKind::Explicit {
                experts: arr,
                count: n,
            },
            gen_id,
        });
        st.busy = true;
        self.shared.job_cv.notify_one();
    }

    /// Enqueue a zero-main-thread-cost all-`T` router-guided lookahead prefetch for `next_layer`.
    fn submit_router_lookahead_batch(
        &self,
        next_layer: u16,
        x_bf16: Vec<u16>,
        rows: usize,
        router_buf: MtlBuffer,
        router_byte_off: usize,
        cached_mask: [u64; 4],
    ) {
        let gen_id = self.shared.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let mut st = self.shared.job_mu.lock().unwrap();
        st.pending = Some(PrefetchRequest {
            next_layer,
            kind: PrefetchKind::RouterLookahead {
                x_bf16,
                rows,
                router_buf,
                router_byte_off,
                cached_mask,
            },
            gen_id,
        });
        st.busy = true;
        self.shared.job_cv.notify_one();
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

// =============================================================================
// Bounded Per-Layer W-TinyLFU + Ping-Pong Bypass + Prefetch + Async Prefill Cache
// =============================================================================

/// Hard-bounded fixed-RAM Metal slab pool (`--expert-cache-mib`) with per-layer partitioned
/// exact W-TinyLFU persistent slots, 96-slot ping-pong transient bypass banks, all-`T` `QD=4`
/// direct-to-slab router lookahead prefetching, and double-buffered async prefill streaming.
pub struct BoundedExpertCache {
    fd: libc::c_int,
    experts_base_offset: u64,
    num_layers: usize,
    slab_buf: MtlBuffer,
    slab_backing: Arc<SlabBacking>,
    max_slots: usize,
    bank_bases: [usize; 2],
    policy: PartitionPolicy,
    predictor: TransitionPredictor,
    last_layer: Option<u16>,
    last_top1: Option<u16>,
    has_router_lookahead: AtomicBool,
    io_pool: Arc<rayon::ThreadPool>,
    prefetch: Option<PrefetchEngine>,
    prefill_stream_active: bool,
    inflight_prefill: Option<InflightPrefill>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub prefetch_hits: AtomicU64,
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
        let policy = PartitionPolicy::new(num_layers, max_slots);
        let bank_bases = [policy.persist_cap, policy.persist_cap + TRANSIENT_BANK_SLOTS];

        let io_pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(effective_prefetch_qd())
                .thread_name(|i| format!("pup-nvme-io-{i}"))
                .build()
                .map_err(|e| anyhow!("Failed to create NVMe I/O thread pool: {e}"))?,
        );

        let prefetch = Some(PrefetchEngine::start(
            fd,
            experts_base_offset,
            Arc::clone(&slab_backing),
            bank_bases,
            Arc::clone(&io_pool),
        ));

        Ok(Self {
            fd,
            experts_base_offset,
            num_layers: num_layers.max(1),
            slab_buf,
            slab_backing,
            max_slots,
            bank_bases,
            policy,
            predictor: TransitionPredictor::new(num_layers),
            last_layer: None,
            last_top1: None,
            has_router_lookahead: AtomicBool::new(false),
            io_pool,
            prefetch,
            prefill_stream_active: false,
            inflight_prefill: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
        })
    }

    pub fn slab_buf(&self) -> &MtlBuffer {
        &self.slab_buf
    }

    pub fn capacity_bytes(&self) -> usize {
        self.max_slots * EXPERT_STRIDE_BYTES
    }

    /// Submit a zero-stall all-`T` router-guided lookahead prefetch for `next_layer`:
    /// scores up to `t_len.min(8)` token rows against `W_router[next_layer]` on 4 worker threads,
    /// ranks uncached experts by `(token_hit_count, max_logit)`, and prefetches up to 16 experts
    /// with `QD=4` directly into `transient_bank[next_layer & 1]` inside `slab_buf`.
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
        let x_copy = x_mixed_bf16[..rows * ROUTER_HIDDEN_DIM].to_vec();
        pf.submit_router_lookahead_batch(
            next_layer,
            x_copy,
            rows,
            shared_buf.clone(),
            next_router_byte_off,
            cached_mask,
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

    /// Submit a speculative background prefetch for up to 4 predicted `next_layer` experts.
    pub fn trigger_prefetch(&self, next_layer: u16, experts: [u16; 4], count: usize) {
        if let Some(ref pf) = self.prefetch {
            pf.submit(next_layer, experts, count);
        }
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

    fn ensure_experts_inner(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
        run_transition_fallback: bool,
    ) -> Result<()> {
        if self.prefill_stream_active {
            self.end_prefill_stream();
        }

        // 1. Preempt any unstarted prefetch reads so workers stop claiming new slots in `bank`.
        if let Some(ref pf) = self.prefetch {
            pf.cancel_pending();
        }

        // 2. Update online transition predictor for `(prev_layer, prev_top1) -> (layer, top2)`.
        if let (Some(prev_l), Some(prev_e)) = (self.last_layer, self.last_top1)
            && layer == prev_l.saturating_add(1)
            && !unique_experts.is_empty()
        {
            self.predictor.observe(prev_l, prev_e, unique_experts);
        }

        // 3. Per-layer exact W-TinyLFU hit/admit/bypass planning.
        let plan = self.policy.plan_access(layer, unique_experts, slot_map);
        self.hits.fetch_add(plan.hits, Ordering::Relaxed);
        self.misses.fetch_add(plan.misses, Ordering::Relaxed);

        let base_ptr = self.slab_buf.contents_ptr() as *mut u8;
        let bank_idx = (layer as usize) & 1;
        let bank_base = self.bank_bases[bank_idx];

        let mut to_load: Vec<(u16, u32)> = Vec::new();
        let mut inflight_admitted: Vec<(u16, usize, u32)> = Vec::new();
        let mut inflight_bypassed: Vec<(u16, usize)> = Vec::new();

        if !plan.admitted_misses.is_empty() || !plan.bypassed_misses.is_empty() {
            let mut ready_promote_copies: Vec<(usize, u32)> = Vec::new();
            let mut cold_bypassed: Vec<u16> = Vec::new();
            let mut inflight_slot_mask = [false; TRANSIENT_BANK_SLOTS];

            // 4a. Match misses against `READY` / `LOADING` prefetched slots in `transient_bank[layer & 1]`.
            if let Some(ref pf) = self.prefetch {
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();

                // Reclaim stale slots from older layers; demote same-layer `Pinned` -> `Ready`.
                for st in slots.iter_mut() {
                    match *st {
                        BankSlotState::Ready(k) | BankSlotState::Pinned(k)
                            if unpack_layer(k) != layer =>
                        {
                            *st = BankSlotState::Empty;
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
                        slots[s] = BankSlotState::Pinned(key);
                        ready_promote_copies.push((s, p_slot));
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    } else if let Some(s) = slots
                        .iter()
                        .position(|&st| st == BankSlotState::Loading(key))
                    {
                        inflight_slot_mask[s] = true;
                        inflight_admitted.push((e, s, p_slot));
                    } else {
                        to_load.push((e, p_slot));
                    }
                }

                // Bypassed misses (point directly at transient slot: ZERO `memcpy` on prefetch hit!):
                for &e in &plan.bypassed_misses {
                    let key = pack_key(layer, e);
                    if let Some(s) = slots.iter().position(|&st| st == BankSlotState::Ready(key)) {
                        slots[s] = BankSlotState::Pinned(key);
                        slot_map[e as usize] = (bank_base + s) as u32;
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    } else if let Some(s) = slots
                        .iter()
                        .position(|&st| st == BankSlotState::Loading(key))
                    {
                        inflight_slot_mask[s] = true;
                        slot_map[e as usize] = (bank_base + s) as u32;
                        inflight_bypassed.push((e, s));
                    } else {
                        cold_bypassed.push(e);
                    }
                }

                // Reclaim any remaining unneeded `Ready` slots in `bank` to maximize contiguous `Empty` runs.
                for (s, st) in slots.iter_mut().enumerate() {
                    if !inflight_slot_mask[s] && matches!(*st, BankSlotState::Ready(_)) {
                        *st = BankSlotState::Empty;
                    }
                }
            } else {
                to_load.extend_from_slice(&plan.admitted_misses);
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
                    let mut slots = pf.shared.banks[bank_idx].slots.lock().unwrap();
                    for &(s, _) in &ready_promote_copies {
                        slots[s] = BankSlotState::Empty;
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
                                    slot_map[e as usize] = phys;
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
                    slot_map[e as usize] = b_slot;
                    to_load.push((e, b_slot));
                }
            }
        }

        // 5. Sort remaining cold `to_load` by ascending expert ID, coalesce adjacent `(e, slot)`
        //    runs into multi-expert `pread`s, and run single-run directly on calling thread.
        if !to_load.is_empty() {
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
                runs.par_iter()
                    .try_for_each(|&(start_e, start_slot, cnt)| -> Result<()> {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (base_addr + (start_slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                                cnt * EXPERT_STRIDE_BYTES,
                            )
                        };
                        pread_expert_run(fd, experts_base, layer, start_e, cnt, dst)
                    })?;
            }
        }

        // 6. Wait for any in-flight `LOADING` prefetch hits (overlapped with Step 5 cold reads!).
        if (!inflight_admitted.is_empty() || !inflight_bypassed.is_empty())
            && let Some(ref pf) = self.prefetch
        {
            let mut post_copies: Vec<(usize, u32)> = Vec::new();
            let mut fallback_loads: Vec<(u16, u32)> = Vec::new();
            {
                let bank = &pf.shared.banks[bank_idx];
                let mut slots = bank.slots.lock().unwrap();
                while inflight_bypassed
                    .iter()
                    .any(|&(_, s)| matches!(slots[s], BankSlotState::Loading(_)))
                    || inflight_admitted
                        .iter()
                        .any(|&(_, s, _)| matches!(slots[s], BankSlotState::Loading(_)))
                {
                    slots = bank.cv.wait(slots).unwrap();
                }

                for &(e, s) in &inflight_bypassed {
                    let key = pack_key(layer, e);
                    if slots[s] == BankSlotState::Ready(key) {
                        slots[s] = BankSlotState::Pinned(key);
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        slots[s] = BankSlotState::Pinned(key);
                        fallback_loads.push((e, (bank_base + s) as u32));
                    }
                }
                for &(e, s, p_slot) in &inflight_admitted {
                    let key = pack_key(layer, e);
                    if slots[s] == BankSlotState::Ready(key) {
                        slots[s] = BankSlotState::Pinned(key);
                        post_copies.push((s, p_slot));
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        fallback_loads.push((e, p_slot));
                    }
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
                let mut slots = pf.shared.banks[bank_idx].slots.lock().unwrap();
                for &(s, _) in &post_copies {
                    slots[s] = BankSlotState::Empty;
                }
            }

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

        // 7. Record current layer state and (only if router lookahead isn't active) run transition fallback.
        self.last_layer = Some(layer);
        self.last_top1 = unique_experts.first().copied();

        if run_transition_fallback
            && ((layer as usize) + 1) < self.num_layers
            && !unique_experts.is_empty()
            && unique_experts.len() <= 64
        {
            let (preds, count) = self.predict_next_experts(layer, unique_experts);
            if count > 0 {
                self.trigger_prefetch(layer + 1, preds, count);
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
        if let Some(prev) = self.inflight_prefill.take() {
            let _ = prev.handle.join();
        }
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

        if self.max_slots >= PREFILL_HYBRID_MIN_SLOTS {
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

        let handle = thread::Builder::new()
            .name(format!("pup-prefill-l{layer}"))
            .spawn(move || -> Result<()> {
                if runs.is_empty() {
                    return Ok(());
                }
                let base_addr = slab.base_ptr() as usize;
                io_pool.install(|| {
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

    /// Fraction of misses satisfied by speculative Layer-`L+1` prefetch (`prefetch_hits / misses`).
    pub fn prefetch_hit_rate(&self) -> f64 {
        let m = self.misses.load(Ordering::Relaxed);
        if m == 0 {
            0.0
        } else {
            (self.prefetch_hits.load(Ordering::Relaxed) as f64) / (m as f64)
        }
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
        // Join async prefill stream and background prefetch workers BEFORE closing `self.fd`.
        self.end_prefill_stream();
        self.prefetch.take();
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
            let engine = PrefetchEngine::start(fd, 0, Arc::clone(&slab), bank_bases, pool);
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
}
