//! Expert weight storage for `Pack-of-Pups` MoE layers:
//! - `Resident`: zero-copy `mmap` (`newBufferWithBytesNoCopy`) of all 40 layers (`9.31 GB`, max speed).
//! - `BoundedSlru`: hard-bounded fixed-size Metal slab pool (`--expert-cache-mib`) streaming
//!   individual `909,312`-byte `ExpertPacked` records via `F_NOCACHE` `pread` (0 OS page-cache bloat,
//!   runs 35B MoE in `< 8 GB` total RAM!) with an online Layer-`L -> L+1` transition predictor
//!   and background single-worker 4-slot prefetch staging buffer (`3.6 MB` host RAM) that hides
//!   cold-miss NVMe latency behind GPU execution.

use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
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

/// Number of host staging slots for speculative Layer-`L+1` expert prefetch (`4 * 909,312 B = 3.64 MB`).
const PREFETCH_SLOTS: usize = 4;

/// Sentinel packed key indicating an empty or in-progress staging slot.
const EMPTY_SLOT_KEY: u32 = u32::MAX;

#[inline]
fn pack_key(layer: u16, expert: u16) -> u32 {
    ((layer as u32) << 16) | (expert as u32)
}

#[inline]
fn unpack_layer(packed: u32) -> u16 {
    (packed >> 16) as u16
}

fn pread_expert(
    fd: libc::c_int,
    experts_base_offset: u64,
    layer: u16,
    expert: u16,
    dst: &mut [u8],
) -> Result<()> {
    debug_assert_eq!(dst.len(), EXPERT_STRIDE_BYTES);
    let file_off = experts_base_offset
        + (layer as u64) * (LAYER_EXPERTS_BYTES as u64)
        + (expert as u64) * (EXPERT_STRIDE_BYTES as u64);
    let mut done = 0usize;
    while done < EXPERT_STRIDE_BYTES {
        let n = unsafe {
            libc::pread(
                fd,
                dst.as_mut_ptr().add(done) as *mut libc::c_void,
                EXPERT_STRIDE_BYTES - done,
                (file_off as libc::off_t) + (done as libc::off_t),
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pread failed for layer={layer} expert={expert}: {err}");
        }
        if n == 0 {
            bail!("Unexpected EOF on pread for layer={layer} expert={expert}");
        }
        done += n as usize;
    }
    Ok(())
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
            self.co_next.resize(prev_layer + 1, [TransEntry::default(); 256]);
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
// Background Single-Worker 4-Slot Staging Prefetcher (3.64 MB host RAM)
// =============================================================================

struct StagingSlot {
    key: Option<(u16, u16)>,
    data: Vec<u8>,
}

#[derive(Clone, Copy)]
struct PrefetchRequest {
    next_layer: u16,
    experts: [u16; 4],
    count: usize,
    gen_id: u64,
}

struct PrefetchJobState {
    pending: Option<PrefetchRequest>,
    busy: bool,
    shutdown: bool,
}

struct PrefetchShared {
    slot_keys: [AtomicU32; PREFETCH_SLOTS],
    slots: [Mutex<StagingSlot>; PREFETCH_SLOTS],
    latest_gen: AtomicU64,
    job_mu: Mutex<PrefetchJobState>,
    job_cv: Condvar,
}

struct PrefetchEngine {
    shared: Arc<PrefetchShared>,
    handle: Option<JoinHandle<()>>,
}

impl PrefetchEngine {
    fn start(fd: libc::c_int, experts_base_offset: u64) -> Self {
        let shared = Arc::new(PrefetchShared {
            slot_keys: std::array::from_fn(|_| AtomicU32::new(EMPTY_SLOT_KEY)),
            slots: std::array::from_fn(|_| {
                Mutex::new(StagingSlot {
                    key: None,
                    data: vec![0u8; EXPERT_STRIDE_BYTES],
                })
            }),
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
                let mut rr: usize = 0;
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

                    for i in 0..req.count.min(4) {
                        // Preempt immediately if the main thread moved on to a newer layer.
                        if worker_shared.latest_gen.load(Ordering::Acquire) != req.gen_id {
                            break;
                        }
                        let e = req.experts[i];
                        let target = pack_key(req.next_layer, e);

                        // Skip if already staged in any slot.
                        if worker_shared
                            .slot_keys
                            .iter()
                            .any(|k| k.load(Ordering::Acquire) == target)
                        {
                            continue;
                        }

                        // Pick a victim staging slot: prefer empty, else from another layer, else round-robin.
                        let slot_idx = (0..PREFETCH_SLOTS)
                            .find(|&s| {
                                worker_shared.slot_keys[s].load(Ordering::Acquire) == EMPTY_SLOT_KEY
                            })
                            .or_else(|| {
                                (0..PREFETCH_SLOTS).find(|&s| {
                                    let k = worker_shared.slot_keys[s].load(Ordering::Acquire);
                                    k != EMPTY_SLOT_KEY && unpack_layer(k) != req.next_layer
                                })
                            })
                            .unwrap_or_else(|| {
                                let s = rr % PREFETCH_SLOTS;
                                rr = rr.wrapping_add(1);
                                s
                            });

                        // Invalidate slot key before reading so `take_into` never contends on disk I/O.
                        let mut guard = worker_shared.slots[slot_idx].lock().unwrap();
                        worker_shared.slot_keys[slot_idx].store(EMPTY_SLOT_KEY, Ordering::Release);
                        guard.key = None;

                        if pread_expert(fd, experts_base_offset, req.next_layer, e, &mut guard.data)
                            .is_ok()
                        {
                            guard.key = Some((req.next_layer, e));
                            worker_shared.slot_keys[slot_idx].store(target, Ordering::Release);
                        }
                    }
                }
            })
            .expect("Failed to spawn pup-expert-prefetch thread");

        Self {
            shared,
            handle: Some(handle),
        }
    }

    /// Enqueue a speculative prefetch request for `next_layer` (overwrites any unstarted stale request).
    fn submit(&self, next_layer: u16, experts: [u16; 4], count: usize) {
        if count == 0 {
            return;
        }
        let gen_id = self.shared.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let mut st = self.shared.job_mu.lock().unwrap();
        st.pending = Some(PrefetchRequest {
            next_layer,
            experts,
            count: count.min(4),
            gen_id,
        });
        st.busy = true;
        self.shared.job_cv.notify_one();
    }

    /// Non-blocking check for `(layer, expert)` in the 4-slot staging buffer.
    /// If ready, copies the `909,312`-byte slab directly into `dst` and frees the staging slot.
    fn take_into(&self, layer: u16, expert: u16, dst: &mut [u8]) -> bool {
        let target = pack_key(layer, expert);
        for s in 0..PREFETCH_SLOTS {
            if self.shared.slot_keys[s].load(Ordering::Acquire) == target
                && let Ok(mut guard) = self.shared.slots[s].try_lock()
                && guard.key == Some((layer, expert))
            {
                dst.copy_from_slice(&guard.data);
                guard.key = None;
                self.shared.slot_keys[s].store(EMPTY_SLOT_KEY, Ordering::Release);
                return true;
            }
        }
        false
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
// Bounded 2-Segment SLRU Expert Cache + Speculative Layer-(L+1) Prefetch
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    Probationary,
    Protected,
}

#[derive(Debug, Clone, Copy)]
struct SlotEntry {
    key: (u16, u16), // (layer, expert_id)
    segment: Segment,
    last_epoch: u64,
}

/// Hard-bounded 2-segment SLRU slab pool over a single `StorageModeShared` Metal buffer,
/// augmented with an online Layer-`L -> L+1` transition predictor and background 4-slot prefetcher.
pub struct BoundedExpertCache {
    fd: libc::c_int,
    experts_base_offset: u64,
    num_layers: usize,
    slab_buf: MtlBuffer,
    max_slots: usize,
    protected_cap: usize,
    protected_len: usize,
    map: HashMap<(u16, u16), u32>,
    slots: Vec<Option<SlotEntry>>,
    free_slots: Vec<u32>,
    prob_q: VecDeque<(u32, u64)>,
    prot_q: VecDeque<(u32, u64)>,
    epoch: u64,
    predictor: TransitionPredictor,
    last_layer: Option<u16>,
    last_top1: Option<u16>,
    prefetch: Option<PrefetchEngine>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub prefetch_hits: AtomicU64,
}

/// Alias for `BoundedExpertCache` matching Wave-2 naming.
pub type BoundedSlruExpertCache = BoundedExpertCache;

impl BoundedExpertCache {
    /// Open a bounded SLRU expert cache with default layer count (`40`).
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

    /// Open a bounded SLRU expert cache sized for `num_layers` transformer layers.
    pub fn open_with_layers(
        pupbin_path: &Path,
        experts_base_offset: u64,
        num_layers: usize,
        cache_mib: usize,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        let min_slots = 512usize; // At least 2 full layers (465 MB) so prefill never thrashes within 1 layer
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
        let free_slots = (0..max_slots as u32).rev().collect();
        let protected_cap = (max_slots * 7) / 10;
        let prefetch = Some(PrefetchEngine::start(fd, experts_base_offset));

        Ok(Self {
            fd,
            experts_base_offset,
            num_layers,
            slab_buf,
            max_slots,
            protected_cap,
            protected_len: 0,
            map: HashMap::with_capacity(max_slots * 2),
            slots: vec![None; max_slots],
            free_slots,
            prob_q: VecDeque::with_capacity(max_slots),
            prot_q: VecDeque::with_capacity(max_slots),
            epoch: 0,
            predictor: TransitionPredictor::new(num_layers),
            last_layer: None,
            last_top1: None,
            prefetch,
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

    fn evict_one(&mut self, pinned_layer: u16, pinned_experts: &[u16]) -> Result<u32> {
        // First try probationary queue (oldest non-stale, non-pinned entry)
        while let Some((slot, ep)) = self.prob_q.pop_front() {
            if let Some(ent) = self.slots[slot as usize]
                && ent.segment == Segment::Probationary
                && ent.last_epoch == ep
            {
                if ent.key.0 == pinned_layer && pinned_experts.contains(&ent.key.1) {
                    self.prob_q.push_back((slot, ep));
                    continue;
                }
                self.map.remove(&ent.key);
                self.slots[slot as usize] = None;
                return Ok(slot);
            }
        }
        // Fall back to protected queue
        while let Some((slot, ep)) = self.prot_q.pop_front() {
            if let Some(ent) = self.slots[slot as usize]
                && ent.segment == Segment::Protected
                && ent.last_epoch == ep
            {
                if ent.key.0 == pinned_layer && pinned_experts.contains(&ent.key.1) {
                    self.prot_q.push_back((slot, ep));
                    continue;
                }
                self.map.remove(&ent.key);
                self.slots[slot as usize] = None;
                self.protected_len = self.protected_len.saturating_sub(1);
                return Ok(slot);
            }
        }
        Err(anyhow!("BoundedExpertCache exhausted: all slots pinned"))
    }

    fn demote_one_protected(&mut self) {
        while let Some((slot, ep)) = self.prot_q.pop_front() {
            if let Some(ent) = self.slots[slot as usize].as_mut()
                && ent.segment == Segment::Protected
                && ent.last_epoch == ep
            {
                self.epoch += 1;
                ent.segment = Segment::Probationary;
                ent.last_epoch = self.epoch;
                self.protected_len = self.protected_len.saturating_sub(1);
                self.prob_q.push_back((slot, self.epoch));
                break;
            }
        }
    }

    /// Predict up to 4 uncached expert IDs for `layer + 1` given `active_experts` resolved at `layer`.
    pub fn predict_next_experts(&self, layer: u16, active_experts: &[u16]) -> ([u16; 4], usize) {
        self.predictor
            .predict(layer, active_experts, |nl, e| self.map.contains_key(&(nl, e)))
    }

    /// Submit a speculative background prefetch for up to 4 predicted `next_layer` experts.
    pub fn trigger_prefetch(&self, next_layer: u16, experts: [u16; 4], count: usize) {
        if let Some(ref pf) = self.prefetch {
            pf.submit(next_layer, experts, count);
        }
    }

    /// Ensure every expert in `unique_experts` for `layer` is resident in `slab_buf`,
    /// installing any hit from the background prefetch staging buffer via `memcpy` and
    /// issuing parallel `F_NOCACHE` `pread`s for remaining cold misses, then updates the
    /// online transition predictor and dispatches speculative prefetch for `layer + 1`.
    pub fn ensure_experts(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> Result<()> {
        // 1. Update online transition predictor for `(prev_layer, prev_top1) -> (layer, top2)`.
        if let (Some(prev_l), Some(prev_e)) = (self.last_layer, self.last_top1)
            && layer == prev_l.saturating_add(1)
            && !unique_experts.is_empty()
        {
            self.predictor.observe(prev_l, prev_e, unique_experts);
        }

        // 2. Resolve hits, staging-buffer prefetch hits, and cold misses.
        let base_ptr = self.slab_buf.contents_ptr() as *mut u8;
        let mut to_load: Vec<(u16, u32)> = Vec::new();
        for &e in unique_experts {
            let key = (layer, e);
            if let Some(&slot) = self.map.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.epoch += 1;
                let ep = self.epoch;
                let entry = self.slots[slot as usize].as_mut().unwrap();
                entry.last_epoch = ep;
                if entry.segment == Segment::Probationary {
                    entry.segment = Segment::Protected;
                    self.protected_len += 1;
                    self.prot_q.push_back((slot, ep));
                    if self.protected_len > self.protected_cap {
                        self.demote_one_protected();
                    }
                } else {
                    self.prot_q.push_back((slot, ep));
                }
                slot_map[e as usize] = slot;
            } else {
                self.misses.fetch_add(1, Ordering::Relaxed);
                let slot = if let Some(s) = self.free_slots.pop() {
                    s
                } else {
                    self.evict_one(layer, unique_experts)?
                };
                self.epoch += 1;
                let ep = self.epoch;
                self.slots[slot as usize] = Some(SlotEntry {
                    key,
                    segment: Segment::Probationary,
                    last_epoch: ep,
                });
                self.map.insert(key, slot);
                self.prob_q.push_back((slot, ep));
                slot_map[e as usize] = slot;

                // Fast path: check 4-slot background prefetch staging buffer before issuing NVMe pread.
                let dst_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        base_ptr.add((slot as usize) * EXPERT_STRIDE_BYTES),
                        EXPERT_STRIDE_BYTES,
                    )
                };
                let staged_hit = self
                    .prefetch
                    .as_ref()
                    .is_some_and(|pf| pf.take_into(layer, e, dst_slice));
                if staged_hit {
                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    to_load.push((e, slot));
                }
            }
        }

        // 3. Issue parallel `F_NOCACHE` `pread`s for any cold misses not covered by staging.
        if !to_load.is_empty() {
            let fd = self.fd;
            let experts_base = self.experts_base_offset;
            let base_addr = base_ptr as usize;
            to_load.par_iter().try_for_each(|&(e, slot)| -> Result<()> {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base_addr + (slot as usize) * EXPERT_STRIDE_BYTES) as *mut u8,
                        EXPERT_STRIDE_BYTES,
                    )
                };
                pread_expert(fd, experts_base, layer, e, dst)
            })?;
        }

        // 4. Record current layer state and kick off background prefetch for Layer `layer + 1`.
        self.last_layer = Some(layer);
        self.last_top1 = unique_experts.first().copied();

        if ((layer as usize) + 1) < self.num_layers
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

    /// Alias for [`Self::ensure_experts`].
    pub fn ensure_resident(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> Result<()> {
        self.ensure_experts(layer, unique_experts, slot_map)
    }

    /// SLRU cache hit rate (`hits / (hits + misses)`).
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

    /// Total cold SLRU misses satisfied from the background prefetch staging buffer via `memcpy`.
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

    /// Fraction of SLRU misses satisfied by speculative Layer-`L+1` prefetch (`prefetch_hits / misses`).
    pub fn prefetch_hit_rate(&self) -> f64 {
        let m = self.misses.load(Ordering::Relaxed);
        if m == 0 {
            0.0
        } else {
            (self.prefetch_hits.load(Ordering::Relaxed) as f64) / (m as f64)
        }
    }
}

impl Drop for BoundedExpertCache {
    fn drop(&mut self) {
        // Join background prefetch worker BEFORE closing `self.fd`.
        self.prefetch.take();
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

/// Unified expert weight backing: either all-resident zero-copy mmap or bounded SLRU slab pool.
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
            let engine = PrefetchEngine::start(fd, 0);
            engine.submit(1, [3, 5, 0, 0], 2);
            engine.wait_idle();

            let mut dst3 = vec![0u8; EXPERT_STRIDE_BYTES];
            assert!(engine.take_into(1, 3, &mut dst3));
            assert_eq!(dst3, pat3);
            // Second take should miss because slot was consumed.
            assert!(!engine.take_into(1, 3, &mut dst3));

            let mut dst5 = vec![0u8; EXPERT_STRIDE_BYTES];
            assert!(engine.take_into(1, 5, &mut dst5));
            assert_eq!(dst5, pat5);
        }

        unsafe {
            libc::close(fd);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
