//! Expert weight storage for `Pack-of-Pups` MoE layers:
//! - `Resident`: zero-copy `mmap` (`newBufferWithBytesNoCopy`) of all 40 layers (`9.31 GB`, max speed).
//! - `BoundedSlru`: hard-bounded fixed-size Metal slab pool (`--expert-cache-mib`) streaming
//!   individual `909,312`-byte `ExpertPacked` records via `F_NOCACHE` `pread` (0 OS page-cache bloat,
//!   runs 35B MoE in `< 8 GB` total RAM!).

use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Hard-bounded 2-segment SLRU slab pool over a single `StorageModeShared` Metal buffer.
pub struct BoundedExpertCache {
    fd: libc::c_int,
    experts_base_offset: u64,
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
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl BoundedExpertCache {
    pub fn open(
        pupbin_path: &Path,
        experts_base_offset: u64,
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

        Ok(Self {
            fd,
            experts_base_offset,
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
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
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
            if let Some(ent) = self.slots[slot as usize] {
                if ent.segment == Segment::Probationary && ent.last_epoch == ep {
                    if ent.key.0 == pinned_layer && pinned_experts.contains(&ent.key.1) {
                        self.prob_q.push_back((slot, ep));
                        continue;
                    }
                    self.map.remove(&ent.key);
                    self.slots[slot as usize] = None;
                    return Ok(slot);
                }
            }
        }
        // Fall back to protected queue
        while let Some((slot, ep)) = self.prot_q.pop_front() {
            if let Some(ent) = self.slots[slot as usize] {
                if ent.segment == Segment::Protected && ent.last_epoch == ep {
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
        }
        Err(anyhow!("BoundedExpertCache exhausted: all slots pinned"))
    }

    fn demote_one_protected(&mut self) {
        while let Some((slot, ep)) = self.prot_q.pop_front() {
            if let Some(ent) = self.slots[slot as usize].as_mut() {
                if ent.segment == Segment::Protected && ent.last_epoch == ep {
                    self.epoch += 1;
                    ent.segment = Segment::Probationary;
                    ent.last_epoch = self.epoch;
                    self.protected_len = self.protected_len.saturating_sub(1);
                    self.prob_q.push_back((slot, self.epoch));
                    break;
                }
            }
        }
    }

    /// Ensure every expert in `unique_experts` for `layer` is resident in `slab_buf`,
    /// issuing parallel `F_NOCACHE` `pread`s for misses, and write `slot_map[exp_id] = slot_id`.
    pub fn ensure_experts(
        &mut self,
        layer: u16,
        unique_experts: &[u16],
        slot_map: &mut [u32; 256],
    ) -> Result<()> {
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
                to_load.push((e, slot));
            }
        }

        if !to_load.is_empty() {
            let fd = self.fd;
            let layer_base =
                self.experts_base_offset + (layer as u64) * (LAYER_EXPERTS_BYTES as u64);
            let base_ptr = self.slab_buf.contents_ptr() as usize;
            to_load.par_iter().try_for_each(|&(e, slot)| -> Result<()> {
                let file_off = layer_base + (e as u64) * (EXPERT_STRIDE_BYTES as u64);
                let dst = (base_ptr + (slot as usize) * EXPERT_STRIDE_BYTES) as *mut libc::c_void;
                let mut done = 0usize;
                while done < EXPERT_STRIDE_BYTES {
                    let n = unsafe {
                        libc::pread(
                            fd,
                            (dst as *mut u8).add(done) as *mut libc::c_void,
                            EXPERT_STRIDE_BYTES - done,
                            (file_off as libc::off_t) + (done as libc::off_t),
                        )
                    };
                    if n <= 0 {
                        bail!(
                            "pread failed for layer={layer} expert={e}: {}",
                            std::io::Error::last_os_error()
                        );
                    }
                    done += n as usize;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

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
}

impl Drop for BoundedExpertCache {
    fn drop(&mut self) {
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
        let cache = BoundedExpertCache::open(
            pupbin_path,
            file.manifest.experts_section_offset,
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
