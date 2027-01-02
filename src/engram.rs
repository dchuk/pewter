use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use memmap2::Mmap;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;
use rayon::prelude::*;

use crate::metal::MtlBuffer;
use crate::pack::f32_to_bf16_rne;

/// Number of `.tern` shards in Pack-of-Pups' Layer-2 Engram table.
pub const ENGRAM_NUM_SHARDS: usize = 128;

/// Default rows per Engram shard (`1,250,028`).
pub const ENGRAM_DEFAULT_ROWS_PER_SHARD: usize = 1_250_028;

/// Default feature width per Engram row (`128`, 16 heads * 128 = 2048).
pub const ENGRAM_DEFAULT_WIDTH: usize = 128;

/// Qwen4 EOS reset token ID used by `shift_right_ignore_eos`.
pub const ENGRAM_EOS_ID: i64 = 248_044;

/// Maximum OS pages advised per anchor-token `madvise(MADV_WILLNEED)` prefetch call
/// (16 heads x up to 2 disjoint pages for trits + scale = 32 pages max, <= 512 KiB on Apple Silicon).
pub const ANCHOR_PREFETCH_MAX_PAGES: usize = 32;

/// Maximum bytes per single `libc::pread` syscall (`1 GiB`) to avoid Darwin's `> INT_MAX` `EINVAL`.
const MAX_PREAD_CHUNK_BYTES: usize = 1024 * 1024 * 1024;

/// Default macOS WindowServer/IOGPU working-set reserve (MiB) on `< 64 GiB` Macs.
pub const DEFAULT_MACOS_VRAM_RESERVE_MIB: usize = 2048;

/// Default bounded hot-row RAM cache budget in MiB for `SsdStream` Engram/PLE lookups
/// (`PEWTER_ENGRAM_RAM_CACHE_MIB`, opt-in default `0` MiB; set `=32` or `=64` for long multi-turn sessions).
pub const DEFAULT_ENGRAM_RAM_CACHE_MIB: usize = 0;

/// Packed byte width of one cached Engram row: `[n_bytes, d0, sc_lo, sc_hi, raw_trits[0..28]]`.
const ENGRAM_PACKED_ROW_BYTES: usize = 32;

/// Maximum row span (`end_row - start_row + 1`) coalesced into one contiguous Engram extent
/// (`ashhart/TensorFold` `406a3d02`).
pub const ENGRAM_COALESCE_MAX_RUN_ROWS: usize = 64;

/// Maximum row gap (`next_row - prev_row`) allowed between adjacent sorted miss rows within a
/// single coalesced Engram extent (`<= ENGRAM_COALESCE_MAX_RUN_ROWS - 1`).
pub const ENGRAM_COALESCE_MAX_GAP_ROWS: usize = ENGRAM_COALESCE_MAX_RUN_ROWS - 1;

/// Physical RAM threshold (`64 GiB`) below which the default macOS IOGPU reserve is applied.
pub const MACOS_VRAM_RESERVE_CUTOFF_BYTES: u64 = 64 * 1024 * 1024 * 1024;

pub(crate) fn parse_engram_coalesce_env(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Whether extent-coalesced Engram `SsdStream` `pread` planning (`PEWTER_ENGRAM_COALESCE`)
/// is enabled (default `true` ON; `=0` reverts to legacy per-row `pread` for A/B testing).
pub fn engram_coalesce_enabled() -> bool {
    std::env::var("PEWTER_ENGRAM_COALESCE")
        .ok()
        .map(|v| parse_engram_coalesce_env(&v))
        .unwrap_or(true)
}

/// One planned contiguous row extent (`start_row..=end_row`) inside a `.tern` shard
/// for extent-coalesced `SsdStream` `pread` reads (`ashhart/TensorFold` `406a3d02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramReadExtent {
    pub shard: usize,
    pub start_row: usize,
    pub end_row: usize,
    pub item_start: usize,
    pub item_end: usize,
}

/// Coalesce per-shard `sorted_rows` (`(row_in_shard, u_pos)` sorted ascending by `row_in_shard`)
/// into contiguous extents whose row gap is `<= max_gap_rows` and total row span
/// `(end_row - start_row + 1) <= max_run_rows`.
pub fn plan_engram_shard_extents(
    shard: usize,
    sorted_rows: &[(u32, u32)],
    max_gap_rows: usize,
    max_run_rows: usize,
) -> Vec<EngramReadExtent> {
    if sorted_rows.is_empty() {
        return Vec::new();
    }
    let cap_run = max_run_rows.max(1);
    let mut extents = Vec::with_capacity(sorted_rows.len().min(64));
    let mut item_start = 0usize;
    let mut start_row = sorted_rows[0].0 as usize;
    let mut prev_row = start_row;

    for (idx, &(rw_u32, _)) in sorted_rows.iter().enumerate().skip(1) {
        let rw = rw_u32 as usize;
        let gap = rw.saturating_sub(prev_row);
        let span = rw.saturating_sub(start_row).saturating_add(1);
        if gap <= max_gap_rows && span <= cap_run {
            prev_row = rw;
        } else {
            extents.push(EngramReadExtent {
                shard,
                start_row,
                end_row: prev_row,
                item_start,
                item_end: idx,
            });
            item_start = idx;
            start_row = rw;
            prev_row = rw;
        }
    }
    extents.push(EngramReadExtent {
        shard,
        start_row,
        end_row: prev_row,
        item_start,
        item_end: sorted_rows.len(),
    });
    extents
}

pub(crate) fn parse_engram_ram_cache_mib(raw: &str) -> Option<usize> {
    raw.trim().parse::<usize>().ok()
}

/// Configured bounded hot-row RAM cache size in MiB (`PEWTER_ENGRAM_RAM_CACHE_MIB`,
/// default `32` MiB when `SsdStream` is active; `0` disables).
pub fn engram_ram_cache_mib() -> usize {
    std::env::var("PEWTER_ENGRAM_RAM_CACHE_MIB")
        .ok()
        .and_then(|v| parse_engram_ram_cache_mib(&v))
        .unwrap_or(DEFAULT_ENGRAM_RAM_CACHE_MIB)
}

/// Bounded zero-allocation 2-way set-associative hot-row RAM cache backed by a single
/// pre-allocated contiguous byte slab (`PEWTER_ENGRAM_RAM_CACHE_MIB`, default `32` MiB,
/// `=0` disables for clean A/B testing).
///
/// Designed for `SsdStream` Engram/PLE and streamed embedding row lookups:
/// - Zero per-read heap allocations (`get` copies directly into caller-provided `&mut [u8]`).
/// - O(1) 2-way set lookup via Lemire fast-range indexing + 1-bit LRU replacement per set.
/// - Exact hit/miss telemetry counters.
pub struct HotRowCache {
    row_bytes: usize,
    num_sets: usize,
    keys: Vec<[u32; 2]>,
    /// Per-set packed flags: bit 0 = way 0 valid, bit 1 = way 1 valid, bit 2 = LRU way (0 or 1).
    state: Vec<u8>,
    /// Single pre-allocated contiguous slab of length `num_sets * 2 * row_bytes`.
    slab: Vec<u8>,
    hits: u64,
    misses: u64,
}

impl HotRowCache {
    /// Allocate a bounded 2-way set-associative cache fitting within `budget_bytes` for
    /// fixed-width `row_bytes` payloads. `budget_bytes == 0` or `row_bytes == 0` creates a
    /// zero-allocation disabled cache.
    pub fn new(budget_bytes: usize, row_bytes: usize) -> Self {
        if budget_bytes == 0 || row_bytes == 0 {
            return Self::disabled(row_bytes);
        }
        let bytes_per_set = row_bytes
            .saturating_mul(2)
            .saturating_add(std::mem::size_of::<[u32; 2]>() + 1);
        if bytes_per_set == 0 {
            return Self::disabled(row_bytes);
        }
        let num_sets = (budget_bytes / bytes_per_set).min(u32::MAX as usize);
        Self::with_sets(num_sets, row_bytes)
    }

    /// Allocate a bounded hot-row cache with `cache_mib` MiB budget (`0` disables).
    pub fn with_mib(cache_mib: usize, row_bytes: usize) -> Self {
        Self::new(cache_mib.saturating_mul(1024 * 1024), row_bytes)
    }

    /// Allocate a 2-way set-associative cache with an explicit `num_sets` count (`0` disables).
    pub fn with_sets(num_sets: usize, row_bytes: usize) -> Self {
        if num_sets == 0 || row_bytes == 0 {
            return Self::disabled(row_bytes);
        }
        let num_sets = num_sets.min(u32::MAX as usize);
        let slab_bytes = num_sets
            .checked_mul(2)
            .and_then(|slots| slots.checked_mul(row_bytes))
            .expect("HotRowCache slab byte size overflow");
        Self {
            row_bytes,
            num_sets,
            keys: vec![[0u32; 2]; num_sets],
            state: vec![0u8; num_sets],
            slab: vec![0u8; slab_bytes],
            hits: 0,
            misses: 0,
        }
    }

    fn disabled(row_bytes: usize) -> Self {
        Self {
            row_bytes,
            num_sets: 0,
            keys: Vec::new(),
            state: Vec::new(),
            slab: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    #[inline(always)]
    fn mix_u32(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x
    }

    #[inline(always)]
    fn set_index(&self, key: u32) -> usize {
        // Lemire fast-range reduction: zero division, uniform over any `num_sets` in `1..=u32::MAX`.
        let h = Self::mix_u32(key) as u64;
        ((h.wrapping_mul(self.num_sets as u64)) >> 32) as usize
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.num_sets > 0
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn num_sets(&self) -> usize {
        self.num_sets
    }

    #[inline]
    pub fn capacity_rows(&self) -> usize {
        self.num_sets.saturating_mul(2)
    }

    /// Total heap bytes held by the contiguous slab and metadata tables.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.slab.len()
            + self.keys.len() * std::mem::size_of::<[u32; 2]>()
            + self.state.len()
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }

    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
    }

    /// Invalidate all cached entries and reset hit/miss counters without reallocating the slab.
    pub fn clear(&mut self) {
        self.state.fill(0);
        self.hits = 0;
        self.misses = 0;
    }

    /// Look up `key` in O(1) with zero heap allocations.
    ///
    /// On hit, copies the exact `row_bytes` payload into `dst`, updates the set's LRU bit,
    /// increments `hits`, and returns `true`. On miss (or when disabled), increments `misses`
    /// and returns `false`.
    #[inline]
    pub fn get(&mut self, key: u32, dst: &mut [u8]) -> bool {
        if self.num_sets == 0 {
            self.misses = self.misses.saturating_add(1);
            return false;
        }
        assert_eq!(
            dst.len(),
            self.row_bytes,
            "HotRowCache::get dst len mismatch: {} != {}",
            dst.len(),
            self.row_bytes
        );
        let set = self.set_index(key);
        let st = self.state[set];
        let ks = self.keys[set];
        let rb = self.row_bytes;

        if (st & 0b001) != 0 && ks[0] == key {
            let off = (set * 2) * rb;
            dst.copy_from_slice(&self.slab[off..off + rb]);
            // Way 0 became MRU -> way 1 is now LRU (bit 2 = 1).
            self.state[set] = st | 0b100;
            self.hits = self.hits.saturating_add(1);
            return true;
        }
        if (st & 0b010) != 0 && ks[1] == key {
            let off = (set * 2 + 1) * rb;
            dst.copy_from_slice(&self.slab[off..off + rb]);
            // Way 1 became MRU -> way 0 is now LRU (bit 2 = 0).
            self.state[set] = st & !0b100;
            self.hits = self.hits.saturating_add(1);
            return true;
        }

        self.misses = self.misses.saturating_add(1);
        false
    }

    /// Insert or update `key` with `src` (`src.len() == self.row_bytes`) using 2-way LRU
    /// replacement with zero heap allocations. No-op when disabled.
    #[inline]
    pub fn insert(&mut self, key: u32, src: &[u8]) {
        if self.num_sets == 0 {
            return;
        }
        assert_eq!(
            src.len(),
            self.row_bytes,
            "HotRowCache::insert src len mismatch: {} != {}",
            src.len(),
            self.row_bytes
        );
        let set = self.set_index(key);
        let st = self.state[set];
        let ks = self.keys[set];

        let way = if (st & 0b001) != 0 && ks[0] == key {
            0usize
        } else if (st & 0b010) != 0 && ks[1] == key {
            1usize
        } else if (st & 0b001) == 0 {
            0usize
        } else if (st & 0b010) == 0 {
            1usize
        } else {
            ((st >> 2) & 1) as usize
        };

        self.keys[set][way] = key;
        let rb = self.row_bytes;
        let off = (set * 2 + way) * rb;
        self.slab[off..off + rb].copy_from_slice(src);

        let valid_mask = st | (1u8 << way);
        self.state[set] = if way == 0 {
            valid_mask | 0b100
        } else {
            valid_mask & !0b100
        };
    }
}

#[inline]
fn pack_engram_row(raw_trits: &[u8], d0: usize, sc_le: [u8; 2]) -> [u8; ENGRAM_PACKED_ROW_BYTES] {
    let mut packed = [0u8; ENGRAM_PACKED_ROW_BYTES];
    let n = raw_trits.len().min(ENGRAM_PACKED_ROW_BYTES - 4);
    packed[0] = n as u8;
    packed[1] = d0 as u8;
    packed[2] = sc_le[0];
    packed[3] = sc_le[1];
    packed[4..4 + n].copy_from_slice(&raw_trits[..n]);
    packed
}

#[inline]
fn decode_packed_engram_row(
    packed: &[u8; ENGRAM_PACKED_ROW_BYTES],
    decode_row: &impl Fn(&[u8], usize, f32, &mut [u16]),
    dst: &mut [u16],
) {
    let n_bytes = (packed[0] as usize).min(ENGRAM_PACKED_ROW_BYTES - 4);
    let d0 = packed[1] as usize;
    let sc = f16::from_le_bytes([packed[2], packed[3]]).to_f32();
    decode_row(&packed[4..4 + n_bytes], d0, sc, dst);
}

/// Backing storage mode for the 4.42 GB Layer-2 ternary Engram table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramMode {
    /// Load all 128 shards into shared Metal buffers (`4.42 GB`, zero-sync GPU gather).
    MetalNocopy,
    /// Memory-map all 128 `.tern` shards read-only on CPU (0 initial GPU RAM).
    CpuMmap,
    /// Direct uncached `pread` via 128 `F_NOCACHE` + `F_RDAHEAD=0` fds (0 page-cache bloat).
    SsdStream,
}

impl EngramMode {
    /// Parse `"auto"`, `"metal_nocopy"`, `"cpu_mmap"`, or `"ssd_stream"`.
    pub fn resolve(mode: &str) -> Result<Self> {
        match mode.trim().to_ascii_lowercase().as_str() {
            "metal_nocopy" => Ok(Self::MetalNocopy),
            "cpu_mmap" => Ok(Self::CpuMmap),
            "ssd_stream" => Ok(Self::SsdStream),
            "auto" => Ok(resolve_auto_for_available_bytes(
                macos_available_working_set_bytes(None),
            )),
            other => bail!(
                "Unsupported engram mode '{other}'; expected 'auto', 'metal_nocopy', 'cpu_mmap', or 'ssd_stream'"
            ),
        }
    }
}

#[inline]
fn resolve_auto_for_available_bytes(avail_bytes: u64) -> EngramMode {
    let avail_gib = (avail_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    if avail_gib >= 24.0 {
        EngramMode::MetalNocopy
    } else if avail_gib >= 19.0 {
        EngramMode::CpuMmap
    } else {
        EngramMode::SsdStream
    }
}

fn host_memory_bytes() -> u64 {
    let mut memsize: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    let ret = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut memsize as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 && memsize > 0 {
        memsize
    } else {
        16 * 1024 * 1024 * 1024
    }
}

#[inline]
fn compute_working_set_bytes(total_bytes: u64, explicit_reserve_mib: Option<usize>) -> u64 {
    let reserve_mib = match explicit_reserve_mib {
        Some(mib) => mib,
        None => {
            if total_bytes < MACOS_VRAM_RESERVE_CUTOFF_BYTES {
                DEFAULT_MACOS_VRAM_RESERVE_MIB
            } else {
                0
            }
        }
    };
    let reserve_bytes = (reserve_mib as u64).saturating_mul(1024 * 1024);
    total_bytes.saturating_sub(reserve_bytes)
}

/// Compute available macOS unified-memory working-set bytes after subtracting the
/// WindowServer / IOGPU reserve (`2048 MiB` by default on `< 64 GiB` Macs, `0` on `>= 64 GiB`).
///
/// Precedence:
/// 1. Explicit `vram_reserve_mib` argument (`Some(mib)`),
/// 2. `PEWTER_VRAM_RESERVE_MIB` environment variable (integer MiB),
/// 3. Default `2048 MiB` on `< 64 GiB` Macs (`0` on `>= 64 GiB`).
pub fn macos_available_working_set_bytes(vram_reserve_mib: Option<usize>) -> u64 {
    let effective_override = vram_reserve_mib.or_else(|| {
        std::env::var("PEWTER_VRAM_RESERVE_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    });
    compute_working_set_bytes(host_memory_bytes(), effective_override)
}

/// Precomputed `[256][5]` signed trit table (`-1, 0, +1`) for fast base-3 decoding.
fn base3_lut_i8() -> &'static [[i8; 5]; 256] {
    static LUT: OnceLock<[[i8; 5]; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut tbl = [[0i8; 5]; 256];
        for (b, row) in tbl.iter_mut().enumerate() {
            let mut v = b as i32;
            for slot in row.iter_mut() {
                *slot = ((v % 3) - 1) as i8;
                v /= 3;
            }
        }
        tbl
    })
}

struct SsdFdGuard {
    fds: Vec<libc::c_int>,
}

impl Drop for SsdFdGuard {
    fn drop(&mut self) {
        for &fd in &self.fds {
            if fd >= 0 {
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }
}

enum EngramBacking {
    MetalNocopy {
        trits_lo: MtlBuffer,
        trits_hi: MtlBuffer,
        scales_f16: MtlBuffer,
    },
    CpuMmap {
        mmaps: Vec<Mmap>,
        _files: Vec<File>,
    },
    SsdStream(SsdFdGuard),
}

/// Default initial power-of-2 slot count for `EpochDedupIndexer` (`16384 * 12 = 192 KB`).
const DEFAULT_DEDUP_SLOTS: usize = 16_384;

#[derive(Clone, Copy, Default)]
struct EpochSlot {
    epoch: u32,
    key: u32,
    unique_idx: u32,
}

/// SandRunes MO-07: `O(1)` zero-allocation flat epoch-stamped open-addressed deduplicator.
///
/// Reuses a power-of-2 flat slot table and scratch buffers across calls by incrementing
/// `cur_epoch` instead of clearing or reallocating the table on every lookup batch.
pub(crate) struct EpochDedupIndexer {
    slots: Vec<EpochSlot>,
    cur_epoch: u32,
    unique_keys: Vec<u32>,
    pos_to_unique: Vec<u32>,
    unique_decoded: Vec<u16>,
    by_shard: Vec<Vec<(u32, u32)>>,
    ssd_misses: Vec<(u32, u32)>,
    ssd_fetched: Vec<(u32, [u8; ENGRAM_PACKED_ROW_BYTES])>,
    by_shard_fetched: Vec<Vec<(u32, [u8; ENGRAM_PACKED_ROW_BYTES])>>,
}

impl EpochDedupIndexer {
    pub(crate) fn new() -> Self {
        Self::with_capacity(DEFAULT_DEDUP_SLOTS)
    }

    pub(crate) fn with_capacity(min_slots: usize) -> Self {
        let cap = min_slots.max(16).next_power_of_two();
        Self {
            slots: vec![EpochSlot::default(); cap],
            cur_epoch: 0,
            unique_keys: Vec::with_capacity(cap / 2),
            pos_to_unique: Vec::with_capacity(cap / 2),
            unique_decoded: Vec::new(),
            by_shard: Vec::new(),
            ssd_misses: Vec::new(),
            ssd_fetched: Vec::new(),
            by_shard_fetched: Vec::new(),
        }
    }

    #[inline(always)]
    fn hash_u32(mut x: u32) -> usize {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x as usize
    }

    /// Deduplicate `indices` in `O(N)` time with zero per-call `memset` or heap allocation
    /// once warmed up. Populates `unique_keys` (first-seen order) and `pos_to_unique`.
    pub(crate) fn dedup(&mut self, indices: &[u32]) {
        self.unique_keys.clear();
        self.pos_to_unique.clear();
        if indices.is_empty() {
            return;
        }

        // Maintain load factor <= 0.5 for short O(1) linear-probe chains.
        let required_slots = indices.len().saturating_mul(2).next_power_of_two();
        if required_slots > self.slots.len() {
            self.slots.resize(required_slots, EpochSlot::default());
            for slot in &mut self.slots {
                slot.epoch = 0;
            }
            self.cur_epoch = 0;
        }

        // Advance epoch; on u32 wraparound clear epochs once so stale entries never collide.
        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 {
            for slot in &mut self.slots {
                slot.epoch = 0;
            }
            self.cur_epoch = 1;
        }

        let epoch = self.cur_epoch;
        let mask = self.slots.len() - 1;
        self.pos_to_unique.reserve(indices.len());

        for &key in indices {
            let mut slot_idx = Self::hash_u32(key) & mask;
            loop {
                // SAFETY: `slot_idx` is masked by `slots.len() - 1` where `slots.len()` is a power of two.
                let slot = unsafe { self.slots.get_unchecked_mut(slot_idx) };
                if slot.epoch != epoch {
                    let u_idx = self.unique_keys.len() as u32;
                    slot.epoch = epoch;
                    slot.key = key;
                    slot.unique_idx = u_idx;
                    self.unique_keys.push(key);
                    self.pos_to_unique.push(u_idx);
                    break;
                }
                if slot.key == key {
                    self.pos_to_unique.push(slot.unique_idx);
                    break;
                }
                slot_idx = (slot_idx + 1) & mask;
            }
        }
    }

    #[inline]
    pub(crate) fn unique_keys(&self) -> &[u32] {
        &self.unique_keys
    }

    #[inline]
    pub(crate) fn pos_to_unique(&self) -> &[u32] {
        &self.pos_to_unique
    }

    #[inline]
    pub(crate) fn has_duplicates(&self) -> bool {
        self.unique_keys.len() < self.pos_to_unique.len()
    }
}

/// Exact shard and byte-offset address of one Engram row (`128` ternary elements + `f16` scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnchorRowAddress {
    /// Global row index across all 128 shards (`shard * rows_per_shard + row_in_shard`).
    pub row_index: u32,
    /// Shard index (`0..ENGRAM_NUM_SHARDS`).
    pub shard: usize,
    /// Row index within `shard` (`0..rows_per_shard`).
    pub row_in_shard: usize,
    /// Byte offset of packed base-3 trits within the `.tern` shard file.
    pub trits_byte_offset: usize,
    /// Byte length of packed base-3 trits covering all 128 elements (`26` or `27` bytes).
    pub trits_byte_len: usize,
    /// Byte offset of the FP16 row scale within the `.tern` shard file.
    pub scale_byte_offset: usize,
    /// Byte length of the FP16 row scale (`2` bytes).
    pub scale_byte_len: usize,
}

#[derive(Clone, Copy)]
struct EngramNgramParams {
    multipliers: [i64; 3],
    vocab_sizes: [i64; 16],
    offsets: [i64; 16],
}

/// Slow-read latency threshold in microseconds (`2 ms = 2,000 µs`; `gufo-org/gufo` PR #2767).
pub const ENGRAM_SLOW_READ_THRESHOLD_US: u64 = 2_000;

/// Rolling ring size for recent `pread` latency telemetry samples.
const ENGRAM_IO_ROLLING_WINDOW: usize = 64;

/// Point-in-time snapshot of [`EngramIoTelemetry`] counters and latency statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngramIoTelemetrySnapshot {
    pub total_reads: u64,
    pub slow_read_count: u64,
    pub rolling_slow_read_count: usize,
    pub rolling_window_samples: usize,
    pub max_read_us: u64,
    pub mean_read_us: f64,
    pub rolling_max_us: u64,
    pub rolling_mean_us: f64,
    pub slow_threshold_us: u64,
    pub prefetch_yields: u64,
}

/// Lock-free slow-Engram `pread` latency telemetry & non-blocking read-ahead yield tracker
/// (pure-MIT `gufo-org/gufo` PR #2767 & #2770).
///
/// Tracks total & rolling slow reads (`> 2 ms` by default), max/mean `pread` duration in
/// microseconds, and the number of times background anchor prefetch yielded immediately
/// because foreground decode arrived.
pub struct EngramIoTelemetry {
    slow_threshold_us: u64,
    total_reads: AtomicU64,
    total_read_us: AtomicU64,
    max_read_us: AtomicU64,
    slow_read_count: AtomicU64,
    prefetch_yields: AtomicU64,
    ring_pos: AtomicU64,
    ring_us: [AtomicU64; ENGRAM_IO_ROLLING_WINDOW],
}

impl Default for EngramIoTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl EngramIoTelemetry {
    pub fn new() -> Self {
        Self::with_threshold_us(ENGRAM_SLOW_READ_THRESHOLD_US)
    }

    pub fn with_threshold_us(slow_threshold_us: u64) -> Self {
        Self {
            slow_threshold_us,
            total_reads: AtomicU64::new(0),
            total_read_us: AtomicU64::new(0),
            max_read_us: AtomicU64::new(0),
            slow_read_count: AtomicU64::new(0),
            prefetch_yields: AtomicU64::new(0),
            ring_pos: AtomicU64::new(0),
            ring_us: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    /// Record one `pread` duration in microseconds (lock-free, safe from Rayon workers).
    #[inline]
    pub fn record_pread_us(&self, elapsed_us: u64) {
        let pos = self.ring_pos.fetch_add(1, Ordering::Relaxed);
        self.ring_us[(pos as usize) % ENGRAM_IO_ROLLING_WINDOW]
            .store(elapsed_us, Ordering::Relaxed);
        self.total_reads.fetch_add(1, Ordering::Relaxed);
        self.total_read_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.max_read_us.fetch_max(elapsed_us, Ordering::Relaxed);
        if elapsed_us > self.slow_threshold_us {
            self.slow_read_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record that a background anchor read-ahead job yielded immediately for foreground decode.
    #[inline]
    pub fn record_prefetch_yield(&self) {
        self.prefetch_yields.fetch_add(1, Ordering::Relaxed);
    }

    /// Take a consistent telemetry snapshot including rolling slow-read count and max/mean µs.
    pub fn snapshot(&self) -> EngramIoTelemetrySnapshot {
        let total_reads = self.total_reads.load(Ordering::Relaxed);
        let total_us = self.total_read_us.load(Ordering::Relaxed);
        let max_read_us = self.max_read_us.load(Ordering::Relaxed);
        let slow_read_count = self.slow_read_count.load(Ordering::Relaxed);
        let prefetch_yields = self.prefetch_yields.load(Ordering::Relaxed);
        let mean_read_us = if total_reads == 0 {
            0.0
        } else {
            total_us as f64 / total_reads as f64
        };

        let samples = (self.ring_pos.load(Ordering::Relaxed) as usize).min(ENGRAM_IO_ROLLING_WINDOW);
        let mut rolling_slow = 0usize;
        let mut rolling_sum = 0u64;
        let mut rolling_max = 0u64;
        for slot in &self.ring_us[..samples] {
            let v = slot.load(Ordering::Relaxed);
            rolling_sum = rolling_sum.saturating_add(v);
            if v > rolling_max {
                rolling_max = v;
            }
            if v > self.slow_threshold_us {
                rolling_slow += 1;
            }
        }
        let rolling_mean_us = if samples == 0 {
            0.0
        } else {
            rolling_sum as f64 / samples as f64
        };

        EngramIoTelemetrySnapshot {
            total_reads,
            slow_read_count,
            rolling_slow_read_count: rolling_slow,
            rolling_window_samples: samples,
            max_read_us,
            mean_read_us,
            rolling_max_us: rolling_max,
            rolling_mean_us,
            slow_threshold_us: self.slow_threshold_us,
            prefetch_yields,
        }
    }

    /// Reset all counters and rolling window samples to zero.
    pub fn reset(&self) {
        self.total_reads.store(0, Ordering::Relaxed);
        self.total_read_us.store(0, Ordering::Relaxed);
        self.max_read_us.store(0, Ordering::Relaxed);
        self.slow_read_count.store(0, Ordering::Relaxed);
        self.prefetch_yields.store(0, Ordering::Relaxed);
        self.ring_pos.store(0, Ordering::Relaxed);
        for slot in &self.ring_us {
            slot.store(0, Ordering::Relaxed);
        }
    }
}

struct PrefetchWorkerShared {
    state: Mutex<PrefetchState>,
    cv: Condvar,
    /// Set to `true` by foreground decode when waiting for/queuing `Full` gather so background
    /// `AnchorWarmup` read-ahead jobs yield immediately instead of delaying foreground decode.
    fg_waiting: AtomicBool,
    io_telemetry: Arc<EngramIoTelemetry>,
}

/// Layer-2 ternary Engram lookup table (`128` shards x `[rows_per_shard, 128]`).
pub struct EngramTable {
    pub mode: EngramMode,
    pub rows_per_shard: usize,
    pub width: usize,
    pub trits_bytes_per_shard: usize,
    pub scale_bytes_per_shard: usize,
    backing: EngramBacking,
    dedup: Mutex<EpochDedupIndexer>,
    hot_row_cache: Mutex<HotRowCache>,
    ngram_params: OnceLock<EngramNgramParams>,
    prefetch_worker: Mutex<Option<Weak<PrefetchWorkerShared>>>,
    io_telemetry: Arc<EngramIoTelemetry>,
}

impl EngramTable {
    /// Open all 128 `.tern` shards (`lookup/000.tern .. 127.tern`) from `engram_dir`.
    ///
    /// `device` is required when `mode == EngramMode::MetalNocopy`.
    pub fn open(
        engram_dir: &Path,
        rows_per_shard: usize,
        width: usize,
        mode: EngramMode,
        device: Option<&ProtocolObject<dyn MTLDevice>>,
    ) -> Result<Self> {
        if width != 128 {
            bail!("Expected Engram width 128, got {width}");
        }
        let trits_bytes_per_shard = (rows_per_shard * width).div_ceil(5);
        let scale_bytes_per_shard = rows_per_shard * 2;
        let expected_file_len = trits_bytes_per_shard + scale_bytes_per_shard;

        let lookup_dir = engram_dir.join("lookup");
        let mut shard_paths: Vec<PathBuf> = Vec::with_capacity(ENGRAM_NUM_SHARDS);
        for s in 0..ENGRAM_NUM_SHARDS {
            let p = lookup_dir.join(format!("{s:03}.tern"));
            if !p.is_file() {
                bail!("Missing Engram shard '{}'", p.display());
            }
            shard_paths.push(p);
        }

        let backing = match mode {
            EngramMode::MetalNocopy => {
                let dev = device
                    .ok_or_else(|| anyhow!("MetalNocopy EngramTable requires a Metal device"))?;
                let trits_lo = MtlBuffer::alloc(dev, 64 * trits_bytes_per_shard)?;
                let trits_hi = MtlBuffer::alloc(dev, 64 * trits_bytes_per_shard)?;
                let scales_f16 = MtlBuffer::alloc(dev, ENGRAM_NUM_SHARDS * scale_bytes_per_shard)?;

                let lo_ptr = trits_lo.contents_ptr() as usize;
                let hi_ptr = trits_hi.contents_ptr() as usize;
                let sc_ptr = scales_f16.contents_ptr() as usize;

                shard_paths
                    .par_iter()
                    .enumerate()
                    .try_for_each(|(s_idx, path)| -> Result<()> {
                        let mut f = File::open(path)
                            .with_context(|| format!("Failed to open '{}'", path.display()))?;
                        let trits_dst = unsafe {
                            if s_idx < 64 {
                                std::slice::from_raw_parts_mut(
                                    (lo_ptr as *mut u8).add(s_idx * trits_bytes_per_shard),
                                    trits_bytes_per_shard,
                                )
                            } else {
                                std::slice::from_raw_parts_mut(
                                    (hi_ptr as *mut u8).add((s_idx - 64) * trits_bytes_per_shard),
                                    trits_bytes_per_shard,
                                )
                            }
                        };
                        f.read_exact(trits_dst).with_context(|| {
                            format!("Failed reading trits from '{}'", path.display())
                        })?;
                        let sc_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (sc_ptr as *mut u8).add(s_idx * scale_bytes_per_shard),
                                scale_bytes_per_shard,
                            )
                        };
                        f.read_exact(sc_dst).with_context(|| {
                            format!("Failed reading scales from '{}'", path.display())
                        })?;
                        Ok(())
                    })?;

                EngramBacking::MetalNocopy {
                    trits_lo,
                    trits_hi,
                    scales_f16,
                }
            }
            EngramMode::CpuMmap => {
                let mut mmaps = Vec::with_capacity(ENGRAM_NUM_SHARDS);
                let mut files = Vec::with_capacity(ENGRAM_NUM_SHARDS);
                for p in &shard_paths {
                    let f = File::open(p)
                        .with_context(|| format!("Failed to open '{}'", p.display()))?;
                    let mm = unsafe { Mmap::map(&f) }
                        .with_context(|| format!("Failed to mmap '{}'", p.display()))?;
                    if mm.len() < expected_file_len {
                        bail!(
                            "Engram shard '{}' truncated: {} < {expected_file_len}",
                            p.display(),
                            mm.len()
                        );
                    }
                    // Random n-gram hash lookups should not trigger wasteful sequential OS
                    // readahead, while still keeping hot pages warm in the OS page cache.
                    #[cfg(unix)]
                    let _ = mm.advise(memmap2::Advice::Random);
                    mmaps.push(mm);
                    files.push(f);
                }
                EngramBacking::CpuMmap {
                    mmaps,
                    _files: files,
                }
            }
            EngramMode::SsdStream => {
                let mut guard = SsdFdGuard {
                    fds: Vec::with_capacity(ENGRAM_NUM_SHARDS),
                };
                for p in &shard_paths {
                    let c_path = CString::new(p.as_os_str().as_bytes())
                        .with_context(|| format!("Invalid path '{}'", p.display()))?;
                    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
                    if fd < 0 {
                        let err = std::io::Error::last_os_error();
                        bail!("Failed to open '{}': {err}", p.display());
                    }
                    #[cfg(target_os = "macos")]
                    unsafe {
                        let _ = libc::fcntl(fd, libc::F_NOCACHE, 1);
                        let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
                    }
                    guard.fds.push(fd);
                }
                EngramBacking::SsdStream(guard)
            }
        };

        let hot_row_cache = match mode {
            EngramMode::SsdStream => {
                HotRowCache::with_mib(engram_ram_cache_mib(), ENGRAM_PACKED_ROW_BYTES)
            }
            EngramMode::MetalNocopy | EngramMode::CpuMmap => {
                HotRowCache::new(0, ENGRAM_PACKED_ROW_BYTES)
            }
        };

        Ok(Self {
            mode,
            rows_per_shard,
            width,
            trits_bytes_per_shard,
            scale_bytes_per_shard,
            backing,
            dedup: Mutex::new(EpochDedupIndexer::new()),
            hot_row_cache: Mutex::new(hot_row_cache),
            ngram_params: OnceLock::new(),
            prefetch_worker: Mutex::new(None),
            io_telemetry: Arc::new(EngramIoTelemetry::new()),
        })
    }

    /// Snapshot slow-Engram `pread` latency telemetry & background prefetch yield counters.
    pub fn io_telemetry(&self) -> EngramIoTelemetrySnapshot {
        self.io_telemetry.snapshot()
    }

    /// Reset slow-Engram `pread` latency telemetry counters.
    pub fn reset_io_telemetry(&self) {
        self.io_telemetry.reset();
    }

    /// Return `(hits, misses)` counters from the `SsdStream` bounded hot-row RAM cache.
    pub fn hot_row_cache_stats(&self) -> (u64, u64) {
        let guard = self.hot_row_cache.lock().unwrap();
        (guard.hits(), guard.misses())
    }

    /// Number of hot rows currently fitting in the `SsdStream` bounded RAM cache (`0` if disabled).
    pub fn hot_row_cache_capacity_rows(&self) -> usize {
        self.hot_row_cache.lock().unwrap().capacity_rows()
    }

    /// Reconfigure the bounded `SsdStream` hot-row RAM cache budget in MiB (`0` disables).
    pub fn set_hot_row_cache_mib(&self, cache_mib: usize) {
        let mut guard = self.hot_row_cache.lock().unwrap();
        *guard = HotRowCache::with_mib(cache_mib, ENGRAM_PACKED_ROW_BYTES);
    }

    /// Store the model's Layer-1 PLE n-gram hash parameters so [`Self::prefetch_anchor_token`]
    /// can compute the exact 16 head row addresses without callers passing table parameters each step.
    pub fn set_ngram_params(
        &self,
        multipliers: [i64; 3],
        vocab_sizes: [i64; 16],
        offsets: [i64; 16],
    ) {
        let _ = self.ngram_params.set(EngramNgramParams {
            multipliers,
            vocab_sizes,
            offsets,
        });
    }

    fn attach_prefetch_worker(&self, worker: Weak<PrefetchWorkerShared>) {
        if let Ok(mut guard) = self.prefetch_worker.lock() {
            *guard = Some(worker);
        }
    }

    /// Compute the exact 16 n-gram row indices for a single upcoming anchor token given its
    /// preceding 2-token history `(prev2, prev1)` (`None` maps to `ENGRAM_EOS_ID`, matching
    /// `shift_right_ignore_eos` in full verification).
    #[inline]
    pub fn compute_anchor_ngram_indices(
        prev2: Option<u32>,
        prev1: Option<u32>,
        anchor_tok: u32,
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
    ) -> [u32; 16] {
        let mut ctx = [
            prev2.map_or(ENGRAM_EOS_ID, |t| t as i64),
            prev1.map_or(ENGRAM_EOS_ID, |t| t as i64),
        ];
        let mut out = [0u32; 16];
        Self::compute_ngram_indices_into(&[anchor_tok], &mut ctx, mult, vocab_sizes, offsets, &mut out);
        out
    }

    /// Resolve a global Engram row index to its exact `(shard, row_in_shard, trits_off/len, scale_off/len)`
    /// address, using the identical byte layout as [`Self::gather_cpu_bf16`].
    #[inline]
    pub fn resolve_row_address(&self, row_index: u32) -> Option<AnchorRowAddress> {
        let idx = row_index as usize;
        let shard = idx / self.rows_per_shard;
        if shard >= ENGRAM_NUM_SHARDS {
            return None;
        }
        let row_in_shard = idx - shard * self.rows_per_shard;
        let e0 = row_in_shard * self.width;
        let b0 = e0 / 5;
        let d0 = e0 - b0 * 5;
        let n_bytes = (d0 + self.width + 4) / 5;
        let sc_off = self.trits_bytes_per_shard + row_in_shard * 2;
        Some(AnchorRowAddress {
            row_index,
            shard,
            row_in_shard,
            trits_byte_offset: b0,
            trits_byte_len: n_bytes,
            scale_byte_offset: sc_off,
            scale_byte_len: 2,
        })
    }

    /// Compute the exact 16 shard/row addresses for a single anchor token `(prev2, prev1, anchor_tok)`.
    pub fn compute_anchor_row_addresses(
        &self,
        prev2: Option<u32>,
        prev1: Option<u32>,
        anchor_tok: u32,
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
    ) -> [Option<AnchorRowAddress>; 16] {
        let indices =
            Self::compute_anchor_ngram_indices(prev2, prev1, anchor_tok, mult, vocab_sizes, offsets);
        std::array::from_fn(|h| self.resolve_row_address(indices[h]))
    }

    /// Bounded, best-effort anchor-token cold Engram/PLE prefetch (`DeeStiz/quench` PR #225).
    ///
    /// Invoke right before launching the 5-layer DFlash-2 draft GPU pass so macOS/NVMe fetches
    /// token 0's scattered Engram pages concurrently with neural drafting:
    /// - `CpuMmap`: issues bounded `libc::madvise(..., MADV_WILLNEED)` on deduplicated,
    ///   page-aligned shard row pages (clamped to [`ANCHOR_PREFETCH_MAX_PAGES`]).
    /// - `SsdStream`: enqueues a non-blocking anchor warm-up job into the attached
    ///   `pup-engram-prefetch` worker so the upcoming verification gather hits the decoded
    ///   token-0 cache with 0 extra NVMe reads.
    /// - `MetalNocopy`: zero-cost no-op (already resident in unified Metal memory).
    ///
    /// Returns the number of OS pages advised (`CpuMmap`) or rows enqueued (`SsdStream`), or `0`
    /// on no-op / unconfigured parameters.
    pub fn prefetch_anchor_token(
        &self,
        prev2: Option<u32>,
        prev1: Option<u32>,
        anchor_tok: u32,
    ) -> usize {
        if matches!(self.backing, EngramBacking::MetalNocopy { .. }) {
            return 0;
        }
        let Some(params) = self.ngram_params.get() else {
            return 0;
        };
        self.prefetch_anchor_token_with_params(
            prev2,
            prev1,
            anchor_tok,
            &params.multipliers,
            &params.vocab_sizes,
            &params.offsets,
        )
    }

    /// Same as [`Self::prefetch_anchor_token`] with explicit n-gram hash parameters.
    pub fn prefetch_anchor_token_with_params(
        &self,
        prev2: Option<u32>,
        prev1: Option<u32>,
        anchor_tok: u32,
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
    ) -> usize {
        if matches!(self.backing, EngramBacking::MetalNocopy { .. }) {
            return 0;
        }
        let indices =
            Self::compute_anchor_ngram_indices(prev2, prev1, anchor_tok, mult, vocab_sizes, offsets);
        self.prefetch_anchor_indices(&indices)
    }

    /// Low-level bounded anchor prefetch operating directly on precomputed 16-head row indices.
    pub fn prefetch_anchor_indices(&self, indices: &[u32; 16]) -> usize {
        match &self.backing {
            EngramBacking::MetalNocopy { .. } => 0,
            EngramBacking::CpuMmap { mmaps, .. } => {
                #[cfg(unix)]
                {
                    let ps_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                    if ps_raw <= 0 {
                        return 0;
                    }
                    let ps = ps_raw as usize;
                    let page_mask = !(ps - 1);
                    let mut pages = [0usize; ANCHOR_PREFETCH_MAX_PAGES];
                    let mut n_pages = 0usize;

                    let push_range = |pages: &mut [usize; ANCHOR_PREFETCH_MAX_PAGES],
                                      n_pages: &mut usize,
                                      mm: &Mmap,
                                      off: usize,
                                      len: usize| {
                        if *n_pages >= ANCHOR_PREFETCH_MAX_PAGES || off >= mm.len() || len == 0 {
                            return;
                        }
                        let base = mm.as_ptr() as usize;
                        let end_off = off.saturating_add(len).min(mm.len());
                        let mut p = (base + off) & page_mask;
                        let last_byte = base + end_off - 1;
                        let end_p = last_byte & page_mask;
                        loop {
                            if !pages[..*n_pages].contains(&p) {
                                pages[*n_pages] = p;
                                *n_pages += 1;
                                if *n_pages >= ANCHOR_PREFETCH_MAX_PAGES {
                                    break;
                                }
                            }
                            if p >= end_p {
                                break;
                            }
                            p += ps;
                        }
                    };

                    for &idx in indices {
                        if n_pages >= ANCHOR_PREFETCH_MAX_PAGES {
                            break;
                        }
                        let Some(addr) = self.resolve_row_address(idx) else {
                            continue;
                        };
                        if addr.shard >= mmaps.len() {
                            continue;
                        }
                        let mm = &mmaps[addr.shard];
                        push_range(
                            &mut pages,
                            &mut n_pages,
                            mm,
                            addr.trits_byte_offset,
                            addr.trits_byte_len,
                        );
                        push_range(
                            &mut pages,
                            &mut n_pages,
                            mm,
                            addr.scale_byte_offset,
                            addr.scale_byte_len,
                        );
                    }

                    let mut advised = 0usize;
                    for &page_addr in &pages[..n_pages] {
                        let rc = unsafe {
                            libc::madvise(
                                page_addr as *mut libc::c_void,
                                ps,
                                libc::MADV_WILLNEED,
                            )
                        };
                        if rc == 0 {
                            advised += 1;
                        }
                    }
                    advised
                }
                #[cfg(not(unix))]
                {
                    let _ = (mmaps, indices);
                    0
                }
            }
            EngramBacking::SsdStream(_) => {
                let worker = self
                    .prefetch_worker
                    .lock()
                    .ok()
                    .and_then(|g| g.as_ref().and_then(Weak::upgrade));
                let Some(shared) = worker else {
                    return 0;
                };
                if enqueue_anchor_warmup(&shared, *indices) {
                    indices.len()
                } else {
                    0
                }
            }
        }
    }

    /// Return `(trits_lo, trits_hi, scales_f16)` Metal buffers when in `MetalNocopy` mode.
    pub fn metal_buffers(&self) -> Option<(&MtlBuffer, &MtlBuffer, &MtlBuffer)> {
        match &self.backing {
            EngramBacking::MetalNocopy {
                trits_lo,
                trits_hi,
                scales_f16,
            } => Some((trits_lo, trits_hi, scales_f16)),
            _ => None,
        }
    }

    /// True if zero-sync GPU gather is available (`MetalNocopy`).
    #[inline]
    pub fn supports_gpu_gather(&self) -> bool {
        matches!(self.backing, EngramBacking::MetalNocopy { .. })
    }

    /// Exact bit-for-bit n-gram hash matching `Qwen4PLELayer` (`eos_id = 248044`,
    /// `shift_right_ignore_eos`, wrapping signed `i64` multiply + XOR + Euclidean mod).
    ///
    /// Writes `token_ids.len() * 16` row indices directly into `out` using a zero-allocation
    /// 2-register rolling `(prev2, prev1)` window and updates `ctx` in-place to the trailing
    /// 2 tokens.
    pub fn compute_ngram_indices_into(
        token_ids: &[u32],
        ctx: &mut [i64; 2],
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
        out: &mut [u32],
    ) {
        let t_len = token_ids.len();
        if t_len == 0 {
            return;
        }
        assert!(
            out.len() >= t_len * 16,
            "compute_ngram_indices_into: out slice too small ({} < {})",
            out.len(),
            t_len * 16
        );

        let mut prev2 = ctx[0];
        let mut prev1 = ctx[1];
        for (t, &tok_u32) in token_ids.iter().enumerate() {
            let tok0 = tok_u32 as i64;

            // shift_right_ignore_eos for shift=1 and shift=2:
            let blk1 = prev1 == ENGRAM_EOS_ID;
            let tok1 = if blk1 { ENGRAM_EOS_ID } else { prev1 };
            let blk2 = blk1 || (prev2 == ENGRAM_EOS_ID);
            let tok2 = if blk2 { ENGRAM_EOS_ID } else { prev2 };

            let m0 = tok0.wrapping_mul(mult[0]);
            let mix2 = m0 ^ tok1.wrapping_mul(mult[1]);
            let mix3 = mix2 ^ tok2.wrapping_mul(mult[2]);

            let row_out = &mut out[t * 16..(t + 1) * 16];
            for h in 0..8 {
                let r = mix2.rem_euclid(vocab_sizes[h]);
                row_out[h] = (r + offsets[h]) as u32;
            }
            for h in 8..16 {
                let r = mix3.rem_euclid(vocab_sizes[h]);
                row_out[h] = (r + offsets[h]) as u32;
            }

            prev2 = prev1;
            prev1 = tok0;
        }

        ctx[0] = prev2;
        ctx[1] = prev1;
    }

    /// Exact bit-for-bit n-gram hash matching `Qwen4PLELayer` (`eos_id = 248044`,
    /// `shift_right_ignore_eos`, wrapping signed `i64` multiply + XOR + Euclidean mod).
    ///
    /// Updates `ctx` in-place to the trailing 2 tokens and returns `token_ids.len() * 16` row indices.
    pub fn compute_ngram_indices(
        token_ids: &[u32],
        ctx: &mut [i64; 2],
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
    ) -> Vec<u32> {
        let t_len = token_ids.len();
        if t_len == 0 {
            return Vec::new();
        }
        let mut out = vec![0u32; t_len * 16];
        Self::compute_ngram_indices_into(token_ids, ctx, mult, vocab_sizes, offsets, &mut out);
        out
    }

    /// Exact ancestor-path n-gram hashing for a topological speculative draft tree
    /// (`parent[0] = -1`, `parent[i] < i` for `i >= 1`).
    ///
    /// Does **NOT** mutate `ctx` (zero mutation during tree verify!); each node `i` hashes
    /// `[parent(parent(i)), parent(i), i]` falling back to committed `ctx = [prev2, prev1]`
    /// before root `0`, matching [`Self::compute_ngram_indices_into`] bit-for-bit along every
    /// root-to-node path.
    pub fn compute_ngram_indices_tree_into(
        tree_tokens: &[u32],
        tree_parents: &[i8],
        ctx: &[i64; 2],
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
        out: &mut [u32],
    ) {
        let t_len = tree_tokens.len();
        assert_eq!(tree_parents.len(), t_len);
        assert!(
            out.len() >= t_len * 16,
            "compute_ngram_indices_tree_into: out slice too small ({} < {})",
            out.len(),
            t_len * 16
        );
        for i in 0..t_len {
            let p1 = tree_parents[i];
            let (prev2, prev1) = if p1 < 0 {
                (ctx[0], ctx[1])
            } else {
                let p1u = p1 as usize;
                let p2 = tree_parents[p1u];
                let prev2 = if p2 < 0 {
                    ctx[1]
                } else {
                    tree_tokens[p2 as usize] as i64
                };
                (prev2, tree_tokens[p1u] as i64)
            };

            let tok0 = tree_tokens[i] as i64;
            let blk1 = prev1 == ENGRAM_EOS_ID;
            let tok1 = if blk1 { ENGRAM_EOS_ID } else { prev1 };
            let blk2 = blk1 || (prev2 == ENGRAM_EOS_ID);
            let tok2 = if blk2 { ENGRAM_EOS_ID } else { prev2 };

            let m0 = tok0.wrapping_mul(mult[0]);
            let mix2 = m0 ^ tok1.wrapping_mul(mult[1]);
            let mix3 = mix2 ^ tok2.wrapping_mul(mult[2]);

            let row_out = &mut out[i * 16..(i + 1) * 16];
            for h in 0..8 {
                let r = mix2.rem_euclid(vocab_sizes[h]);
                row_out[h] = (r + offsets[h]) as u32;
            }
            for h in 8..16 {
                let r = mix3.rem_euclid(vocab_sizes[h]);
                row_out[h] = (r + offsets[h]) as u32;
            }
        }
    }

    /// Advance committed Layer-1 PLE n-gram context `ctx` along the accepted tree `path`.
    #[inline]
    pub fn advance_ngram_ctx_for_path(tree_tokens: &[u32], path: &[usize], ctx: &mut [i64; 2]) {
        for &node in path {
            ctx[0] = ctx[1];
            ctx[1] = tree_tokens[node] as i64;
        }
    }

    /// Decode `indices.len()` rows (each 128 elements) into `out_bf16` (`u16` RNE BF16 bit patterns).
    ///
    /// Deduplicates `indices` in `O(N)` via `EpochDedupIndexer`, decodes each unique row once,
    /// and scatters duplicates directly to all matching output rows (bit-exact with naive gather).
    ///
    /// For 1 token (`16` indices), writes `2048` BF16 values directly into `out_bf16[..2048]`.
    pub fn gather_cpu_bf16(&self, indices: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        self.gather_cpu_bf16_with_coalesce(indices, out_bf16, engram_coalesce_enabled())
    }

    /// Same as [`Self::gather_cpu_bf16`] with an explicit `coalesce` toggle (allowing deterministic
    /// A/B comparison between extent-coalesced `SsdStream` reads and legacy per-row `pread`).
    pub fn gather_cpu_bf16_with_coalesce(
        &self,
        indices: &[u32],
        out_bf16: &mut [u16],
        coalesce: bool,
    ) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let needed = indices.len() * self.width;
        if out_bf16.len() < needed {
            bail!(
                "out_bf16 slice too small: len {} < required {needed}",
                out_bf16.len()
            );
        }
        let lut = base3_lut_i8();
        let rows_per_shard = self.rows_per_shard;
        let trits_bps = self.trits_bytes_per_shard;

        let decode_row = |raw_bytes: &[u8], d0: usize, sc_f32: f32, dst: &mut [u16]| {
            let sc = sc_f32.max(1e-8);
            let val_tbl = [f32_to_bf16_rne(-sc), 0u16, f32_to_bf16_rne(sc)];
            let mut written = 0usize;
            let mut start_d = d0;
            for &b in raw_bytes {
                let trits = &lut[b as usize];
                for &t in &trits[start_d..5] {
                    dst[written] = val_tbl[(t + 1) as usize];
                    written += 1;
                    if written == 128 {
                        return;
                    }
                }
                start_d = 0;
            }
        };

        let mut dedup = self.dedup.lock().unwrap();
        dedup.dedup(indices);
        let has_dups = dedup.has_duplicates();
        let EpochDedupIndexer {
            unique_keys,
            pos_to_unique,
            unique_decoded,
            by_shard,
            ssd_misses,
            ssd_fetched,
            by_shard_fetched,
            ..
        } = &mut *dedup;
        let u_len = unique_keys.len();
        let u_needed = u_len * 128;
        if has_dups {
            unique_decoded.resize(u_needed, 0);
        }
        // When there are no duplicates, unique_keys[u] == indices[u] so we decode directly
        // into `out_bf16[..needed]` with zero intermediate buffer and zero scatter copy.
        let target_buf: &mut [u16] = if has_dups {
            &mut unique_decoded[..u_needed]
        } else {
            &mut out_bf16[..needed]
        };

        match &self.backing {
            EngramBacking::CpuMmap { mmaps, .. } => {
                let read_mmap = |idx: u32, dst: &mut [u16]| -> Result<()> {
                    let sh = (idx as usize) / rows_per_shard;
                    let rw = (idx as usize) - sh * rows_per_shard;
                    if sh >= mmaps.len() {
                        bail!("Engram index {idx} out of bounds (shard {sh})");
                    }
                    let mm = &mmaps[sh];
                    let e0 = rw * 128;
                    let b0 = e0 / 5;
                    let d0 = e0 - b0 * 5;
                    let n_bytes = (d0 + 128 + 4) / 5;
                    let sc_off = trits_bps + rw * 2;
                    let sc = f16::from_le_bytes([mm[sc_off], mm[sc_off + 1]]).to_f32();
                    decode_row(&mm[b0..b0 + n_bytes], d0, sc, dst);
                    Ok(())
                };
                if u_len >= 64 {
                    target_buf
                        .par_chunks_exact_mut(128)
                        .zip(unique_keys.par_iter())
                        .try_for_each(|(dst, &idx)| read_mmap(idx, dst))?;
                } else {
                    for (u, &idx) in unique_keys.iter().enumerate() {
                        read_mmap(idx, &mut target_buf[u * 128..(u + 1) * 128])?;
                    }
                }
            }
            EngramBacking::SsdStream(guard) => {
                let fds = &guard.fds;
                let read_one_packed =
                    |idx: u32, dst: &mut [u16]| -> Result<[u8; ENGRAM_PACKED_ROW_BYTES]> {
                        let sh = (idx as usize) / rows_per_shard;
                        let rw = (idx as usize) - sh * rows_per_shard;
                        if sh >= fds.len() {
                            bail!("Engram index {idx} out of bounds (shard {sh})");
                        }
                        let fd = fds[sh];
                        let e0 = rw * 128;
                        let b0 = e0 / 5;
                        let d0 = e0 - b0 * 5;
                        let n_bytes = (d0 + 128 + 4) / 5;
                        let mut raw_buf = [0u8; 32];
                        pread_exact_timed(
                            fd,
                            &mut raw_buf[..n_bytes],
                            b0 as libc::off_t,
                            &self.io_telemetry,
                        )?;
                        let mut sc_buf = [0u8; 2];
                        pread_exact_timed(
                            fd,
                            &mut sc_buf,
                            (trits_bps + rw * 2) as libc::off_t,
                            &self.io_telemetry,
                        )?;
                        let sc = f16::from_le_bytes(sc_buf).to_f32();
                        decode_row(&raw_buf[..n_bytes], d0, sc, dst);
                        Ok(pack_engram_row(&raw_buf[..n_bytes], d0, sc_buf))
                    };

                // Bounded 2-way set-associative hot-row RAM cache probe: hits skip `pread`
                // completely (zero heap allocations, 100% bit-exact).
                let cache_enabled = {
                    let mut hot_cache = self.hot_row_cache.lock().unwrap();
                    if hot_cache.is_enabled() {
                        ssd_misses.clear();
                        let mut packed = [0u8; ENGRAM_PACKED_ROW_BYTES];
                        for (u, &idx) in unique_keys.iter().enumerate() {
                            if hot_cache.get(idx, &mut packed) {
                                decode_packed_engram_row(
                                    &packed,
                                    &decode_row,
                                    &mut target_buf[u * 128..(u + 1) * 128],
                                );
                            } else {
                                ssd_misses.push((u as u32, idx));
                            }
                        }
                        true
                    } else {
                        false
                    }
                };

                if cache_enabled && ssd_misses.is_empty() {
                    // 100% hot-row RAM cache hit: zero NVMe syscalls!
                } else {
                    // Unified Priority NVMe Scheduler: Engram/PLE F_NOCACHE pread bursts preempt
                    // normal-priority MoE background prefetches until this tiny read burst completes.
                    let _hp_nvme = crate::expert_cache::enter_high_prio_nvme_io();
                    let miss_count = if cache_enabled {
                        ssd_misses.len()
                    } else {
                        u_len
                    };

                    if coalesce && miss_count >= 8 {
                        // Extent-coalesced Engram SSD read planner (`ashhart/TensorFold` `406a3d02`,
                        // `PEWTER_ENGRAM_COALESCE=1`): sort deduplicated misses by `(shard_idx, row_id)`,
                        // coalesce nearby rows up to `ENGRAM_COALESCE_MAX_RUN_ROWS = 64`, read each
                        // extent via 16 KiB-aligned `F_NOCACHE` staging (`pread_aligned_nocache`),
                        // and scatter the requested rows out (100% bit-exact, 2-8x fewer syscalls).
                        if by_shard.len() != fds.len() {
                            by_shard.resize_with(fds.len(), Vec::new);
                        }
                        for shard_vec in by_shard.iter_mut() {
                            shard_vec.clear();
                        }
                        if cache_enabled {
                            if by_shard_fetched.len() != fds.len() {
                                by_shard_fetched.resize_with(fds.len(), Vec::new);
                            }
                            for fv in by_shard_fetched.iter_mut() {
                                fv.clear();
                            }
                            for &(u_pos, idx) in ssd_misses.iter() {
                                let sh = (idx as usize) / rows_per_shard;
                                let rw = (idx as usize) - sh * rows_per_shard;
                                if sh >= fds.len() {
                                    bail!("Engram index {idx} out of bounds (shard {sh})");
                                }
                                by_shard[sh].push((rw as u32, u_pos));
                            }
                        } else {
                            for (u_pos, &idx) in unique_keys.iter().enumerate() {
                                let sh = (idx as usize) / rows_per_shard;
                                let rw = (idx as usize) - sh * rows_per_shard;
                                if sh >= fds.len() {
                                    bail!("Engram index {idx} out of bounds (shard {sh})");
                                }
                                by_shard[sh].push((rw as u32, u_pos as u32));
                            }
                        }

                        let target_ptr = target_buf.as_mut_ptr() as usize;
                        // Max trits span for 64 rows: (63 * 128) / 5 + 27 = 1639 B <= 2048 B.
                        const MAX_EXTENT_TRITS_BYTES: usize = 2048;
                        const MAX_EXTENT_SCALE_BYTES: usize = ENGRAM_COALESCE_MAX_RUN_ROWS * 2;

                        if cache_enabled {
                            by_shard
                                .par_iter_mut()
                                .zip(by_shard_fetched.par_iter_mut())
                                .enumerate()
                                .try_for_each(|(sh, (items, fetched))| -> Result<()> {
                                    if items.is_empty() {
                                        return Ok(());
                                    }
                                    if items.len() > 1 {
                                        items.sort_unstable_by_key(|&(rw, _)| rw);
                                    }
                                    fetched.reserve(items.len());
                                    let fd = fds[sh];
                                    let extents = plan_engram_shard_extents(
                                        sh,
                                        items,
                                        ENGRAM_COALESCE_MAX_GAP_ROWS,
                                        ENGRAM_COALESCE_MAX_RUN_ROWS,
                                    );
                                    let mut trits_buf = [0u8; MAX_EXTENT_TRITS_BYTES];
                                    let mut scale_buf = [0u8; MAX_EXTENT_SCALE_BYTES];
                                    for ext in extents {
                                        let b0_start = (ext.start_row * 128) / 5;
                                        let e0_end = ext.end_row * 128;
                                        let b0_end = e0_end / 5;
                                        let d0_end = e0_end - b0_end * 5;
                                        let n_bytes_end = (d0_end + 128 + 4) / 5;
                                        let trits_len = (b0_end + n_bytes_end) - b0_start;
                                        pread_aligned_timed(
                                            fd,
                                            &mut trits_buf[..trits_len],
                                            b0_start as libc::off_t,
                                            &self.io_telemetry,
                                        )?;

                                        let sc_start = trits_bps + ext.start_row * 2;
                                        let sc_len = (ext.end_row - ext.start_row + 1) * 2;
                                        pread_aligned_timed(
                                            fd,
                                            &mut scale_buf[..sc_len],
                                            sc_start as libc::off_t,
                                            &self.io_telemetry,
                                        )?;

                                        for &(rw_u32, u_pos_u32) in
                                            &items[ext.item_start..ext.item_end]
                                        {
                                            let rw = rw_u32 as usize;
                                            let u_pos = u_pos_u32 as usize;
                                            let e0 = rw * 128;
                                            let b0 = e0 / 5;
                                            let d0 = e0 - b0 * 5;
                                            let n_bytes = (d0 + 128 + 4) / 5;
                                            let rel_b = b0 - b0_start;
                                            let raw_slice = &trits_buf[rel_b..rel_b + n_bytes];
                                            let rel_s = (rw - ext.start_row) * 2;
                                            let sc_le = [scale_buf[rel_s], scale_buf[rel_s + 1]];
                                            let sc = f16::from_le_bytes(sc_le).to_f32();
                                            let dst = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    (target_ptr as *mut u16).add(u_pos * 128),
                                                    128,
                                                )
                                            };
                                            decode_row(raw_slice, d0, sc, dst);
                                            let global_idx = (sh * rows_per_shard + rw) as u32;
                                            fetched.push((
                                                global_idx,
                                                pack_engram_row(raw_slice, d0, sc_le),
                                            ));
                                        }
                                    }
                                    Ok(())
                                })?;

                            let mut hot_cache = self.hot_row_cache.lock().unwrap();
                            for shard_fetched in by_shard_fetched.iter() {
                                for &(idx, ref packed) in shard_fetched {
                                    hot_cache.insert(idx, packed);
                                }
                            }
                        } else {
                            by_shard
                                .par_iter_mut()
                                .enumerate()
                                .try_for_each(|(sh, items)| -> Result<()> {
                                    if items.is_empty() {
                                        return Ok(());
                                    }
                                    if items.len() > 1 {
                                        items.sort_unstable_by_key(|&(rw, _)| rw);
                                    }
                                    let fd = fds[sh];
                                    let extents = plan_engram_shard_extents(
                                        sh,
                                        items,
                                        ENGRAM_COALESCE_MAX_GAP_ROWS,
                                        ENGRAM_COALESCE_MAX_RUN_ROWS,
                                    );
                                    let mut trits_buf = [0u8; MAX_EXTENT_TRITS_BYTES];
                                    let mut scale_buf = [0u8; MAX_EXTENT_SCALE_BYTES];
                                    for ext in extents {
                                        let b0_start = (ext.start_row * 128) / 5;
                                        let e0_end = ext.end_row * 128;
                                        let b0_end = e0_end / 5;
                                        let d0_end = e0_end - b0_end * 5;
                                        let n_bytes_end = (d0_end + 128 + 4) / 5;
                                        let trits_len = (b0_end + n_bytes_end) - b0_start;
                                        pread_aligned_timed(
                                            fd,
                                            &mut trits_buf[..trits_len],
                                            b0_start as libc::off_t,
                                            &self.io_telemetry,
                                        )?;

                                        let sc_start = trits_bps + ext.start_row * 2;
                                        let sc_len = (ext.end_row - ext.start_row + 1) * 2;
                                        pread_aligned_timed(
                                            fd,
                                            &mut scale_buf[..sc_len],
                                            sc_start as libc::off_t,
                                            &self.io_telemetry,
                                        )?;

                                        for &(rw_u32, u_pos_u32) in
                                            &items[ext.item_start..ext.item_end]
                                        {
                                            let rw = rw_u32 as usize;
                                            let u_pos = u_pos_u32 as usize;
                                            let e0 = rw * 128;
                                            let b0 = e0 / 5;
                                            let d0 = e0 - b0 * 5;
                                            let n_bytes = (d0 + 128 + 4) / 5;
                                            let rel_b = b0 - b0_start;
                                            let raw_slice = &trits_buf[rel_b..rel_b + n_bytes];
                                            let rel_s = (rw - ext.start_row) * 2;
                                            let sc_le = [scale_buf[rel_s], scale_buf[rel_s + 1]];
                                            let sc = f16::from_le_bytes(sc_le).to_f32();
                                            let dst = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    (target_ptr as *mut u16).add(u_pos * 128),
                                                    128,
                                                )
                                            };
                                            decode_row(raw_slice, d0, sc, dst);
                                        }
                                    }
                                    Ok(())
                                })?;
                        }
                    } else if miss_count >= 64 {
                        // Batched path: group missed indices by shard, sort per-shard in
                        // parallel for ascending NVMe offset locality, and coalesce 4KB scale reads.
                        if by_shard.len() != fds.len() {
                            by_shard.resize_with(fds.len(), Vec::new);
                        }
                        for shard_vec in by_shard.iter_mut() {
                            shard_vec.clear();
                        }
                        if cache_enabled {
                            if by_shard_fetched.len() != fds.len() {
                                by_shard_fetched.resize_with(fds.len(), Vec::new);
                            }
                            for fv in by_shard_fetched.iter_mut() {
                                fv.clear();
                            }
                            for &(u_pos, idx) in ssd_misses.iter() {
                                let sh = (idx as usize) / rows_per_shard;
                                let rw = (idx as usize) - sh * rows_per_shard;
                                if sh >= fds.len() {
                                    bail!("Engram index {idx} out of bounds (shard {sh})");
                                }
                                by_shard[sh].push((rw as u32, u_pos));
                            }
                        } else {
                            for (u_pos, &idx) in unique_keys.iter().enumerate() {
                                let sh = (idx as usize) / rows_per_shard;
                                let rw = (idx as usize) - sh * rows_per_shard;
                                if sh >= fds.len() {
                                    bail!("Engram index {idx} out of bounds (shard {sh})");
                                }
                                by_shard[sh].push((rw as u32, u_pos as u32));
                            }
                        }

                        let target_ptr = target_buf.as_mut_ptr() as usize;
                        let shard_end_sc = trits_bps + self.scale_bytes_per_shard;

                        if cache_enabled {
                            by_shard
                                .par_iter_mut()
                                .zip(by_shard_fetched.par_iter_mut())
                                .enumerate()
                                .try_for_each(|(sh, (items, fetched))| -> Result<()> {
                                    if items.is_empty() {
                                        return Ok(());
                                    }
                                    if items.len() > 1 {
                                        items.sort_unstable_by_key(|&(rw, _)| rw);
                                    }
                                    fetched.reserve(items.len());
                                    let fd = fds[sh];
                                    let mut sc_page = [0u8; 4098];
                                    let mut sc_page_off: isize = -1;
                                    let mut raw_buf = [0u8; 32];
                                    for &(rw_u32, u_pos_u32) in items.iter() {
                                        let rw = rw_u32 as usize;
                                        let u_pos = u_pos_u32 as usize;
                                        let e0 = rw * 128;
                                        let b0 = e0 / 5;
                                        let d0 = e0 - b0 * 5;
                                        let n_bytes = (d0 + 128 + 4) / 5;
                                        pread_exact_timed(
                                            fd,
                                            &mut raw_buf[..n_bytes],
                                            b0 as libc::off_t,
                                            &self.io_telemetry,
                                        )?;

                                        let sc_abs = trits_bps + rw * 2;
                                        let page_base = (sc_abs & !4095usize) as isize;
                                        if page_base != sc_page_off {
                                            let avail = (shard_end_sc - page_base as usize).min(4098);
                                            pread_exact_timed(
                                                fd,
                                                &mut sc_page[..avail],
                                                page_base as libc::off_t,
                                                &self.io_telemetry,
                                            )?;
                                            sc_page_off = page_base;
                                        }
                                        let in_page = sc_abs - page_base as usize;
                                        let sc_le = [sc_page[in_page], sc_page[in_page + 1]];
                                        let sc = f16::from_le_bytes(sc_le).to_f32();
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                (target_ptr as *mut u16).add(u_pos * 128),
                                                128,
                                            )
                                        };
                                        decode_row(&raw_buf[..n_bytes], d0, sc, dst);
                                        let global_idx = (sh * rows_per_shard + rw) as u32;
                                        fetched.push((
                                            global_idx,
                                            pack_engram_row(&raw_buf[..n_bytes], d0, sc_le),
                                        ));
                                    }
                                    Ok(())
                                })?;

                            let mut hot_cache = self.hot_row_cache.lock().unwrap();
                            for shard_fetched in by_shard_fetched.iter() {
                                for &(idx, ref packed) in shard_fetched {
                                    hot_cache.insert(idx, packed);
                                }
                            }
                        } else {
                            by_shard
                                .par_iter_mut()
                                .enumerate()
                                .try_for_each(|(sh, items)| -> Result<()> {
                                    if items.is_empty() {
                                        return Ok(());
                                    }
                                    if items.len() > 1 {
                                        items.sort_unstable_by_key(|&(rw, _)| rw);
                                    }
                                    let fd = fds[sh];
                                    let mut sc_page = [0u8; 4098];
                                    let mut sc_page_off: isize = -1;
                                    let mut raw_buf = [0u8; 32];
                                    for &(rw_u32, u_pos_u32) in items.iter() {
                                        let rw = rw_u32 as usize;
                                        let u_pos = u_pos_u32 as usize;
                                        let e0 = rw * 128;
                                        let b0 = e0 / 5;
                                        let d0 = e0 - b0 * 5;
                                        let n_bytes = (d0 + 128 + 4) / 5;
                                        pread_exact_timed(
                                            fd,
                                            &mut raw_buf[..n_bytes],
                                            b0 as libc::off_t,
                                            &self.io_telemetry,
                                        )?;

                                        let sc_abs = trits_bps + rw * 2;
                                        let page_base = (sc_abs & !4095usize) as isize;
                                        if page_base != sc_page_off {
                                            let avail = (shard_end_sc - page_base as usize).min(4098);
                                            pread_exact_timed(
                                                fd,
                                                &mut sc_page[..avail],
                                                page_base as libc::off_t,
                                                &self.io_telemetry,
                                            )?;
                                            sc_page_off = page_base;
                                        }
                                        let in_page = sc_abs - page_base as usize;
                                        let sc = f16::from_le_bytes([
                                            sc_page[in_page],
                                            sc_page[in_page + 1],
                                        ])
                                        .to_f32();
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                (target_ptr as *mut u16).add(u_pos * 128),
                                                128,
                                            )
                                        };
                                        decode_row(&raw_buf[..n_bytes], d0, sc, dst);
                                    }
                                    Ok(())
                                })?;
                        }
                    } else if miss_count >= 8 {
                        if cache_enabled {
                            let target_ptr = target_buf.as_mut_ptr() as usize;
                            ssd_fetched.resize(miss_count, (0u32, [0u8; ENGRAM_PACKED_ROW_BYTES]));
                            ssd_misses
                                .par_iter()
                                .zip(ssd_fetched.par_iter_mut())
                                .try_for_each(|(&(u_pos, idx), slot)| -> Result<()> {
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (target_ptr as *mut u16).add((u_pos as usize) * 128),
                                            128,
                                        )
                                    };
                                    let packed = read_one_packed(idx, dst)?;
                                    *slot = (idx, packed);
                                    Ok(())
                                })?;
                            let mut hot_cache = self.hot_row_cache.lock().unwrap();
                            for &(idx, ref packed) in ssd_fetched.iter() {
                                hot_cache.insert(idx, packed);
                            }
                        } else {
                            target_buf
                                .par_chunks_exact_mut(128)
                                .zip(unique_keys.par_iter())
                                .try_for_each(|(dst, &idx)| -> Result<()> {
                                    let _ = read_one_packed(idx, dst)?;
                                    Ok(())
                                })?;
                        }
                    } else if cache_enabled {
                        ssd_fetched.clear();
                        for &(u_pos, idx) in ssd_misses.iter() {
                            let u = u_pos as usize;
                            let packed =
                                read_one_packed(idx, &mut target_buf[u * 128..(u + 1) * 128])?;
                            ssd_fetched.push((idx, packed));
                        }
                        let mut hot_cache = self.hot_row_cache.lock().unwrap();
                        for &(idx, ref packed) in ssd_fetched.iter() {
                            hot_cache.insert(idx, packed);
                        }
                    } else {
                        for (u, &idx) in unique_keys.iter().enumerate() {
                            let _ =
                                read_one_packed(idx, &mut target_buf[u * 128..(u + 1) * 128])?;
                        }
                    }
                }
            }
            EngramBacking::MetalNocopy {
                trits_lo,
                trits_hi,
                scales_f16,
            } => {
                let lo = trits_lo.as_slice::<u8>(64 * trits_bps);
                let hi = trits_hi.as_slice::<u8>(64 * trits_bps);
                let sc_all = scales_f16.as_slice::<u8>(ENGRAM_NUM_SHARDS * self.scale_bytes_per_shard);
                for (u, &idx) in unique_keys.iter().enumerate() {
                    let sh = (idx as usize) / rows_per_shard;
                    let rw = (idx as usize) - sh * rows_per_shard;
                    if sh >= ENGRAM_NUM_SHARDS {
                        bail!("Engram index {idx} out of bounds (shard {sh})");
                    }
                    let shard_trits = if sh < 64 {
                        &lo[sh * trits_bps..(sh + 1) * trits_bps]
                    } else {
                        &hi[(sh - 64) * trits_bps..(sh - 63) * trits_bps]
                    };
                    let e0 = rw * 128;
                    let b0 = e0 / 5;
                    let d0 = e0 - b0 * 5;
                    let n_bytes = (d0 + 128 + 4) / 5;
                    let sc_off = (sh * rows_per_shard + rw) * 2;
                    let sc = f16::from_le_bytes([sc_all[sc_off], sc_all[sc_off + 1]]).to_f32();
                    decode_row(
                        &shard_trits[b0..b0 + n_bytes],
                        d0,
                        sc,
                        &mut target_buf[u * 128..(u + 1) * 128],
                    );
                }
            }
        }

        if has_dups {
            for (i, &u_pos) in pos_to_unique.iter().enumerate() {
                let u = u_pos as usize;
                out_bf16[i * 128..(i + 1) * 128]
                    .copy_from_slice(&unique_decoded[u * 128..(u + 1) * 128]);
            }
        }

        Ok(())
    }

    /// Cooperative interruptible gather used by background `AnchorWarmup` read-ahead jobs
    /// (`gufo-org/gufo` PR #2770): checks `yield_flag` before every row so if foreground decode
    /// arrives, read-ahead yields immediately and returns `Ok(false)` without blocking the hot path.
    pub(crate) fn gather_cpu_bf16_interruptible(
        &self,
        indices: &[u32],
        out_bf16: &mut [u16],
        yield_flag: &AtomicBool,
    ) -> Result<bool> {
        if indices.is_empty() {
            return Ok(true);
        }
        let needed = indices.len() * self.width;
        if out_bf16.len() < needed {
            bail!(
                "out_bf16 slice too small: len {} < required {needed}",
                out_bf16.len()
            );
        }
        let lut = base3_lut_i8();
        let rows_per_shard = self.rows_per_shard;
        let trits_bps = self.trits_bytes_per_shard;

        let decode_row = |raw_bytes: &[u8], d0: usize, sc_f32: f32, dst: &mut [u16]| {
            let sc = sc_f32.max(1e-8);
            let val_tbl = [f32_to_bf16_rne(-sc), 0u16, f32_to_bf16_rne(sc)];
            let mut written = 0usize;
            let mut start_d = d0;
            for &b in raw_bytes {
                let trits = &lut[b as usize];
                for &t in &trits[start_d..5] {
                    dst[written] = val_tbl[(t + 1) as usize];
                    written += 1;
                    if written == 128 {
                        return;
                    }
                }
                start_d = 0;
            }
        };

        for (i, &idx) in indices.iter().enumerate() {
            if yield_flag.load(Ordering::Acquire) {
                self.io_telemetry.record_prefetch_yield();
                return Ok(false);
            }
            let dst = &mut out_bf16[i * 128..(i + 1) * 128];
            let sh = (idx as usize) / rows_per_shard;
            let rw = (idx as usize) - sh * rows_per_shard;
            let e0 = rw * 128;
            let b0 = e0 / 5;
            let d0 = e0 - b0 * 5;
            let n_bytes = (d0 + 128 + 4) / 5;

            match &self.backing {
                EngramBacking::CpuMmap { mmaps, .. } => {
                    if sh >= mmaps.len() {
                        bail!("Engram index {idx} out of bounds (shard {sh})");
                    }
                    let mm = &mmaps[sh];
                    let sc_off = trits_bps + rw * 2;
                    let sc = f16::from_le_bytes([mm[sc_off], mm[sc_off + 1]]).to_f32();
                    decode_row(&mm[b0..b0 + n_bytes], d0, sc, dst);
                }
                EngramBacking::SsdStream(guard) => {
                    let fds = &guard.fds;
                    if sh >= fds.len() {
                        bail!("Engram index {idx} out of bounds (shard {sh})");
                    }
                    let mut packed = [0u8; ENGRAM_PACKED_ROW_BYTES];
                    let hit = self
                        .hot_row_cache
                        .try_lock()
                        .ok()
                        .is_some_and(|mut c| c.is_enabled() && c.get(idx, &mut packed));
                    if hit {
                        decode_packed_engram_row(&packed, &decode_row, dst);
                    } else {
                        if yield_flag.load(Ordering::Acquire) {
                            self.io_telemetry.record_prefetch_yield();
                            return Ok(false);
                        }
                        let fd = fds[sh];
                        let mut raw_buf = [0u8; 32];
                        pread_exact_timed(
                            fd,
                            &mut raw_buf[..n_bytes],
                            b0 as libc::off_t,
                            &self.io_telemetry,
                        )?;
                        let mut sc_buf = [0u8; 2];
                        pread_exact_timed(
                            fd,
                            &mut sc_buf,
                            (trits_bps + rw * 2) as libc::off_t,
                            &self.io_telemetry,
                        )?;
                        let sc = f16::from_le_bytes(sc_buf).to_f32();
                        decode_row(&raw_buf[..n_bytes], d0, sc, dst);
                        if let Ok(mut c) = self.hot_row_cache.try_lock()
                            && c.is_enabled()
                        {
                            let p = pack_engram_row(&raw_buf[..n_bytes], d0, sc_buf);
                            c.insert(idx, &p);
                        }
                    }
                }
                EngramBacking::MetalNocopy {
                    trits_lo,
                    trits_hi,
                    scales_f16,
                } => {
                    if sh >= ENGRAM_NUM_SHARDS {
                        bail!("Engram index {idx} out of bounds (shard {sh})");
                    }
                    let lo = trits_lo.as_slice::<u8>(64 * trits_bps);
                    let hi = trits_hi.as_slice::<u8>(64 * trits_bps);
                    let sc_all =
                        scales_f16.as_slice::<u8>(ENGRAM_NUM_SHARDS * self.scale_bytes_per_shard);
                    let shard_trits = if sh < 64 {
                        &lo[sh * trits_bps..(sh + 1) * trits_bps]
                    } else {
                        &hi[(sh - 64) * trits_bps..(sh - 63) * trits_bps]
                    };
                    let sc_off = (sh * rows_per_shard + rw) * 2;
                    let sc = f16::from_le_bytes([sc_all[sc_off], sc_all[sc_off + 1]]).to_f32();
                    decode_row(&shard_trits[b0..b0 + n_bytes], d0, sc, dst);
                }
            }
        }
        Ok(true)
    }
}

#[inline]
fn pread_chunk_len(remaining: usize) -> usize {
    remaining.min(MAX_PREAD_CHUNK_BYTES)
}

fn pread_exact_timed(
    fd: libc::c_int,
    buf: &mut [u8],
    offset: libc::off_t,
    telemetry: &EngramIoTelemetry,
) -> Result<()> {
    let t0 = Instant::now();
    let res = pread_exact(fd, buf, offset);
    telemetry.record_pread_us(t0.elapsed().as_micros() as u64);
    res
}

fn pread_aligned_timed(
    fd: libc::c_int,
    buf: &mut [u8],
    offset: libc::off_t,
    telemetry: &EngramIoTelemetry,
) -> Result<()> {
    let t0 = Instant::now();
    let res = if crate::gguf::aligned_nocache_enabled() {
        crate::gguf::pread_aligned_nocache(fd, offset as u64, buf)
            .with_context(|| format!("aligned pread failed on Engram fd {fd} at offset {offset}"))
    } else {
        pread_exact(fd, buf, offset)
    };
    telemetry.record_pread_us(t0.elapsed().as_micros() as u64);
    res
}

fn pread_exact(fd: libc::c_int, mut buf: &mut [u8], mut offset: libc::off_t) -> Result<()> {
    while !buf.is_empty() {
        let to_read = pread_chunk_len(buf.len());
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                to_read,
                offset,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pread failed on fd {fd} at offset {offset}: {err}");
        }
        if n == 0 {
            bail!("Unexpected EOF on pread fd {fd} at offset {offset}");
        }
        let nu = n as usize;
        buf = &mut buf[nu..];
        offset += n as libc::off_t;
    }
    Ok(())
}

// =============================================================================
// Async Overlapped Prefetch Worker (runs during Layer 0 so Layer 1 waits 0 ms)
// =============================================================================

enum PrefetchWork {
    Full {
        indices: Vec<u32>,
        out_buf: MtlBuffer,
        out_offset_u16: usize,
    },
    AnchorWarmup {
        indices: [u32; 16],
    },
}

struct AnchorDecodedCache {
    indices: [u32; 16],
    bf16: [u16; 16 * ENGRAM_DEFAULT_WIDTH],
}

struct PrefetchState {
    pending: Option<PrefetchWork>,
    recycled_indices: Vec<u32>,
    anchor_cache: Option<Box<AnchorDecodedCache>>,
    recycled_anchor_box: Option<Box<AnchorDecodedCache>>,
    anchor_cache_hits: u64,
    in_flight: bool,
    last_error: Option<String>,
    shutdown: bool,
}

fn enqueue_anchor_warmup(shared: &PrefetchWorkerShared, indices: [u32; 16]) -> bool {
    // Non-blocking read-ahead guard (`gufo-org/gufo` PR #2770): immediately yield if foreground
    // decode is waiting or mutex is contended so anchor warmup NEVER stalls foreground decode.
    if shared.fg_waiting.load(Ordering::Acquire) {
        shared.io_telemetry.record_prefetch_yield();
        return false;
    }
    let Ok(mut st) = shared.state.try_lock() else {
        shared.io_telemetry.record_prefetch_yield();
        return false;
    };
    if st.shutdown || st.in_flight || st.pending.is_some() {
        return false;
    }
    if st.anchor_cache.as_ref().is_some_and(|c| c.indices == indices) {
        return true;
    }
    st.in_flight = true;
    st.pending = Some(PrefetchWork::AnchorWarmup { indices });
    shared.cv.notify_one();
    true
}

struct FgWaitGuard<'a>(&'a AtomicBool);

impl Drop for FgWaitGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Persistent background worker thread that overlaps CPU/NVMe Engram gathering
/// with Layer 0 GPU execution, writing BF16 embeddings directly into a shared `MtlBuffer`.
pub struct AsyncEngramPrefetch {
    shared: Arc<PrefetchWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncEngramPrefetch {
    /// Spawn the persistent background prefetch worker bound to `table`.
    pub fn start(table: Arc<EngramTable>) -> Self {
        let shared = Arc::new(PrefetchWorkerShared {
            state: Mutex::new(PrefetchState {
                pending: None,
                recycled_indices: Vec::with_capacity(128),
                anchor_cache: None,
                recycled_anchor_box: None,
                anchor_cache_hits: 0,
                in_flight: false,
                last_error: None,
                shutdown: false,
            }),
            cv: Condvar::new(),
            fg_waiting: AtomicBool::new(false),
            io_telemetry: Arc::clone(&table.io_telemetry),
        });
        table.attach_prefetch_worker(Arc::downgrade(&shared));
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("pup-engram-prefetch".to_string())
            .spawn(move || {
                let lock = &worker_shared.state;
                let cv = &worker_shared.cv;
                loop {
                    let (work, cached_anchor, warmup_box) = {
                        let mut st = lock.lock().unwrap();
                        while st.pending.is_none() && !st.shutdown {
                            st = cv.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        let work = st.pending.take().unwrap();
                        match &work {
                            PrefetchWork::Full { indices, .. } => {
                                let hit = st
                                    .anchor_cache
                                    .as_ref()
                                    .is_some_and(|c| indices.len() >= 16 && indices[..16] == c.indices);
                                let cached = if hit {
                                    st.anchor_cache_hits = st.anchor_cache_hits.saturating_add(1);
                                    st.anchor_cache.take()
                                } else {
                                    None
                                };
                                (work, cached, None)
                            }
                            PrefetchWork::AnchorWarmup { .. } => {
                                let bx = st.recycled_anchor_box.take().or_else(|| st.anchor_cache.take());
                                (work, None, bx)
                            }
                        }
                    };

                    match work {
                        PrefetchWork::Full {
                            indices,
                            out_buf,
                            out_offset_u16,
                        } => {
                            let needed = indices.len() * table.width;
                            let dst = out_buf.as_mut_slice::<u16>(out_offset_u16 + needed);
                            let res = if let Some(ref cached) = cached_anchor {
                                let anchor_elems = 16 * table.width;
                                dst[out_offset_u16..out_offset_u16 + anchor_elems]
                                    .copy_from_slice(&cached.bf16[..anchor_elems]);
                                if indices.len() > 16 {
                                    table.gather_cpu_bf16(
                                        &indices[16..],
                                        &mut dst[out_offset_u16 + anchor_elems..],
                                    )
                                } else {
                                    Ok(())
                                }
                            } else {
                                table.gather_cpu_bf16(&indices, &mut dst[out_offset_u16..])
                            };

                            let mut st = lock.lock().unwrap();
                            let mut recycled = indices;
                            recycled.clear();
                            if recycled.capacity() > st.recycled_indices.capacity() {
                                st.recycled_indices = recycled;
                            }
                            if let Some(c) = cached_anchor {
                                if st.anchor_cache.is_none() {
                                    st.anchor_cache = Some(c);
                                } else {
                                    st.recycled_anchor_box = Some(c);
                                }
                            }
                            st.last_error = res.err().map(|e| format!("{e:#}"));
                            st.in_flight = false;
                            cv.notify_all();
                        }
                        PrefetchWork::AnchorWarmup { indices } => {
                            let mut slot = warmup_box.unwrap_or_else(|| {
                                Box::new(AnchorDecodedCache {
                                    indices: [0u32; 16],
                                    bf16: [0u16; 16 * ENGRAM_DEFAULT_WIDTH],
                                })
                            });
                            let completed = table.gather_cpu_bf16_interruptible(
                                &indices,
                                &mut slot.bf16,
                                &worker_shared.fg_waiting,
                            );
                            let mut st = lock.lock().unwrap();
                            if matches!(completed, Ok(true)) {
                                slot.indices = indices;
                                st.anchor_cache = Some(slot);
                            } else {
                                // Yielded for foreground decode or hit I/O error -> never publish partial slot.
                                st.recycled_anchor_box = Some(slot);
                            }
                            st.in_flight = false;
                            cv.notify_all();
                        }
                    }
                }
            })
            .expect("Failed to spawn pup-engram-prefetch thread");

        Self {
            shared,
            handle: Some(handle),
        }
    }

    /// Enqueue a best-effort non-blocking 16-head anchor-token warmup job into the worker.
    /// Returns `true` if queued or already cached; returns `false` immediately if foreground
    /// decode is waiting.
    pub fn prefetch_anchor_indices(&self, indices: [u32; 16]) -> bool {
        enqueue_anchor_warmup(&self.shared, indices)
    }

    /// Explicitly mark whether foreground decode is currently waiting (used by decode loops
    /// and tests to ensure background read-ahead yields immediately).
    #[inline]
    pub fn set_foreground_waiting(&self, waiting: bool) {
        self.shared.fg_waiting.store(waiting, Ordering::Release);
    }

    /// Returns `true` when foreground decode is currently signaled as waiting.
    #[inline]
    pub fn is_foreground_waiting(&self) -> bool {
        self.shared.fg_waiting.load(Ordering::Acquire)
    }

    /// Lifetime count of background anchor read-ahead yields triggered by foreground decode.
    #[inline]
    pub fn prefetch_yields(&self) -> u64 {
        self.shared.io_telemetry.snapshot().prefetch_yields
    }

    /// Lifetime count of full-gather calls whose token-0 rows were served directly from the
    /// overlapped anchor warmup cache.
    pub fn anchor_cache_hits(&self) -> u64 {
        self.shared.state.lock().unwrap().anchor_cache_hits
    }

    /// Kick off an asynchronous Engram gather directly into `out_buf` (at `out_offset_u16` BF16 elements).
    pub fn prefetch(&self, indices: Vec<u32>, out_buf: MtlBuffer, out_offset_u16: usize) {
        self.shared.fg_waiting.store(true, Ordering::Release);
        let fg_guard = FgWaitGuard(&self.shared.fg_waiting);
        let mut st = self.shared.state.lock().unwrap();
        if matches!(st.pending, Some(PrefetchWork::AnchorWarmup { .. })) {
            st.pending = None;
            st.in_flight = false;
            self.shared.io_telemetry.record_prefetch_yield();
        }
        while st.in_flight {
            st = self.shared.cv.wait(st).unwrap();
        }
        st.last_error = None;
        st.in_flight = true;
        st.pending = Some(PrefetchWork::Full {
            indices,
            out_buf,
            out_offset_u16,
        });
        drop(fg_guard);
        self.shared.cv.notify_one();
    }

    /// Zero-allocation decode/verify hot path: computes n-gram indices into the worker's
    /// recycled buffer (updating `ctx` in-place in `O(1)` without extra heap allocations)
    /// and immediately wakes the background worker to gather BF16 embeddings into `out_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefetch_tokens(
        &self,
        token_ids: &[u32],
        ctx: &mut [i64; 2],
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
        out_buf: MtlBuffer,
        out_offset_u16: usize,
    ) {
        self.shared.fg_waiting.store(true, Ordering::Release);
        let fg_guard = FgWaitGuard(&self.shared.fg_waiting);
        let mut st = self.shared.state.lock().unwrap();
        if matches!(st.pending, Some(PrefetchWork::AnchorWarmup { .. })) {
            st.pending = None;
            st.in_flight = false;
            self.shared.io_telemetry.record_prefetch_yield();
        }
        while st.in_flight {
            st = self.shared.cv.wait(st).unwrap();
        }
        let mut indices = std::mem::take(&mut st.recycled_indices);
        let n_idx = token_ids.len() * 16;
        indices.resize(n_idx, 0);
        EngramTable::compute_ngram_indices_into(
            token_ids,
            ctx,
            mult,
            vocab_sizes,
            offsets,
            &mut indices,
        );
        st.last_error = None;
        st.in_flight = true;
        st.pending = Some(PrefetchWork::Full {
            indices,
            out_buf,
            out_offset_u16,
        });
        drop(fg_guard);
        self.shared.cv.notify_one();
    }

    /// Zero-allocation tree-speculative variant of [`Self::prefetch_tokens`]: computes exact
    /// ancestor-path n-gram indices without mutating `ctx` and wakes the background worker.
    #[allow(clippy::too_many_arguments)]
    pub fn prefetch_tree_tokens(
        &self,
        tree_tokens: &[u32],
        tree_parents: &[i8],
        ctx: &[i64; 2],
        mult: &[i64; 3],
        vocab_sizes: &[i64; 16],
        offsets: &[i64; 16],
        out_buf: MtlBuffer,
        out_offset_u16: usize,
    ) {
        self.shared.fg_waiting.store(true, Ordering::Release);
        let fg_guard = FgWaitGuard(&self.shared.fg_waiting);
        let mut st = self.shared.state.lock().unwrap();
        if matches!(st.pending, Some(PrefetchWork::AnchorWarmup { .. })) {
            st.pending = None;
            st.in_flight = false;
            self.shared.io_telemetry.record_prefetch_yield();
        }
        while st.in_flight {
            st = self.shared.cv.wait(st).unwrap();
        }
        let mut indices = std::mem::take(&mut st.recycled_indices);
        let n_idx = tree_tokens.len() * 16;
        indices.resize(n_idx, 0);
        EngramTable::compute_ngram_indices_tree_into(
            tree_tokens,
            tree_parents,
            ctx,
            mult,
            vocab_sizes,
            offsets,
            &mut indices,
        );
        st.last_error = None;
        st.in_flight = true;
        st.pending = Some(PrefetchWork::Full {
            indices,
            out_buf,
            out_offset_u16,
        });
        drop(fg_guard);
        self.shared.cv.notify_one();
    }

    /// Block until the active prefetch finishes and return any I/O error.
    pub fn wait(&self) -> Result<()> {
        let mut st = self.shared.state.lock().unwrap();
        while st.in_flight {
            st = self.shared.cv.wait(st).unwrap();
        }
        if let Some(err) = st.last_error.take() {
            bail!("AsyncEngramPrefetch failed: {err}");
        }
        Ok(())
    }
}

impl Drop for AsyncEngramPrefetch {
    fn drop(&mut self) {
        {
            self.shared.fg_waiting.store(true, Ordering::Release);
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_hash_resets_on_eos_and_updates_ctx() {
        let mut ctx = [ENGRAM_EOS_ID, ENGRAM_EOS_ID];
        let mult = [3i64, 5, 7];
        let vocab_sizes = [1009i64; 16];
        let offsets = [0i64; 16];

        let ids = EngramTable::compute_ngram_indices(
            &[10, 20, ENGRAM_EOS_ID as u32, 30],
            &mut ctx,
            &mult,
            &vocab_sizes,
            &offsets,
        );
        assert_eq!(ids.len(), 4 * 16);
        assert_eq!(ctx, [ENGRAM_EOS_ID, 30]);

        // Token 3 (value=30) immediately follows EOS, so both shift=1 and shift=2 are EOS.
        let expected_mix2 = (30i64 * 3) ^ (ENGRAM_EOS_ID * 5);
        let expected_mix3 = expected_mix2 ^ (ENGRAM_EOS_ID * 7);
        assert_eq!(ids[3 * 16], expected_mix2.rem_euclid(1009) as u32);
        assert_eq!(ids[3 * 16 + 8], expected_mix3.rem_euclid(1009) as u32);
    }

    #[test]
    fn ngram_into_rollback_boundaries_and_eos_match_full_sequence() {
        let mult = [100_003i64, 200_003, 300_007];
        let vocab_sizes: [i64; 16] = std::array::from_fn(|i| 1009 + (i as i64) * 17);
        let offsets: [i64; 16] = std::array::from_fn(|i| (i as i64) * 2048);

        let prefix = [11u32, 22, ENGRAM_EOS_ID as u32, 33, 44];
        let draft = [55u32, ENGRAM_EOS_ID as u32, 77, 88, 99];
        let next_toks = [123u32, 456, 789];

        // Compute prefix context once.
        let mut base_ctx = [ENGRAM_EOS_ID, ENGRAM_EOS_ID];
        let mut scratch = vec![0u32; prefix.len() * 16];
        EngramTable::compute_ngram_indices_into(
            &prefix,
            &mut base_ctx,
            &mult,
            &vocab_sizes,
            &offsets,
            &mut scratch,
        );

        // Verify every possible DFlash-2 speculative accept count `keep in 0..=draft.len()`
        // restores exact `[prev2, prev1]` at the rollback boundary with 0 recomputation!
        for keep in 0..=draft.len() {
            let mut verify_ctx = base_ctx;
            let mut snap_hist = Vec::with_capacity(2 + draft.len());
            snap_hist.push(verify_ctx[0]);
            snap_hist.push(verify_ctx[1]);
            for &tok in &draft {
                snap_hist.push(tok as i64);
            }

            let mut verify_out = vec![0u32; draft.len() * 16];
            EngramTable::compute_ngram_indices_into(
                &draft,
                &mut verify_ctx,
                &mult,
                &vocab_sizes,
                &offsets,
                &mut verify_out,
            );

            // O(1) rollback boundary restore:
            let mut rolled_ctx = [snap_hist[keep], snap_hist[keep + 1]];
            let mut post_out = vec![0u32; next_toks.len() * 16];
            EngramTable::compute_ngram_indices_into(
                &next_toks,
                &mut rolled_ctx,
                &mult,
                &vocab_sizes,
                &offsets,
                &mut post_out,
            );

            // Compare against monolithic ground truth `prefix + draft[..keep] + next_toks`.
            let mut full_seq = Vec::new();
            full_seq.extend_from_slice(&prefix);
            full_seq.extend_from_slice(&draft[..keep]);
            full_seq.extend_from_slice(&next_toks);
            let mut ref_ctx = [ENGRAM_EOS_ID, ENGRAM_EOS_ID];
            let full_ids = EngramTable::compute_ngram_indices(
                &full_seq,
                &mut ref_ctx,
                &mult,
                &vocab_sizes,
                &offsets,
            );

            assert_eq!(rolled_ctx, ref_ctx, "ctx mismatch after rollback keep={keep}");
            let post_start = (prefix.len() + keep) * 16;
            assert_eq!(
                &post_out[..],
                &full_ids[post_start..],
                "post-rollback n-gram indices mismatch for keep={keep}"
            );
        }
    }

    struct ScratchDirGuard(PathBuf);

    impl Drop for ScratchDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn epoch_dedup_fanout_growth_and_wraparound() {
        let mut idx = EpochDedupIndexer::with_capacity(16);

        // First call (epoch = 1): heavy duplicates + fan-out verification.
        let batch1 = [42u32, 7, 42, 99, 7, 42, 100_000_001, 99];
        idx.dedup(&batch1);
        assert!(idx.has_duplicates());
        assert_eq!(idx.unique_keys(), &[42, 7, 99, 100_000_001]);
        assert_eq!(idx.pos_to_unique(), &[0, 1, 0, 2, 1, 0, 3, 2]);
        for (i, &k) in batch1.iter().enumerate() {
            assert_eq!(idx.unique_keys()[idx.pos_to_unique()[i] as usize], k);
        }

        // Steady-state call with all unique keys: zero allocations & no stale hits from epoch 1.
        let slots_ptr = idx.slots.as_ptr();
        let batch2 = [1u32, 2, 3, 4];
        idx.dedup(&batch2);
        assert!(!idx.has_duplicates());
        assert_eq!(idx.slots.as_ptr(), slots_ptr);
        assert_eq!(idx.unique_keys(), &[1, 2, 3, 4]);
        assert_eq!(idx.pos_to_unique(), &[0, 1, 2, 3]);

        // Force epoch wraparound: insert 42 at epoch 1 above, now jump near u32::MAX,
        // wrap across 0 back to epoch 1, and ensure 42 does NOT falsely match stale slot data.
        idx.cur_epoch = u32::MAX - 1;
        idx.dedup(&[500, 501, 500]);
        assert_eq!(idx.cur_epoch, u32::MAX);
        assert_eq!(idx.unique_keys(), &[500, 501]);

        idx.dedup(&[777, 42, 777]);
        assert_eq!(idx.cur_epoch, 1);
        assert_eq!(idx.unique_keys(), &[777, 42]);
        assert_eq!(idx.pos_to_unique(), &[0, 1, 0]);

        // Verify automatic table growth when batch exceeds 50% load factor of 16 slots.
        let big: Vec<u32> = (0..200u32).map(|i| (i * 13) % 64).collect();
        idx.dedup(&big);
        assert!(idx.slots.len() >= 512);
        assert_eq!(idx.unique_keys().len(), 64);
        for (i, &k) in big.iter().enumerate() {
            assert_eq!(idx.unique_keys()[idx.pos_to_unique()[i] as usize], k);
        }
    }

    fn naive_decode_synthetic(
        shards: &[Vec<u8>],
        rows_per_shard: usize,
        trits_bps: usize,
        indices: &[u32],
    ) -> Vec<u16> {
        let lut = base3_lut_i8();
        let mut out = vec![0u16; indices.len() * 128];
        for (i, &idx) in indices.iter().enumerate() {
            let sh = (idx as usize) / rows_per_shard;
            let rw = (idx as usize) - sh * rows_per_shard;
            let data = &shards[sh];
            let e0 = rw * 128;
            let b0 = e0 / 5;
            let d0 = e0 - b0 * 5;
            let n_bytes = (d0 + 128 + 4) / 5;
            let sc_off = trits_bps + rw * 2;
            let sc = f16::from_le_bytes([data[sc_off], data[sc_off + 1]])
                .to_f32()
                .max(1e-8);
            let val_tbl = [f32_to_bf16_rne(-sc), 0u16, f32_to_bf16_rne(sc)];
            let dst = &mut out[i * 128..(i + 1) * 128];
            let mut written = 0usize;
            let mut start_d = d0;
            for &b in &data[b0..b0 + n_bytes] {
                let trits = &lut[b as usize];
                for &t in &trits[start_d..5] {
                    dst[written] = val_tbl[(t + 1) as usize];
                    written += 1;
                    if written == 128 {
                        break;
                    }
                }
                if written == 128 {
                    break;
                }
                start_d = 0;
            }
        }
        out
    }

    #[test]
    fn gather_cpu_bf16_bit_exact_with_heavy_duplicates() {
        let rows_per_shard = 64usize;
        let width = ENGRAM_DEFAULT_WIDTH;
        let trits_bps = (rows_per_shard * width).div_ceil(5);
        let scale_bps = rows_per_shard * 2;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("engram_dedup_parity_{}", std::process::id()));
        let lookup_dir = dir.join("lookup");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&lookup_dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let mut shard_bytes = Vec::with_capacity(ENGRAM_NUM_SHARDS);
        for s in 0..ENGRAM_NUM_SHARDS {
            let mut buf = vec![0u8; trits_bps + scale_bps];
            // Valid base-3 packed bytes are in 0..243.
            for (j, byte) in buf[..trits_bps].iter_mut().enumerate() {
                *byte = ((s * 37 + j * 13 + 7) % 243) as u8;
            }
            for r in 0..rows_per_shard {
                let sc_val = 0.05f32 + ((s * 7 + r * 3) % 29) as f32 * 0.03125;
                let bits = f16::from_f32(sc_val).to_le_bytes();
                buf[trits_bps + r * 2] = bits[0];
                buf[trits_bps + r * 2 + 1] = bits[1];
            }
            std::fs::write(lookup_dir.join(format!("{s:03}.tern")), &buf).unwrap();
            shard_bytes.push(buf);
        }

        let mmap_tbl = EngramTable::open(&dir, rows_per_shard, width, EngramMode::CpuMmap, None)
            .expect("open CpuMmap");
        let ssd_tbl = EngramTable::open(&dir, rows_per_shard, width, EngramMode::SsdStream, None)
            .expect("open SsdStream");

        let total_rows = (ENGRAM_NUM_SHARDS * rows_per_shard) as u32;
        // 1) Small batch with duplicates (T=1, 16 lookups)
        let small_dups: Vec<u32> = vec![5, 5, 130, 5, 8191, 130, 0, 0, 4097, 5, 63, 64, 64, 1, 2, 5];
        // 2) Heavy-duplicate prefill batch (512 lookups, 80 unique keys across many shards, unsorted)
        let heavy_dups: Vec<u32> = (0..512u32)
            .map(|i| ((i.wrapping_mul(17) % 80).wrapping_mul(97) + 11) % total_rows)
            .collect();
        // 3) All-unique large batch (256 unique keys across shards)
        let all_unique: Vec<u32> = (0..256u32)
            .map(|i| (i * 31 + 3) % total_rows)
            .collect();
        // 4) Extreme fan-out: 256 copies of a single row
        let all_same = vec![(73 * rows_per_shard + 41) as u32; 256];

        for batch in [&small_dups, &heavy_dups, &all_unique, &all_same] {
            let expected = naive_decode_synthetic(&shard_bytes, rows_per_shard, trits_bps, batch);

            let mut got_mmap = vec![0xBEEFu16; batch.len() * width];
            mmap_tbl.gather_cpu_bf16(batch, &mut got_mmap).unwrap();
            assert_eq!(got_mmap, expected, "CpuMmap mismatch for len={}", batch.len());

            let mut got_ssd = vec![0xCAFEu16; batch.len() * width];
            ssd_tbl.gather_cpu_bf16(batch, &mut got_ssd).unwrap();
            assert_eq!(got_ssd, expected, "SsdStream mismatch for len={}", batch.len());
        }
    }

    #[test]
    fn pread_chunk_len_caps_at_1gib() {
        let gib = 1024 * 1024 * 1024usize;
        assert_eq!(pread_chunk_len(0), 0);
        assert_eq!(pread_chunk_len(4096), 4096);
        assert_eq!(pread_chunk_len(gib), gib);
        assert_eq!(pread_chunk_len(gib + 1), gib);
        assert_eq!(pread_chunk_len(3 * gib), gib);
    }

    #[test]
    fn macos_working_set_reserve_and_auto_mode_selection() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;

        // < 64 GiB Macs default to 2048 MiB WindowServer/IOGPU reserve.
        let ws_16 = compute_working_set_bytes(16 * gib, None);
        assert_eq!(ws_16, 16 * gib - 2048 * mib);
        assert_eq!(resolve_auto_for_available_bytes(ws_16), EngramMode::SsdStream);

        let ws_24 = compute_working_set_bytes(24 * gib, None);
        assert_eq!(ws_24, 24 * gib - 2048 * mib); // 22 GiB -> CpuMmap (safe under WindowServer)
        assert_eq!(resolve_auto_for_available_bytes(ws_24), EngramMode::CpuMmap);

        // Explicit 0 MiB override on 24 GiB restores full 24 GiB -> MetalNocopy.
        let ws_24_no_res = compute_working_set_bytes(24 * gib, Some(0));
        assert_eq!(ws_24_no_res, 24 * gib);
        assert_eq!(
            resolve_auto_for_available_bytes(ws_24_no_res),
            EngramMode::MetalNocopy
        );

        let ws_32 = compute_working_set_bytes(32 * gib, None);
        assert_eq!(ws_32, 32 * gib - 2048 * mib); // 30 GiB -> MetalNocopy
        assert_eq!(resolve_auto_for_available_bytes(ws_32), EngramMode::MetalNocopy);

        // >= 64 GiB Macs apply 0 default reserve unless explicitly overridden.
        assert_eq!(compute_working_set_bytes(64 * gib, None), 64 * gib);
        assert_eq!(
            compute_working_set_bytes(64 * gib, Some(4096)),
            64 * gib - 4096 * mib
        );

        // Oversized reserve saturates cleanly at 0.
        assert_eq!(compute_working_set_bytes(16 * gib, Some(32_768)), 0);

        // Live host check: explicit 2048 MiB reserve yields <= explicit 0 MiB reserve.
        let live_full = macos_available_working_set_bytes(Some(0));
        let live_res = macos_available_working_set_bytes(Some(2048));
        assert!(live_full >= live_res);
        assert_eq!(live_full.saturating_sub(live_res), 2048 * mib);
    }

    #[test]
    fn anchor_token_prefetch_addresses_match_full_verification_and_ssd_cache_parity() {
        let rows_per_shard = 64usize;
        let width = ENGRAM_DEFAULT_WIDTH;
        let trits_bps = (rows_per_shard * width).div_ceil(5);
        let scale_bps = rows_per_shard * 2;
        let total_rows = (ENGRAM_NUM_SHARDS * rows_per_shard) as i64;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("engram_anchor_prefetch_{}", std::process::id()));
        let lookup_dir = dir.join("lookup");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&lookup_dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let mut shard_bytes = Vec::with_capacity(ENGRAM_NUM_SHARDS);
        for s in 0..ENGRAM_NUM_SHARDS {
            let mut buf = vec![0u8; trits_bps + scale_bps];
            for (j, byte) in buf[..trits_bps].iter_mut().enumerate() {
                *byte = ((s * 41 + j * 19 + 5) % 243) as u8;
            }
            for r in 0..rows_per_shard {
                let sc_val = 0.04f32 + ((s * 11 + r * 5) % 31) as f32 * 0.03125;
                let bits = f16::from_f32(sc_val).to_le_bytes();
                buf[trits_bps + r * 2] = bits[0];
                buf[trits_bps + r * 2 + 1] = bits[1];
            }
            std::fs::write(lookup_dir.join(format!("{s:03}.tern")), &buf).unwrap();
            shard_bytes.push(buf);
        }

        let mult = [100_003i64, 200_003, 300_007];
        let per_head = total_rows / 16; // 512 rows per head -> spans all 128 shards
        let vocab_sizes: [i64; 16] = std::array::from_fn(|i| per_head - (i as i64) * 3);
        let offsets: [i64; 16] = std::array::from_fn(|i| (i as i64) * per_head);

        let mmap_tbl = EngramTable::open(&dir, rows_per_shard, width, EngramMode::CpuMmap, None)
            .expect("open CpuMmap");
        mmap_tbl.set_ngram_params(mult, vocab_sizes, offsets);

        let ssd_tbl = Arc::new(
            EngramTable::open(&dir, rows_per_shard, width, EngramMode::SsdStream, None)
                .expect("open SsdStream"),
        );
        ssd_tbl.set_ngram_params(mult, vocab_sizes, offsets);

        // 1. Regression check across start-of-sequence, 1-token prefix, EOS reset, and general histories:
        //    anchor-token indices & shard/row byte addresses must match full verification 100% identically!
        let cases: &[(Option<u32>, Option<u32>, u32, [u32; 4])] = &[
            (None, None, 42, [42, 100, 200, 300]),
            (None, Some(17), 42, [42, 101, 201, 301]),
            (Some(99), Some(ENGRAM_EOS_ID as u32), 77, [77, 102, 202, 302]),
            (Some(ENGRAM_EOS_ID as u32), Some(55), 88, [88, 103, 203, 303]),
            (Some(12_345), Some(67_890), 111_222, [111_222, 9, 8, 7]),
        ];

        for &(prev2, prev1, anchor, verify_block) in cases {
            assert_eq!(verify_block[0], anchor);

            let anchor_indices = EngramTable::compute_anchor_ngram_indices(
                prev2,
                prev1,
                anchor,
                &mult,
                &vocab_sizes,
                &offsets,
            );
            let mut full_ctx = [
                prev2.map_or(ENGRAM_EOS_ID, |t| t as i64),
                prev1.map_or(ENGRAM_EOS_ID, |t| t as i64),
            ];
            let full_indices = EngramTable::compute_ngram_indices(
                &verify_block,
                &mut full_ctx,
                &mult,
                &vocab_sizes,
                &offsets,
            );

            assert_eq!(
                &anchor_indices[..],
                &full_indices[..16],
                "anchor n-gram indices must match token 0 of full verification for ({prev2:?}, {prev1:?}, {anchor})"
            );

            let addrs = mmap_tbl.compute_anchor_row_addresses(
                prev2,
                prev1,
                anchor,
                &mult,
                &vocab_sizes,
                &offsets,
            );
            for h in 0..16 {
                let addr = addrs[h].expect("in-bounds anchor address");
                let idx = full_indices[h] as usize;
                let expected_shard = idx / rows_per_shard;
                let expected_row = idx - expected_shard * rows_per_shard;
                let expected_e0 = expected_row * width;
                let expected_b0 = expected_e0 / 5;
                let expected_d0 = expected_e0 - expected_b0 * 5;
                let expected_nbytes = (expected_d0 + width + 4) / 5;
                let expected_sc_off = trits_bps + expected_row * 2;

                assert_eq!(addr.row_index, full_indices[h]);
                assert_eq!(addr.shard, expected_shard);
                assert_eq!(addr.row_in_shard, expected_row);
                assert_eq!(addr.trits_byte_offset, expected_b0);
                assert_eq!(addr.trits_byte_len, expected_nbytes);
                assert_eq!(addr.scale_byte_offset, expected_sc_off);
                assert_eq!(addr.scale_byte_len, 2);
            }

            // CpuMmap bounded madvise(MADV_WILLNEED) succeeds and respects page budget.
            let pages = mmap_tbl.prefetch_anchor_token(prev2, prev1, anchor);
            assert!(
                pages <= ANCHOR_PREFETCH_MAX_PAGES,
                "CpuMmap prefetch exceeded max page budget: {pages} > {ANCHOR_PREFETCH_MAX_PAGES}"
            );
            #[cfg(unix)]
            assert!(pages >= 1, "expected >= 1 advised page on Unix CpuMmap");
        }

        // 2. SsdStream async worker anchor warmup -> full verification gather hits decoded token-0 cache
        //    and produces 100% bit-exact BF16 output!
        let Ok(metal_ctx) = crate::metal::MetalContext::new() else {
            return;
        };
        let prefetcher = AsyncEngramPrefetch::start(Arc::clone(&ssd_tbl));
        let prev2 = Some(12_345u32);
        let prev1 = Some(67_890u32);
        let verify_block = [111_222u32, 9, 8, 7];

        let queued = ssd_tbl.prefetch_anchor_token(prev2, prev1, verify_block[0]);
        assert_eq!(queued, 16, "SsdStream should enqueue 16 anchor rows into pup-engram-prefetch");
        prefetcher.wait().expect("anchor warmup complete");

        let out_buf = MtlBuffer::alloc(&metal_ctx.device, verify_block.len() * 16 * width * 2).unwrap();
        let mut ctx_async = [prev2.unwrap() as i64, prev1.unwrap() as i64];
        prefetcher.prefetch_tokens(
            &verify_block,
            &mut ctx_async,
            &mult,
            &vocab_sizes,
            &offsets,
            out_buf.clone(),
            0,
        );
        prefetcher.wait().expect("full verify gather complete");
        assert_eq!(
            prefetcher.anchor_cache_hits(),
            1,
            "full verify gather must hit warmed anchor cache for token 0"
        );

        let mut ctx_ref = [prev2.unwrap() as i64, prev1.unwrap() as i64];
        let ref_indices = EngramTable::compute_ngram_indices(
            &verify_block,
            &mut ctx_ref,
            &mult,
            &vocab_sizes,
            &offsets,
        );
        let expected_bf16 = naive_decode_synthetic(&shard_bytes, rows_per_shard, trits_bps, &ref_indices);
        assert_eq!(
            out_buf.as_slice::<u16>(expected_bf16.len()),
            expected_bf16.as_slice(),
            "SsdStream anchor-cached full verify gather must be bit-exact"
        );
    }

    #[test]
    fn hot_row_cache_hit_miss_2way_eviction_disable_and_bit_exact() {
        assert_eq!(parse_engram_ram_cache_mib("32"), Some(32));
        assert_eq!(parse_engram_ram_cache_mib(" 0 "), Some(0));
        assert_eq!(parse_engram_ram_cache_mib("invalid"), None);

        // 1. Zero-size disable (=0): 0 bytes allocated, always misses, insert is a no-op.
        let mut disabled = HotRowCache::with_mib(0, 32);
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.num_sets(), 0);
        assert_eq!(disabled.capacity_rows(), 0);
        assert_eq!(disabled.allocated_bytes(), 0);
        let payload_a = [0x11u8; 32];
        disabled.insert(7, &payload_a);
        let mut out = [0u8; 32];
        assert!(!disabled.get(7, &mut out));
        assert_eq!(disabled.hits(), 0);
        assert_eq!(disabled.misses(), 1);

        // 2. Single-set (num_sets == 1) exact 2-way LRU eviction & zero per-read realloc:
        //    All keys hash to set 0, exercising both ways and LRU victim selection deterministically.
        let mut cache = HotRowCache::with_sets(1, 32);
        assert!(cache.is_enabled());
        assert_eq!(cache.capacity_rows(), 2);
        let slab_ptr = cache.slab.as_ptr();

        let p0: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add(1));
        let p1: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(5).wrapping_add(2));
        let p2: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));

        assert!(!cache.get(10, &mut out));
        assert_eq!(cache.misses(), 1);

        cache.insert(10, &p0); // way 0 = 10 (MRU), way 1 = empty
        cache.insert(20, &p1); // way 1 = 20 (MRU), way 0 = 10 (LRU)

        // Touch key 10 -> promotes key 10 to MRU, demotes key 20 to LRU!
        assert!(cache.get(10, &mut out));
        assert_eq!(out, p0, "bit-exact payload for key 10");
        assert_eq!(cache.hits(), 1);

        // Insert key 30 -> MUST evict LRU key 20 while keeping MRU key 10 resident!
        cache.insert(30, &p2);
        assert!(!cache.get(20, &mut out), "LRU key 20 must have been evicted");
        assert!(cache.get(10, &mut out), "MRU key 10 must survive eviction");
        assert_eq!(out, p0);
        assert!(cache.get(30, &mut out), "newly inserted key 30 must hit");
        assert_eq!(out, p2);
        assert_eq!(cache.hits(), 3);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.slab.as_ptr(), slab_ptr, "slab must never reallocate");

        // Update existing key in place (including u32::MAX sentinel-free key).
        cache.insert(u32::MAX, &p1); // evicts LRU key 10 (since key 30 was just read)
        assert!(cache.get(u32::MAX, &mut out));
        assert_eq!(out, p1);
        assert!(cache.get(30, &mut out));
        assert_eq!(out, p2);

        // 3. Budgeted MiB constructor stays strictly <= budget_bytes.
        let budgeted = HotRowCache::with_mib(1, 32);
        assert!(budgeted.is_enabled());
        assert!(budgeted.allocated_bytes() <= 1024 * 1024);
        assert!(budgeted.capacity_rows() > 20_000);
    }

    #[test]
    fn ssd_stream_hot_row_cache_hits_skip_pread_and_match_bit_exact() {
        let rows_per_shard = 64usize;
        let width = ENGRAM_DEFAULT_WIDTH;
        let trits_bps = (rows_per_shard * width).div_ceil(5);
        let scale_bps = rows_per_shard * 2;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("engram_hotrow_ssd_{}", std::process::id()));
        let lookup_dir = dir.join("lookup");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&lookup_dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let mut shard_bytes = Vec::with_capacity(ENGRAM_NUM_SHARDS);
        for s in 0..ENGRAM_NUM_SHARDS {
            let mut buf = vec![0u8; trits_bps + scale_bps];
            for (j, byte) in buf[..trits_bps].iter_mut().enumerate() {
                *byte = ((s * 29 + j * 17 + 3) % 243) as u8;
            }
            for r in 0..rows_per_shard {
                let sc_val = 0.06f32 + ((s * 5 + r * 7) % 23) as f32 * 0.03125;
                let bits = f16::from_f32(sc_val).to_le_bytes();
                buf[trits_bps + r * 2] = bits[0];
                buf[trits_bps + r * 2 + 1] = bits[1];
            }
            std::fs::write(lookup_dir.join(format!("{s:03}.tern")), &buf).unwrap();
            shard_bytes.push(buf);
        }

        let ssd_tbl = EngramTable::open(&dir, rows_per_shard, width, EngramMode::SsdStream, None)
            .expect("open SsdStream");
        ssd_tbl.set_hot_row_cache_mib(4); // ~114k hot rows for deterministic 100% hit test
        assert!(ssd_tbl.hot_row_cache_capacity_rows() > 50_000);

        let total_rows = (ENGRAM_NUM_SHARDS * rows_per_shard) as u32;
        // Exercise all 3 SsdStream tiers: <8 (4 rows), 8..64 (16 rows), and >=64 (96 rows).
        let small_batch: Vec<u32> = vec![3, 70, 512, 1025];
        let med_batch: Vec<u32> = (0..16u32).map(|i| (i * 197 + 11) % total_rows).collect();
        let big_batch: Vec<u32> = (0..96u32).map(|i| (i * 73 + 5) % total_rows).collect();

        for batch in [&small_batch, &med_batch, &big_batch] {
            let expected = naive_decode_synthetic(&shard_bytes, rows_per_shard, trits_bps, batch);

            // First gather: populates hot-row cache via pread.
            let mut out1 = vec![0xDEADu16; batch.len() * width];
            ssd_tbl.gather_cpu_bf16(batch, &mut out1).unwrap();
            assert_eq!(out1, expected);

            // Second gather of identical batch: MUST hit HotRowCache 100% (0 new misses) & be bit-exact!
            let (hits_before, misses_before) = ssd_tbl.hot_row_cache_stats();
            let mut out2 = vec![0xBEEFu16; batch.len() * width];
            ssd_tbl.gather_cpu_bf16(batch, &mut out2).unwrap();
            assert_eq!(out2, expected);
            let (hits_after, misses_after) = ssd_tbl.hot_row_cache_stats();
            assert_eq!(
                hits_after - hits_before,
                batch.len() as u64,
                "repeat gather of {} unique rows must 100% hit HotRowCache",
                batch.len()
            );
            assert_eq!(
                misses_after, misses_before,
                "repeat gather must incur 0 HotRowCache misses (skipping pread)"
            );
        }

        // Disabled mode (=0 MiB) still returns 100% bit-exact results.
        ssd_tbl.set_hot_row_cache_mib(0);
        assert_eq!(ssd_tbl.hot_row_cache_capacity_rows(), 0);
        let expected_big =
            naive_decode_synthetic(&shard_bytes, rows_per_shard, trits_bps, &big_batch);
        let mut out_disabled = vec![0xCAFEu16; big_batch.len() * width];
        ssd_tbl
            .gather_cpu_bf16(&big_batch, &mut out_disabled)
            .unwrap();
        assert_eq!(out_disabled, expected_big);
    }

    #[test]
    fn slow_engram_io_telemetry_and_non_blocking_readahead_yield() {
        // 1. EngramIoTelemetry tracks rolling slow reads (> 2 ms), max/mean us, and yields.
        let tel = EngramIoTelemetry::new();
        assert_eq!(tel.snapshot().total_reads, 0);
        assert_eq!(tel.snapshot().slow_threshold_us, ENGRAM_SLOW_READ_THRESHOLD_US);

        tel.record_pread_us(150);
        tel.record_pread_us(450);
        tel.record_pread_us(2_000); // boundary (not strictly > 2 ms)
        tel.record_pread_us(2_500); // slow #1
        tel.record_pread_us(4_900); // slow #2
        tel.record_prefetch_yield();

        let snap = tel.snapshot();
        assert_eq!(snap.total_reads, 5);
        assert_eq!(snap.slow_read_count, 2);
        assert_eq!(snap.rolling_slow_read_count, 2);
        assert_eq!(snap.rolling_window_samples, 5);
        assert_eq!(snap.max_read_us, 4_900);
        assert_eq!(snap.rolling_max_us, 4_900);
        assert!((snap.mean_read_us - 2_000.0).abs() < 1e-6);
        assert!((snap.rolling_mean_us - 2_000.0).abs() < 1e-6);
        assert_eq!(snap.prefetch_yields, 1);

        // Push 64 fast reads -> rolling slow-read count decays back to 0 while lifetime total stays 2!
        for _ in 0..ENGRAM_IO_ROLLING_WINDOW {
            tel.record_pread_us(100);
        }
        let snap2 = tel.snapshot();
        assert_eq!(snap2.total_reads, 5 + ENGRAM_IO_ROLLING_WINDOW as u64);
        assert_eq!(snap2.slow_read_count, 2);
        assert_eq!(snap2.rolling_slow_read_count, 0);
        assert_eq!(snap2.rolling_max_us, 100);
        assert!((snap2.rolling_mean_us - 100.0).abs() < 1e-6);
        assert_eq!(snap2.max_read_us, 4_900);

        // 2. Non-blocking read-ahead guard: synthetic SsdStream table records real `pread`
        //    telemetry and yields immediately when `fg_waiting` is signaled!
        let rows_per_shard = 32usize;
        let width = ENGRAM_DEFAULT_WIDTH;
        let trits_bps = (rows_per_shard * width).div_ceil(5);
        let scale_bps = rows_per_shard * 2;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("engram_telemetry_yield_{}", std::process::id()));
        let lookup_dir = dir.join("lookup");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&lookup_dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let mut shard_buf = vec![0u8; trits_bps + scale_bps];
        for (j, b) in shard_buf[..trits_bps].iter_mut().enumerate() {
            *b = ((j * 13 + 5) % 243) as u8;
        }
        for s in 0..ENGRAM_NUM_SHARDS {
            std::fs::write(lookup_dir.join(format!("{s:03}.tern")), &shard_buf).unwrap();
        }

        let ssd_tbl = Arc::new(
            EngramTable::open(&dir, rows_per_shard, width, EngramMode::SsdStream, None)
                .expect("open SsdStream"),
        );
        ssd_tbl.set_hot_row_cache_mib(0);
        let mut out = vec![0u16; 16 * width];
        let batch: [u32; 16] = std::array::from_fn(|i| (i * rows_per_shard) as u32);
        ssd_tbl.gather_cpu_bf16(&batch, &mut out).unwrap();
        assert!(
            ssd_tbl.io_telemetry().total_reads >= 16,
            "SsdStream gather must record pread telemetry"
        );

        // Interruptible gather yields immediately before reading any row when cancel flag is set.
        let cancel = AtomicBool::new(true);
        let yields_before = ssd_tbl.io_telemetry().prefetch_yields;
        let completed = ssd_tbl
            .gather_cpu_bf16_interruptible(&batch, &mut out, &cancel)
            .unwrap();
        assert!(!completed, "must yield immediately when foreground is waiting");
        assert_eq!(ssd_tbl.io_telemetry().prefetch_yields, yields_before + 1);

        // AsyncEngramPrefetch refuses anchor warmup non-blockingly while foreground is waiting.
        let prefetcher = AsyncEngramPrefetch::start(Arc::clone(&ssd_tbl));
        prefetcher.set_foreground_waiting(true);
        assert!(prefetcher.is_foreground_waiting());
        assert!(
            !prefetcher.prefetch_anchor_indices(batch),
            "anchor warmup must yield immediately when foreground decode is waiting"
        );
        assert!(prefetcher.prefetch_yields() >= yields_before + 2);
        prefetcher.set_foreground_waiting(false);
        assert!(!prefetcher.is_foreground_waiting());
        assert!(prefetcher.prefetch_anchor_indices(batch));
        prefetcher.wait().unwrap();
    }

    #[test]
    fn engram_extent_coalesced_planner_bit_exact_and_fewer_syscalls() {
        assert!(parse_engram_coalesce_env("1"));
        assert!(parse_engram_coalesce_env("true"));
        assert!(!parse_engram_coalesce_env("0"));
        assert!(!parse_engram_coalesce_env("false"));

        // 1. Unit-test pure extent planner splitting at max_run_rows = 64 and gap threshold.
        let rows: Vec<(u32, u32)> = vec![
            (0, 0),
            (3, 1),
            (63, 2),  // span = 64 -> fits in extent 0
            (64, 3),  // span = 65 > 64 -> starts extent 1
            (70, 4),  // fits in extent 1
            (200, 5), // gap = 130 > 63 -> starts extent 2
        ];
        let exts = plan_engram_shard_extents(
            5,
            &rows,
            ENGRAM_COALESCE_MAX_GAP_ROWS,
            ENGRAM_COALESCE_MAX_RUN_ROWS,
        );
        assert_eq!(exts.len(), 3);
        assert_eq!(
            exts[0],
            EngramReadExtent {
                shard: 5,
                start_row: 0,
                end_row: 63,
                item_start: 0,
                item_end: 3,
            }
        );
        assert_eq!(
            exts[1],
            EngramReadExtent {
                shard: 5,
                start_row: 64,
                end_row: 70,
                item_start: 3,
                item_end: 5,
            }
        );
        assert_eq!(
            exts[2],
            EngramReadExtent {
                shard: 5,
                start_row: 200,
                end_row: 200,
                item_start: 5,
                item_end: 6,
            }
        );

        // 2. End-to-end synthetic SsdStream parity: coalesced vs per-row pread on clustered &
        //    unsorted duplicate batches (both cache=0 and cache=1 MiB).
        let rows_per_shard = 256usize;
        let width = ENGRAM_DEFAULT_WIDTH;
        let trits_bps = (rows_per_shard * width).div_ceil(5);
        let scale_bps = rows_per_shard * 2;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("engram_coalesce_test_{}", std::process::id()));
        let lookup_dir = dir.join("lookup");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&lookup_dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let mut shard_bytes = Vec::with_capacity(ENGRAM_NUM_SHARDS);
        for s in 0..ENGRAM_NUM_SHARDS {
            let mut buf = vec![0u8; trits_bps + scale_bps];
            for (j, b) in buf[..trits_bps].iter_mut().enumerate() {
                *b = ((s * 31 + j * 17 + 9) % 243) as u8;
            }
            for r in 0..rows_per_shard {
                let sc = 0.02 + ((s * 7 + r) % 41) as f32 * 0.013;
                let le = f16::from_f32(sc).to_le_bytes();
                buf[trits_bps + r * 2] = le[0];
                buf[trits_bps + r * 2 + 1] = le[1];
            }
            std::fs::write(lookup_dir.join(format!("{s:03}.tern")), &buf).unwrap();
            shard_bytes.push(buf);
        }

        let ssd_tbl = EngramTable::open(&dir, rows_per_shard, width, EngramMode::SsdStream, None)
            .expect("open SsdStream");

        // Build an unsorted, duplicate-heavy batch hitting clustered rows across 4 shards
        // (hits row 0, mod-5 offsets, dense runs > 64 rows, and isolated tail rows).
        let mut batch = Vec::new();
        for sh in [0usize, 3, 19, 127] {
            let base = (sh * rows_per_shard) as u32;
            for r in (0..90u32).step_by(2) {
                batch.push(base + r);
            }
            batch.push(base + 255); // isolated last row in shard
        }
        // Reverse and duplicate a slice to stress sorting + dedup scatter.
        batch.reverse();
        let dup_tail: Vec<u32> = batch.iter().copied().take(32).collect();
        batch.extend(dup_tail);

        let expected = naive_decode_synthetic(&shard_bytes, rows_per_shard, trits_bps, &batch);

        for &cache_mib in &[0usize, 1usize] {
            ssd_tbl.set_hot_row_cache_mib(cache_mib);

            ssd_tbl.reset_io_telemetry();
            let mut out_legacy = vec![0xBEEFu16; batch.len() * width];
            ssd_tbl
                .gather_cpu_bf16_with_coalesce(&batch, &mut out_legacy, false)
                .unwrap();
            let legacy_reads = ssd_tbl.io_telemetry().total_reads;
            assert_eq!(out_legacy, expected, "legacy mismatch cache_mib={cache_mib}");

            // Clear hot-row cache so coalesced path also misses 100% from disk.
            ssd_tbl.set_hot_row_cache_mib(cache_mib);
            ssd_tbl.reset_io_telemetry();
            let mut out_coal = vec![0xCAFEu16; batch.len() * width];
            ssd_tbl
                .gather_cpu_bf16_with_coalesce(&batch, &mut out_coal, true)
                .unwrap();
            let coal_reads = ssd_tbl.io_telemetry().total_reads;
            assert_eq!(out_coal, out_legacy, "coalesced != legacy cache_mib={cache_mib}");
            assert!(
                coal_reads * 2 <= legacy_reads,
                "expected >=2x syscall reduction (coal={coal_reads}, legacy={legacy_reads})"
            );

            if cache_mib > 0 {
                // Repeat gather must hit hot-row RAM cache with 0 disk reads.
                ssd_tbl.reset_io_telemetry();
                let mut out_cached = vec![0u16; batch.len() * width];
                ssd_tbl
                    .gather_cpu_bf16_with_coalesce(&batch, &mut out_cached, true)
                    .unwrap();
                assert_eq!(out_cached, expected);
                assert_eq!(ssd_tbl.io_telemetry().total_reads, 0);
            }
        }
    }
}
