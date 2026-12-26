use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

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
            "auto" => {
                let ram_gib = host_memory_gib();
                if ram_gib >= 24.0 {
                    Ok(Self::MetalNocopy)
                } else if ram_gib >= 19.0 {
                    Ok(Self::CpuMmap)
                } else {
                    Ok(Self::SsdStream)
                }
            }
            other => bail!(
                "Unsupported engram mode '{other}'; expected 'auto', 'metal_nocopy', 'cpu_mmap', or 'ssd_stream'"
            ),
        }
    }
}

fn host_memory_gib() -> f64 {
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
        (memsize as f64) / (1024.0 * 1024.0 * 1024.0)
    } else {
        16.0
    }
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

/// Layer-2 ternary Engram lookup table (`128` shards x `[rows_per_shard, 128]`).
pub struct EngramTable {
    pub mode: EngramMode,
    pub rows_per_shard: usize,
    pub width: usize,
    pub trits_bytes_per_shard: usize,
    pub scale_bytes_per_shard: usize,
    backing: EngramBacking,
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

        Ok(Self {
            mode,
            rows_per_shard,
            width,
            trits_bytes_per_shard,
            scale_bytes_per_shard,
            backing,
        })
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

        let mut history = Vec::with_capacity(2 + t_len);
        history.push(ctx[0]);
        history.push(ctx[1]);
        for &tok in token_ids {
            history.push(tok as i64);
        }

        let mut out = vec![0u32; t_len * 16];
        for t in 0..t_len {
            let p = 2 + t;
            let tok0 = history[p];
            let prev1 = history[p - 1];
            let prev2 = history[p - 2];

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
        }

        ctx[0] = history[t_len];
        ctx[1] = history[t_len + 1];
        out
    }

    /// Decode `indices.len()` rows (each 128 elements) into `out_bf16` (`u16` RNE BF16 bit patterns).
    ///
    /// For 1 token (`16` indices), writes `2048` BF16 values directly into `out_bf16[..2048]`.
    pub fn gather_cpu_bf16(&self, indices: &[u32], out_bf16: &mut [u16]) -> Result<()> {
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
                if indices.len() >= 64 {
                    out_bf16[..needed]
                        .par_chunks_exact_mut(128)
                        .zip(indices.par_iter())
                        .try_for_each(|(dst, &idx)| read_mmap(idx, dst))?;
                } else {
                    for (i, &idx) in indices.iter().enumerate() {
                        read_mmap(idx, &mut out_bf16[i * 128..(i + 1) * 128])?;
                    }
                }
            }
            EngramBacking::SsdStream(guard) => {
                let fds = &guard.fds;
                let read_one = |idx: u32, dst: &mut [u16]| -> Result<()> {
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
                    pread_exact(fd, &mut raw_buf[..n_bytes], b0 as libc::off_t)?;
                    let mut sc_buf = [0u8; 2];
                    pread_exact(fd, &mut sc_buf, (trits_bps + rw * 2) as libc::off_t)?;
                    let sc = f16::from_le_bytes(sc_buf).to_f32();
                    decode_row(&raw_buf[..n_bytes], d0, sc, dst);
                    Ok(())
                };

                if indices.len() >= 128 {
                    // Prefill path: deduplicate + sort by (shard, row) for NVMe locality and
                    // coalesce same-page 4KB scale reads within each shard.
                    let mut uniq: Vec<u32> = indices.to_vec();
                    uniq.sort_unstable();
                    uniq.dedup();

                    // Group unique indices by shard so each shard's reads run sequentially in
                    // ascending offset order, parallelized across shards with rayon.
                    let mut by_shard: Vec<Vec<(usize, usize)>> = vec![Vec::new(); fds.len()];
                    for (u_pos, &idx) in uniq.iter().enumerate() {
                        let sh = (idx as usize) / rows_per_shard;
                        let rw = (idx as usize) - sh * rows_per_shard;
                        if sh >= fds.len() {
                            bail!("Engram index {idx} out of bounds (shard {sh})");
                        }
                        by_shard[sh].push((u_pos, rw));
                    }

                    let mut uniq_decoded = vec![0u16; uniq.len() * 128];
                    let uniq_ptr = uniq_decoded.as_mut_ptr() as usize;

                    by_shard
                        .par_iter()
                        .enumerate()
                        .try_for_each(|(sh, items)| -> Result<()> {
                            if items.is_empty() {
                                return Ok(());
                            }
                            let fd = fds[sh];
                            let mut sc_page = [0u8; 4098];
                            let mut sc_page_off: isize = -1;
                            let mut raw_buf = [0u8; 32];
                            let shard_end_sc = trits_bps + self.scale_bytes_per_shard;
                            for &(u_pos, rw) in items {
                                let e0 = rw * 128;
                                let b0 = e0 / 5;
                                let d0 = e0 - b0 * 5;
                                let n_bytes = (d0 + 128 + 4) / 5;
                                pread_exact(fd, &mut raw_buf[..n_bytes], b0 as libc::off_t)?;

                                let sc_abs = trits_bps + rw * 2;
                                let page_base = (sc_abs & !4095usize) as isize;
                                if page_base != sc_page_off {
                                    let avail = (shard_end_sc - page_base as usize).min(4098);
                                    pread_exact(fd, &mut sc_page[..avail], page_base as libc::off_t)?;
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
                                        (uniq_ptr as *mut u16).add(u_pos * 128),
                                        128,
                                    )
                                };
                                decode_row(&raw_buf[..n_bytes], d0, sc, dst);
                            }
                            Ok(())
                        })?;

                    for (i, &idx) in indices.iter().enumerate() {
                        let u_pos = uniq.binary_search(&idx).expect("deduped index missing");
                        out_bf16[i * 128..(i + 1) * 128]
                            .copy_from_slice(&uniq_decoded[u_pos * 128..(u_pos + 1) * 128]);
                    }
                } else if indices.len() >= 8 {
                    out_bf16[..needed]
                        .par_chunks_exact_mut(128)
                        .zip(indices.par_iter())
                        .try_for_each(|(dst, &idx)| read_one(idx, dst))?;
                } else {
                    for (i, &idx) in indices.iter().enumerate() {
                        read_one(idx, &mut out_bf16[i * 128..(i + 1) * 128])?;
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
                for (i, &idx) in indices.iter().enumerate() {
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
                        &mut out_bf16[i * 128..(i + 1) * 128],
                    );
                }
            }
        }
        Ok(())
    }
}

fn pread_exact(fd: libc::c_int, mut buf: &mut [u8], mut offset: libc::off_t) -> Result<()> {
    while !buf.is_empty() {
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len(),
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

struct PrefetchJob {
    indices: Vec<u32>,
    out_buf: MtlBuffer,
    out_offset_u16: usize,
}

struct PrefetchState {
    pending: Option<PrefetchJob>,
    in_flight: bool,
    last_error: Option<String>,
    shutdown: bool,
}

/// Persistent background worker thread that overlaps CPU/NVMe Engram gathering
/// with Layer 0 GPU execution, writing BF16 embeddings directly into a shared `MtlBuffer`.
pub struct AsyncEngramPrefetch {
    shared: Arc<(Mutex<PrefetchState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncEngramPrefetch {
    /// Spawn the persistent background prefetch worker bound to `table`.
    pub fn start(table: Arc<EngramTable>) -> Self {
        let shared = Arc::new((
            Mutex::new(PrefetchState {
                pending: None,
                in_flight: false,
                last_error: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("pup-engram-prefetch".to_string())
            .spawn(move || {
                let (lock, cv) = &*worker_shared;
                loop {
                    let job = {
                        let mut st = lock.lock().unwrap();
                        while st.pending.is_none() && !st.shutdown {
                            st = cv.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        st.pending.take().unwrap()
                    };

                    let needed = job.indices.len() * table.width;
                    let dst = job
                        .out_buf
                        .as_mut_slice::<u16>(job.out_offset_u16 + needed);
                    let res = table
                        .gather_cpu_bf16(&job.indices, &mut dst[job.out_offset_u16..]);

                    let mut st = lock.lock().unwrap();
                    st.last_error = res.err().map(|e| format!("{e:#}"));
                    st.in_flight = false;
                    cv.notify_all();
                }
            })
            .expect("Failed to spawn pup-engram-prefetch thread");

        Self {
            shared,
            handle: Some(handle),
        }
    }

    /// Kick off an asynchronous Engram gather directly into `out_buf` (at `out_offset_u16` BF16 elements).
    pub fn prefetch(&self, indices: Vec<u32>, out_buf: MtlBuffer, out_offset_u16: usize) {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap();
        while st.in_flight {
            st = cv.wait(st).unwrap();
        }
        st.last_error = None;
        st.in_flight = true;
        st.pending = Some(PrefetchJob {
            indices,
            out_buf,
            out_offset_u16,
        });
        cv.notify_one();
    }

    /// Block until the active prefetch finishes and return any I/O error.
    pub fn wait(&self) -> Result<()> {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap();
        while st.in_flight {
            st = cv.wait(st).unwrap();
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
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cv.notify_all();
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
}
