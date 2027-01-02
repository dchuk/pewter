//! Compact hybrid Prefix Checkpoint Bank ("Session Bank") for `pups serve`.
//!
//! Snapshots and restores the complete hybrid inference state (30 GDN recurrent + conv layers,
//! 10 QSA TQ4 Hadamard KV caches + sparse indexer state, Layer-1 PLE n-gram/conv state, and
//! optional DFlash2 KV ring + shortlist) into plain CPU RAM and optional NVMe `.pupcp` files:
//! - Repeated system prompts + tool definitions restore in ~10-15 ms instead of ~4.4 s cold prefill.
//! - Multiple concurrent agent sessions / tabs share one `pups serve` without thrashing each other.
//! - GDN `ssm_state` matrices (`30 × 32 × 128 × 128`) are compressed from FP32 to BF16 (`PUPCP002`,
//!   backward-compatible with `PUPCP001`), cutting per-slot RAM and NVMe size by ~45% (~75 MB -> ~43 MB).

use crate::dflash::{DFLASH_LAYERS, DFLASH_RING_CAP, DFlashRingState, DFlashShortlist};
use crate::state::ModelState;
use aes_gcm::aead::{Aead, OsRng, Payload, rand_core::RngCore};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::ffi::CString;
use std::fs;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{Ordering, compiler_fence};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default number of cached hybrid prefix checkpoints in CPU RAM (0 disables checkpointing).
pub const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;

/// Default disk budget (MiB) for NVMe-parked conversation checkpoints (`0` disables disk parking).
pub const DEFAULT_SESSION_DISK_MIB: usize = 2048;

/// Default rolling 24-hour SSD endurance write budget in GiB (`PEWTER_SSD_WRITE_BUDGET_GIB`).
pub const DEFAULT_SSD_WRITE_BUDGET_GIB: u64 = 50;

/// Rolling window duration (24 hours in seconds) for SSD TBW endurance tracking.
pub const SSD_WRITE_WINDOW_SECS: u64 = 24 * 60 * 60;

/// Minimum APFS free space (8 GiB) required to spill checkpoints to SSD; below this threshold
/// SSD spills pause cleanly and degrade to RAM-only operation (`haseebeqx/mist` `a891bdf9`).
pub const MIN_APFS_FREE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Default minimum estimated unshared-tail prefill time (ms) required before parking a short
/// conversation checkpoint (`PEWTER_PARK_MIN_PREFILL_MS`, `enigma-labz` `2559716590`).
pub const DEFAULT_PARK_MIN_PREFILL_MS: f64 = 500.0;

/// Default shallow prefix checkpoint boundary in tokens (`PEWTER_SHALLOW_PREFIX_TOKENS`).
/// Captures the shared system prompt + tool schema boundary on long prompts (`>= 2 * boundary`)
/// so sibling coding/agent sessions warm-start at 2,048 tokens instead of cold-prefilling from 0
/// (inspired by `DeeStiz/quench` two-point shallow + deep prefix checkpointing).
pub const DEFAULT_SHALLOW_PREFIX_TOKENS: usize = 2048;

/// Minimum prompt length multiplier relative to the shallow boundary before capturing a shallow
/// checkpoint alongside the deep end-of-prompt checkpoint (`prompt_len >= shallow_boundary * 2`).
pub const SHALLOW_PREFIX_MIN_PROMPT_MULT: usize = 2;

/// Default post-release background refill cooldown window in seconds (`PEWTER_REFILL_PAUSE_SECS`;
/// pure-MIT `gufo-org/gufo` PR #2756 & #2757) so macOS does not immediately re-thrash memory
/// after pressure-driven idle-tail checkpoint eviction.
pub const DEFAULT_REFILL_PAUSE_SECS: u64 = 5;

/// Apple Silicon page alignment (16 KiB) for direct `F_NOCACHE` windowed checkpoint reads.
pub const ALIGNED_NOCACHE_ALIGNMENT: usize = 16 * 1024;

/// Default 8 MiB windowed read buffer for `AlignedNoCacheReader` (`quench` `241ad13d`).
pub const ALIGNED_NOCACHE_WINDOW_BYTES: usize = 8 * 1024 * 1024;

/// Parse `PEWTER_ALIGNED_NOCACHE` (`0` / `false` / `no` / `off` disables; default `true` ON).
pub fn parse_aligned_nocache_env(raw: Option<&str>) -> bool {
    opt_out_env_enabled(raw)
}

/// Returns `true` when 16 KiB-aligned 8 MiB windowed `F_NOCACHE` checkpoint restore is enabled
/// (`PEWTER_ALIGNED_NOCACHE=1|0`, default `true` ON).
pub fn aligned_nocache_enabled() -> bool {
    let raw = std::env::var("PEWTER_ALIGNED_NOCACHE").ok();
    parse_aligned_nocache_env(raw.as_deref())
}

/// 16 KiB-aligned, 8 MiB windowed `F_NOCACHE` sequential reader (`quench` `241ad13d`).
///
/// Sets `fcntl(fd, F_NOCACHE, 1)` on macOS so restoring multi-megabyte `.pupcp` checkpoints
/// leaves 0 B in the OS unified buffer cache, while issuing large page-aligned sequential
/// reads into a 16 KiB-aligned staging buffer and slicing arbitrary `std::io::Read` calls
/// out of it.
pub struct AlignedNoCacheReader {
    file: fs::File,
    buf_ptr: *mut u8,
    buf_cap: usize,
    layout: std::alloc::Layout,
    pos: usize,
    filled: usize,
    eof: bool,
    nocache_applied: bool,
    total_bytes_read: u64,
}

// SAFETY: `buf_ptr` is uniquely owned by `AlignedNoCacheReader` and never aliased.
unsafe impl Send for AlignedNoCacheReader {}

impl Drop for AlignedNoCacheReader {
    fn drop(&mut self) {
        if !self.buf_ptr.is_null() {
            // SAFETY: `buf_ptr` was allocated with `std::alloc::alloc(self.layout)`.
            unsafe {
                std::alloc::dealloc(self.buf_ptr, self.layout);
            }
            self.buf_ptr = std::ptr::null_mut();
        }
    }
}

impl AlignedNoCacheReader {
    /// Open `path` with an 8 MiB, 16 KiB-aligned `F_NOCACHE` staging buffer.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = fs::File::open(path)?;
        Self::new(file)
    }

    /// Wrap an open `file` at offset 0 with the default 8 MiB, 16 KiB-aligned `F_NOCACHE` buffer.
    pub fn new(file: fs::File) -> std::io::Result<Self> {
        Self::with_window_bytes(file, ALIGNED_NOCACHE_WINDOW_BYTES)
    }

    /// Wrap an open `file` with a custom window size (rounded up to a multiple of 16 KiB).
    pub fn with_window_bytes(file: fs::File, window_bytes: usize) -> std::io::Result<Self> {
        let aligned_cap = window_bytes
            .max(ALIGNED_NOCACHE_ALIGNMENT)
            .div_ceil(ALIGNED_NOCACHE_ALIGNMENT)
            .saturating_mul(ALIGNED_NOCACHE_ALIGNMENT);
        let layout = std::alloc::Layout::from_size_align(aligned_cap, ALIGNED_NOCACHE_ALIGNMENT)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
        // SAFETY: `aligned_cap >= 16384 > 0` and alignment is power-of-two 16384.
        let buf_ptr = unsafe { std::alloc::alloc(layout) };
        if buf_ptr.is_null() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                "failed to allocate 16 KiB-aligned F_NOCACHE staging buffer",
            ));
        }

        #[cfg(target_os = "macos")]
        let nocache_applied = {
            let fd = file.as_raw_fd();
            // SAFETY: valid open file descriptor; `F_NOCACHE` disables OS page-cache retention.
            let rc = unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) };
            let _ = unsafe { libc::fcntl(fd, libc::F_RDAHEAD, 0) };
            rc == 0
        };
        #[cfg(not(target_os = "macos"))]
        let nocache_applied = false;

        Ok(Self {
            file,
            buf_ptr,
            buf_cap: aligned_cap,
            layout,
            pos: 0,
            filled: 0,
            eof: false,
            nocache_applied,
            total_bytes_read: 0,
        })
    }

    /// Returns `true` iff the staging buffer base pointer is 16 KiB aligned.
    #[inline]
    pub fn is_16k_aligned(&self) -> bool {
        (self.buf_ptr as usize).is_multiple_of(ALIGNED_NOCACHE_ALIGNMENT)
    }

    /// Staging window capacity in bytes (default 8 MiB).
    #[inline]
    pub fn window_bytes(&self) -> usize {
        self.buf_cap
    }

    /// Returns `true` if `fcntl(fd, F_NOCACHE, 1)` succeeded on macOS.
    #[inline]
    pub fn nocache_applied(&self) -> bool {
        self.nocache_applied
    }

    /// Total raw bytes read from the underlying file descriptor so far.
    #[inline]
    pub fn total_bytes_read(&self) -> u64 {
        self.total_bytes_read
    }

    fn refill(&mut self) -> std::io::Result<usize> {
        if self.eof {
            return Ok(0);
        }
        self.pos = 0;
        self.filled = 0;
        // SAFETY: `self.buf_ptr` is valid for `self.buf_cap` bytes and exclusively owned.
        let staging = unsafe { std::slice::from_raw_parts_mut(self.buf_ptr, self.buf_cap) };
        while self.filled < self.buf_cap {
            match self.file.read(&mut staging[self.filled..]) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => {
                    self.filled += n;
                    self.total_bytes_read += n as u64;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(self.filled)
    }
}

impl Read for AlignedNoCacheReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.pos >= self.filled {
            let n = self.refill()?;
            if n == 0 {
                return Ok(0);
            }
        }
        let avail = self.filled - self.pos;
        let to_copy = avail.min(out.len());
        // SAFETY: `self.pos + to_copy <= self.filled <= self.buf_cap`.
        let src = unsafe { std::slice::from_raw_parts(self.buf_ptr.add(self.pos), to_copy) };
        out[..to_copy].copy_from_slice(src);
        self.pos += to_copy;
        Ok(to_copy)
    }
}

enum DiskStreamReader {
    Aligned(AlignedNoCacheReader),
    Buffered(std::io::BufReader<fs::File>),
}

impl Read for DiskStreamReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Aligned(r) => r.read(buf),
            Self::Buffered(r) => r.read(buf),
        }
    }
}

/// Lightweight header-only preflight check for a `.pupcp` disk checkpoint file (`TensorFold` `39c23e5a`).
///
/// Called *before* evicting a warm RAM slot on cold disk restore so corrupt, truncated,
/// uncommitted, or stale-fingerprint disk files never destroy a valid warm RAM entry.
pub fn preflight_disk_checkpoint_header(
    path: &Path,
    expected_fingerprint: Option<&str>,
) -> std::io::Result<()> {
    let meta = fs::metadata(path)?;
    let file_len = meta.len();
    if file_len < 8 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "pupcp checkpoint file shorter than 8-byte magic",
        ));
    }
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic == SESSION_GEN_HEADER_MAGIC {
        if file_len < SESSION_GEN_HEADER_BYTES as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated PUPGH001 generation header",
            ));
        }
        let mut hdr_buf = [0u8; SESSION_GEN_HEADER_BYTES];
        hdr_buf[..8].copy_from_slice(&magic);
        f.read_exact(&mut hdr_buf[8..])?;
        let header = GenerationHeader::from_bytes(&hdr_buf)?;
        if header.committed != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "uncommitted PUPGH001 generation header",
            ));
        }
        if let Some(fp) = expected_fingerprint
            && !fp.is_empty()
            && header.model_fingerprint_hash != model_fingerprint_hash(fp)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPGH001 model fingerprint mismatch",
            ));
        }
        let actual_payload_len = file_len - SESSION_GEN_HEADER_BYTES as u64;
        if header.payload_len != actual_payload_len || header.token_count == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPGH001 payload_len or token_count invalid",
            ));
        }
        let mut inner_magic = [0u8; 8];
        f.read_exact(&mut inner_magic)?;
        if &inner_magic == DISK_MAGIC || &inner_magic == DISK_MAGIC_V1 {
            let n_tok = read_u32(&mut f)?;
            if n_tok != header.token_count
                || (n_tok as u64).saturating_mul(4).saturating_add(12) > header.payload_len
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "PUPGH001 inner token_count mismatch",
                ));
            }
            return Ok(());
        }
        if &inner_magic == PUPCP_MAGIC_ENC {
            if actual_payload_len < (8 + 12 + 16) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "truncated encrypted PUPCP003 payload",
                ));
            }
            return Ok(());
        }
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid inner pupcp magic after PUPGH001 header",
        ));
    }
    if &magic == PUPCP_MAGIC_ENC {
        if file_len < (8 + 12 + 16) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated encrypted PUPCP003 checkpoint",
            ));
        }
        return Ok(());
    }
    if &magic == DISK_MAGIC || &magic == DISK_MAGIC_V1 {
        let n_tok = read_u32(&mut f)? as u64;
        if n_tok == 0 || n_tok.saturating_mul(4).saturating_add(12) > file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid or truncated pupcp token header",
            ));
        }
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "invalid pupcp magic",
    ))
}

/// Metadata for an idle checkpoint segment surrendered under macOS memory pressure (`gufo` `5233917`),
/// tracked for contiguous recommit when memory demand rebounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurrenderedTailSegment {
    pub tokens_hash: u64,
    pub token_count: usize,
    pub byte_size: usize,
    pub parked_path: Option<PathBuf>,
    pub last_used_tick: u64,
    pub is_shallow: bool,
}

/// Summary returned by [`PrefixCheckpointBank::recommit_surrendered_tail`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RecommitReport {
    pub recommitted_segments: usize,
    pub recommitted_bytes: usize,
    pub skipped_corrupt: usize,
    pub remaining_surrendered: usize,
}

/// Parse `PEWTER_REFILL_PAUSE_SECS` (`0` disables post-release refill pause; default `5` s).
pub fn parse_refill_pause_secs(raw: Option<&str>) -> u64 {
    match raw {
        Some(v) => v.trim().parse::<u64>().unwrap_or(DEFAULT_REFILL_PAUSE_SECS),
        None => DEFAULT_REFILL_PAUSE_SECS,
    }
}

/// Read `PEWTER_REFILL_PAUSE_SECS` from environment (default `5` s; `0` disables).
pub fn refill_pause_secs_from_env() -> u64 {
    let raw = std::env::var("PEWTER_REFILL_PAUSE_SECS").ok();
    parse_refill_pause_secs(raw.as_deref())
}

/// Planned commit & rollback boundary when a stop token or tool-call terminator occurs inside
/// a speculative verify block (`antirez/ds4` `6cb09362`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MidBlockStopCommitPlan {
    /// Prompt/prefix token length committed prior to this speculative verify block.
    pub base_prefix_len: usize,
    /// Number of tokens inside the verified block valid to commit into the Session Bank.
    pub valid_block_tokens: usize,
    /// Total valid prefix length (`base_prefix_len + valid_block_tokens`).
    pub committed_total_tokens: usize,
    /// Trailing speculative tokens beyond the stop boundary to roll back from KV/GDN state.
    pub rollback_tokens: usize,
    /// `true` iff a stop token or string/tool stop boundary fired inside the verified block.
    pub stop_in_block: bool,
    /// Always `true`: preserves existing Session Bank entries rather than invalidating them.
    pub preserve_existing_entry: bool,
}

/// Compute the exact commit & rollback boundaries when stopping inside a speculative verify block
/// (`antirez/ds4` `6cb09362`).
///
/// - `stop_token_ids`: token IDs that end generation (e.g., EOS, `<|im_end|>`).
/// - `stop_boundary_tokens`: optional token count inside `verified_block_tokens` where a decoded
///   string stop sequence or `</tool_call>` boundary completed.
/// - `include_stop_token`: when `true`, includes a matched `stop_token_ids` token in the committed
///   prefix; when `false`, commits strictly up to the token preceding it.
pub fn plan_mid_spec_block_stop_commit(
    base_prefix_len: usize,
    verified_block_tokens: &[u32],
    stop_token_ids: &[u32],
    stop_boundary_tokens: Option<usize>,
    include_stop_token: bool,
) -> MidBlockStopCommitPlan {
    let block_len = verified_block_tokens.len();
    let mut best_valid = block_len;
    let mut stop_in_block = false;

    if let Some(pos) = verified_block_tokens
        .iter()
        .position(|tok| stop_token_ids.contains(tok))
    {
        let cut = if include_stop_token { pos + 1 } else { pos };
        if cut <= best_valid {
            best_valid = cut;
            stop_in_block = true;
        }
    }

    if let Some(bound) = stop_boundary_tokens {
        let clamped = bound.min(block_len);
        if clamped <= best_valid {
            best_valid = clamped;
            stop_in_block = true;
        }
    }

    MidBlockStopCommitPlan {
        base_prefix_len,
        valid_block_tokens: best_valid,
        committed_total_tokens: base_prefix_len.saturating_add(best_valid),
        rollback_tokens: block_len.saturating_sub(best_valid),
        stop_in_block,
        preserve_existing_entry: true,
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

/// Parse `PEWTER_SSD_WRITE_BUDGET_GIB` into bytes (default `50 GiB`; `0` pauses all SSD spills).
pub fn parse_ssd_write_budget_bytes(raw: Option<&str>) -> u64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    match raw {
        Some(v) => match v.trim().parse::<f64>() {
            Ok(gib) if gib.is_finite() && gib >= 0.0 => (gib * GIB).round() as u64,
            _ => DEFAULT_SSD_WRITE_BUDGET_GIB * 1024 * 1024 * 1024,
        },
        None => DEFAULT_SSD_WRITE_BUDGET_GIB * 1024 * 1024 * 1024,
    }
}

/// Read `PEWTER_SSD_WRITE_BUDGET_GIB` from environment (default `50 GiB/24h`).
pub fn ssd_write_budget_bytes_from_env() -> u64 {
    let raw = std::env::var("PEWTER_SSD_WRITE_BUDGET_GIB").ok();
    parse_ssd_write_budget_bytes(raw.as_deref())
}

/// Parse `PEWTER_PARK_MIN_PREFILL_MS` (default `500.0` ms; `0.0` disables short-chat parking skip).
pub fn parse_park_min_prefill_ms(raw: Option<&str>) -> f64 {
    match raw {
        Some(v) => match v.trim().parse::<f64>() {
            Ok(ms) if ms.is_finite() && ms >= 0.0 => ms,
            _ => DEFAULT_PARK_MIN_PREFILL_MS,
        },
        None => DEFAULT_PARK_MIN_PREFILL_MS,
    }
}

/// Read `PEWTER_PARK_MIN_PREFILL_MS` from environment (default `500.0` ms).
pub fn park_min_prefill_ms_from_env() -> f64 {
    let raw = std::env::var("PEWTER_PARK_MIN_PREFILL_MS").ok();
    parse_park_min_prefill_ms(raw.as_deref())
}

/// Parse `PEWTER_SHALLOW_PREFIX_TOKENS` (`0` disables; default `2048`).
pub fn parse_shallow_prefix_tokens(raw: Option<&str>) -> usize {
    match raw {
        Some(v) => v
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_SHALLOW_PREFIX_TOKENS),
        None => DEFAULT_SHALLOW_PREFIX_TOKENS,
    }
}

/// Read `PEWTER_SHALLOW_PREFIX_TOKENS` from environment (default `2048`; `0` disables).
pub fn shallow_prefix_tokens_from_env() -> usize {
    let raw = std::env::var("PEWTER_SHALLOW_PREFIX_TOKENS").ok();
    parse_shallow_prefix_tokens(raw.as_deref())
}

/// Configuration for Two-Point Shallow + Deep Prefix Cache Checkpointing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoPointCheckpointConfig {
    /// Token boundary for the shallow prefix checkpoint (`0` disables; default `2048`).
    pub shallow_tokens: usize,
    /// Minimum prompt-length multiple of `shallow_tokens` required to capture a shallow
    /// checkpoint alongside the deep checkpoint (default `2`, i.e., `>= 4096` tokens).
    pub min_prompt_mult: usize,
}

impl Default for TwoPointCheckpointConfig {
    fn default() -> Self {
        Self {
            shallow_tokens: DEFAULT_SHALLOW_PREFIX_TOKENS,
            min_prompt_mult: SHALLOW_PREFIX_MIN_PROMPT_MULT,
        }
    }
}

impl TwoPointCheckpointConfig {
    /// Construct from `PEWTER_SHALLOW_PREFIX_TOKENS` (default `2048`, `0` disables).
    pub fn from_env() -> Self {
        Self {
            shallow_tokens: shallow_prefix_tokens_from_env(),
            min_prompt_mult: SHALLOW_PREFIX_MIN_PROMPT_MULT,
        }
    }

    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.shallow_tokens > 0
    }

    /// Return `Some(shallow_tokens)` when a prompt of `prompt_len` tokens starting from
    /// `reused_tokens` should capture an intermediate shallow checkpoint at `shallow_tokens`.
    #[inline]
    pub const fn shallow_split_point(
        &self,
        prompt_len: usize,
        reused_tokens: usize,
    ) -> Option<usize> {
        let boundary = self.shallow_tokens;
        if boundary == 0 || reused_tokens >= boundary {
            return None;
        }
        let mult = if self.min_prompt_mult < 2 {
            2
        } else {
            self.min_prompt_mult
        };
        let min_len = boundary.saturating_mul(mult);
        if prompt_len >= min_len && boundary < prompt_len {
            Some(boundary)
        } else {
            None
        }
    }
}

/// Pure decision helper returning `Some(shallow_boundary)` when Two-Point Shallow + Deep
/// prefix checkpointing should capture a shallow checkpoint at `shallow_boundary` during prefill.
#[inline]
pub const fn plan_shallow_checkpoint_boundary(
    prompt_len: usize,
    reused_tokens: usize,
    shallow_boundary: usize,
) -> Option<usize> {
    TwoPointCheckpointConfig {
        shallow_tokens: shallow_boundary,
        min_prompt_mult: SHALLOW_PREFIX_MIN_PROMPT_MULT,
    }
    .shallow_split_point(prompt_len, reused_tokens)
}

/// Planned prefill split boundaries for Two-Point Shallow + Deep Prefix Checkpointing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoPointPrefillPlan {
    /// Starting token offset already restored from Session Bank or live state.
    pub start_pos: usize,
    /// Optional intermediate shallow checkpoint token offset (e.g. `Some(2048)`).
    /// When `Some(b)`, backend prefill processes `start_pos..b`, flushes recurrent/KV state,
    /// calls [`PrefixCheckpointBank::capture_shallow_checkpoint`] on `&prompt_ids[..b]`,
    /// and then prefills `b..total_len`.
    pub shallow_boundary: Option<usize>,
    /// Total prompt token count.
    pub total_len: usize,
}

/// Deterministic 64-bit FNV-1a hash of a token prefix slice (used for fast shallow/deep lookup).
#[inline]
pub fn hash_token_prefix(tokens: &[u32]) -> u64 {
    fnv1a_tokens(tokens)
}

/// Pure decision helper for time-thresholded short-chat checkpoint parking skip:
/// returns `true` when re-prefilling `unshared_tail_tokens` at `prefill_tps` takes less than
/// `min_prefill_ms`, making checkpoint copy/spill overhead pointless.
#[inline]
pub fn should_skip_short_chat_park(
    unshared_tail_tokens: usize,
    prefill_tps: f64,
    min_prefill_ms: f64,
) -> bool {
    if !min_prefill_ms.is_finite() || min_prefill_ms <= 0.0 {
        return false;
    }
    if unshared_tail_tokens == 0 {
        return true;
    }
    if !prefill_tps.is_finite() || prefill_tps <= 0.0 {
        return false;
    }
    let est_ms = (unshared_tail_tokens as f64 / prefill_tps) * 1000.0;
    est_ms < min_prefill_ms
}

/// Rolling 24-hour SSD TBW write-budget tracker preventing excessive NVMe wear.
#[derive(Debug, Clone)]
pub struct RollingWriteBudget {
    window_secs: u64,
    budget_bytes: u64,
    events: VecDeque<(u64, u64)>,
    window_total_bytes: u64,
}

impl RollingWriteBudget {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            window_secs: SSD_WRITE_WINDOW_SECS,
            budget_bytes,
            events: VecDeque::new(),
            window_total_bytes: 0,
        }
    }

    pub fn prune(&mut self, now_unix: u64) {
        while let Some(&(ts, bytes)) = self.events.front() {
            if now_unix.saturating_sub(ts) >= self.window_secs {
                self.events.pop_front();
                self.window_total_bytes = self.window_total_bytes.saturating_sub(bytes);
            } else {
                break;
            }
        }
    }

    pub fn can_write_at(&mut self, bytes: u64, now_unix: u64) -> bool {
        self.prune(now_unix);
        self.budget_bytes > 0 && self.window_total_bytes.saturating_add(bytes) <= self.budget_bytes
    }

    pub fn record_write_at(&mut self, bytes: u64, now_unix: u64) {
        self.prune(now_unix);
        if bytes > 0 {
            self.events.push_back((now_unix, bytes));
            self.window_total_bytes = self.window_total_bytes.saturating_add(bytes);
        }
    }

    pub fn bytes_written_24h(&mut self, now_unix: u64) -> u64 {
        self.prune(now_unix);
        self.window_total_bytes
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn set_budget_bytes(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
    }
}

/// Query available non-root filesystem free space (in bytes) for `dir` via `libc::statvfs`.
#[cfg(unix)]
pub fn available_disk_bytes(dir: &Path) -> std::io::Result<u64> {
    let target = if dir.exists() {
        dir
    } else {
        dir.parent().filter(|p| p.exists()).unwrap_or(Path::new("."))
    };
    let c_path = CString::new(target.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path contains interior NUL byte",
        )
    })?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let block_size = if st.f_frsize > 0 {
        st.f_frsize as u64
    } else {
        st.f_bsize as u64
    };
    Ok((st.f_bavail as u64).saturating_mul(block_size))
}

#[cfg(not(unix))]
pub fn available_disk_bytes(_dir: &Path) -> std::io::Result<u64> {
    Ok(u64::MAX)
}

/// Pure decision helper checking whether available disk space meets the APFS free-space floor.
#[inline]
pub fn has_sufficient_free_space(avail_bytes: u64, min_free_bytes: u64) -> bool {
    avail_bytes >= min_free_bytes
}

/// Outcome of an O(1) APFS `clonefile()` session fork (or copy fallback on non-APFS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionForkResult {
    pub src_id: String,
    pub dst_id: String,
    pub dst_path: PathBuf,
    pub cow_cloned: bool,
    pub file_bytes: usize,
    pub token_count: usize,
}

fn normalize_session_id(id: &str) -> std::io::Result<(String, String)> {
    let trimmed = id.trim();
    let stem = trimmed.strip_suffix(".pupcp").unwrap_or(trimmed);
    if stem.is_empty()
        || stem.len() > 128
        || stem.contains('/')
        || stem.contains('\\')
        || stem.contains("..")
        || stem.contains('\0')
        || !stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid session id '{id}'"),
        ));
    }
    Ok((stem.to_string(), format!("{stem}.pupcp")))
}

/// Clone `src` to `dst` via macOS APFS O(1) copy-on-write `clonefile(2)`, falling back
/// cleanly to `fs::copy` on non-APFS filesystems (`ENOTSUP` / `EXDEV` / `ENOSYS`).
/// Returns `Ok(true)` if `clonefile()` succeeded, `Ok(false)` if copied.
fn clonefile_or_copy(src: &Path, dst: &Path) -> std::io::Result<bool> {
    #[cfg(target_os = "macos")]
    {
        let c_src = CString::new(src.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid src path")
        })?;
        let c_dst = CString::new(dst.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid dst path")
        })?;
        let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
        if rc == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        let raw = err.raw_os_error().unwrap_or(0);
        // Fall back to regular file copy only when APFS CoW cloning is unsupported across volumes/FS.
        if matches!(raw, libc::ENOTSUP | libc::EXDEV | libc::ENOSYS | libc::EOPNOTSUPP) {
            fs::copy(src, dst)?;
            return Ok(false);
        }
        return Err(err);
    }
    #[cfg(not(target_os = "macos"))]
    {
        fs::copy(src, dst)?;
        Ok(false)
    }
}

/// Legacy `.pupcp` v1 magic (raw FP32 GDN `ssm_state`, still readable for backward compatibility).
const DISK_MAGIC_V1: &[u8; 8] = b"PUPCP001";
/// Compact `.pupcp` v2 magic (BF16-compressed GDN `ssm_state`, ~45% smaller RAM & NVMe slots).
const DISK_MAGIC: &[u8; 8] = b"PUPCP002";
/// Encrypted `.pupcp` v3 magic: `[PUPCP003 (8B) | nonce (12B) | AES-256-GCM(PUPCP002, aad=PUPCP003)]`.
pub const PUPCP_MAGIC_ENC: &[u8; 8] = b"PUPCP003";

/// 4 KiB page-aligned Generation Header magic for crash-safe persistent `--session-dir` `.pupcp` files.
pub const SESSION_GEN_HEADER_MAGIC: &[u8; 8] = b"PUPGH001";
/// Fixed 4 KiB (4096-byte) aligned header size prefixed to every persisted session checkpoint file.
pub const SESSION_GEN_HEADER_BYTES: usize = 4096;
/// Persistent JSON index filename maintained atomically inside `--session-dir`.
pub const SESSION_INDEX_FILENAME: &str = "session_index.json";
/// Hard upper bound on `session_index.json` size read at startup (16 MiB, fail-closed guard).
pub const MAX_SESSION_INDEX_BYTES: u64 = 16 * 1024 * 1024;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Incrementally update a 64-bit FNV-1a digest over `data`.
#[inline]
pub fn fnv1a_update(mut hash: u64, data: &[u8]) -> u64 {
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Compute a 64-bit FNV-1a digest over `data`.
#[inline]
pub fn fnv1a_bytes(data: &[u8]) -> u64 {
    fnv1a_update(FNV1A_OFFSET_BASIS, data)
}

/// Deterministic 64-bit hash of a model fingerprint string (stored inside `PUPGH001` headers).
#[inline]
pub fn model_fingerprint_hash(model_fingerprint: &str) -> u64 {
    fnv1a_bytes(model_fingerprint.as_bytes())
}

/// Extract modification time in nanoseconds since `UNIX_EPOCH` (falling back to `0`).
#[inline]
fn metadata_mtime_ns(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// Compute a deterministic 64-bit FNV-1a hex fingerprint uniquely identifying a model build
/// and active sequence configuration (`model_path`, file size, architecture, quantization, `max_seq`).
pub fn compute_model_fingerprint(
    model_path: &Path,
    model_size_bytes: u64,
    arch: &str,
    quant: &str,
    max_seq: usize,
) -> String {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_update(h, b"pewter-model-fp-v1\0");
    h = fnv1a_update(h, model_path.to_string_lossy().as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &model_size_bytes.to_le_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, arch.as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, quant.as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &(max_seq as u64).to_le_bytes());
    format!("{h:016x}")
}

/// Compute a deterministic 64-bit FNV-1a hex fingerprint incorporating weight file `mtime_ns`
/// (nanoseconds since `UNIX_EPOCH`) so same-size in-place weight swaps invalidate stale `.pupcp`
/// checkpoints.
pub fn compute_model_fingerprint_with_mtime(
    model_path: &Path,
    model_size_bytes: u64,
    mtime_ns: u128,
    arch: &str,
    quant: &str,
    max_seq: usize,
) -> String {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_update(h, b"pewter-model-fp-v2\0");
    h = fnv1a_update(h, model_path.to_string_lossy().as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &model_size_bytes.to_le_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &mtime_ns.to_le_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, arch.as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, quant.as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &(max_seq as u64).to_le_bytes());
    format!("{h:016x}")
}

/// Compute a deterministic 64-bit FNV-1a hex fingerprint over a directory of weight shards by
/// hashing sorted `(filename, len, mtime_ns)` entries alongside `model_path`, `arch`, `quant`,
/// and `max_seq`.
pub fn compute_model_fingerprint_with_entries(
    model_path: &Path,
    entries: &[(&str, u64, u128)],
    arch: &str,
    quant: &str,
    max_seq: usize,
) -> String {
    let mut sorted: Vec<(&str, u64, u128)> = entries.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_update(h, b"pewter-model-fp-dir-v2\0");
    h = fnv1a_update(h, model_path.to_string_lossy().as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &(sorted.len() as u64).to_le_bytes());
    for (name, len, mtime_ns) in sorted {
        h = fnv1a_update(h, b"\0");
        h = fnv1a_update(h, name.as_bytes());
        h = fnv1a_update(h, b"\0");
        h = fnv1a_update(h, &len.to_le_bytes());
        h = fnv1a_update(h, &mtime_ns.to_le_bytes());
    }
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, arch.as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, quant.as_bytes());
    h = fnv1a_update(h, b"\0");
    h = fnv1a_update(h, &(max_seq as u64).to_le_bytes());
    format!("{h:016x}")
}

/// Convenience wrapper that reads `model_path` size and modification time (`mtime_ns`) from
/// filesystem metadata. When `model_path` is a directory of shards, hashes sorted
/// `(filename, len, mtime_ns)` entries so in-place same-size shard swaps invalidate stale
/// `.pupcp` checkpoints cleanly.
pub fn compute_model_fingerprint_from_path(
    model_path: &Path,
    arch: &str,
    quant: &str,
    max_seq: usize,
) -> String {
    match fs::metadata(model_path) {
        Ok(meta) if meta.is_dir() => {
            let mut owned_entries: Vec<(String, u64, u128)> = Vec::new();
            if let Ok(rd) = fs::read_dir(model_path) {
                for ent in rd.flatten() {
                    if let Ok(em) = ent.metadata()
                        && em.is_file()
                    {
                        let name = ent.file_name().to_string_lossy().into_owned();
                        owned_entries.push((name, em.len(), metadata_mtime_ns(&em)));
                    }
                }
            }
            if owned_entries.is_empty() {
                compute_model_fingerprint_with_mtime(
                    model_path,
                    meta.len(),
                    metadata_mtime_ns(&meta),
                    arch,
                    quant,
                    max_seq,
                )
            } else {
                let borrowed: Vec<(&str, u64, u128)> = owned_entries
                    .iter()
                    .map(|(n, l, m)| (n.as_str(), *l, *m))
                    .collect();
                compute_model_fingerprint_with_entries(model_path, &borrowed, arch, quant, max_seq)
            }
        }
        Ok(meta) => compute_model_fingerprint_with_mtime(
            model_path,
            meta.len(),
            metadata_mtime_ns(&meta),
            arch,
            quant,
            max_seq,
        ),
        Err(_) => compute_model_fingerprint_with_mtime(model_path, 0, 0, arch, quant, max_seq),
    }
}

/// 4 KiB page-aligned crash-safe Generation Header (`PUPGH001`) prefixed to persisted `.pupcp` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationHeader {
    pub magic: [u8; 8],
    pub generation: u64,
    pub payload_len: u64,
    pub payload_checksum: u64,
    pub model_fingerprint_hash: u64,
    pub token_count: u32,
    pub committed: u32,
}

impl GenerationHeader {
    /// Encode into a 4096-byte zero-padded little-endian page.
    pub fn to_bytes(&self) -> [u8; SESSION_GEN_HEADER_BYTES] {
        let mut buf = [0u8; SESSION_GEN_HEADER_BYTES];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..16].copy_from_slice(&self.generation.to_le_bytes());
        buf[16..24].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.payload_checksum.to_le_bytes());
        buf[32..40].copy_from_slice(&self.model_fingerprint_hash.to_le_bytes());
        buf[40..44].copy_from_slice(&self.token_count.to_le_bytes());
        buf[44..48].copy_from_slice(&self.committed.to_le_bytes());
        buf
    }

    /// Decode and validate the `PUPGH001` magic from a 4096-byte header page.
    pub fn from_bytes(buf: &[u8; SESSION_GEN_HEADER_BYTES]) -> std::io::Result<Self> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if &magic != SESSION_GEN_HEADER_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid PUPGH001 generation header magic",
            ));
        }
        Ok(Self {
            magic,
            generation: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            payload_len: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            payload_checksum: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            model_fingerprint_hash: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            token_count: u32::from_le_bytes(buf[40..44].try_into().unwrap()),
            committed: u32::from_le_bytes(buf[44..48].try_into().unwrap()),
        })
    }
}

/// Summary returned when attaching a persistent cold-restart `--session-dir`.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRestoreReport {
    pub loaded: usize,
    pub skipped_other_model: usize,
    pub quarantined_corrupt: usize,
    pub restore_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionIndexEntry {
    filename: String,
    generation: u64,
    model_fingerprint: String,
    model_fingerprint_hash: u64,
    token_count: usize,
    tokens_hash: u64,
    file_bytes: usize,
    payload_len: u64,
    payload_checksum: u64,
    last_used_unix: u64,
    #[serde(default)]
    is_shallow: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SessionIndex {
    version: u32,
    next_generation: u64,
    entries: Vec<SessionIndexEntry>,
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn quarantine_corrupt_file(path: &Path) -> std::io::Result<PathBuf> {
    let mut os = path.as_os_str().to_os_string();
    os.push(".corrupt");
    let dest = PathBuf::from(os);
    fs::rename(path, &dest)?;
    Ok(dest)
}

fn is_safe_pupcp_filename(name: &str) -> bool {
    !name.is_empty()
        && name.ends_with(".pupcp")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
}

struct Fnv1aWriter<W> {
    inner: W,
    hash: u64,
    written: u64,
}

impl<W: Write> Fnv1aWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hash: FNV1A_OFFSET_BASIS,
            written: 0,
        }
    }

    fn finish(mut self) -> std::io::Result<(u64, u64)> {
        self.inner.flush()?;
        Ok((self.written, self.hash))
    }
}

impl<W: Write> Write for Fnv1aWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hash = fnv1a_update(self.hash, &buf[..n]);
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct Fnv1aReader<R> {
    inner: R,
    hash: u64,
    bytes_read: u64,
}

impl<R: Read> Fnv1aReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hash: FNV1A_OFFSET_BASIS,
            bytes_read: 0,
        }
    }

    fn drain_to_eof(&mut self) -> std::io::Result<()> {
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = self.read(&mut buf)?;
            if n == 0 {
                break;
            }
        }
        Ok(())
    }

    fn finish(&self) -> u64 {
        self.hash
    }
}

impl<R: Read> Read for Fnv1aReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hash = fnv1a_update(self.hash, &buf[..n]);
        self.bytes_read += n as u64;
        Ok(n)
    }
}

/// Read `PEWTER_ENCRYPT_CACHE` environment flag (default `false`).
pub fn encrypt_cache_from_env() -> bool {
    match std::env::var("PEWTER_ENCRYPT_CACHE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Parse an opt-out boolean env string (`0` / `false` / `no` / `off` disables; default `true`).
#[inline]
fn opt_out_env_enabled(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Parse `PEWTER_PREFIX_PRESSURE_GUARD` value (default `true`; `"0"|"false"|"no"|"off"` disables).
pub fn prefix_pressure_guard_enabled_str(raw: Option<&str>) -> bool {
    opt_out_env_enabled(raw)
}

/// Returns `true` when `PEWTER_PREFIX_PRESSURE_GUARD` is enabled (default `true`).
/// When enabled, optional Session Bank prefix checkpoint saves/parks are skipped under
/// macOS `Warn` (`>= 1`) or `Critical` (`>= 2`) memory pressure so saving a checkpoint
/// never tips the machine into swap/OOM.
pub fn prefix_pressure_guard_enabled() -> bool {
    let raw = std::env::var("PEWTER_PREFIX_PRESSURE_GUARD").ok();
    prefix_pressure_guard_enabled_str(raw.as_deref())
}

/// Pure decision helper for pressure-gated prefix checkpoint saves.
/// Returns `true` when an optional checkpoint copy/park should be skipped (`Warn` or `Critical`).
#[inline]
pub fn should_skip_prefix_save_for_pressure(pressure_level: u32, guard_enabled: bool) -> bool {
    guard_enabled && pressure_level >= 1
}

/// Parse `PEWTER_PROTECT_RECENT_TURNS` value (default `true`; `"0"|"false"|"no"|"off"` disables).
pub fn protect_recent_turns_enabled_str(raw: Option<&str>) -> bool {
    opt_out_env_enabled(raw)
}

/// Returns `true` when `PEWTER_PROTECT_RECENT_TURNS` is enabled (default `true`).
/// When enabled, LRU eviction prefers evicting shorter unmarked/auxiliary slots before
/// evicting a longer recent completed multi-turn conversation checkpoint.
pub fn protect_recent_turns_enabled() -> bool {
    let raw = std::env::var("PEWTER_PROTECT_RECENT_TURNS").ok();
    protect_recent_turns_enabled_str(raw.as_deref())
}

/// Cryptographically zeroize a sensitive byte slice using volatile writes + compiler fence.
#[inline(never)]
fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusively borrowed mutable reference.
        unsafe {
            std::ptr::write_volatile(b, 0u8);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

fn generate_session_aead_key() -> ([u8; 32], [u8; 4]) {
    let key = Aes256Gcm::generate_key(OsRng);
    let mut raw_key = [0u8; 32];
    raw_key.copy_from_slice(key.as_slice());
    let mut salt = [0u8; 4];
    OsRng.fill_bytes(&mut salt);
    (raw_key, salt)
}

fn decrypt_pupcp003_bytes(
    nonce_bytes: &[u8; 12],
    ciphertext: &[u8],
    aead_key: &[u8; 32],
) -> std::io::Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(aead_key).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid AES-256-GCM key")
    })?;
    let nonce = Nonce::from_slice(nonce_bytes);
    cipher
        .decrypt(
            nonce,
            Payload {
                msg: ciphertext,
                aad: PUPCP_MAGIC_ENC.as_slice(),
            },
        )
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPCP003 AEAD authentication failed (tampered or wrong session key)",
            )
        })
}

/// Convert IEEE-754 `f32` to `bfloat16` bit pattern (`u16`) using round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
}

/// Convert `bfloat16` bit pattern (`u16`) back to IEEE-754 `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

struct GdnLayerSnap {
    conv_state: Vec<u8>,
    /// BF16-compressed `[32, 128, 128]` recurrent SSM state (`1 MiB` per layer vs `2 MiB` FP32).
    ssm_state_bf16: Vec<u16>,
}

struct QsaLayerSnap {
    offset: usize,
    n_pooled: usize,
    tail_len: usize,
    /// Per-head populated K codes `[head0_bytes, head1_bytes]` (`offset * 128` each).
    k_codes_h0: Vec<u8>,
    k_codes_h1: Vec<u8>,
    v_codes_h0: Vec<u8>,
    v_codes_h1: Vec<u8>,
    /// Per-head populated K/V scales (`offset * 4 * 2` bytes each).
    k_scales_h0: Vec<u8>,
    k_scales_h1: Vec<u8>,
    v_scales_h0: Vec<u8>,
    v_scales_h1: Vec<u8>,
    /// Populated pooled indexer keys (`n_pooled * 128 * 2` bytes).
    idx_pooled_k: Vec<u8>,
    /// Populated trailing raw indexer keys (`tail_len * 128 * 2` bytes).
    idx_raw_tail: Vec<u8>,
}

struct PleSnap {
    ngram_ctx: [i64; 2],
    conv_state: Vec<u8>,
}

struct ModelStateSnap {
    seq_pos: usize,
    gdn: Vec<GdnLayerSnap>,
    qsa: Vec<QsaLayerSnap>,
    ple: PleSnap,
}

struct DFlashSnap {
    ctx_len: usize,
    write_head: usize,
    seq_pos: usize,
    /// Per-layer populated ring K/V bytes (`[2, rows, 128]` bf16 where `rows = ctx_len` if unwrapped else `DFLASH_RING_CAP`).
    ring_k: Vec<Vec<u8>>,
    ring_v: Vec<Vec<u8>>,
    full_ring: bool,
    shortlist_tiles: Vec<u32>,
    shortlist_bits: Vec<u64>,
}

struct PrefixCheckpoint {
    tokens: Vec<u32>,
    tokens_hash: u64,
    pinned: bool,
    completed_turn: bool,
    is_shallow: bool,
    is_side_request: bool,
    last_used_tick: u64,
    hits: u64,
    byte_size: usize,
    model: ModelStateSnap,
    dflash: Option<DFlashSnap>,
}

impl ModelStateSnap {
    fn capture(state: &ModelState) -> (Self, usize) {
        let mut bytes = 0usize;

        let gdn: Vec<GdnLayerSnap> = state
            .gdn
            .par_iter()
            .map(|g| {
                let cs = g.conv_state.as_slice::<u8>(g.conv_state.len()).to_vec();
                let n_elems = g.ssm_state.len() / std::mem::size_of::<f32>();
                let src = g.ssm_state.as_slice::<f32>(n_elems);
                let ssm_state_bf16: Vec<u16> = src.iter().map(|&v| f32_to_bf16_rne(v)).collect();
                GdnLayerSnap {
                    conv_state: cs,
                    ssm_state_bf16,
                }
            })
            .collect();
        for g in &gdn {
            bytes += g.conv_state.len() + g.ssm_state_bf16.len() * std::mem::size_of::<u16>();
        }

        let mut qsa = Vec::with_capacity(state.qsa.len());
        for q in &state.qsa {
            let off = q.offset;
            let code_len = off * 128;
            let code_stride = q.max_seq * 128;
            let scale_len = off * 4 * 2;
            let scale_stride = q.max_seq * 4 * 2;
            let pooled_len = q.n_pooled * 128 * 2;
            let tail_bytes = q.tail_len * 128 * 2;

            let kc = q.k_codes.as_slice::<u8>(q.k_codes.len());
            let vc = q.v_codes.as_slice::<u8>(q.v_codes.len());
            let ks = q.k_scales.as_slice::<u8>(q.k_scales.len());
            let vs = q.v_scales.as_slice::<u8>(q.v_scales.len());

            let k_codes_h0 = kc[..code_len].to_vec();
            let k_codes_h1 = kc[code_stride..code_stride + code_len].to_vec();
            let v_codes_h0 = vc[..code_len].to_vec();
            let v_codes_h1 = vc[code_stride..code_stride + code_len].to_vec();
            let k_scales_h0 = ks[..scale_len].to_vec();
            let k_scales_h1 = ks[scale_stride..scale_stride + scale_len].to_vec();
            let v_scales_h0 = vs[..scale_len].to_vec();
            let v_scales_h1 = vs[scale_stride..scale_stride + scale_len].to_vec();
            let idx_pooled_k = q.idx_pooled_k.as_slice::<u8>(pooled_len).to_vec();
            let idx_raw_tail = q.idx_raw_tail.as_slice::<u8>(tail_bytes).to_vec();

            bytes += k_codes_h0.len()
                + k_codes_h1.len()
                + v_codes_h0.len()
                + v_codes_h1.len()
                + k_scales_h0.len()
                + k_scales_h1.len()
                + v_scales_h0.len()
                + v_scales_h1.len()
                + idx_pooled_k.len()
                + idx_raw_tail.len();

            qsa.push(QsaLayerSnap {
                offset: q.offset,
                n_pooled: q.n_pooled,
                tail_len: q.tail_len,
                k_codes_h0,
                k_codes_h1,
                v_codes_h0,
                v_codes_h1,
                k_scales_h0,
                k_scales_h1,
                v_scales_h0,
                v_scales_h1,
                idx_pooled_k,
                idx_raw_tail,
            });
        }

        let ple_conv = state
            .ple
            .conv_state
            .as_slice::<u8>(state.ple.conv_state.len())
            .to_vec();
        bytes += ple_conv.len();

        (
            Self {
                seq_pos: state.seq_pos,
                gdn,
                qsa,
                ple: PleSnap {
                    ngram_ctx: state.ple.ngram_ctx,
                    conv_state: ple_conv,
                },
            },
            bytes,
        )
    }

    fn restore(&self, state: &mut ModelState) {
        state.seq_pos = self.seq_pos;
        state.snap_seq_pos = self.seq_pos;

        state
            .gdn
            .par_iter_mut()
            .zip(self.gdn.par_iter())
            .for_each(|(dst, src)| {
                dst.conv_state
                    .as_mut_slice::<u8>(src.conv_state.len())
                    .copy_from_slice(&src.conv_state);
                let dst_ssm = dst.ssm_state.as_mut_slice::<f32>(src.ssm_state_bf16.len());
                for (d, &b) in dst_ssm.iter_mut().zip(src.ssm_state_bf16.iter()) {
                    *d = bf16_to_f32(b);
                }
            });

        for (dst, src) in state.qsa.iter_mut().zip(self.qsa.iter()) {
            dst.offset = src.offset;
            dst.n_pooled = src.n_pooled;
            dst.tail_len = src.tail_len;
            dst.snap_offset = src.offset;
            dst.snap_n_pooled = src.n_pooled;
            dst.snap_tail_len = src.tail_len;
            dst.snap_raw_tail_backup.clear();

            let code_len = src.k_codes_h0.len();
            let code_stride = dst.max_seq * 128;
            let scale_len = src.k_scales_h0.len();
            let scale_stride = dst.max_seq * 4 * 2;

            if code_len > 0 {
                let kc = dst.k_codes.as_mut_slice::<u8>(dst.k_codes.len());
                kc[..code_len].copy_from_slice(&src.k_codes_h0);
                kc[code_stride..code_stride + code_len].copy_from_slice(&src.k_codes_h1);

                let vc = dst.v_codes.as_mut_slice::<u8>(dst.v_codes.len());
                vc[..code_len].copy_from_slice(&src.v_codes_h0);
                vc[code_stride..code_stride + code_len].copy_from_slice(&src.v_codes_h1);

                let ks = dst.k_scales.as_mut_slice::<u8>(dst.k_scales.len());
                ks[..scale_len].copy_from_slice(&src.k_scales_h0);
                ks[scale_stride..scale_stride + scale_len].copy_from_slice(&src.k_scales_h1);

                let vs = dst.v_scales.as_mut_slice::<u8>(dst.v_scales.len());
                vs[..scale_len].copy_from_slice(&src.v_scales_h0);
                vs[scale_stride..scale_stride + scale_len].copy_from_slice(&src.v_scales_h1);
            }
            if !src.idx_pooled_k.is_empty() {
                dst.idx_pooled_k
                    .as_mut_slice::<u8>(src.idx_pooled_k.len())
                    .copy_from_slice(&src.idx_pooled_k);
            }
            if !src.idx_raw_tail.is_empty() {
                dst.idx_raw_tail
                    .as_mut_slice::<u8>(src.idx_raw_tail.len())
                    .copy_from_slice(&src.idx_raw_tail);
            }
        }

        state.ple.ngram_ctx = self.ple.ngram_ctx;
        state.ple.snap_ngram_hist.clear();
        state
            .ple
            .conv_state
            .as_mut_slice::<u8>(self.ple.conv_state.len())
            .copy_from_slice(&self.ple.conv_state);
    }
}

impl DFlashSnap {
    fn capture(ring: &DFlashRingState, shortlist: &DFlashShortlist) -> (Self, usize) {
        let mut bytes = 0usize;
        let full_ring = ring.ctx_len >= DFLASH_RING_CAP || ring.write_head < ring.ctx_len;
        let head_stride = DFLASH_RING_CAP * 128 * 2;
        let copy_len = if full_ring {
            head_stride
        } else {
            ring.ctx_len * 128 * 2
        };

        let mut ring_k = Vec::with_capacity(DFLASH_LAYERS);
        let mut ring_v = Vec::with_capacity(DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
            let k_raw = ring.ring_k[l].as_slice::<u8>(ring.ring_k[l].len());
            let v_raw = ring.ring_v[l].as_slice::<u8>(ring.ring_v[l].len());
            let mut ks = Vec::with_capacity(copy_len * 2);
            let mut vs = Vec::with_capacity(copy_len * 2);
            if full_ring {
                ks.extend_from_slice(k_raw);
                vs.extend_from_slice(v_raw);
            } else {
                ks.extend_from_slice(&k_raw[..copy_len]);
                ks.extend_from_slice(&k_raw[head_stride..head_stride + copy_len]);
                vs.extend_from_slice(&v_raw[..copy_len]);
                vs.extend_from_slice(&v_raw[head_stride..head_stride + copy_len]);
            }
            bytes += ks.len() + vs.len();
            ring_k.push(ks);
            ring_v.push(vs);
        }

        let (shortlist_tiles, shortlist_bits) = shortlist.snapshot();
        bytes += shortlist_tiles.len() * 4 + shortlist_bits.len() * 8;

        (
            Self {
                ctx_len: ring.ctx_len,
                write_head: ring.write_head,
                seq_pos: ring.seq_pos,
                ring_k,
                ring_v,
                full_ring,
                shortlist_tiles,
                shortlist_bits,
            },
            bytes,
        )
    }

    fn restore(&self, ring: &mut DFlashRingState, shortlist: &mut DFlashShortlist) {
        ring.ctx_len = self.ctx_len;
        ring.write_head = self.write_head;
        ring.seq_pos = self.seq_pos;
        let head_stride = DFLASH_RING_CAP * 128 * 2;

        for l in 0..DFLASH_LAYERS {
            let k_dst = ring.ring_k[l].as_mut_slice::<u8>(ring.ring_k[l].len());
            let v_dst = ring.ring_v[l].as_mut_slice::<u8>(ring.ring_v[l].len());
            if self.full_ring {
                k_dst.copy_from_slice(&self.ring_k[l]);
                v_dst.copy_from_slice(&self.ring_v[l]);
            } else {
                let half = self.ring_k[l].len() / 2;
                if half > 0 {
                    k_dst[..half].copy_from_slice(&self.ring_k[l][..half]);
                    k_dst[head_stride..head_stride + half].copy_from_slice(&self.ring_k[l][half..]);
                    v_dst[..half].copy_from_slice(&self.ring_v[l][..half]);
                    v_dst[head_stride..head_stride + half].copy_from_slice(&self.ring_v[l][half..]);
                }
            }
        }
        shortlist.restore(&self.shortlist_tiles, &self.shortlist_bits);
    }
}

/// Binary serialization helpers for SSD conversation parking (`.pupcp`).
fn write_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_bytes(w: &mut impl Write, b: &[u8]) -> std::io::Result<()> {
    write_u64(w, b.len() as u64)?;
    w.write_all(b)
}
fn write_u16_le_bytes(w: &mut impl Write, data: &[u16]) -> std::io::Result<()> {
    let byte_len = data.len() * std::mem::size_of::<u16>();
    write_u64(w, byte_len as u64)?;
    #[cfg(target_endian = "little")]
    {
        w.write_all(bytemuck::cast_slice(data))
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}
fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}
fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
fn read_bytes_into(r: &mut impl Read, dst: &mut [u8]) -> std::io::Result<usize> {
    let n = read_u64(r)? as usize;
    if n > dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp field length {n} exceeds target buffer capacity {}",
                dst.len()
            ),
        ));
    }
    if n > 0 {
        r.read_exact(&mut dst[..n])?;
    }
    Ok(n)
}

fn stream_bf16_into_f32(
    r: &mut impl Read,
    dst: &mut [f32],
    chunk: &mut [u8],
) -> std::io::Result<()> {
    let n_bytes = read_u64(r)? as usize;
    if !n_bytes.is_multiple_of(2) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "odd byte length for BF16 ssm_state",
        ));
    }
    let n_elems = n_bytes / 2;
    if n_elems > dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("pupcp BF16 ssm_state ({n_elems} elems) exceeds target ({})", dst.len()),
        ));
    }
    let chunk_cap = (chunk.len() & !1usize).max(2);
    let mut elem_off = 0usize;
    let mut rem_bytes = n_bytes;
    while rem_bytes > 0 {
        let take = rem_bytes.min(chunk_cap);
        let slice = &mut chunk[..take];
        r.read_exact(slice)?;
        for pair in slice.chunks_exact(2) {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            dst[elem_off] = bf16_to_f32(bits);
            elem_off += 1;
        }
        rem_bytes -= take;
    }
    Ok(())
}

fn stream_f32_into_f32(
    r: &mut impl Read,
    dst_bytes: &mut [u8],
    chunk: &mut [u8],
) -> std::io::Result<()> {
    let n_bytes = read_u64(r)? as usize;
    if !n_bytes.is_multiple_of(4) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "misaligned byte length for legacy FP32 ssm_state",
        ));
    }
    if n_bytes > dst_bytes.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp FP32 ssm_state ({n_bytes} B) exceeds target ({} B)",
                dst_bytes.len()
            ),
        ));
    }
    #[cfg(target_endian = "little")]
    {
        let _ = chunk;
        if n_bytes > 0 {
            r.read_exact(&mut dst_bytes[..n_bytes])?;
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let chunk_cap = (chunk.len() & !3usize).max(4);
        let mut off = 0usize;
        let mut rem = n_bytes;
        while rem > 0 {
            let take = rem.min(chunk_cap);
            let slice = &mut chunk[..take];
            r.read_exact(slice)?;
            for quad in slice.chunks_exact(4) {
                let v = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                dst_bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                off += 4;
            }
            rem -= take;
        }
    }
    Ok(())
}

fn read_split_ring_into(
    r: &mut impl Read,
    dst: &mut [u8],
    head_stride: usize,
) -> std::io::Result<()> {
    let total = read_u64(r)? as usize;
    if !total.is_multiple_of(2) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "odd byte length for split DFlash ring",
        ));
    }
    let half = total / 2;
    if half > head_stride || head_stride.saturating_add(half) > dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "split DFlash ring exceeds target buffer capacity",
        ));
    }
    if half > 0 {
        r.read_exact(&mut dst[..half])?;
        r.read_exact(&mut dst[head_stride..head_stride + half])?;
    }
    Ok(())
}

fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn serialize_checkpoint_v2(w: &mut impl Write, cp: &PrefixCheckpoint) -> std::io::Result<()> {
    w.write_all(DISK_MAGIC)?;
    write_u32(w, cp.tokens.len() as u32)?;
    for &t in &cp.tokens {
        write_u32(w, t)?;
    }
    // ModelStateSnap
    write_u64(w, cp.model.seq_pos as u64)?;
    write_u32(w, cp.model.gdn.len() as u32)?;
    for g in &cp.model.gdn {
        write_bytes(w, &g.conv_state)?;
        write_u16_le_bytes(w, &g.ssm_state_bf16)?;
    }
    write_u32(w, cp.model.qsa.len() as u32)?;
    for q in &cp.model.qsa {
        write_u64(w, q.offset as u64)?;
        write_u64(w, q.n_pooled as u64)?;
        write_u64(w, q.tail_len as u64)?;
        write_bytes(w, &q.k_codes_h0)?;
        write_bytes(w, &q.k_codes_h1)?;
        write_bytes(w, &q.v_codes_h0)?;
        write_bytes(w, &q.v_codes_h1)?;
        write_bytes(w, &q.k_scales_h0)?;
        write_bytes(w, &q.k_scales_h1)?;
        write_bytes(w, &q.v_scales_h0)?;
        write_bytes(w, &q.v_scales_h1)?;
        write_bytes(w, &q.idx_pooled_k)?;
        write_bytes(w, &q.idx_raw_tail)?;
    }
    write_u64(w, cp.model.ple.ngram_ctx[0] as u64)?;
    write_u64(w, cp.model.ple.ngram_ctx[1] as u64)?;
    write_bytes(w, &cp.model.ple.conv_state)?;

    // Optional DFlashSnap
    if let Some(ref df) = cp.dflash {
        write_u32(w, 1)?;
        write_u64(w, df.ctx_len as u64)?;
        write_u64(w, df.write_head as u64)?;
        write_u64(w, df.seq_pos as u64)?;
        write_u32(w, u32::from(df.full_ring))?;
        write_u32(w, df.ring_k.len() as u32)?;
        for l in 0..df.ring_k.len() {
            write_bytes(w, &df.ring_k[l])?;
            write_bytes(w, &df.ring_v[l])?;
        }
        write_u32(w, df.shortlist_tiles.len() as u32)?;
        for &t in &df.shortlist_tiles {
            write_u32(w, t)?;
        }
        write_u32(w, df.shortlist_bits.len() as u32)?;
        for &b in &df.shortlist_bits {
            write_u64(w, b)?;
        }
    } else {
        write_u32(w, 0)?;
    }
    Ok(())
}

fn save_checkpoint_file(
    path: &Path,
    cp: &PrefixCheckpoint,
    aead: Option<(&[u8; 32], &[u8; 12])>,
) -> std::io::Result<usize> {
    let tmp = path.with_extension("pupcp.tmp");
    let mut f = std::io::BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
    if let Some((key, nonce_bytes)) = aead {
        let mut plaintext = Vec::with_capacity(cp.byte_size + 4096);
        serialize_checkpoint_v2(&mut plaintext, cp)?;
        let cipher = Aes256Gcm::new_from_slice(key).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid AES-256-GCM key")
        })?;
        let nonce = Nonce::from_slice(nonce_bytes);
        let enc_res = cipher.encrypt(
            nonce,
            Payload {
                msg: &plaintext,
                aad: PUPCP_MAGIC_ENC.as_slice(),
            },
        );
        zeroize_bytes(&mut plaintext);
        let ciphertext = enc_res.map_err(|_| {
            std::io::Error::other("AES-256-GCM encryption failed for PUPCP003")
        })?;
        f.write_all(PUPCP_MAGIC_ENC)?;
        f.write_all(nonce_bytes)?;
        f.write_all(&ciphertext)?;
    } else {
        serialize_checkpoint_v2(&mut f, cp)?;
    }
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(fs::metadata(path).map(|m| m.len() as usize).unwrap_or(cp.byte_size))
}

/// Atomically write a crash-safe persistent `.pupcp` file wrapped with a 4 KiB aligned
/// `PUPGH001` Generation Header (`<file>.tmp` -> `sync_all()` -> `fs::rename()`).
/// Returns `(total_file_bytes, payload_len, payload_checksum)`.
fn save_persistent_checkpoint_file(
    path: &Path,
    cp: &PrefixCheckpoint,
    generation: u64,
    model_fp_hash: u64,
) -> std::io::Result<(usize, u64, u64)> {
    let tmp = path.with_extension("pupcp.tmp");
    let write_res = (|| -> std::io::Result<(usize, u64, u64)> {
        let mut file = fs::File::create(&tmp)?;
        // Reserve 4 KiB uncommitted header page (`committed == 0`) until payload finishes.
        let zero_hdr = [0u8; SESSION_GEN_HEADER_BYTES];
        file.write_all(&zero_hdr)?;

        let (payload_len, payload_checksum) = {
            let buf_w = std::io::BufWriter::with_capacity(1 << 20, &mut file);
            let mut hash_w = Fnv1aWriter::new(buf_w);
            serialize_checkpoint_v2(&mut hash_w, cp)?;
            hash_w.finish()?
        };

        let header = GenerationHeader {
            magic: *SESSION_GEN_HEADER_MAGIC,
            generation,
            payload_len,
            payload_checksum,
            model_fingerprint_hash: model_fp_hash,
            token_count: u32::try_from(cp.tokens.len()).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "token count exceeds u32")
            })?,
            committed: 1,
        };
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header.to_bytes())?;
        file.sync_all()?;
        drop(file);

        fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent()
            && let Ok(dir_f) = fs::File::open(parent)
        {
            let _ = dir_f.sync_all();
        }
        let total_bytes = SESSION_GEN_HEADER_BYTES + payload_len as usize;
        Ok((total_bytes, payload_len, payload_checksum))
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// Atomically persist `session_index.json` (`session_index.json.tmp` -> `sync_all()` -> `fs::rename()`).
fn write_session_index_atomic(dir: &Path, index: &SessionIndex) -> std::io::Result<()> {
    let final_path = dir.join(SESSION_INDEX_FILENAME);
    let tmp_path = dir.join("session_index.json.tmp");
    let res = (|| -> std::io::Result<()> {
        let bytes = serde_json::to_vec_pretty(index).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("failed to serialize session_index.json: {e}"),
            )
        })?;
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, &final_path)?;
        if let Ok(dir_f) = fs::File::open(dir) {
            let _ = dir_f.sync_all();
        }
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// Validate a persistent `.pupcp` file on startup: checks 4 KiB `PUPGH001` header magic,
/// `committed == 1`, `model_fingerprint_hash`, exact `payload_len == file_size - 4096`,
/// inner `PUPCP002`/`PUPCP001` magic + token prefix, and full-payload FNV-1a checksum.
fn validate_persistent_checkpoint_file(
    path: &Path,
    expected_fp_hash: u64,
) -> std::io::Result<(GenerationHeader, Vec<u32>, usize)> {
    let file = fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < SESSION_GEN_HEADER_BYTES as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp file shorter than 4 KiB generation header",
        ));
    }
    let mut reader = std::io::BufReader::with_capacity(1 << 20, file);
    let mut hdr_buf = [0u8; SESSION_GEN_HEADER_BYTES];
    reader.read_exact(&mut hdr_buf)?;
    let header = GenerationHeader::from_bytes(&hdr_buf)?;
    if header.committed != 1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp generation header is uncommitted",
        ));
    }
    if header.model_fingerprint_hash != expected_fp_hash {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp model fingerprint hash mismatch",
        ));
    }
    let expected_payload_len = file_len - SESSION_GEN_HEADER_BYTES as u64;
    if header.payload_len != expected_payload_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "persisted pupcp payload_len {} != actual {}",
                header.payload_len, expected_payload_len
            ),
        ));
    }
    if header.token_count == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp has zero tokens",
        ));
    }

    let mut hasher = Fnv1aReader::new(reader);
    let mut inner_magic = [0u8; 8];
    hasher.read_exact(&mut inner_magic)?;
    if &inner_magic != DISK_MAGIC && &inner_magic != DISK_MAGIC_V1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid inner pupcp magic after PUPGH001 header",
        ));
    }
    let n_tok = read_u32(&mut hasher)? as usize;
    if n_tok != header.token_count as usize
        || (n_tok as u64).saturating_mul(4) > header.payload_len
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp token_count mismatch with generation header",
        ));
    }
    let mut tokens = Vec::with_capacity(n_tok);
    for _ in 0..n_tok {
        tokens.push(read_u32(&mut hasher)?);
    }
    hasher.drain_to_eof()?;
    if hasher.bytes_read != header.payload_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp payload truncated during checksum verification",
        ));
    }
    if hasher.finish() != header.payload_checksum {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persisted pupcp payload checksum mismatch",
        ));
    }
    Ok((header, tokens, file_len as usize))
}

fn read_checkpoint_header(
    path: &Path,
    aead_key: Option<&[u8; 32]>,
) -> std::io::Result<(Vec<u32>, usize)> {
    let meta = fs::metadata(path)?;
    let mut f = fs::File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic == SESSION_GEN_HEADER_MAGIC {
        if meta.len() < SESSION_GEN_HEADER_BYTES as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated PUPGH001 generation header",
            ));
        }
        let mut hdr_buf = [0u8; SESSION_GEN_HEADER_BYTES];
        hdr_buf[..8].copy_from_slice(&magic);
        f.read_exact(&mut hdr_buf[8..])?;
        let header = GenerationHeader::from_bytes(&hdr_buf)?;
        if header.committed != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "uncommitted PUPGH001 generation header",
            ));
        }
        f.read_exact(&mut magic)?;
    }
    if &magic == PUPCP_MAGIC_ENC {
        let Some(key) = aead_key else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "encrypted PUPCP003 checkpoint requires session AEAD key",
            ));
        };
        let mut nonce = [0u8; 12];
        f.read_exact(&mut nonce)?;
        let mut ciphertext = Vec::new();
        f.read_to_end(&mut ciphertext)?;
        let mut plaintext = decrypt_pupcp003_bytes(&nonce, &ciphertext, key)?;
        let mut cur = Cursor::new(plaintext.as_slice());
        let mut inner_magic = [0u8; 8];
        cur.read_exact(&mut inner_magic)?;
        if &inner_magic != DISK_MAGIC && &inner_magic != DISK_MAGIC_V1 {
            zeroize_bytes(&mut plaintext);
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid inner pupcp magic inside PUPCP003",
            ));
        }
        let n = read_u32(&mut cur)? as usize;
        let mut tokens = Vec::with_capacity(n);
        for _ in 0..n {
            tokens.push(read_u32(&mut cur)?);
        }
        zeroize_bytes(&mut plaintext);
        return Ok((tokens, meta.len() as usize));
    }
    if &magic != DISK_MAGIC && &magic != DISK_MAGIC_V1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid pupcp magic",
        ));
    }
    let n = read_u32(&mut f)? as usize;
    let mut tokens = Vec::with_capacity(n);
    for _ in 0..n {
        tokens.push(read_u32(&mut f)?);
    }
    Ok((tokens, meta.len() as usize))
}

/// Stream a `.pupcp` (`PUPCP002` BF16 or legacy `PUPCP001` FP32) checkpoint file directly
/// layer-by-layer from a `BufReader` into target `ModelState` (+ optional DFlash2 ring/shortlist)
/// Metal buffers without allocating a full-checkpoint heap copy.
///
/// On any I/O or format validation failure, resets `state` cleanly so partial bytes never leak.
pub fn restore_disk_streamed(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
) -> std::io::Result<Vec<u32>> {
    restore_disk_streamed_with_key(path, state, df_ring, df_shortlist, None)
}

/// Stream a `.pupcp` (`PUPCP003` AES-256-GCM encrypted, `PUPCP002` BF16, or legacy `PUPCP001` FP32)
/// checkpoint file into target `ModelState` (+ optional DFlash2 ring/shortlist) Metal buffers.
///
/// Encrypted `PUPCP003` payloads are authenticated (AAD = `PUPCP003`) and decrypted before
/// restoring; any tamper or wrong key returns `InvalidData` and resets `state` cleanly.
pub fn restore_disk_streamed_with_key(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
    aead_key: Option<&[u8; 32]>,
) -> std::io::Result<Vec<u32>> {
    restore_disk_streamed_checked(path, state, df_ring, df_shortlist, aead_key, None)
}

fn restore_disk_streamed_checked(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
    aead_key: Option<&[u8; 32]>,
    expected_fp_hash: Option<u64>,
) -> std::io::Result<Vec<u32>> {
    let res = restore_disk_streamed_inner(
        path,
        state,
        df_ring,
        df_shortlist,
        aead_key,
        expected_fp_hash,
    );
    if res.is_err() {
        state.reset();
    }
    res
}

fn restore_disk_streamed_inner(
    path: &Path,
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
    aead_key: Option<&[u8; 32]>,
    expected_fp_hash: Option<u64>,
) -> std::io::Result<Vec<u32>> {
    let file = fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut f = if aligned_nocache_enabled() {
        match AlignedNoCacheReader::new(file) {
            Ok(aligned) => DiskStreamReader::Aligned(aligned),
            Err(_) => {
                let fallback = fs::File::open(path)?;
                DiskStreamReader::Buffered(std::io::BufReader::with_capacity(1 << 20, fallback))
            }
        }
    } else {
        DiskStreamReader::Buffered(std::io::BufReader::with_capacity(1 << 20, file))
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic == SESSION_GEN_HEADER_MAGIC {
        if file_len < SESSION_GEN_HEADER_BYTES as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated PUPGH001 generation header",
            ));
        }
        let mut hdr_buf = [0u8; SESSION_GEN_HEADER_BYTES];
        hdr_buf[..8].copy_from_slice(&magic);
        f.read_exact(&mut hdr_buf[8..])?;
        let header = GenerationHeader::from_bytes(&hdr_buf)?;
        if header.committed != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "uncommitted PUPGH001 generation header",
            ));
        }
        if let Some(exp_fp) = expected_fp_hash
            && header.model_fingerprint_hash != exp_fp
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPGH001 model fingerprint hash mismatch",
            ));
        }
        let actual_payload_len = file_len - SESSION_GEN_HEADER_BYTES as u64;
        if header.payload_len != actual_payload_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPGH001 payload_len does not match file size",
            ));
        }
        let mut hasher = Fnv1aReader::new(f);
        let mut inner_magic = [0u8; 8];
        hasher.read_exact(&mut inner_magic)?;
        let tokens = restore_from_reader_after_magic(
            &mut hasher,
            inner_magic,
            state,
            df_ring,
            df_shortlist,
        )?;
        hasher.drain_to_eof()?;
        if hasher.bytes_read != header.payload_len
            || hasher.finish() != header.payload_checksum
            || tokens.len() as u32 != header.token_count
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "PUPGH001 payload checksum or token_count verification failed",
            ));
        }
        return Ok(tokens);
    }
    if &magic == PUPCP_MAGIC_ENC {
        let Some(key) = aead_key else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "encrypted PUPCP003 checkpoint requires session AEAD key",
            ));
        };
        let mut nonce = [0u8; 12];
        f.read_exact(&mut nonce)?;
        let mut ciphertext = Vec::new();
        f.read_to_end(&mut ciphertext)?;
        let mut plaintext = decrypt_pupcp003_bytes(&nonce, &ciphertext, key)?;
        let mut cur = Cursor::new(plaintext.as_slice());
        let mut inner_magic = [0u8; 8];
        cur.read_exact(&mut inner_magic)?;
        let res = restore_from_reader_after_magic(&mut cur, inner_magic, state, df_ring, df_shortlist);
        zeroize_bytes(&mut plaintext);
        return res;
    }
    restore_from_reader_after_magic(&mut f, magic, state, df_ring, df_shortlist)
}

fn restore_from_reader_after_magic(
    f: &mut impl Read,
    magic: [u8; 8],
    state: &mut ModelState,
    df_ring: Option<&mut DFlashRingState>,
    df_shortlist: Option<&mut DFlashShortlist>,
) -> std::io::Result<Vec<u32>> {
    let ssm_is_bf16 = if &magic == DISK_MAGIC {
        true
    } else if &magic == DISK_MAGIC_V1 {
        false
    } else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid pupcp magic",
        ));
    };

    let n_tok = read_u32(f)? as usize;
    let mut tokens = Vec::with_capacity(n_tok);
    for _ in 0..n_tok {
        tokens.push(read_u32(f)?);
    }

    let seq_pos = read_u64(f)? as usize;
    let n_gdn = read_u32(f)? as usize;
    if n_gdn != state.gdn.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp GDN layer count {n_gdn} != state GDN layers {}",
                state.gdn.len()
            ),
        ));
    }

    // Single reusable 64 KiB conversion buffer shared across all GDN layers (zero per-layer heap alloc).
    let mut chunk = vec![0u8; 64 * 1024];
    for dst in &mut state.gdn {
        let conv_dst = dst.conv_state.as_mut_slice::<u8>(dst.conv_state.len());
        read_bytes_into(f, conv_dst)?;
        if ssm_is_bf16 {
            let n_elems = dst.ssm_state.len() / std::mem::size_of::<f32>();
            let ssm_dst = dst.ssm_state.as_mut_slice::<f32>(n_elems);
            stream_bf16_into_f32(f, ssm_dst, &mut chunk)?;
        } else {
            let ssm_dst = dst.ssm_state.as_mut_slice::<u8>(dst.ssm_state.len());
            stream_f32_into_f32(f, ssm_dst, &mut chunk)?;
        }
    }

    let n_qsa = read_u32(f)? as usize;
    if n_qsa != state.qsa.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pupcp QSA layer count {n_qsa} != state QSA layers {}",
                state.qsa.len()
            ),
        ));
    }

    for dst in &mut state.qsa {
        let offset = read_u64(f)? as usize;
        let n_pooled = read_u64(f)? as usize;
        let tail_len = read_u64(f)? as usize;
        if offset > dst.max_seq {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("pupcp QSA offset {offset} exceeds max_seq {}", dst.max_seq),
            ));
        }

        let code_stride = dst.max_seq * 128;
        let scale_stride = dst.max_seq * 4 * 2;

        let kc = dst.k_codes.as_mut_slice::<u8>(dst.k_codes.len());
        if kc.len() < code_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA k_codes buffer smaller than 2 * code_stride",
            ));
        }
        let (kc_h0, kc_h1) = kc.split_at_mut(code_stride);
        read_bytes_into(f, kc_h0)?;
        read_bytes_into(f, kc_h1)?;

        let vc = dst.v_codes.as_mut_slice::<u8>(dst.v_codes.len());
        if vc.len() < code_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA v_codes buffer smaller than 2 * code_stride",
            ));
        }
        let (vc_h0, vc_h1) = vc.split_at_mut(code_stride);
        read_bytes_into(f, vc_h0)?;
        read_bytes_into(f, vc_h1)?;

        let ks = dst.k_scales.as_mut_slice::<u8>(dst.k_scales.len());
        if ks.len() < scale_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA k_scales buffer smaller than 2 * scale_stride",
            ));
        }
        let (ks_h0, ks_h1) = ks.split_at_mut(scale_stride);
        read_bytes_into(f, ks_h0)?;
        read_bytes_into(f, ks_h1)?;

        let vs = dst.v_scales.as_mut_slice::<u8>(dst.v_scales.len());
        if vs.len() < scale_stride * 2 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "QSA v_scales buffer smaller than 2 * scale_stride",
            ));
        }
        let (vs_h0, vs_h1) = vs.split_at_mut(scale_stride);
        read_bytes_into(f, vs_h0)?;
        read_bytes_into(f, vs_h1)?;

        let pooled_dst = dst.idx_pooled_k.as_mut_slice::<u8>(dst.idx_pooled_k.len());
        read_bytes_into(f, pooled_dst)?;

        let tail_dst = dst.idx_raw_tail.as_mut_slice::<u8>(dst.idx_raw_tail.len());
        read_bytes_into(f, tail_dst)?;

        dst.offset = offset;
        dst.n_pooled = n_pooled;
        dst.tail_len = tail_len;
        dst.snap_offset = offset;
        dst.snap_n_pooled = n_pooled;
        dst.snap_tail_len = tail_len;
        dst.snap_raw_tail_backup.clear();
    }

    let ng0 = read_u64(f)? as i64;
    let ng1 = read_u64(f)? as i64;
    let ple_dst = state
        .ple
        .conv_state
        .as_mut_slice::<u8>(state.ple.conv_state.len());
    read_bytes_into(f, ple_dst)?;
    state.ple.ngram_ctx = [ng0, ng1];
    state.ple.snap_ngram_hist.clear();

    let has_df = read_u32(f)? != 0;
    if has_df
        && let (Some(ring), Some(sl)) = (df_ring, df_shortlist)
    {
        let ctx_len = read_u64(f)? as usize;
        let write_head = read_u64(f)? as usize;
        let df_seq_pos = read_u64(f)? as usize;
        let full_ring = read_u32(f)? != 0;
        let nl = read_u32(f)? as usize;
        if nl != DFLASH_LAYERS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("pupcp DFlash layer count {nl} != {DFLASH_LAYERS}"),
            ));
        }
        let head_stride = DFLASH_RING_CAP * 128 * 2;
        for l in 0..nl {
            let k_dst = ring.ring_k[l].as_mut_slice::<u8>(ring.ring_k[l].len());
            let v_dst = ring.ring_v[l].as_mut_slice::<u8>(ring.ring_v[l].len());
            if full_ring {
                read_bytes_into(f, k_dst)?;
                read_bytes_into(f, v_dst)?;
            } else {
                read_split_ring_into(f, k_dst, head_stride)?;
                read_split_ring_into(f, v_dst, head_stride)?;
            }
        }
        let nt = read_u32(f)? as usize;
        let mut shortlist_tiles = Vec::with_capacity(nt);
        for _ in 0..nt {
            shortlist_tiles.push(read_u32(f)?);
        }
        let nb = read_u32(f)? as usize;
        let mut shortlist_bits = Vec::with_capacity(nb);
        for _ in 0..nb {
            shortlist_bits.push(read_u64(f)?);
        }
        ring.ctx_len = ctx_len;
        ring.write_head = write_head;
        ring.seq_pos = df_seq_pos;
        sl.restore(&shortlist_tiles, &shortlist_bits);
    }

    state.seq_pos = seq_pos;
    state.snap_seq_pos = seq_pos;
    Ok(tokens)
}

struct DiskEntry {
    tokens: Vec<u32>,
    tokens_hash: u64,
    is_shallow: bool,
    path: PathBuf,
    filename: String,
    file_bytes: usize,
    last_used_tick: u64,
    generation: u64,
    payload_len: u64,
    payload_checksum: u64,
    last_used_unix: u64,
}

/// Bounded LRU bank of hybrid prefix checkpoints (`ModelState` + optional `DFlash2` ring)
/// with optional NVMe SSD conversation parking (`--session-cache-dir`, Strata-style disk tier),
/// optional crash-safe cold-restart persistent session resume (`--session-dir`, `PUPGH001`),
/// and optional per-session AES-256-GCM AEAD encryption + crypto-shredding (`PUPCP003`).
pub struct PrefixCheckpointBank {
    max_slots: usize,
    tick: u64,
    total_restores: u64,
    disk_restores: u64,
    total_saved_tokens: u64,
    slots: Vec<PrefixCheckpoint>,
    disk_dir: Option<PathBuf>,
    max_disk_bytes: usize,
    disk_entries: Vec<DiskEntry>,
    aead_key: Option<[u8; 32]>,
    aead_nonce_salt: [u8; 4],
    aead_nonce_counter: u64,
    /// Persistent cold-restart directory (`--session-dir`). When `None`, preserves 100%
    /// identical ephemeral behavior; when `Some`, persisted `.pupcp` + `session_index.json`
    /// survive across cold restarts and are never deleted on drop.
    session_dir: Option<PathBuf>,
    /// Deterministic model identity fingerprint (e.g. from [`compute_model_fingerprint`]).
    model_fingerprint: String,
    /// 64-bit FNV-1a hash of `model_fingerprint` embedded in `PUPGH001` generation headers.
    model_fingerprint_hash: u64,
    /// Monotonically increasing checkpoint generation counter across cold restarts.
    next_generation: u64,
    /// Index entries for other models sharing the same `session_dir`, preserved intact on disk.
    foreign_index_entries: Vec<SessionIndexEntry>,
    /// Most recent startup restore summary from [`Self::set_session_dir`] / [`Self::with_session_dir`].
    last_restore_report: Option<SessionRestoreReport>,
    /// Number of optional prefix checkpoint saves skipped due to Warn/Critical macOS memory pressure.
    pressure_skipped_saves: u64,
    /// Number of times LRU eviction protected a longer recent completed turn by evicting a shorter unmarked slot instead.
    protected_turn_eviction_saves: u64,
    /// Optional explicit override for `PEWTER_PREFIX_PRESSURE_GUARD` (`None` reads env var).
    prefix_pressure_guard_override: Option<bool>,
    /// Optional explicit override for `PEWTER_PROTECT_RECENT_TURNS` (`None` reads env var).
    protect_recent_turns_override: Option<bool>,
    /// Rolling 24-hour SSD TBW write-budget tracker (`PEWTER_SSD_WRITE_BUDGET_GIB`, default 50 GiB).
    ssd_write_budget: RollingWriteBudget,
    /// Minimum APFS free space (bytes) required before spilling to SSD (default 8 GiB).
    min_free_disk_bytes: u64,
    /// Optional deterministic test override for `available_disk_bytes`.
    free_disk_bytes_override: Option<u64>,
    /// Number of SSD spills paused to RAM-only due to 24h TBW budget or `< 8 GiB` free space.
    ssd_spills_paused_endurance: u64,
    /// Number of unhit (`hits == 0`) evicted RAM slots skipped from SSD spill under RAM-first persistence.
    ssd_spills_skipped_cold: u64,
    /// Number of short-chat checkpoint parks skipped because unshared tail prefill `< PEWTER_PARK_MIN_PREFILL_MS`.
    short_chat_park_skips: u64,
    /// Optional explicit override for `PEWTER_PARK_MIN_PREFILL_MS`.
    park_min_prefill_ms_override: Option<f64>,
    /// Optional explicit override for `PEWTER_SHALLOW_PREFIX_TOKENS` (`Some(0)` disables).
    shallow_prefix_tokens_override: Option<usize>,
    /// Total shallow checkpoints captured via Two-Point Shallow + Deep prefix checkpointing.
    shallow_captures: u64,
    /// Total restores served from a shallow (`is_shallow == true`) checkpoint.
    shallow_hits: u64,
    /// Hash & token length of the active live frontier session preserved during idle-tail pressure trims
    /// (pure-MIT `gufo-org/gufo` PR #2756 & #2757).
    live_frontier_hash: Option<u64>,
    live_frontier_len: usize,
    /// Post-release cooldown deadline during which background refills pause to prevent OS re-thrash.
    refill_paused_until: Option<Instant>,
    /// Optional explicit override for `PEWTER_REFILL_PAUSE_SECS`.
    refill_pause_secs_override: Option<u64>,
    /// Total idle non-frontier checkpoints evicted by pressure-driven idle-tail trims.
    idle_tail_trims: u64,
    /// Total background refill/warmup captures skipped during post-release refill pause.
    refill_pause_skips: u64,
    /// Total mid-speculative-block stop prefixes preserved cleanly without invalidating Session Bank.
    mid_spec_block_preservations: u64,
    /// Number of times a short side-request was prevented from evicting a long agent session (`Strata` `64b74b5`).
    side_request_eviction_blocks: u64,
    /// Number of cold disk restores aborted during header preflight before evicting any warm RAM slot.
    preflight_disk_rejections: u64,
    /// Pressure-trimmed idle tail segments tracked for contiguous recommit when memory demand rebounds (`gufo` `5233917`).
    surrendered_tail: Vec<SurrenderedTailSegment>,
    /// Cumulative count of surrendered idle segments recommitted on memory rebound.
    total_surrendered_recommits: u64,
}

impl Drop for PrefixCheckpointBank {
    fn drop(&mut self) {
        // Always zeroize ephemeral RAM AEAD keys (never delete persisted `session_dir` files!).
        if let Some(ref mut key) = self.aead_key {
            zeroize_bytes(key);
        }
        zeroize_bytes(&mut self.aead_nonce_salt);
        self.aead_key = None;
    }
}

impl PrefixCheckpointBank {
    pub fn new(max_slots: usize) -> Self {
        Self::with_encryption(max_slots, None, 0, false)
    }

    /// Construct a Session Bank with optional NVMe SSD conversation parking.
    /// Honors `PEWTER_ENCRYPT_CACHE=1` to automatically enable per-session AES-256-GCM AEAD
    /// encryption (`PUPCP003`) with volatile crypto-shredding on drop.
    /// Scans existing `*.pupcp` headers in `< 1 ms` so conversations survive server restarts!
    pub fn with_disk_parking(
        max_slots: usize,
        disk_dir: Option<PathBuf>,
        max_disk_mib: usize,
    ) -> Self {
        Self::with_encryption(max_slots, disk_dir, max_disk_mib, encrypt_cache_from_env())
    }

    /// Construct a Session Bank configured for crash-safe cold-restart persistent NVMe session
    /// resume in `session_dir` scoped to `model_fingerprint`.
    ///
    /// Fails closed if `PEWTER_ENCRYPT_CACHE` is enabled, because ephemeral per-session AEAD keys
    /// are crypto-shredded on exit and cannot be decrypted after a cold restart.
    pub fn with_session_dir(
        max_ram_slots: usize,
        max_disk_mib: usize,
        session_dir: PathBuf,
        model_fingerprint: String,
    ) -> std::io::Result<Self> {
        if encrypt_cache_from_env() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot enable persistent --session-dir while PEWTER_ENCRYPT_CACHE / --encrypt-cache is active (ephemeral AEAD keys are crypto-shredded on exit)",
            ));
        }
        let mut bank = Self::with_encryption_key(
            max_ram_slots,
            None,
            max_disk_mib,
            None,
            [0u8; 4],
        );
        bank.set_session_dir(session_dir, model_fingerprint)?;
        Ok(bank)
    }

    /// Construct a Session Bank with explicit control over per-session AES-256-GCM AEAD
    /// encryption (`PUPCP003`) for NVMe-parked checkpoints.
    pub fn with_encryption(
        max_slots: usize,
        disk_dir: Option<PathBuf>,
        max_disk_mib: usize,
        encrypt: bool,
    ) -> Self {
        let (aead_key, aead_nonce_salt) = if encrypt {
            let (k, s) = generate_session_aead_key();
            (Some(k), s)
        } else {
            (None, [0u8; 4])
        };
        Self::with_encryption_key(max_slots, disk_dir, max_disk_mib, aead_key, aead_nonce_salt)
    }

    fn with_encryption_key(
        max_slots: usize,
        disk_dir: Option<PathBuf>,
        max_disk_mib: usize,
        aead_key: Option<[u8; 32]>,
        aead_nonce_salt: [u8; 4],
    ) -> Self {
        let mut disk_entries = Vec::new();
        let active_dir = if max_slots > 0 && max_disk_mib > 0 {
            if let Some(dir) = disk_dir {
                let _ = fs::create_dir_all(&dir);
                if let Ok(rd) = fs::read_dir(&dir) {
                    let mut tick = 0u64;
                    for ent in rd.flatten() {
                        let p = ent.path();
                        if p.extension().and_then(|e| e.to_str()) == Some("pupcp")
                            && let Ok((tokens, file_bytes)) =
                                read_checkpoint_header(&p, aead_key.as_ref())
                        {
                            let filename = p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or_default()
                                .to_string();
                            tick += 1;
                            let tokens_hash = fnv1a_tokens(&tokens);
                            disk_entries.push(DiskEntry {
                                tokens,
                                tokens_hash,
                                is_shallow: false,
                                path: p,
                                filename,
                                file_bytes,
                                last_used_tick: tick,
                                generation: 0,
                                payload_len: 0,
                                payload_checksum: 0,
                                last_used_unix: 0,
                            });
                        }
                    }
                }
                Some(dir)
            } else {
                None
            }
        } else {
            None
        };

        Self {
            max_slots,
            tick: disk_entries.len() as u64,
            total_restores: 0,
            disk_restores: 0,
            total_saved_tokens: 0,
            slots: Vec::with_capacity(max_slots),
            disk_dir: active_dir,
            max_disk_bytes: max_disk_mib * 1024 * 1024,
            disk_entries,
            aead_key,
            aead_nonce_salt,
            aead_nonce_counter: 1,
            session_dir: None,
            model_fingerprint: String::new(),
            model_fingerprint_hash: 0,
            next_generation: 1,
            foreign_index_entries: Vec::new(),
            last_restore_report: None,
            pressure_skipped_saves: 0,
            protected_turn_eviction_saves: 0,
            prefix_pressure_guard_override: None,
            protect_recent_turns_override: None,
            ssd_write_budget: RollingWriteBudget::new(ssd_write_budget_bytes_from_env()),
            min_free_disk_bytes: MIN_APFS_FREE_BYTES,
            free_disk_bytes_override: None,
            ssd_spills_paused_endurance: 0,
            ssd_spills_skipped_cold: 0,
            short_chat_park_skips: 0,
            park_min_prefill_ms_override: None,
            shallow_prefix_tokens_override: None,
            shallow_captures: 0,
            shallow_hits: 0,
            live_frontier_hash: None,
            live_frontier_len: 0,
            refill_paused_until: None,
            refill_pause_secs_override: None,
            idle_tail_trims: 0,
            refill_pause_skips: 0,
            mid_spec_block_preservations: 0,
            side_request_eviction_blocks: 0,
            preflight_disk_rejections: 0,
            surrendered_tail: Vec::new(),
            total_surrendered_recommits: 0,
        }
    }

    /// Attach a crash-safe persistent cold-restart `--session-dir` scoped to `model_fingerprint`.
    ///
    /// - Fails closed with `InvalidInput` if ephemeral `--encrypt-cache` AEAD encryption is active,
    ///   since ephemeral keys are crypto-shredded on drop and cannot decrypt persisted files.
    /// - Loads `session_index.json` (bounded to `<= 16 MiB`), validates every matching entry's
    ///   4 KiB `PUPGH001` generation header + full payload checksum, skips other models' entries
    ///   intact, and quarantines any corrupt/truncated/checksum-mismatched/orphan `.pupcp` files
    ///   by renaming them to `<name>.corrupt`.
    pub fn set_session_dir(
        &mut self,
        dir: PathBuf,
        model_fingerprint: String,
    ) -> std::io::Result<SessionRestoreReport> {
        if self.aead_key.is_some() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot enable persistent --session-dir while --encrypt-cache (ephemeral AEAD key) is active; ephemeral keys are crypto-shredded on exit",
            ));
        }

        let t0 = Instant::now();
        fs::create_dir_all(&dir)?;

        let fp_hash = model_fingerprint_hash(&model_fingerprint);
        let index_path = dir.join(SESSION_INDEX_FILENAME);

        let mut loaded = 0usize;
        let mut skipped_other_model = 0usize;
        let mut quarantined_corrupt = 0usize;
        let mut index_dirty = false;

        let index: SessionIndex = if index_path.exists() {
            match fs::metadata(&index_path) {
                Ok(meta) if meta.len() > MAX_SESSION_INDEX_BYTES => {
                    let _ = quarantine_corrupt_file(&index_path);
                    quarantined_corrupt += 1;
                    index_dirty = true;
                    SessionIndex::default()
                }
                Ok(_) => match fs::read(&index_path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<SessionIndex>(&b).ok())
                {
                    Some(parsed) => parsed,
                    None => {
                        let _ = quarantine_corrupt_file(&index_path);
                        quarantined_corrupt += 1;
                        index_dirty = true;
                        SessionIndex::default()
                    }
                },
                Err(_) => {
                    index_dirty = true;
                    SessionIndex::default()
                }
            }
        } else {
            SessionIndex::default()
        };

        let mut next_gen = index.next_generation.max(1);
        let mut referenced_files: HashSet<String> = HashSet::new();
        let mut foreign_entries: Vec<SessionIndexEntry> = Vec::new();
        let mut restored_entries: Vec<DiskEntry> = Vec::new();

        for entry in index.entries {
            if !is_safe_pupcp_filename(&entry.filename) {
                index_dirty = true;
                continue;
            }
            let path = dir.join(&entry.filename);
            if !path.is_file() {
                index_dirty = true;
                continue;
            }
            next_gen = next_gen.max(entry.generation.saturating_add(1));

            if entry.model_fingerprint_hash != fp_hash {
                // Keep other models' session files completely intact on disk and in the index.
                skipped_other_model += 1;
                referenced_files.insert(entry.filename.clone());
                foreign_entries.push(entry);
                continue;
            }

            match validate_persistent_checkpoint_file(&path, fp_hash) {
                Ok((header, tokens, file_bytes)) => {
                    next_gen = next_gen.max(header.generation.saturating_add(1));
                    referenced_files.insert(entry.filename.clone());
                    // Deduplicate by token prefix, preferring higher generation if duplicates exist.
                    if let Some(pos) = restored_entries
                        .iter()
                        .position(|e| e.tokens.as_slice() == tokens.as_slice())
                    {
                        if header.generation > restored_entries[pos].generation {
                            let tokens_hash = fnv1a_tokens(&tokens);
                            restored_entries[pos] = DiskEntry {
                                tokens,
                                tokens_hash,
                                is_shallow: entry.is_shallow,
                                path,
                                filename: entry.filename,
                                file_bytes,
                                last_used_tick: entry.last_used_unix.max(header.generation),
                                generation: header.generation,
                                payload_len: header.payload_len,
                                payload_checksum: header.payload_checksum,
                                last_used_unix: entry.last_used_unix,
                            };
                        }
                        index_dirty = true;
                    } else {
                        let tokens_hash = fnv1a_tokens(&tokens);
                        restored_entries.push(DiskEntry {
                            tokens,
                            tokens_hash,
                            is_shallow: entry.is_shallow,
                            path,
                            filename: entry.filename,
                            file_bytes,
                            last_used_tick: entry.last_used_unix.max(header.generation),
                            generation: header.generation,
                            payload_len: header.payload_len,
                            payload_checksum: header.payload_checksum,
                            last_used_unix: entry.last_used_unix,
                        });
                        loaded += 1;
                    }
                }
                Err(_) => {
                    if quarantine_corrupt_file(&path).is_ok() {
                        quarantined_corrupt += 1;
                    }
                    index_dirty = true;
                }
            }
        }

        // Quarantine any orphan `.pupcp` files not tracked in `session_index.json`, and remove
        // any leftover uncommitted `.tmp` staging files from an interrupted write.
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if fname.ends_with(".pupcp.tmp") || fname == "session_index.json.tmp" {
                    let _ = fs::remove_file(&p);
                    continue;
                }
                if fname.ends_with(".pupcp") && !referenced_files.contains(fname) {
                    if quarantine_corrupt_file(&p).is_ok() {
                        quarantined_corrupt += 1;
                        index_dirty = true;
                    }
                }
            }
        }

        if self.max_disk_bytes == 0 {
            self.max_disk_bytes = DEFAULT_SESSION_DISK_MIB * 1024 * 1024;
        }
        self.session_dir = Some(dir.clone());
        self.disk_dir = Some(dir);
        self.model_fingerprint = model_fingerprint;
        self.model_fingerprint_hash = fp_hash;
        self.next_generation = next_gen;
        self.foreign_index_entries = foreign_entries;
        self.disk_entries = restored_entries;
        self.tick = self.tick.max(self.disk_entries.len() as u64);

        if index_dirty {
            let _ = self.flush_session_index();
        }

        let report = SessionRestoreReport {
            loaded,
            skipped_other_model,
            quarantined_corrupt,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        self.last_restore_report = Some(report.clone());
        Ok(report)
    }

    fn flush_session_index(&self) -> std::io::Result<()> {
        let Some(ref dir) = self.session_dir else {
            return Ok(());
        };
        let mut entries = Vec::with_capacity(
            self.foreign_index_entries.len() + self.disk_entries.len(),
        );
        entries.extend(self.foreign_index_entries.iter().cloned());
        for ent in &self.disk_entries {
            entries.push(SessionIndexEntry {
                filename: ent.filename.clone(),
                generation: ent.generation,
                model_fingerprint: self.model_fingerprint.clone(),
                model_fingerprint_hash: self.model_fingerprint_hash,
                token_count: ent.tokens.len(),
                tokens_hash: ent.tokens_hash,
                file_bytes: ent.file_bytes,
                payload_len: ent.payload_len,
                payload_checksum: ent.payload_checksum,
                last_used_unix: ent.last_used_unix,
                is_shallow: ent.is_shallow,
            });
        }
        let idx = SessionIndex {
            version: 1,
            next_generation: self.next_generation,
            entries,
        };
        write_session_index_atomic(dir, &idx)
    }

    /// Persist all currently resident RAM checkpoint slots into the configured persistent
    /// `--session-dir` with 4 KiB `PUPGH001` generation headers and an atomic `session_index.json`.
    /// Returns the number of RAM slots ensured persisted on NVMe (`Ok(0)` when `session_dir` is `None`).
    pub fn persist_all_ram_slots_to_session_dir(&mut self) -> std::io::Result<usize> {
        let Some(dir) = self.session_dir.clone() else {
            return Ok(0);
        };
        if self.aead_key.is_some() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot persist RAM slots to --session-dir while --encrypt-cache is active",
            ));
        }
        if self.max_disk_bytes == 0 {
            return Ok(0);
        }
        fs::create_dir_all(&dir)?;

        let mut persisted = 0usize;
        let mut dirty = false;
        let n_slots = self.slots.len();
        for idx in 0..n_slots {
            let already_present = self
                .disk_entries
                .iter()
                .any(|e| e.tokens.as_slice() == self.slots[idx].tokens.as_slice());
            if already_present {
                persisted += 1;
                continue;
            }
            let generation = self.next_generation;
            self.next_generation = self.next_generation.saturating_add(1);
            let fname = format!(
                "{:016x}_{:016x}_{}.pupcp",
                self.model_fingerprint_hash,
                fnv1a_tokens(&self.slots[idx].tokens),
                self.slots[idx].tokens.len()
            );
            let path = dir.join(&fname);
            let (file_bytes, payload_len, payload_checksum) = save_persistent_checkpoint_file(
                &path,
                &self.slots[idx],
                generation,
                self.model_fingerprint_hash,
            )?;
            self.tick += 1;
            self.disk_entries.push(DiskEntry {
                tokens: self.slots[idx].tokens.clone(),
                tokens_hash: self.slots[idx].tokens_hash,
                is_shallow: self.slots[idx].is_shallow,
                path,
                filename: fname,
                file_bytes,
                last_used_tick: self.tick,
                generation,
                payload_len,
                payload_checksum,
                last_used_unix: unix_timestamp_secs(),
            });
            persisted += 1;
            dirty = true;
        }
        if self.enforce_disk_budget() {
            dirty = true;
        }
        if dirty || !dir.join(SESSION_INDEX_FILENAME).is_file() {
            self.flush_session_index()?;
        }
        Ok(persisted)
    }

    pub fn model_fingerprint(&self) -> &str {
        &self.model_fingerprint
    }

    pub fn session_dir(&self) -> Option<&Path> {
        self.session_dir.as_deref()
    }

    pub fn last_restore_report(&self) -> Option<&SessionRestoreReport> {
        self.last_restore_report.as_ref()
    }

    pub fn is_encrypted(&self) -> bool {
        self.aead_key.is_some()
    }

    pub fn is_enabled(&self) -> bool {
        self.max_slots > 0
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn disk_len(&self) -> usize {
        self.disk_entries.len()
    }

    pub fn disk_restores(&self) -> u64 {
        self.disk_restores
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn total_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.byte_size).sum()
    }

    pub fn total_restores(&self) -> u64 {
        self.total_restores
    }

    pub fn total_saved_tokens(&self) -> u64 {
        self.total_saved_tokens
    }

    pub fn has_exact(&self, tokens: &[u32]) -> bool {
        let h = fnv1a_tokens(tokens);
        self.slots
            .iter()
            .any(|s| s.tokens.len() == tokens.len() && s.tokens_hash == h && s.tokens.as_slice() == tokens)
    }

    /// Returns `true` when an exact checkpoint for `prefix_tokens` (verified by both FNV-1a hash
    /// and token sequence equality) already exists in either RAM slots or NVMe-parked disk entries.
    pub fn has_prefix_hash(&self, prefix_tokens: &[u32]) -> bool {
        let h = fnv1a_tokens(prefix_tokens);
        self.slots.iter().any(|s| {
            s.tokens.len() == prefix_tokens.len()
                && s.tokens_hash == h
                && s.tokens.as_slice() == prefix_tokens
        }) || self.disk_entries.iter().any(|e| {
            e.tokens.len() == prefix_tokens.len()
                && e.tokens_hash == h
                && e.tokens.as_slice() == prefix_tokens
        })
    }

    /// Active shallow prefix checkpoint boundary in tokens (`PEWTER_SHALLOW_PREFIX_TOKENS`,
    /// default `2048`, `0` disables).
    pub fn shallow_prefix_tokens(&self) -> usize {
        self.shallow_prefix_tokens_override
            .unwrap_or_else(shallow_prefix_tokens_from_env)
    }

    /// Override `PEWTER_SHALLOW_PREFIX_TOKENS` for this bank instance (`0` disables).
    pub fn set_shallow_prefix_tokens(&mut self, tokens: usize) {
        self.shallow_prefix_tokens_override = Some(tokens);
    }

    /// Number of in-RAM checkpoint slots marked `is_shallow == true`.
    pub fn shallow_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_shallow).count()
    }

    /// Returns `true` if `tokens` is currently resident in RAM and tagged `is_shallow == true`.
    pub fn is_shallow_slot(&self, tokens: &[u32]) -> bool {
        let h = fnv1a_tokens(tokens);
        self.slots.iter().any(|s| {
            s.is_shallow
                && s.tokens.len() == tokens.len()
                && s.tokens_hash == h
                && s.tokens.as_slice() == tokens
        })
    }

    /// Total number of shallow prefix checkpoints captured in this bank.
    pub fn shallow_captures(&self) -> u64 {
        self.shallow_captures
    }

    /// Total number of prefix restores served from a shallow checkpoint.
    pub fn shallow_hits(&self) -> u64 {
        self.shallow_hits
    }

    /// Determine whether prefilling `prompt_ids` from `reused_tokens` should split at a shallow
    /// prefix checkpoint boundary (default `2048` when `prompt_ids.len() >= 4096` and no exact
    /// checkpoint for `&prompt_ids[..boundary]` already exists in RAM or disk).
    pub fn shallow_checkpoint_target(
        &self,
        prompt_ids: &[u32],
        reused_tokens: usize,
    ) -> Option<usize> {
        if !self.is_enabled() {
            return None;
        }
        let boundary = plan_shallow_checkpoint_boundary(
            prompt_ids.len(),
            reused_tokens,
            self.shallow_prefix_tokens(),
        )?;
        if self.has_prefix_hash(&prompt_ids[..boundary]) {
            return None;
        }
        Some(boundary)
    }

    /// Compute the [`TwoPointPrefillPlan`] for prefilling `prompt_ids` starting at `reused_tokens`.
    pub fn plan_two_point_prefill(
        &self,
        prompt_ids: &[u32],
        reused_tokens: usize,
    ) -> TwoPointPrefillPlan {
        TwoPointPrefillPlan {
            start_pos: reused_tokens,
            shallow_boundary: self.shallow_checkpoint_target(prompt_ids, reused_tokens),
            total_len: prompt_ids.len(),
        }
    }

    /// Number of optional prefix checkpoint saves skipped under Warn/Critical memory pressure.
    pub fn pressure_skipped_saves(&self) -> u64 {
        self.pressure_skipped_saves
    }

    /// Number of LRU evictions that evicted a shorter unmarked slot to protect a longer recent completed turn.
    pub fn protected_turn_eviction_saves(&self) -> u64 {
        self.protected_turn_eviction_saves
    }

    /// Override `PEWTER_PREFIX_PRESSURE_GUARD` for this bank instance (primarily for tests/config).
    pub fn set_prefix_pressure_guard(&mut self, enabled: bool) {
        self.prefix_pressure_guard_override = Some(enabled);
    }

    /// Override `PEWTER_PROTECT_RECENT_TURNS` for this bank instance (primarily for tests/config).
    pub fn set_protect_recent_turns(&mut self, enabled: bool) {
        self.protect_recent_turns_override = Some(enabled);
    }

    /// Override the rolling 24h SSD TBW write budget in bytes (primarily for tests/config).
    pub fn set_ssd_write_budget_bytes(&mut self, bytes: u64) {
        self.ssd_write_budget.set_budget_bytes(bytes);
    }

    pub fn ssd_write_budget_bytes(&self) -> u64 {
        self.ssd_write_budget.budget_bytes()
    }

    pub fn ssd_bytes_written_24h(&mut self) -> u64 {
        self.ssd_write_budget.bytes_written_24h(unix_timestamp_secs())
    }

    /// Override minimum APFS free space floor in bytes (default `MIN_APFS_FREE_BYTES` = 8 GiB).
    pub fn set_min_free_disk_bytes(&mut self, bytes: u64) {
        self.min_free_disk_bytes = bytes;
    }

    /// Deterministic test hook to simulate low or high free disk space without filling disk.
    pub fn set_free_disk_bytes_override(&mut self, avail: Option<u64>) {
        self.free_disk_bytes_override = avail;
    }

    pub fn ssd_spills_paused_endurance(&self) -> u64 {
        self.ssd_spills_paused_endurance
    }

    pub fn ssd_spills_skipped_cold(&self) -> u64 {
        self.ssd_spills_skipped_cold
    }

    pub fn short_chat_park_skips(&self) -> u64 {
        self.short_chat_park_skips
    }

    /// Override `PEWTER_PARK_MIN_PREFILL_MS` for this bank instance.
    pub fn set_park_min_prefill_ms(&mut self, ms: f64) {
        self.park_min_prefill_ms_override = Some(ms);
    }

    /// Return the length of the longest strict prefix of `tokens` already cached in RAM or on disk.
    pub fn longest_cached_prefix_len(&self, tokens: &[u32]) -> usize {
        if self.max_slots == 0 || tokens.is_empty() {
            return 0;
        }
        let mut best = 0usize;
        for cp in &self.slots {
            let n = cp.tokens.len();
            if n > best && n < tokens.len() && tokens.starts_with(&cp.tokens) {
                best = n;
            }
        }
        for ent in &self.disk_entries {
            let n = ent.tokens.len();
            if n > best && n < tokens.len() && tokens.starts_with(&ent.tokens) {
                best = n;
            }
        }
        best
    }

    /// Returns `true` (and increments `short_chat_park_skips`) when the unshared tail of `tokens`
    /// has an estimated prefill time strictly below `PEWTER_PARK_MIN_PREFILL_MS` at `prefill_tps`.
    pub fn should_skip_park_for_short_tail(&mut self, tokens: &[u32], prefill_tps: f64) -> bool {
        let min_ms = self
            .park_min_prefill_ms_override
            .unwrap_or_else(park_min_prefill_ms_from_env);
        let shared = self.longest_cached_prefix_len(tokens);
        let tail = tokens.len().saturating_sub(shared);
        if should_skip_short_chat_park(tail, prefill_tps, min_ms) {
            self.short_chat_park_skips += 1;
            true
        } else {
            false
        }
    }

    /// List session IDs (`.pupcp` filename stems) currently parked on disk.
    pub fn disk_session_ids(&self) -> Vec<String> {
        self.disk_entries
            .iter()
            .map(|e| {
                e.filename
                    .strip_suffix(".pupcp")
                    .unwrap_or(&e.filename)
                    .to_string()
            })
            .collect()
    }

    /// Fork a disk-parked session checkpoint `src_id` -> `dst_id` in O(1) using macOS APFS
    /// copy-on-write `clonefile(2)` (falling back to regular copy on non-APFS filesystems).
    ///
    /// Fails closed when `--encrypt-cache` is enabled so per-session AEAD ciphertexts/nonces
    /// are never duplicated across sessions.
    pub fn fork_session_cow(
        &mut self,
        src_id: &str,
        dst_id: &str,
    ) -> std::io::Result<SessionForkResult> {
        if self.aead_key.is_some() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cannot fork session via APFS clonefile while --encrypt-cache is enabled",
            ));
        }

        let (src_stem, src_fname) = normalize_session_id(src_id)?;
        let (dst_stem, dst_fname) = normalize_session_id(dst_id)?;
        if src_stem == dst_stem {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "src_id and dst_id must differ",
            ));
        }

        let dir = self
            .session_dir
            .clone()
            .or_else(|| self.disk_dir.clone())
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "disk session parking is disabled (no session_dir or disk_dir configured)",
                )
            })?;

        let src_entry_idx = self
            .disk_entries
            .iter()
            .position(|e| e.filename == src_fname || e.filename.strip_suffix(".pupcp") == Some(&src_stem));

        let (src_path, tokens, generation, payload_len, payload_checksum) =
            if let Some(idx) = src_entry_idx {
                let ent = &self.disk_entries[idx];
                (
                    ent.path.clone(),
                    ent.tokens.clone(),
                    ent.generation,
                    ent.payload_len,
                    ent.payload_checksum,
                )
            } else {
                let candidate = dir.join(&src_fname);
                if !candidate.is_file() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("source session '{src_stem}' not found"),
                    ));
                }
                let (toks, _) = read_checkpoint_header(&candidate, None)?;
                (candidate, toks, 0, 0, 0)
            };

        if !src_path.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("source session file '{}' missing on disk", src_path.display()),
            ));
        }

        // Fail-closed if the underlying file is encrypted (`PUPCP003`) even if bank key is unset.
        {
            let mut magic = [0u8; 8];
            let mut f = fs::File::open(&src_path)?;
            f.read_exact(&mut magic)?;
            if &magic == PUPCP_MAGIC_ENC {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "cannot fork encrypted PUPCP003 session via APFS clonefile",
                ));
            }
        }

        let dst_path = dir.join(&dst_fname);
        let tmp_dst = dir.join(format!("{dst_stem}.pupcp.fork.tmp"));
        let _ = fs::remove_file(&tmp_dst);
        let cow_cloned = match clonefile_or_copy(&src_path, &tmp_dst) {
            Ok(cow) => {
                if let Err(e) = fs::rename(&tmp_dst, &dst_path) {
                    let _ = fs::remove_file(&tmp_dst);
                    return Err(e);
                }
                cow
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_dst);
                return Err(e);
            }
        };

        let file_bytes = fs::metadata(&dst_path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        self.tick += 1;
        let now_unix = unix_timestamp_secs();
        let token_count = tokens.len();

        let new_entry = DiskEntry {
            tokens_hash: fnv1a_tokens(&tokens),
            is_shallow: false,
            tokens,
            path: dst_path.clone(),
            filename: dst_fname.clone(),
            file_bytes,
            last_used_tick: self.tick,
            generation,
            payload_len,
            payload_checksum,
            last_used_unix: now_unix,
        };
        if let Some(pos) = self
            .disk_entries
            .iter()
            .position(|e| e.filename == dst_fname)
        {
            self.disk_entries[pos] = new_entry;
        } else {
            self.disk_entries.push(new_entry);
        }
        if self.session_dir.is_some() {
            let _ = self.flush_session_index();
        }

        Ok(SessionForkResult {
            src_id: src_stem,
            dst_id: dst_stem,
            dst_path,
            cow_cloned,
            file_bytes,
            token_count,
        })
    }

    fn check_ssd_endurance_guards(&mut self, dir: &Path, est_bytes: u64, now_unix: u64) -> bool {
        let avail = self
            .free_disk_bytes_override
            .or_else(|| available_disk_bytes(dir).ok())
            .unwrap_or(u64::MAX);
        if !has_sufficient_free_space(avail, self.min_free_disk_bytes) {
            self.ssd_spills_paused_endurance += 1;
            return false;
        }
        if !self.ssd_write_budget.can_write_at(est_bytes, now_unix) {
            self.ssd_spills_paused_endurance += 1;
            return false;
        }
        true
    }

    #[inline]
    fn is_prefix_pressure_guard_enabled(&self) -> bool {
        self.prefix_pressure_guard_override
            .unwrap_or_else(prefix_pressure_guard_enabled)
    }

    #[inline]
    fn is_protect_recent_turns_enabled(&self) -> bool {
        self.protect_recent_turns_override
            .unwrap_or_else(protect_recent_turns_enabled)
    }

    /// Mark an existing RAM checkpoint slot as a completed multi-turn conversation so LRU
    /// eviction under `PEWTER_PROTECT_RECENT_TURNS` prefers evicting shorter unmarked entries first.
    pub fn mark_completed_turn(&mut self, tokens: &[u32]) -> bool {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.tokens.as_slice() == tokens) {
            slot.completed_turn = true;
            self.tick += 1;
            slot.last_used_tick = self.tick;
            true
        } else {
            false
        }
    }

    /// Returns `true` if `tokens` is currently resident in RAM and marked as a completed turn.
    pub fn is_completed_turn(&self, tokens: &[u32]) -> bool {
        self.slots
            .iter()
            .any(|s| s.tokens.as_slice() == tokens && s.completed_turn)
    }

    /// Number of in-RAM slots currently marked as completed multi-turn conversations.
    pub fn completed_turn_count(&self) -> usize {
        self.slots.iter().filter(|s| s.completed_turn).count()
    }

    #[inline]
    fn slot_is_live_frontier(&self, slot: &PrefixCheckpoint) -> bool {
        self.live_frontier_hash == Some(slot.tokens_hash)
            && slot.tokens.len() == self.live_frontier_len
    }

    /// Mark `tokens` as the active live frontier session preserved during pressure-driven
    /// idle-tail cache trims (`gufo-org/gufo` PR #2756 & #2757).
    pub fn mark_live_frontier(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            self.clear_live_frontier();
            return;
        }
        let h = fnv1a_tokens(tokens);
        self.live_frontier_hash = Some(h);
        self.live_frontier_len = tokens.len();
        self.tick += 1;
        if let Some(slot) = self.slots.iter_mut().find(|s| {
            s.tokens.len() == tokens.len() && s.tokens_hash == h && s.tokens.as_slice() == tokens
        }) {
            slot.last_used_tick = self.tick;
        }
    }

    /// Clear the active live frontier marker.
    pub fn clear_live_frontier(&mut self) {
        self.live_frontier_hash = None;
        self.live_frontier_len = 0;
    }

    /// Returns `true` if `tokens` matches the currently tracked active live frontier session.
    pub fn is_live_frontier(&self, tokens: &[u32]) -> bool {
        !tokens.is_empty()
            && self.live_frontier_len == tokens.len()
            && self.live_frontier_hash == Some(fnv1a_tokens(tokens))
    }

    /// Configured post-release refill pause duration in seconds (`PEWTER_REFILL_PAUSE_SECS`, default `5` s).
    pub fn refill_pause_secs(&self) -> u64 {
        self.refill_pause_secs_override
            .unwrap_or_else(refill_pause_secs_from_env)
    }

    /// Override `PEWTER_REFILL_PAUSE_SECS` for this bank instance (`0` disables pause).
    pub fn set_refill_pause_secs(&mut self, secs: u64) {
        self.refill_pause_secs_override = Some(secs);
    }

    /// Returns `true` while background cache refills are paused after a pressure-driven trim.
    pub fn is_refill_paused(&self) -> bool {
        self.is_refill_paused_at(Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::is_refill_paused`].
    pub fn is_refill_paused_at(&self, now: Instant) -> bool {
        self.refill_paused_until.is_some_and(|until| now < until)
    }

    /// Start (or extend) the post-release refill pause window (`PEWTER_REFILL_PAUSE_SECS`).
    pub fn trigger_refill_pause(&mut self) {
        self.trigger_refill_pause_at(Instant::now());
    }

    /// Deterministic clock-injected variant of [`Self::trigger_refill_pause`].
    pub fn trigger_refill_pause_at(&mut self, now: Instant) {
        let secs = self.refill_pause_secs();
        if secs > 0 {
            let until = now + Duration::from_secs(secs);
            self.refill_paused_until = Some(match self.refill_paused_until {
                Some(prev) if prev > until => prev,
                _ => until,
            });
        }
    }

    /// Clear any active post-release refill pause window.
    pub fn clear_refill_pause(&mut self) {
        self.refill_paused_until = None;
    }

    /// Check whether background refills/warmups are allowed at `now`; if currently paused,
    /// increments `refill_pause_skips` and returns `false`.
    pub fn allow_background_refill_at(&mut self, now: Instant) -> bool {
        if self.is_refill_paused_at(now) {
            self.refill_pause_skips += 1;
            false
        } else {
            true
        }
    }

    /// Check whether background refills/warmups are currently allowed.
    pub fn allow_background_refill(&mut self) -> bool {
        self.allow_background_refill_at(Instant::now())
    }

    pub fn idle_tail_trims(&self) -> u64 {
        self.idle_tail_trims
    }

    pub fn refill_pause_skips(&self) -> u64 {
        self.refill_pause_skips
    }

    pub fn mid_spec_block_preservations(&self) -> u64 {
        self.mid_spec_block_preservations
    }

    /// Number of times bounded side-request isolation prevented a short side-request from
    /// evicting a long agent session.
    pub fn side_request_eviction_blocks(&self) -> u64 {
        self.side_request_eviction_blocks
    }

    /// Number of corrupt/stale cold disk restores rejected by [`preflight_disk_checkpoint_header`]
    /// before touching or evicting any warm RAM slot.
    pub fn preflight_disk_rejections(&self) -> u64 {
        self.preflight_disk_rejections
    }

    /// Number of in-RAM slots currently marked `is_side_request == true`.
    pub fn side_request_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_side_request).count()
    }

    /// Returns `true` if `tokens` is currently resident in RAM and tagged `is_side_request == true`.
    pub fn is_side_request_slot(&self, tokens: &[u32]) -> bool {
        let h = fnv1a_tokens(tokens);
        self.slots.iter().any(|s| {
            s.tokens.len() == tokens.len()
                && s.tokens_hash == h
                && s.tokens.as_slice() == tokens
                && s.is_side_request
        })
    }

    /// Number of pressure-surrendered idle tail segments currently tracked for rebound recommit.
    pub fn surrendered_tail_len(&self) -> usize {
        self.surrendered_tail.len()
    }

    /// Total surrendered bytes tracked in the idle tail queue.
    pub fn surrendered_tail_bytes(&self) -> usize {
        self.surrendered_tail.iter().map(|s| s.byte_size).sum()
    }

    /// Cumulative number of surrendered idle tail segments recommitted on memory rebound.
    pub fn total_surrendered_recommits(&self) -> u64 {
        self.total_surrendered_recommits
    }

    fn record_surrendered_segment(&mut self, removed: &PrefixCheckpoint) {
        let parked_path = self
            .disk_entries
            .iter()
            .find(|e| e.tokens_hash == removed.tokens_hash && e.tokens.len() == removed.tokens.len())
            .map(|e| e.path.clone());
        self.surrendered_tail.push(SurrenderedTailSegment {
            tokens_hash: removed.tokens_hash,
            token_count: removed.tokens.len(),
            byte_size: removed.byte_size,
            parked_path,
            last_used_tick: removed.last_used_tick,
            is_shallow: removed.is_shallow,
        });
        let cap = self.max_slots.max(1).saturating_mul(4);
        if self.surrendered_tail.len() > cap {
            let drain_n = self.surrendered_tail.len() - cap;
            self.surrendered_tail.drain(..drain_n);
        }
    }

    /// Contiguously recommit up to `max_segments` previously pressure-surrendered idle tail
    /// segments when macOS memory demand rebounds (`gufo` `5233917`).
    pub fn recommit_surrendered_tail(
        &mut self,
        max_segments: usize,
        pressure_level: u32,
    ) -> RecommitReport {
        self.recommit_surrendered_tail_at(max_segments, pressure_level, Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::recommit_surrendered_tail`].
    pub fn recommit_surrendered_tail_at(
        &mut self,
        max_segments: usize,
        pressure_level: u32,
        now: Instant,
    ) -> RecommitReport {
        if pressure_level > 0
            || max_segments == 0
            || self.surrendered_tail.is_empty()
            || self.is_refill_paused_at(now)
        {
            return RecommitReport {
                recommitted_segments: 0,
                recommitted_bytes: 0,
                skipped_corrupt: 0,
                remaining_surrendered: self.surrendered_tail.len(),
            };
        }
        let avail_slots = self.max_slots.saturating_sub(self.slots.len());
        let budget = max_segments.min(avail_slots);
        if budget == 0 {
            return RecommitReport {
                recommitted_segments: 0,
                recommitted_bytes: 0,
                skipped_corrupt: 0,
                remaining_surrendered: self.surrendered_tail.len(),
            };
        }

        let expected_fp = if self.session_dir.is_some() && !self.model_fingerprint.is_empty() {
            Some(self.model_fingerprint.as_str())
        } else {
            None
        };

        let mut recommitted_segments = 0usize;
        let mut recommitted_bytes = 0usize;
        let mut skipped_corrupt = 0usize;

        // Recommit contiguously from the tail (LIFO: most-recently surrendered segments first).
        while recommitted_segments < budget {
            let Some(seg) = self.surrendered_tail.pop() else {
                break;
            };
            if let Some(ref p) = seg.parked_path {
                if preflight_disk_checkpoint_header(p, expected_fp).is_err() {
                    skipped_corrupt += 1;
                    self.preflight_disk_rejections += 1;
                    continue;
                }
            }
            recommitted_segments += 1;
            recommitted_bytes += seg.byte_size;
            self.total_surrendered_recommits += 1;
        }

        RecommitReport {
            recommitted_segments,
            recommitted_bytes,
            skipped_corrupt,
            remaining_surrendered: self.surrendered_tail.len(),
        }
    }

    /// Select the preferred unpinned eviction victim.
    ///
    /// Priority order (highest protection first):
    /// 1. Live frontier slot is preserved whenever any non-frontier unpinned candidate exists.
    /// 2. Short side-request slots (`is_side_request == true`) are evicted FIRST before any
    ///    long agent session (`Strata` `64b74b5`).
    /// 3. Under `PEWTER_PROTECT_RECENT_TURNS`, shorter unmarked non-shared leaf slots are
    ///    evicted before longer completed turns.
    /// 4. Even in the pure-LRU fallback path, unexpired shared shallow prefixes
    ///    (`is_shallow && hits > 0`) are protected ahead of single-session leaf entries
    ///    (`TensorFold` `a4d11a6c`).
    ///
    /// Returns `(slot_index, protected_older_completed_turn)`.
    fn select_unpinned_eviction_victim(&self) -> Option<(usize, bool)> {
        let has_non_frontier_unpinned = self
            .slots
            .iter()
            .any(|s| !s.pinned && !self.slot_is_live_frontier(s));

        // 1. Prefer evicting bounded side-request slots ahead of any agent session.
        if let Some((side_idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                !s.pinned
                    && s.is_side_request
                    && (!has_non_frontier_unpinned || !self.slot_is_live_frontier(s))
            })
            .min_by_key(|(_, s)| s.last_used_tick)
        {
            return Some((side_idx, false));
        }

        let pure_lru = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                !s.pinned && (!has_non_frontier_unpinned || !self.slot_is_live_frontier(s))
            })
            .min_by_key(|(_, s)| s.last_used_tick);
        let (lru_idx, lru_slot) = pure_lru?;

        if self.is_protect_recent_turns_enabled() {
            let max_completed_len = self
                .slots
                .iter()
                .filter(|s| !s.pinned && s.completed_turn)
                .map(|s| s.tokens.len())
                .max()
                .unwrap_or(0);
            if max_completed_len > 0 {
                if let Some((short_idx, short_slot)) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        !s.pinned
                            && !self.slot_is_live_frontier(s)
                            && !s.completed_turn
                            && !(s.is_shallow && s.hits > 0)
                            && s.tokens.len() < max_completed_len
                    })
                    .min_by_key(|(_, s)| (s.last_used_tick, s.tokens.len()))
                {
                    let protected = short_idx != lru_idx
                        && lru_slot.completed_turn
                        && short_slot.last_used_tick > lru_slot.last_used_tick;
                    return Some((short_idx, protected));
                }
            }
        }

        // Pure-LRU fallback shared-prefix guard: protect unexpired shared shallow prefixes
        // (`s.is_shallow && s.hits > 0`) ahead of single-session leaf entries.
        if lru_slot.is_shallow && lru_slot.hits > 0 {
            if let Some((leaf_idx, _)) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    !s.pinned
                        && (!has_non_frontier_unpinned || !self.slot_is_live_frontier(s))
                        && !(s.is_shallow && s.hits > 0)
                })
                .min_by_key(|(_, s)| s.last_used_tick)
            {
                return Some((leaf_idx, false));
            }
        }
        Some((lru_idx, false))
    }

    /// Select the oldest idle non-frontier slot (preferring unpinned before pinned non-frontier).
    fn select_idle_tail_victim(&self) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !self.slot_is_live_frontier(s))
            .min_by_key(|(_, s)| (s.pinned, s.last_used_tick, s.tokens.len()))
            .map(|(i, _)| i)
    }

    /// Proactively trim in-RAM Session Bank checkpoints when macOS signals memory pressure
    /// (`Warn` -> trim idle non-frontier tail and keep at most 1 live frontier / hottest slot;
    /// `Critical` -> trim idle non-frontier slots first, then drain all RAM slots), parking
    /// eligible evicted entries to NVMe first, returning freed heap pages to the OS via
    /// `malloc_zone_pressure_relief`, and starting the post-release refill pause cooldown
    /// (`PEWTER_REFILL_PAUSE_SECS`, default `5` s).
    /// Returns `(evicted_slots, freed_bytes)`.
    pub fn trim_for_memory_pressure(&mut self, critical: bool) -> (usize, usize) {
        self.trim_idle_tail_for_pressure_at(critical, Instant::now())
    }

    /// Pressure-driven idle-tail trim + post-release refill pause & live-frontier preservation
    /// (`gufo-org/gufo` PR #2756 & #2757).
    pub fn trim_idle_tail_for_pressure(&mut self, critical: bool) -> (usize, usize) {
        self.trim_idle_tail_for_pressure_at(critical, Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::trim_idle_tail_for_pressure`].
    pub fn trim_idle_tail_for_pressure_at(
        &mut self,
        critical: bool,
        now: Instant,
    ) -> (usize, usize) {
        let target_len = if critical { 0 } else { 1 };
        let has_live_frontier = self.slots.iter().any(|s| self.slot_is_live_frontier(s));
        let mut evicted = 0usize;
        let mut freed_bytes = 0usize;

        while self.slots.len() > target_len {
            let (victim_idx, protected) = if critical {
                // Evict idle non-frontier slots FIRST before ever touching the live frontier.
                if let Some(idle_idx) = self.select_idle_tail_victim() {
                    (idle_idx, false)
                } else if let Some(i) = self
                    .slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.last_used_tick)
                    .map(|(i, _)| i)
                {
                    (i, false)
                } else {
                    break;
                }
            } else if has_live_frontier {
                // Preserve live frontier unconditionally under non-critical pressure; evict idle tail.
                match self.select_idle_tail_victim() {
                    Some(idle_idx) => (idle_idx, false),
                    None => break,
                }
            } else {
                match self.select_unpinned_eviction_victim() {
                    Some(pair) => pair,
                    None => break,
                }
            };

            if protected {
                self.protected_turn_eviction_saves += 1;
            }
            let removed = self.slots.remove(victim_idx);
            if self.session_dir.is_some() || removed.pinned || removed.hits >= 1 {
                self.park_to_disk(&removed);
            } else if self.disk_dir.is_some() && self.max_disk_bytes > 0 {
                self.ssd_spills_skipped_cold += 1;
            }
            self.record_surrendered_segment(&removed);
            freed_bytes += removed.byte_size;
            evicted += 1;
        }
        if evicted > 0 {
            self.idle_tail_trims += evicted as u64;
            self.trigger_refill_pause_at(now);
            let _ = crate::sysmon::release_free_host_memory();
        }
        (evicted, freed_bytes)
    }

    /// Evict ALL idle non-frontier RAM checkpoints while preserving the active live frontier
    /// session intact, then activate the post-release refill pause cooldown window.
    /// Returns `(evicted_slots, freed_bytes)`.
    pub fn trim_idle_tail_preserving_frontier(&mut self, now: Instant) -> (usize, usize) {
        let mut evicted = 0usize;
        let mut freed_bytes = 0usize;
        while let Some(victim_idx) = self.select_idle_tail_victim() {
            let removed = self.slots.remove(victim_idx);
            if self.session_dir.is_some() || removed.pinned || removed.hits >= 1 {
                self.park_to_disk(&removed);
            } else if self.disk_dir.is_some() && self.max_disk_bytes > 0 {
                self.ssd_spills_skipped_cold += 1;
            }
            self.record_surrendered_segment(&removed);
            freed_bytes += removed.byte_size;
            evicted += 1;
        }
        if evicted > 0 {
            self.idle_tail_trims += evicted as u64;
            self.trigger_refill_pause_at(now);
            let _ = crate::sysmon::release_free_host_memory();
        }
        (evicted, freed_bytes)
    }

    fn enforce_disk_budget(&mut self) -> bool {
        let mut evicted = false;
        let mut total: usize = self.disk_entries.iter().map(|e| e.file_bytes).sum();
        while total > self.max_disk_bytes && self.disk_entries.len() > 1 {
            if let Some((idx, _)) = self
                .disk_entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_tick)
            {
                let removed = self.disk_entries.swap_remove(idx);
                total = total.saturating_sub(removed.file_bytes);
                let _ = fs::remove_file(&removed.path);
                evicted = true;
            } else {
                break;
            }
        }
        evicted
    }

    fn park_to_disk(&mut self, cp: &PrefixCheckpoint) {
        if self.max_disk_bytes == 0 {
            return;
        }
        if self
            .disk_entries
            .iter()
            .any(|e| e.tokens.as_slice() == cp.tokens.as_slice())
        {
            return;
        }

        let now_unix = unix_timestamp_secs();
        let est_bytes = cp.byte_size as u64;

        if let Some(sdir) = self.session_dir.clone() {
            // Fail-closed: never persist ephemeral-key encrypted files into persistent session_dir.
            if self.aead_key.is_some() {
                return;
            }
            if !self.check_ssd_endurance_guards(&sdir, est_bytes, now_unix) {
                return;
            }
            let generation = self.next_generation;
            self.next_generation = self.next_generation.saturating_add(1);
            let fname = format!(
                "{:016x}_{:016x}_{}.pupcp",
                self.model_fingerprint_hash,
                fnv1a_tokens(&cp.tokens),
                cp.tokens.len()
            );
            let path = sdir.join(&fname);
            if let Ok((file_bytes, payload_len, payload_checksum)) =
                save_persistent_checkpoint_file(&path, cp, generation, self.model_fingerprint_hash)
            {
                self.ssd_write_budget
                    .record_write_at(file_bytes as u64, now_unix);
                self.tick += 1;
                self.disk_entries.push(DiskEntry {
                    tokens: cp.tokens.clone(),
                    tokens_hash: cp.tokens_hash,
                    is_shallow: cp.is_shallow,
                    path,
                    filename: fname,
                    file_bytes,
                    last_used_tick: self.tick,
                    generation,
                    payload_len,
                    payload_checksum,
                    last_used_unix: now_unix,
                });
                self.enforce_disk_budget();
                let _ = self.flush_session_index();
            }
            return;
        }

        let Some(dir) = self.disk_dir.clone() else {
            return;
        };
        if !self.check_ssd_endurance_guards(&dir, est_bytes, now_unix) {
            return;
        }
        let fname = format!("{:016x}_{}.pupcp", fnv1a_tokens(&cp.tokens), cp.tokens.len());
        let path = dir.join(&fname);
        let nonce_opt = self.aead_key.as_ref().map(|_| {
            let ctr = self.aead_nonce_counter;
            self.aead_nonce_counter = self.aead_nonce_counter.wrapping_add(1);
            let mut nonce = [0u8; 12];
            nonce[..4].copy_from_slice(&self.aead_nonce_salt);
            nonce[4..].copy_from_slice(&ctr.to_le_bytes());
            nonce
        });
        let aead_ref = match (self.aead_key.as_ref(), nonce_opt.as_ref()) {
            (Some(k), Some(n)) => Some((k, n)),
            _ => None,
        };
        if let Ok(file_bytes) = save_checkpoint_file(&path, cp, aead_ref) {
            self.ssd_write_budget
                .record_write_at(file_bytes as u64, now_unix);
            self.tick += 1;
            self.disk_entries.push(DiskEntry {
                tokens: cp.tokens.clone(),
                tokens_hash: cp.tokens_hash,
                is_shallow: cp.is_shallow,
                path,
                filename: fname,
                file_bytes,
                last_used_tick: self.tick,
                generation: 0,
                payload_len: 0,
                payload_checksum: 0,
                last_used_unix: 0,
            });
            self.enforce_disk_budget();
        }
    }

    /// Find the longest matching prefix across BOTH in-RAM slots and NVMe-parked `.pupcp` files,
    /// restoring it bit-exactly into `state` (+ optional DFlash2 ring/shortlist).
    /// Returns `Some((restored_tokens, from_disk))` on hit.
    pub fn restore_longest_prefix(
        &mut self,
        prompt_ids: &[u32],
        state: &mut ModelState,
        mut df_ring: Option<&mut DFlashRingState>,
        mut df_shortlist: Option<&mut DFlashShortlist>,
    ) -> Option<(Vec<u32>, bool)> {
        if self.max_slots == 0 || prompt_ids.is_empty() {
            return None;
        }

        let ram_best = self.find_longest_prefix(prompt_ids).map(|i| (i, self.slots[i].tokens.len()));
        let mut disk_best: Option<(usize, usize)> = None;
        for (idx, ent) in self.disk_entries.iter().enumerate() {
            let n = ent.tokens.len();
            if n > 0 && n < prompt_ids.len() && prompt_ids.starts_with(&ent.tokens) {
                if disk_best.is_none_or(|(_, bl)| n > bl) {
                    disk_best = Some((idx, n));
                }
            }
        }

        match (ram_best, disk_best) {
            (Some((ri, rlen)), Some((_, dlen))) if rlen >= dlen => {
                Some((self.restore(ri, state, df_ring, df_shortlist), false))
            }
            (Some((ri, _)), None) => Some((self.restore(ri, state, df_ring, df_shortlist), false)),
            (_, Some((di, _))) => {
                let path = self.disk_entries[di].path.clone();
                let expected_fp_str = if self.session_dir.is_some() && !self.model_fingerprint.is_empty() {
                    Some(self.model_fingerprint.as_str())
                } else {
                    None
                };
                // Header-only preflight BEFORE touching state or evicting any warm RAM slot:
                // corrupt/truncated/stale-fingerprint disk files fail fast and preserve warm RAM!
                if preflight_disk_checkpoint_header(&path, expected_fp_str).is_err() {
                    self.preflight_disk_rejections += 1;
                    if self.session_dir.is_some() {
                        let _ = quarantine_corrupt_file(&path);
                        self.disk_entries.swap_remove(di);
                        let _ = self.flush_session_index();
                    }
                    if let Some((ri, _)) = ram_best {
                        return Some((self.restore(ri, state, df_ring, df_shortlist), false));
                    }
                    return None;
                }
                self.tick += 1;
                let tick = self.tick;
                let expected_fp = self
                    .session_dir
                    .as_ref()
                    .map(|_| self.model_fingerprint_hash);
                // Stream directly from NVMe into target Metal buffers without double-allocating
                // the entire ~43 MB checkpoint payload on CPU heap (or AEAD-decrypt PUPCP003).
                if let Ok(toks) = restore_disk_streamed_checked(
                    &path,
                    state,
                    df_ring.as_deref_mut(),
                    df_shortlist.as_deref_mut(),
                    self.aead_key.as_ref(),
                    expected_fp,
                ) {
                    self.disk_entries[di].last_used_tick = tick;
                    if self.session_dir.is_some() {
                        self.disk_entries[di].last_used_unix = unix_timestamp_secs();
                    }
                    if self.disk_entries[di].is_shallow {
                        self.shallow_hits += 1;
                    }
                    self.total_restores += 1;
                    self.disk_restores += 1;
                    self.total_saved_tokens += toks.len() as u64;
                    Some((toks, true))
                } else {
                    // Fail-closed: if a persisted file became corrupt after startup, quarantine it
                    // and evict its index entry so future requests cleanly re-prefill.
                    if self.session_dir.is_some() {
                        let _ = quarantine_corrupt_file(&path);
                        self.disk_entries.swap_remove(di);
                        let _ = self.flush_session_index();
                    }
                    if let Some((ri, _)) = ram_best {
                        return Some((self.restore(ri, state, df_ring, df_shortlist), false));
                    }
                    None
                }
            }
            (None, None) => None,
        }
    }

    /// Preflight a disk checkpoint file header before promoting it into RAM (which would
    /// otherwise evict a warm RAM slot). Corrupt or stale-fingerprint files fail cleanly without
    /// evicting any warm RAM entry (`TensorFold` `39c23e5a`).
    pub fn restore_disk_and_promote_to_ram(
        &mut self,
        path: &Path,
        state: &mut ModelState,
        mut df_ring: Option<&mut DFlashRingState>,
        mut df_shortlist: Option<&mut DFlashShortlist>,
    ) -> std::io::Result<Vec<u32>> {
        let expected_fp_str = if self.session_dir.is_some() && !self.model_fingerprint.is_empty() {
            Some(self.model_fingerprint.as_str())
        } else {
            None
        };
        if let Err(e) = preflight_disk_checkpoint_header(path, expected_fp_str) {
            self.preflight_disk_rejections += 1;
            return Err(e);
        }
        let expected_fp = self
            .session_dir
            .as_ref()
            .map(|_| self.model_fingerprint_hash);
        let toks = restore_disk_streamed_checked(
            path,
            state,
            df_ring.as_deref_mut(),
            df_shortlist.as_deref_mut(),
            self.aead_key.as_ref(),
            expected_fp,
        )?;
        self.capture_and_store_with_pressure_level(
            &toks,
            false,
            false,
            state,
            df_ring.as_deref(),
            df_shortlist.as_deref(),
            0,
        );
        Ok(toks)
    }

    fn insert_ram_slot(&mut self, cp: PrefixCheckpoint) -> bool {
        if self.slots.len() >= self.max_slots {
            // Bounded side-request isolation (`Strata` `64b74b5`): a short autocomplete/title/summary
            // side-request may replace another side-request slot, but MUST NEVER evict a long agent session!
            if cp.is_side_request {
                if let Some((side_idx, _)) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.pinned && s.is_side_request && !self.slot_is_live_frontier(s))
                    .min_by_key(|(_, s)| s.last_used_tick)
                {
                    let _ = self.slots.swap_remove(side_idx);
                    self.slots.push(cp);
                    return true;
                }
                self.side_request_eviction_blocks += 1;
                return false;
            }
            let evict_choice = self.select_unpinned_eviction_victim().or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.last_used_tick)
                    .map(|(i, _)| (i, false))
            });
            if let Some((i, protected)) = evict_choice {
                if protected {
                    self.protected_turn_eviction_saves += 1;
                }
                let evicted = self.slots.swap_remove(i);
                // RAM-first selective persistence: only spill evicted slots to SSD when
                // reused (`hits >= 1`), pinned, or explicitly persisted via `--session-dir`.
                if !evicted.is_side_request
                    && (self.session_dir.is_some() || evicted.pinned || evicted.hits >= 1)
                {
                    self.park_to_disk(&evicted);
                } else if self.disk_dir.is_some() && self.max_disk_bytes > 0 {
                    self.ssd_spills_skipped_cold += 1;
                }
            }
        }
        self.slots.push(cp);
        true
    }

    /// Find the in-RAM checkpoint with the longest strict prefix matching `prompt_ids`.
    pub fn find_longest_prefix(&self, prompt_ids: &[u32]) -> Option<usize> {
        if self.max_slots == 0 || prompt_ids.is_empty() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, cp) in self.slots.iter().enumerate() {
            let n = cp.tokens.len();
            if n > 0 && n < prompt_ids.len() && prompt_ids.starts_with(&cp.tokens) {
                if best.is_none_or(|(_, best_len)| n > best_len) {
                    best = Some((idx, n));
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Restore checkpoint `idx` bit-exactly into `state` (+ optional DFlash2 ring/shortlist).
    /// Returns the restored token prefix.
    pub fn restore(
        &mut self,
        idx: usize,
        state: &mut ModelState,
        df_ring: Option<&mut DFlashRingState>,
        df_shortlist: Option<&mut DFlashShortlist>,
    ) -> Vec<u32> {
        self.tick += 1;
        let cp = &mut self.slots[idx];
        cp.last_used_tick = self.tick;
        cp.hits += 1;
        let was_shallow = cp.is_shallow;
        cp.model.restore(state);
        if let (Some(snap_df), Some(ring), Some(sl)) = (cp.dflash.as_ref(), df_ring, df_shortlist) {
            snap_df.restore(ring, sl);
        }
        let toks = cp.tokens.clone();
        self.total_restores += 1;
        if was_shallow {
            self.shallow_hits += 1;
        }
        self.total_saved_tokens += toks.len() as u64;
        toks
    }

    /// Capture and store the current inference state under `tokens`.
    /// Pinned system checkpoints are also persisted to disk when SSD parking is enabled so
    /// even cold server restarts start warm!
    ///
    /// Respects `PEWTER_PREFIX_PRESSURE_GUARD` (enabled by default): skips optional copies
    /// under macOS `Warn` or `Critical` memory pressure so checkpointing never tips the Mac
    /// into swap/OOM.
    pub fn capture_and_store(
        &mut self,
        tokens: &[u32],
        pinned: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
    ) {
        let _ = self.capture_and_store_turn(tokens, pinned, false, state, df_ring, df_shortlist);
    }

    /// Capture and store the current inference state under `tokens`, optionally marking the
    /// slot as a completed multi-turn conversation (`completed_turn = true`) protected under
    /// `PEWTER_PROTECT_RECENT_TURNS`.
    ///
    /// Returns `true` if stored or refreshed, `false` if disabled, empty, or skipped under
    /// macOS `Warn`/`Critical` memory pressure (`PEWTER_PREFIX_PRESSURE_GUARD`).
    pub fn capture_and_store_turn(
        &mut self,
        tokens: &[u32],
        pinned: bool,
        completed_turn: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
    ) -> bool {
        let pressure_level = crate::sysmon::macos_memory_pressure_level();
        self.capture_and_store_with_pressure_level(
            tokens,
            pinned,
            completed_turn,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    /// Capture and store a lightweight **shallow** prefix checkpoint (e.g. at token `2048`
    /// covering the shared system prompt + tool schema) marked `is_shallow = true`.
    ///
    /// Shallow checkpoints are unpinned so LRU eviction and memory-pressure trimming treat
    /// them fairly alongside deep checkpoints while respecting RAM/disk budgets.
    /// Returns `true` if a new shallow checkpoint was captured (or refreshed), `false` if skipped.
    pub fn capture_shallow_checkpoint(
        &mut self,
        prefix_tokens: &[u32],
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
    ) -> bool {
        let pressure_level = crate::sysmon::macos_memory_pressure_level();
        self.capture_shallow_checkpoint_with_pressure_level(
            prefix_tokens,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    /// Deterministic testable entry point for shallow prefix checkpoint capture.
    pub fn capture_shallow_checkpoint_with_pressure_level(
        &mut self,
        prefix_tokens: &[u32],
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
        pressure_level: u32,
    ) -> bool {
        if self.max_slots == 0 || prefix_tokens.is_empty() {
            return false;
        }
        if !self.allow_background_refill() {
            return false;
        }
        if self.has_prefix_hash(prefix_tokens) {
            // Touch existing RAM slot if present without reallocating.
            let h = fnv1a_tokens(prefix_tokens);
            self.tick += 1;
            if let Some(existing) = self.slots.iter_mut().find(|s| {
                s.tokens.len() == prefix_tokens.len()
                    && s.tokens_hash == h
                    && s.tokens.as_slice() == prefix_tokens
            }) {
                existing.last_used_tick = self.tick;
            }
            return false;
        }
        self.capture_and_store_internal(
            prefix_tokens,
            false,
            false,
            true,
            false,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    /// Capture and store a bounded auxiliary/side-request checkpoint (autocomplete/title/summary)
    /// tagged `is_side_request = true` so it can never evict long agent sessions (`Strata` `64b74b5`).
    pub fn capture_side_request(
        &mut self,
        tokens: &[u32],
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
    ) -> bool {
        let pressure_level = crate::sysmon::macos_memory_pressure_level();
        self.capture_side_request_with_pressure_level(
            tokens,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    /// Deterministic testable entry point for bounded side-request checkpoint capture.
    pub fn capture_side_request_with_pressure_level(
        &mut self,
        tokens: &[u32],
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
        pressure_level: u32,
    ) -> bool {
        self.capture_and_store_internal(
            tokens,
            false,
            false,
            false,
            true,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    /// Deterministic testable entry point for pressure-gated, turn-aware checkpoint capture.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_and_store_with_pressure_level(
        &mut self,
        tokens: &[u32],
        pinned: bool,
        completed_turn: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
        pressure_level: u32,
    ) -> bool {
        self.capture_and_store_internal(
            tokens,
            pinned,
            completed_turn,
            false,
            false,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_and_store_internal(
        &mut self,
        tokens: &[u32],
        pinned: bool,
        completed_turn: bool,
        is_shallow: bool,
        is_side_request: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
        pressure_level: u32,
    ) -> bool {
        if self.max_slots == 0 || tokens.is_empty() {
            return false;
        }
        let tokens_hash = fnv1a_tokens(tokens);
        self.tick += 1;
        if let Some(existing) = self.slots.iter_mut().find(|s| {
            s.tokens.len() == tokens.len()
                && s.tokens_hash == tokens_hash
                && s.tokens.as_slice() == tokens
        }) {
            existing.last_used_tick = self.tick;
            if pinned {
                existing.pinned = true;
            }
            if completed_turn {
                existing.completed_turn = true;
            }
            if !is_shallow {
                existing.is_shallow = false;
            }
            if !is_side_request {
                existing.is_side_request = false;
            }
            return true;
        }

        if should_skip_prefix_save_for_pressure(
            pressure_level,
            self.is_prefix_pressure_guard_enabled(),
        ) {
            self.pressure_skipped_saves += 1;
            eprintln!(
                "[pewter] Skipping optional prefix checkpoint save under {} macOS memory pressure (tokens={}, skipped={})",
                crate::sysmon::memory_pressure_label(pressure_level),
                tokens.len(),
                self.pressure_skipped_saves
            );
            return false;
        }

        // Fast-path isolation check: avoid capturing state if a side-request cannot enter a full bank.
        if is_side_request
            && self.slots.len() >= self.max_slots
            && !self
                .slots
                .iter()
                .any(|s| !s.pinned && s.is_side_request && !self.slot_is_live_frontier(s))
        {
            self.side_request_eviction_blocks += 1;
            return false;
        }

        let (model_snap, mut byte_size) = ModelStateSnap::capture(state);
        let dflash_snap = match (df_ring, df_shortlist) {
            (Some(ring), Some(sl)) => {
                let (ds, db) = DFlashSnap::capture(ring, sl);
                byte_size += db;
                Some(ds)
            }
            _ => None,
        };
        byte_size += tokens.len() * 4;

        let cp = PrefixCheckpoint {
            tokens: tokens.to_vec(),
            tokens_hash,
            pinned,
            completed_turn,
            is_shallow,
            is_side_request,
            last_used_tick: self.tick,
            hits: 0,
            byte_size,
            model: model_snap,
            dflash: dflash_snap,
        };
        if is_shallow {
            self.shallow_captures += 1;
        }
        if !is_side_request && (pinned || self.session_dir.is_some()) {
            self.park_to_disk(&cp);
        }
        self.insert_ram_slot(cp)
    }

    /// Commit and preserve the valid prefix up to a stop/tool-call sequence discovered mid-block
    /// during speculative verification (`antirez/ds4` `6cb09362`) without invalidating existing
    /// Session Bank entries.
    ///
    /// Callers must roll `state` back to `base_tokens.len() + valid_block_tokens` prior to calling.
    /// - When `valid_block_tokens == 0`, preserves and refreshes any existing `base_tokens` entry
    ///   (or captures `base_tokens` cleanly) without invalidating it.
    /// - When `valid_block_tokens > 0`, commits `[base_tokens, verified_block[..valid_block_tokens]]`
    ///   and updates the live frontier marker so subsequent turns hit the exact post-stop prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_mid_spec_block_prefix(
        &mut self,
        base_tokens: &[u32],
        verified_block_tokens: &[u32],
        valid_block_tokens: usize,
        pinned: bool,
        completed_turn: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
    ) -> bool {
        let pressure_level = crate::sysmon::macos_memory_pressure_level();
        self.commit_mid_spec_block_prefix_with_pressure_level(
            base_tokens,
            verified_block_tokens,
            valid_block_tokens,
            pinned,
            completed_turn,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        )
    }

    /// Deterministic testable variant of [`Self::commit_mid_spec_block_prefix`].
    #[allow(clippy::too_many_arguments)]
    pub fn commit_mid_spec_block_prefix_with_pressure_level(
        &mut self,
        base_tokens: &[u32],
        verified_block_tokens: &[u32],
        valid_block_tokens: usize,
        pinned: bool,
        completed_turn: bool,
        state: &ModelState,
        df_ring: Option<&DFlashRingState>,
        df_shortlist: Option<&DFlashShortlist>,
        pressure_level: u32,
    ) -> bool {
        let valid_n = valid_block_tokens.min(verified_block_tokens.len());
        let mut committed = Vec::with_capacity(base_tokens.len() + valid_n);
        committed.extend_from_slice(base_tokens);
        committed.extend_from_slice(&verified_block_tokens[..valid_n]);
        if committed.is_empty() {
            return false;
        }
        let stored = self.capture_and_store_with_pressure_level(
            &committed,
            pinned,
            completed_turn,
            state,
            df_ring,
            df_shortlist,
            pressure_level,
        );
        if stored {
            self.mark_live_frontier(&committed);
            self.mid_spec_block_preservations += 1;
        }
        stored
    }
}

/// Find the byte offset immediately after ALL leading `<|im_start|>system\n...<|im_end|>\n` blocks
/// in a rendered Qwen4 chat prompt (covering both the `Reasoning effort` + `<tools>` system block
/// and any subsequent user-supplied `role: "system"` block!).
pub fn find_system_block_byte_end(rendered_prompt: &str) -> Option<usize> {
    const SYS_OPEN: &str = "<|im_start|>system\n";
    const END_MARK: &str = "<|im_end|>\n";
    let mut pos = 0usize;
    while rendered_prompt[pos..].starts_with(SYS_OPEN) {
        let rel_end = rendered_prompt[pos..].find(END_MARK)?;
        pos += rel_end + END_MARK.len();
    }
    if pos > 0 { Some(pos) } else { None }
}

/// Returns `true` when partial prefill made enough forward progress to justify rescuing a
/// prefix checkpoint on client disconnect (`warpgrid` `59ca4b81`).
///
/// Requires:
/// - `completed_pos > cached_tokens` (strict forward progress beyond any restored prefix),
/// - `completed_pos < prompt_len` (strict prefix so a retry of the same prompt hits the
///   rescued checkpoint with at least one trailing token remaining for logits), and
/// - `completed_pos - cached_tokens >= min_progress` (enough new prefill work saved).
#[inline]
pub fn rescue_checkpoint_allowed(
    completed_pos: usize,
    cached_tokens: usize,
    prompt_len: usize,
    min_progress: usize,
) -> bool {
    completed_pos > cached_tokens
        && completed_pos < prompt_len
        && (completed_pos - cached_tokens) >= min_progress
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::MetalContext;

    #[test]
    fn find_system_block_detects_qwen4_header() {
        let p = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are helpful.\n<tools>...</tools><|im_end|>\n<|im_start|>user\nhi<|im_end|>\n";
        let end = find_system_block_byte_end(p).unwrap();
        assert_eq!(
            &p[..end],
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are helpful.\n<tools>...</tools><|im_end|>\n"
        );
        assert!(find_system_block_byte_end("<|im_start|>user\nhi").is_none());
    }

    #[test]
    fn bf16_rne_roundtrip_accuracy() {
        // Exact BF16-representable values (including zero, negative zero, exact fractions)
        for x in [0.0f32, 1.0, -1.0, 0.5, -0.5, 3.25, -3.25, 7.75, -7.75, -256.0] {
            let rt = bf16_to_f32(f32_to_bf16_rne(x));
            assert_eq!(rt, x, "expected exact BF16 roundtrip for {x}");
        }
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(-0.0f32)).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(bf16_to_f32(f32_to_bf16_rne(f32::INFINITY)), f32::INFINITY);
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(f32::NEG_INFINITY)),
            f32::NEG_INFINITY
        );
        assert!(bf16_to_f32(f32_to_bf16_rne(f32::NAN)).is_nan());

        // Round-to-nearest-even tie breaking
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80); // tie -> even
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82); // tie -> round up to even
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8001)), 0x3F81); // above tie -> round up
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_7FFF)), 0x3F80); // below tie -> round down

        // Subnormal values (exact BF16 subnormal, overflow to smallest normal, underflow to zero)
        let sub_exact = f32::from_bits(0x0040_0000);
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(sub_exact)).to_bits(),
            sub_exact.to_bits()
        );
        let neg_sub_exact = f32::from_bits(0x8040_0000);
        assert_eq!(
            bf16_to_f32(f32_to_bf16_rne(neg_sub_exact)).to_bits(),
            neg_sub_exact.to_bits()
        );
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x007F_FFFF)), 0x0080);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x0000_0001)), 0x0000);

        // Typical recurrent activation magnitudes (< 0.4% relative error, worst-case 2^-8 = 0.390625%)
        let typical = [
            1e-5f32,
            1e-3,
            0.012_345,
            0.123_456,
            0.987_654,
            3.141_592_7,
            42.195,
            1_234.567,
            -1e-5,
            -1e-3,
            -0.012_345,
            -0.333_333_3,
            -0.876_543,
            -2.718_281_8,
            -99.95,
            -8_192.25,
        ];
        for &x in &typical {
            let rt = bf16_to_f32(f32_to_bf16_rne(x));
            let rel_err = (rt - x).abs() / x.abs();
            assert!(
                rel_err < 0.004,
                "BF16 roundtrip relative error {rel_err} >= 0.4% for x={x} (rt={rt})"
            );
        }
    }

    #[test]
    fn checkpoint_bank_roundtrips_model_state_and_evicts_lru() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 12;
        state.ple.ngram_ctx = [42, 99];
        state.ple.conv_state.as_mut_slice::<u16>(8)[3] = 0x3C00;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[5] = 0x4200;
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(16);
            ssm[7] = 3.25;
            ssm[8] = -4.5;
            ssm[9] = 0.123_456;
        }
        state.qsa[0].offset = 12;
        state.qsa[0].n_pooled = 3;
        state.qsa[0].tail_len = 0;
        state.qsa[0].k_codes.as_mut_slice::<u8>(12 * 128)[100] = 0xAB;
        let stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(stride + 12 * 128)[stride + 100] = 0xCD;

        let mut bank = PrefixCheckpointBank::new(2);
        let sys_toks = vec![1, 2, 3, 4];
        bank.capture_and_store(&sys_toks, true, &state, None, None);
        assert_eq!(bank.len(), 1);
        let raw_fp32_ssm_bytes: usize = state.gdn.iter().map(|g| g.ssm_state.len()).sum();
        assert!(bank.total_bytes() > 0);
        // BF16 halves GDN ssm_state (3 layers * 1 MiB = 3 MiB vs 6 MiB FP32)
        assert!(
            bank.total_bytes() < raw_fp32_ssm_bytes,
            "expected BF16 checkpoint ({} B) < raw FP32 ssm_state ({} B)",
            bank.total_bytes(),
            raw_fp32_ssm_bytes
        );

        // Add two more non-pinned checkpoints -> pinned system checkpoint must survive!
        let sess_a = vec![1, 2, 3, 4, 10, 11];
        let sess_b = vec![1, 2, 3, 4, 20, 21];
        bank.capture_and_store(&sess_a, false, &state, None, None);
        bank.capture_and_store(&sess_b, false, &state, None, None);
        assert_eq!(bank.len(), 2);
        assert!(bank.has_exact(&sys_toks));
        assert!(bank.has_exact(&sess_b));
        assert!(!bank.has_exact(&sess_a));

        // Reset GPU state completely and restore from checkpoint!
        state.reset();
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(16)[7], 0.0);

        let query = vec![1, 2, 3, 4, 20, 21, 99];
        let idx = bank.find_longest_prefix(&query).unwrap();
        let restored_toks = bank.restore(idx, &mut state, None, None);
        assert_eq!(restored_toks, sess_b);
        assert_eq!(state.seq_pos, 12);
        assert_eq!(state.ple.ngram_ctx, [42, 99]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[3], 0x3C00);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[5], 0x4200);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(16);
        assert_eq!(ssm[7], 3.25);
        assert_eq!(ssm[8], -4.5);
        assert!((ssm[9] - 0.123_456).abs() / 0.123_456 < 0.004);
        assert_eq!(state.qsa[0].offset, 12);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(12 * 128)[100], 0xAB);
        assert_eq!(
            state.qsa[0].k_codes.as_slice::<u8>(stride + 12 * 128)[stride + 100],
            0xCD
        );
        assert_eq!(bank.total_restores(), 1);
    }

    #[test]
    fn disk_parking_persists_and_restores_across_bank_restarts() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 8;
        state.ple.ngram_ctx = [11, 22];
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(16);
            ssm[3] = 7.75;
            ssm[4] = -0.654_321;
        }
        state.qsa[0].offset = 8;
        state.qsa[0].n_pooled = 2;
        state.qsa[0].k_codes.as_mut_slice::<u8>(8 * 128)[17] = 0x5E;

        let dir = std::path::PathBuf::from("target/test_pupcp_parking");
        let _ = fs::remove_dir_all(&dir);

        // Bank #1 parks pinned system checkpoint to disk in compact PUPCP002 format
        let sys_toks = vec![100, 101, 102, 103, 104];
        {
            let mut bank1 = PrefixCheckpointBank::with_disk_parking(1, Some(dir.clone()), 128);
            bank1.capture_and_store(&sys_toks, true, &state, None, None);
            assert_eq!(bank1.disk_len(), 1);
            let mut magic = [0u8; 8];
            let mut f = fs::File::open(&bank1.disk_entries[0].path).unwrap();
            f.read_exact(&mut magic).unwrap();
            assert_eq!(&magic, DISK_MAGIC);
            assert!(
                bank1.disk_entries[0].file_bytes < 4 * 1024 * 1024,
                "expected compact BF16 .pupcp file (< 4 MiB for 3 GDN layers), got {} B",
                bank1.disk_entries[0].file_bytes
            );
        }

        // Simulate full server restart: zero GPU state and open Bank #2 on the same directory
        state.reset();
        assert_eq!(state.seq_pos, 0);
        let mut bank2 = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 128);
        assert_eq!(bank2.len(), 0);
        assert_eq!(bank2.disk_len(), 1);

        let query = vec![100, 101, 102, 103, 104, 200, 201];
        let (restored_toks, from_disk) = bank2
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("disk-parked checkpoint must restore across restarts");
        assert!(from_disk);
        assert_eq!(restored_toks, sys_toks);
        assert_eq!(state.seq_pos, 8);
        assert_eq!(state.ple.ngram_ctx, [11, 22]);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(16);
        assert_eq!(ssm[3], 7.75);
        assert!((ssm[4] + 0.654_321).abs() / 0.654_321 < 0.004);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(8 * 128)[17], 0x5E);
        assert_eq!(bank2.disk_restores(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_pupcp001_disk_file_loads_and_compresses_to_bf16() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 4;
        state.ple.ngram_ctx = [7, 8];
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[5] = 3.25;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[6] = -0.375;

        let dir = std::path::PathBuf::from("target/test_pupcp_v1_compat");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let toks = vec![10u32, 20, 30, 40];
        let path = dir.join("legacy_v1.pupcp");
        {
            let mut f = std::io::BufWriter::new(fs::File::create(&path).unwrap());
            f.write_all(DISK_MAGIC_V1).unwrap();
            write_u32(&mut f, toks.len() as u32).unwrap();
            for &t in &toks {
                write_u32(&mut f, t).unwrap();
            }
            write_u64(&mut f, state.seq_pos as u64).unwrap();
            write_u32(&mut f, state.gdn.len() as u32).unwrap();
            for g in &state.gdn {
                write_bytes(&mut f, g.conv_state.as_slice::<u8>(g.conv_state.len())).unwrap();
                write_bytes(&mut f, g.ssm_state.as_slice::<u8>(g.ssm_state.len())).unwrap();
            }
            write_u32(&mut f, state.qsa.len() as u32).unwrap();
            for _ in &state.qsa {
                write_u64(&mut f, 0).unwrap();
                write_u64(&mut f, 0).unwrap();
                write_u64(&mut f, 0).unwrap();
                for _ in 0..10 {
                    write_bytes(&mut f, &[]).unwrap();
                }
            }
            write_u64(&mut f, state.ple.ngram_ctx[0] as u64).unwrap();
            write_u64(&mut f, state.ple.ngram_ctx[1] as u64).unwrap();
            write_bytes(
                &mut f,
                state
                    .ple
                    .conv_state
                    .as_slice::<u8>(state.ple.conv_state.len()),
            )
            .unwrap();
            write_u32(&mut f, 0).unwrap(); // no DFlash
            f.flush().unwrap();
        }

        state.reset();
        let mut bank = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 128);
        assert_eq!(bank.disk_len(), 1);

        let query = vec![10, 20, 30, 40, 50];
        let (restored_toks, from_disk) = bank
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("legacy PUPCP001 checkpoint must restore seamlessly");
        assert!(from_disk);
        assert_eq!(restored_toks, toks);
        assert_eq!(state.seq_pos, 4);
        assert_eq!(state.ple.ngram_ctx, [7, 8]);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(16);
        assert_eq!(ssm[5], 3.25);
        assert_eq!(ssm[6], -0.375);
        // Loaded slot in RAM must now be BF16-compressed (< 4 MiB for 3 GDN layers)
        assert!(bank.total_bytes() < 4 * 1024 * 1024);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bf16_checkpoint_saves_31mb_on_30_gdn_layers() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 40, 64, 128, false).unwrap();
        assert_eq!(state.gdn.len(), 30);

        let mut bank = PrefixCheckpointBank::new(1);
        let toks = vec![1u32, 2, 3, 4];
        bank.capture_and_store(&toks, true, &state, None, None);

        let raw_fp32_ssm_bytes: usize = state.gdn.iter().map(|g| g.ssm_state.len()).sum();
        let gdn_conv_bytes: usize = state.gdn.iter().map(|g| g.conv_state.len()).sum();
        let expected_bf16_slot_bytes =
            gdn_conv_bytes + raw_fp32_ssm_bytes / 2 + state.ple.conv_state.len() + toks.len() * 4;
        let expected_fp32_slot_bytes = expected_bf16_slot_bytes + raw_fp32_ssm_bytes / 2;

        assert_eq!(bank.total_bytes(), expected_bf16_slot_bytes);
        let saved_bytes = expected_fp32_slot_bytes - bank.total_bytes();
        assert_eq!(saved_bytes, 30 * 32 * 128 * 128 * 2); // 31,457,280 B (~31.46 MB)
    }

    #[test]
    fn restore_disk_streamed_roundtrips_and_resets_on_truncation() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 10;
        state.ple.ngram_ctx = [123, 456];
        state.ple.conv_state.as_mut_slice::<u16>(8)[2] = 0x4120;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[4] = 0x3E00;
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(32);
            ssm[0] = -2.5;
            ssm[15] = 6.25;
            ssm[31] = 0.25;
        }
        state.qsa[0].offset = 10;
        state.qsa[0].n_pooled = 2;
        state.qsa[0].tail_len = 2;
        let code_stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[23] = 0xA5;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[code_stride + 23] = 0x5A;
        state.qsa[0].v_codes.as_mut_slice::<u8>(code_stride * 2)[41] = 0x3C;
        state.qsa[0].idx_raw_tail.as_mut_slice::<u8>(2 * 128 * 2)[7] = 0x77;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_pupcp_streamed");
        let _ = fs::remove_dir_all(&dir);

        let toks = vec![11u32, 22, 33, 44, 55];
        let path = {
            let mut bank = PrefixCheckpointBank::with_disk_parking(1, Some(dir.clone()), 64);
            bank.capture_and_store(&toks, true, &state, None, None);
            bank.disk_entries[0].path.clone()
        };

        // Streamed restore directly into a zeroed ModelState (no RAM double-allocation).
        state.reset();
        let restored = restore_disk_streamed(&path, &mut state, None, None)
            .expect("streamed disk restore must succeed");
        assert_eq!(restored, toks);
        assert_eq!(state.seq_pos, 10);
        assert_eq!(state.snap_seq_pos, 10);
        assert_eq!(state.ple.ngram_ctx, [123, 456]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[2], 0x4120);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[4], 0x3E00);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(32);
        assert_eq!(ssm[0], -2.5);
        assert_eq!(ssm[15], 6.25);
        assert_eq!(ssm[31], 0.25);
        assert_eq!(state.qsa[0].offset, 10);
        assert_eq!(state.qsa[0].n_pooled, 2);
        assert_eq!(state.qsa[0].tail_len, 2);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[23], 0xA5);
        assert_eq!(
            state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[code_stride + 23],
            0x5A
        );
        assert_eq!(state.qsa[0].v_codes.as_slice::<u8>(code_stride * 2)[41], 0x3C);
        assert_eq!(state.qsa[0].idx_raw_tail.as_slice::<u8>(2 * 128 * 2)[7], 0x77);

        // Truncated file must return Err AND cleanly reset state.
        let trunc_path = dir.join("truncated.pupcp");
        let full_bytes = fs::read(&path).unwrap();
        fs::write(&trunc_path, &full_bytes[..full_bytes.len() / 2]).unwrap();
        assert!(restore_disk_streamed(&trunc_path, &mut state, None, None).is_err());
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(32)[15], 0.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rescue_checkpoint_allowed_enforces_progress_and_prefix_bounds() {
        // Sufficient strict-prefix progress beyond cached_tokens -> allowed.
        assert!(rescue_checkpoint_allowed(1024, 512, 2048, 512));
        assert!(rescue_checkpoint_allowed(1024, 0, 2048, 256));
        assert!(rescue_checkpoint_allowed(1, 0, 2, 1));
        assert!(rescue_checkpoint_allowed(513, 512, 1000, 0));

        // Insufficient progress (< min_progress) -> denied.
        assert!(!rescue_checkpoint_allowed(768, 512, 2048, 512));
        assert!(!rescue_checkpoint_allowed(511, 0, 2048, 512));

        // Zero or negative forward progress -> denied.
        assert!(!rescue_checkpoint_allowed(0, 0, 2048, 0));
        assert!(!rescue_checkpoint_allowed(512, 512, 2048, 0));
        assert!(!rescue_checkpoint_allowed(256, 512, 2048, 0));

        // Must be a strict prefix (< prompt_len) so retrying the same prompt hits the checkpoint.
        assert!(!rescue_checkpoint_allowed(2048, 512, 2048, 512));
        assert!(!rescue_checkpoint_allowed(3000, 512, 2048, 512));
        assert!(!rescue_checkpoint_allowed(0, 0, 0, 0));
    }

    #[test]
    fn encrypted_pupcp003_roundtrip_and_tamper_rejection() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 14;
        state.ple.ngram_ctx = [0x1122_3344, 0x5566_7788];
        state.ple.conv_state.as_mut_slice::<u16>(8)[1] = 0x3E40;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[6] = 0x4180;
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(32);
            ssm[1] = 5.5;
            ssm[12] = -3.75;
            ssm[29] = 0.875;
        }
        let secret_marker = b"SECRET_KV_MARKER";
        state.qsa[0].offset = 14;
        state.qsa[0].n_pooled = 3;
        state.qsa[0].tail_len = 2;
        let code_stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[64..64 + secret_marker.len()]
            .copy_from_slice(secret_marker);
        state.qsa[0].v_codes.as_mut_slice::<u8>(code_stride * 2)[code_stride + 32] = 0xD7;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_pupcp003_enc");
        let _ = fs::remove_dir_all(&dir);

        let toks = vec![701u32, 702, 703, 704, 705, 706];
        let mut bank = PrefixCheckpointBank::with_encryption(1, Some(dir.clone()), 64, true);
        assert!(bank.is_encrypted());
        bank.capture_and_store(&toks, true, &state, None, None);
        assert_eq!(bank.disk_len(), 1);

        let path = bank.disk_entries[0].path.clone();
        let raw_disk = fs::read(&path).unwrap();
        // Verify PUPCP003 header and confirm plaintext magic & secret marker never appear on disk.
        assert_eq!(&raw_disk[..8], PUPCP_MAGIC_ENC);
        assert!(
            !raw_disk.windows(DISK_MAGIC.len()).any(|w| w == DISK_MAGIC),
            "plaintext PUPCP002 magic leaked into encrypted PUPCP003 file"
        );
        assert!(
            !raw_disk
                .windows(secret_marker.len())
                .any(|w| w == secret_marker),
            "plaintext KV bytes leaked into encrypted PUPCP003 file"
        );

        // Evict RAM slot so restore_longest_prefix must load and decrypt from NVMe.
        bank.slots.clear();
        state.reset();
        assert_eq!(state.seq_pos, 0);

        let query = vec![701, 702, 703, 704, 705, 706, 999];
        let (restored_toks, from_disk) = bank
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("valid session key must decrypt and restore PUPCP003");
        assert!(from_disk);
        assert_eq!(restored_toks, toks);
        assert_eq!(state.seq_pos, 14);
        assert_eq!(state.ple.ngram_ctx, [0x1122_3344, 0x5566_7788]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[1], 0x3E40);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[6], 0x4180);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(32);
        assert_eq!(ssm[1], 5.5);
        assert_eq!(ssm[12], -3.75);
        assert_eq!(ssm[29], 0.875);
        assert_eq!(
            &state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[64..64 + secret_marker.len()],
            secret_marker
        );
        assert_eq!(
            state.qsa[0].v_codes.as_slice::<u8>(code_stride * 2)[code_stride + 32],
            0xD7
        );

        let valid_key = bank.aead_key.unwrap();

        // Wrong key must fail cleanly and reset state.
        let mut wrong_key = valid_key;
        wrong_key[0] ^= 0x01;
        assert!(
            restore_disk_streamed_with_key(&path, &mut state, None, None, Some(&wrong_key))
                .is_err()
        );
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(32)[1], 0.0);

        // Missing key (plain restore_disk_streamed) must also reject PUPCP003 cleanly.
        assert!(restore_disk_streamed(&path, &mut state, None, None).is_err());
        assert_eq!(state.seq_pos, 0);

        // 1-bit tamper in ciphertext body must be rejected cleanly.
        let mut tampered_ct = raw_disk.clone();
        let mid = 20 + (tampered_ct.len() - 20) / 2;
        tampered_ct[mid] ^= 0x01;
        let tampered_ct_path = dir.join("tampered_ct.pupcp");
        fs::write(&tampered_ct_path, &tampered_ct).unwrap();
        assert!(
            restore_disk_streamed_with_key(
                &tampered_ct_path,
                &mut state,
                None,
                None,
                Some(&valid_key)
            )
            .is_err()
        );
        assert_eq!(state.seq_pos, 0);

        // 1-bit tamper in auth tag (final byte) must be rejected cleanly.
        let mut tampered_tag = raw_disk.clone();
        let last = tampered_tag.len() - 1;
        tampered_tag[last] ^= 0x80;
        let tampered_tag_path = dir.join("tampered_tag.pupcp");
        fs::write(&tampered_tag_path, &tampered_tag).unwrap();
        assert!(
            restore_disk_streamed_with_key(
                &tampered_tag_path,
                &mut state,
                None,
                None,
                Some(&valid_key)
            )
            .is_err()
        );
        assert_eq!(state.seq_pos, 0);

        // Fresh bank with a new ephemeral session key (simulating restart after crypto-shred)
        // must skip old PUPCP003 files rather than failing to initialize.
        drop(bank);
        let bank2 = PrefixCheckpointBank::with_encryption(1, Some(dir.clone()), 64, true);
        assert_eq!(bank2.disk_len(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_dir_cold_restart_roundtrip_and_latency() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_session_dir_cold_restart");
        let _ = fs::remove_dir_all(&dir);

        let fp = compute_model_fingerprint(
            Path::new("pack-of-pups-d4.pupbin"),
            19_500_000_000,
            "qwen4_moe",
            "d4/lm6/df4+H128",
            8192,
        );
        let fp_hash = model_fingerprint_hash(&fp);

        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 16;
        state.ple.ngram_ctx = [314, 271];
        state.ple.conv_state.as_mut_slice::<u16>(8)[3] = 0x41A0;
        state.gdn[0].conv_state.as_mut_slice::<u16>(8)[2] = 0x3D80;
        {
            let ssm = state.gdn[0].ssm_state.as_mut_slice::<f32>(32);
            ssm[2] = 9.5;
            ssm[11] = -1.75;
            ssm[24] = 0.375;
        }
        state.qsa[0].offset = 16;
        state.qsa[0].n_pooled = 4;
        state.qsa[0].tail_len = 2;
        let code_stride = state.qsa[0].max_seq * 128;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[55] = 0xBE;
        state.qsa[0].k_codes.as_mut_slice::<u8>(code_stride * 2)[code_stride + 55] = 0xEF;
        state.qsa[0].v_codes.as_mut_slice::<u8>(code_stride * 2)[77] = 0x42;
        state.qsa[0].idx_raw_tail.as_mut_slice::<u8>(2 * 128 * 2)[19] = 0x9A;

        let sys_toks = vec![10u32, 20, 30, 40, 50];
        let turn_toks = vec![10u32, 20, 30, 40, 50, 60, 70, 80];

        // Bank A: save pinned + non-pinned checkpoints and persist, then drop (cold shutdown).
        {
            let mut bank_a =
                PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp.clone()).unwrap();
            let rep_a = bank_a.last_restore_report().unwrap();
            assert_eq!(rep_a.loaded, 0);
            assert_eq!(rep_a.quarantined_corrupt, 0);

            bank_a.capture_and_store(&sys_toks, true, &state, None, None);
            bank_a.capture_and_store(&turn_toks, false, &state, None, None);
            let persisted = bank_a.persist_all_ram_slots_to_session_dir().unwrap();
            assert_eq!(persisted, 2);
            assert_eq!(bank_a.disk_len(), 2);

            // Inspect 4 KiB PUPGH001 generation headers on disk.
            let mut gens = Vec::new();
            for ent in &bank_a.disk_entries {
                let raw = fs::read(&ent.path).unwrap();
                assert!(raw.len() > SESSION_GEN_HEADER_BYTES);
                let hdr_arr: [u8; SESSION_GEN_HEADER_BYTES] =
                    raw[..SESSION_GEN_HEADER_BYTES].try_into().unwrap();
                let hdr = GenerationHeader::from_bytes(&hdr_arr).unwrap();
                assert_eq!(&hdr.magic, SESSION_GEN_HEADER_MAGIC);
                assert_eq!(hdr.committed, 1);
                assert_eq!(hdr.model_fingerprint_hash, fp_hash);
                assert_eq!(hdr.payload_len as usize, raw.len() - SESSION_GEN_HEADER_BYTES);
                assert_eq!(hdr.payload_checksum, fnv1a_bytes(&raw[SESSION_GEN_HEADER_BYTES..]));
                assert_eq!(hdr.token_count as usize, ent.tokens.len());
                gens.push(hdr.generation);
            }
            assert_eq!(gens, vec![1, 2]);
        }

        // Verify persisted files survived Bank A drop (not deleted!).
        assert!(dir.join(SESSION_INDEX_FILENAME).is_file());

        // Bank B: cold restart on same session_dir with completely zeroed GPU state.
        state.reset();
        assert_eq!(state.seq_pos, 0);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(32)[2], 0.0);

        let mut bank_b =
            PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp.clone()).unwrap();
        let rep_b = bank_b.last_restore_report().unwrap().clone();
        assert_eq!(rep_b.loaded, 2);
        assert_eq!(rep_b.skipped_other_model, 0);
        assert_eq!(rep_b.quarantined_corrupt, 0);
        assert!(rep_b.restore_ms >= 0.0);
        assert_eq!(bank_b.len(), 0);
        assert_eq!(bank_b.disk_len(), 2);

        // Very first request after cold restart restores longest matching prefix from NVMe.
        let query = vec![10u32, 20, 30, 40, 50, 60, 70, 80, 90, 91];
        let t_restore = Instant::now();
        let (restored_toks, from_disk) = bank_b
            .restore_longest_prefix(&query, &mut state, None, None)
            .expect("cold restart must restore longest prefix from NVMe");
        let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
        assert!(from_disk);
        assert_eq!(restored_toks, turn_toks);
        assert_eq!(bank_b.disk_restores(), 1);
        assert!(
            restore_ms < 5_000.0,
            "unexpectedly slow cold NVMe restore: {restore_ms:.2} ms"
        );

        // Bit-exact verification of restored state.
        assert_eq!(state.seq_pos, 16);
        assert_eq!(state.ple.ngram_ctx, [314, 271]);
        assert_eq!(state.ple.conv_state.as_slice::<u16>(8)[3], 0x41A0);
        assert_eq!(state.gdn[0].conv_state.as_slice::<u16>(8)[2], 0x3D80);
        let ssm = state.gdn[0].ssm_state.as_slice::<f32>(32);
        assert_eq!(ssm[2], 9.5);
        assert_eq!(ssm[11], -1.75);
        assert_eq!(ssm[24], 0.375);
        assert_eq!(state.qsa[0].offset, 16);
        assert_eq!(state.qsa[0].n_pooled, 4);
        assert_eq!(state.qsa[0].tail_len, 2);
        assert_eq!(state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[55], 0xBE);
        assert_eq!(
            state.qsa[0].k_codes.as_slice::<u8>(code_stride * 2)[code_stride + 55],
            0xEF
        );
        assert_eq!(state.qsa[0].v_codes.as_slice::<u8>(code_stride * 2)[77], 0x42);
        assert_eq!(state.qsa[0].idx_raw_tail.as_slice::<u8>(2 * 128 * 2)[19], 0x9A);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_dir_quarantines_corrupt_truncated_and_orphan_files() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_session_dir_quarantine");
        let _ = fs::remove_dir_all(&dir);

        let fp = compute_model_fingerprint(
            Path::new("pack-of-pups-q.pupbin"),
            12_345_678,
            "qwen4_moe",
            "d4/lm6/df4",
            4096,
        );
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 6;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 4.25;

        let tok_good = vec![1u32, 2, 3, 4];
        let tok_trunc = vec![5u32, 6, 7, 8];
        let tok_flip = vec![9u32, 10, 11, 12];
        let tok_uncommitted = vec![13u32, 14, 15, 16];

        let (trunc_path, flip_path, uncommitted_path) = {
            let mut bank =
                PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp.clone()).unwrap();
            bank.capture_and_store(&tok_good, true, &state, None, None);
            bank.capture_and_store(&tok_trunc, true, &state, None, None);
            bank.capture_and_store(&tok_flip, true, &state, None, None);
            bank.capture_and_store(&tok_uncommitted, true, &state, None, None);
            (
                bank.disk_entries[1].path.clone(),
                bank.disk_entries[2].path.clone(),
                bank.disk_entries[3].path.clone(),
            )
        };

        // 1. Truncate `tok_trunc` mid-payload.
        let trunc_bytes = fs::read(&trunc_path).unwrap();
        fs::write(&trunc_path, &trunc_bytes[..trunc_bytes.len() / 2]).unwrap();

        // 2. Flip 1 bit inside `tok_flip` payload (checksum mismatch).
        let mut flip_bytes = fs::read(&flip_path).unwrap();
        let mid = SESSION_GEN_HEADER_BYTES + (flip_bytes.len() - SESSION_GEN_HEADER_BYTES) / 2;
        flip_bytes[mid] ^= 0x01;
        fs::write(&flip_path, &flip_bytes).unwrap();

        // 3. Mark `tok_uncommitted` header `committed = 0` (simulated mid-write crash).
        let mut uncomm_bytes = fs::read(&uncommitted_path).unwrap();
        uncomm_bytes[44..48].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&uncommitted_path, &uncomm_bytes).unwrap();

        // 4. Plant an orphan unindexed `.pupcp` file and a leftover `.pupcp.tmp` file.
        let orphan_path = dir.join("orphan_crash.pupcp");
        fs::write(&orphan_path, b"ORPHAN_GARBAGE").unwrap();
        let stale_tmp = dir.join("interrupted.pupcp.tmp");
        fs::write(&stale_tmp, b"PARTIAL_TMP").unwrap();

        // Restart Bank B: startup must succeed cleanly and quarantine all 4 bad `.pupcp` files!
        let mut bank_b =
            PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp.clone()).unwrap();
        let rep = bank_b.last_restore_report().unwrap().clone();
        assert_eq!(rep.loaded, 1);
        assert_eq!(rep.skipped_other_model, 0);
        assert_eq!(rep.quarantined_corrupt, 4);
        assert_eq!(bank_b.disk_len(), 1);

        for bad in [&trunc_path, &flip_path, &uncommitted_path, &orphan_path] {
            assert!(!bad.exists(), "corrupt file should have been moved: {}", bad.display());
            let mut corrupt_os = bad.as_os_str().to_os_string();
            corrupt_os.push(".corrupt");
            assert!(
                PathBuf::from(&corrupt_os).is_file(),
                "expected quarantined file {}",
                PathBuf::from(&corrupt_os).display()
            );
        }
        assert!(!stale_tmp.exists(), "stale .pupcp.tmp must be cleaned up");

        // Good checkpoint restores cleanly; corrupt ones do not exist in bank.
        state.reset();
        let (toks, from_disk) = bank_b
            .restore_longest_prefix(&[1, 2, 3, 4, 99], &mut state, None, None)
            .expect("good checkpoint must still restore after quarantining bad siblings");
        assert!(from_disk);
        assert_eq!(toks, tok_good);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(16)[0], 4.25);
        assert!(
            bank_b
                .restore_longest_prefix(&[5, 6, 7, 8, 99], &mut state, None, None)
                .is_none()
        );

        // Corrupt `session_index.json` must also quarantine cleanly without crashing startup.
        drop(bank_b);
        fs::write(dir.join(SESSION_INDEX_FILENAME), b"{ not valid json").unwrap();
        let bank_c = PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp).unwrap();
        let rep_c = bank_c.last_restore_report().unwrap();
        assert_eq!(rep_c.loaded, 0);
        assert!(rep_c.quarantined_corrupt >= 1);
        assert!(dir.join("session_index.json.corrupt").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_dir_isolates_different_model_fingerprints() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_session_dir_model_isolation");
        let _ = fs::remove_dir_all(&dir);

        let fp_pups = compute_model_fingerprint(
            Path::new("pack-of-pups.pupbin"),
            20_000_000_000,
            "qwen4_moe",
            "d4/lm6/df4",
            8192,
        );
        let fp_glimmer = compute_model_fingerprint(
            Path::new("muse-glimmer.gguf"),
            18_000_000_000,
            "glimmer_30b",
            "q4_k_m",
            8192,
        );
        assert_ne!(fp_pups, fp_glimmer);
        assert_ne!(
            model_fingerprint_hash(&fp_pups),
            model_fingerprint_hash(&fp_glimmer)
        );

        let mut state_a = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state_a.seq_pos = 10;
        state_a.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 1.5;

        let mut state_b = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state_b.seq_pos = 20;
        state_b.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 7.5;

        let shared_toks = vec![100u32, 200, 300, 400];

        // Model A (Pack-of-Pups) persists its checkpoint.
        let pups_file = {
            let mut bank_a =
                PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp_pups.clone())
                    .unwrap();
            bank_a.capture_and_store(&shared_toks, true, &state_a, None, None);
            bank_a.disk_entries[0].path.clone()
        };

        // Model B (Muse Glimmer) opens the SAME session_dir: must skip Model A without
        // quarantining or deleting it, and persist its own separate checkpoint cleanly.
        let glimmer_file = {
            let mut bank_b =
                PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp_glimmer.clone())
                    .unwrap();
            let rep_b = bank_b.last_restore_report().unwrap().clone();
            assert_eq!(rep_b.loaded, 0);
            assert_eq!(rep_b.skipped_other_model, 1);
            assert_eq!(rep_b.quarantined_corrupt, 0);
            assert!(pups_file.is_file(), "other model's session file must remain intact");

            bank_b.capture_and_store(&shared_toks, true, &state_b, None, None);
            bank_b.disk_entries[0].path.clone()
        };
        assert_ne!(pups_file, glimmer_file);

        // Switching back to Model A loads ONLY Model A's checkpoint and preserves Model B's!
        let mut bank_a2 =
            PrefixCheckpointBank::with_session_dir(4, 128, dir.clone(), fp_pups).unwrap();
        let rep_a2 = bank_a2.last_restore_report().unwrap().clone();
        assert_eq!(rep_a2.loaded, 1);
        assert_eq!(rep_a2.skipped_other_model, 1);
        assert_eq!(rep_a2.quarantined_corrupt, 0);
        assert!(glimmer_file.is_file());

        let mut check_state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let (toks, from_disk) = bank_a2
            .restore_longest_prefix(&[100, 200, 300, 400, 500], &mut check_state, None, None)
            .expect("Model A must restore its own checkpoint after model switch");
        assert!(from_disk);
        assert_eq!(toks, shared_toks);
        assert_eq!(check_state.seq_pos, 10);
        assert_eq!(check_state.gdn[0].ssm_state.as_slice::<f32>(16)[0], 1.5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_dir_atomic_index_and_encrypt_cache_fail_closed() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_session_dir_atomic_and_enc");
        let _ = fs::remove_dir_all(&dir);

        let fp = compute_model_fingerprint(
            Path::new("model.pupbin"),
            1024,
            "qwen4_moe",
            "d8",
            4096,
        );

        // 1. Fail-closed guard: encrypted (ephemeral AEAD key) bank must reject `--session-dir`.
        let mut enc_bank = PrefixCheckpointBank::with_encryption(2, None, 64, true);
        let err = enc_bank
            .set_session_dir(dir.clone(), fp.clone())
            .expect_err("encrypted ephemeral bank must fail closed on set_session_dir");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(enc_bank.session_dir().is_none());
        assert!(!dir.exists());

        // 2. Atomic index replacement & `persist_all_ram_slots_to_session_dir` on pre-populated RAM bank.
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 5;
        let mut bank = PrefixCheckpointBank::new(4);
        bank.capture_and_store(&[1, 2, 3], false, &state, None, None);
        assert_eq!(bank.len(), 1);
        assert_eq!(bank.disk_len(), 0);

        let rep = bank.set_session_dir(dir.clone(), fp.clone()).unwrap();
        assert_eq!(rep.loaded, 0);
        let persisted = bank.persist_all_ram_slots_to_session_dir().unwrap();
        assert_eq!(persisted, 1);
        assert_eq!(bank.disk_len(), 1);
        assert!(dir.join(SESSION_INDEX_FILENAME).is_file());
        assert!(!dir.join("session_index.json.tmp").exists());

        let idx1: SessionIndex =
            serde_json::from_slice(&fs::read(dir.join(SESSION_INDEX_FILENAME)).unwrap()).unwrap();
        assert_eq!(idx1.version, 1);
        assert_eq!(idx1.entries.len(), 1);
        assert_eq!(idx1.entries[0].generation, 1);
        assert_eq!(idx1.next_generation, 2);

        // Second checkpoint atomically replaces `session_index.json` with incremented generation.
        bank.capture_and_store(&[1, 2, 3, 4, 5], false, &state, None, None);
        let idx2: SessionIndex =
            serde_json::from_slice(&fs::read(dir.join(SESSION_INDEX_FILENAME)).unwrap()).unwrap();
        assert_eq!(idx2.entries.len(), 2);
        assert_eq!(idx2.entries[1].generation, 2);
        assert_eq!(idx2.next_generation, 3);
        assert!(!dir.join("session_index.json.tmp").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pressure_gated_prefix_checkpoint_save_skips_warn_and_critical() {
        // 1. Env parsing defaults enabled; "0"/"false"/"no"/"off" disables.
        assert!(prefix_pressure_guard_enabled_str(None));
        assert!(prefix_pressure_guard_enabled_str(Some("1")));
        assert!(prefix_pressure_guard_enabled_str(Some("true")));
        assert!(!prefix_pressure_guard_enabled_str(Some("0")));
        assert!(!prefix_pressure_guard_enabled_str(Some("false")));
        assert!(!prefix_pressure_guard_enabled_str(Some("NO")));
        assert!(!prefix_pressure_guard_enabled_str(Some("off")));

        assert!(!should_skip_prefix_save_for_pressure(0, true));
        assert!(should_skip_prefix_save_for_pressure(1, true));
        assert!(should_skip_prefix_save_for_pressure(2, true));
        assert!(!should_skip_prefix_save_for_pressure(1, false));
        assert!(!should_skip_prefix_save_for_pressure(2, false));

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 16;

        let mut bank = PrefixCheckpointBank::new(3);
        bank.set_prefix_pressure_guard(true);

        // Normal (0) succeeds.
        let tok_a = vec![10, 20, 30, 40];
        assert!(bank.capture_and_store_with_pressure_level(&tok_a, false, true, &state, None, None, 0));
        assert_eq!(bank.len(), 1);
        assert_eq!(bank.pressure_skipped_saves(), 0);

        // Warn (1) and Critical (2) skip new optional copies cleanly without allocating/storing.
        let tok_warn = vec![10, 20, 30, 40, 50];
        let tok_crit = vec![10, 20, 30, 40, 60];
        assert!(!bank.capture_and_store_with_pressure_level(
            &tok_warn, false, false, &state, None, None, 1
        ));
        assert!(!bank.capture_and_store_with_pressure_level(
            &tok_crit, true, false, &state, None, None, 2
        ));
        assert_eq!(bank.len(), 1);
        assert!(!bank.has_exact(&tok_warn));
        assert!(!bank.has_exact(&tok_crit));
        assert_eq!(bank.pressure_skipped_saves(), 2);

        // Refreshing an ALREADY-resident exact prefix does zero allocation and succeeds even under Warn.
        assert!(bank.capture_and_store_with_pressure_level(&tok_a, false, true, &state, None, None, 1));
        assert_eq!(bank.pressure_skipped_saves(), 2);

        // Disabling PEWTER_PREFIX_PRESSURE_GUARD allows saving even under Warn/Critical.
        bank.set_prefix_pressure_guard(false);
        assert!(bank.capture_and_store_with_pressure_level(
            &tok_warn, false, false, &state, None, None, 1
        ));
        assert!(bank.capture_and_store_with_pressure_level(
            &tok_crit, false, false, &state, None, None, 2
        ));
        assert_eq!(bank.len(), 3);
        assert_eq!(bank.pressure_skipped_saves(), 2);
    }

    #[test]
    fn protect_recent_turns_evicts_short_unmarked_before_longer_completed_turn() {
        // 1. Env parsing defaults enabled; "0"/"false"/"no"/"off" disables.
        assert!(protect_recent_turns_enabled_str(None));
        assert!(protect_recent_turns_enabled_str(Some("1")));
        assert!(!protect_recent_turns_enabled_str(Some("0")));
        assert!(!protect_recent_turns_enabled_str(Some("false")));
        assert!(!protect_recent_turns_enabled_str(Some("off")));

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();

        // 2. With protection ON: 2-slot bank holds an older long completed turn (len=32)
        //    and a newer short unmarked auxiliary request (len=4). Adding a 3rd entry MUST
        //    evict the short unmarked entry and preserve the longer completed turn!
        let mut bank = PrefixCheckpointBank::new(2);
        bank.set_prefix_pressure_guard(false);
        bank.set_protect_recent_turns(true);

        let long_turn: Vec<u32> = (100..132).collect();
        let short_aux: Vec<u32> = vec![1, 2, 3, 4];
        let incoming: Vec<u32> = (200..216).collect();

        assert!(bank.capture_and_store_with_pressure_level(
            &long_turn, false, true, &state, None, None, 0
        ));
        assert!(bank.capture_and_store_with_pressure_level(
            &short_aux, false, false, &state, None, None, 0
        ));
        assert!(bank.is_completed_turn(&long_turn));
        assert!(!bank.is_completed_turn(&short_aux));
        assert_eq!(bank.completed_turn_count(), 1);

        // Insert 3rd slot -> short_aux (newer, unmarked, len=4) is evicted instead of long_turn (len=32).
        assert!(bank.capture_and_store_with_pressure_level(
            &incoming, false, true, &state, None, None, 0
        ));
        assert!(bank.has_exact(&long_turn), "longer recent completed turn must survive");
        assert!(!bank.has_exact(&short_aux), "short unmarked aux slot must be evicted first");
        assert!(bank.has_exact(&incoming));
        assert_eq!(bank.protected_turn_eviction_saves(), 1);

        // 3. When all unpinned slots are completed turns, pure LRU ages out the oldest one.
        let newer_turn: Vec<u32> = (300..320).collect();
        assert!(bank.capture_and_store_with_pressure_level(
            &newer_turn, false, true, &state, None, None, 0
        ));
        assert!(!bank.has_exact(&long_turn), "oldest completed turn ages out via LRU when no short unmarked slots remain");
        assert!(bank.has_exact(&incoming));
        assert!(bank.has_exact(&newer_turn));

        // 4. Warn-pressure trim (target_len=1) also preserves the longer completed turn over a short unmarked entry.
        let mut warn_bank = PrefixCheckpointBank::new(3);
        warn_bank.set_prefix_pressure_guard(false);
        warn_bank.set_protect_recent_turns(true);
        warn_bank.capture_and_store_with_pressure_level(&long_turn, false, true, &state, None, None, 0);
        warn_bank.capture_and_store_with_pressure_level(&short_aux, false, false, &state, None, None, 0);
        let (evicted, _) = warn_bank.trim_for_memory_pressure(false);
        assert_eq!(evicted, 1);
        assert!(warn_bank.has_exact(&long_turn));
        assert!(!warn_bank.has_exact(&short_aux));

        // 5. With PEWTER_PROTECT_RECENT_TURNS=0: pure LRU evicts the older long completed turn.
        let mut plain_bank = PrefixCheckpointBank::new(2);
        plain_bank.set_prefix_pressure_guard(false);
        plain_bank.set_protect_recent_turns(false);
        plain_bank.capture_and_store_with_pressure_level(&long_turn, false, true, &state, None, None, 0);
        plain_bank.capture_and_store_with_pressure_level(&short_aux, false, false, &state, None, None, 0);
        plain_bank.capture_and_store_with_pressure_level(&incoming, false, false, &state, None, None, 0);
        assert!(!plain_bank.has_exact(&long_turn), "disabled protection must restore pure LRU");
        assert!(plain_bank.has_exact(&short_aux));
        assert!(plain_bank.has_exact(&incoming));
        assert_eq!(plain_bank.protected_turn_eviction_saves(), 0);
    }

    #[test]
    fn ssd_endurance_write_budget_and_apfs_free_space_guard_pause_spills() {
        // 1. Rolling 24h TBW budget window tracks and expires old writes cleanly.
        let mut budget = RollingWriteBudget::new(1000);
        assert!(budget.can_write_at(600, 10_000));
        budget.record_write_at(600, 10_000);
        assert_eq!(budget.bytes_written_24h(10_000), 600);
        assert!(!budget.can_write_at(500, 10_050)); // 600 + 500 > 1000
        assert!(budget.can_write_at(400, 10_050));
        // After 24h elapses, old event prunes and full budget is restored.
        assert!(budget.can_write_at(900, 10_000 + SSD_WRITE_WINDOW_SECS));
        assert_eq!(budget.bytes_written_24h(10_000 + SSD_WRITE_WINDOW_SECS), 0);

        // Env parser defaults to 50 GiB.
        assert_eq!(
            parse_ssd_write_budget_bytes(None),
            DEFAULT_SSD_WRITE_BUDGET_GIB * 1024 * 1024 * 1024
        );
        assert_eq!(parse_ssd_write_budget_bytes(Some("0")), 0);
        assert_eq!(
            parse_ssd_write_budget_bytes(Some("10")),
            10 * 1024 * 1024 * 1024
        );

        // Live statvfs on workspace returns a positive byte count.
        let avail = available_disk_bytes(Path::new(".")).expect("statvfs must succeed");
        assert!(avail > 0);
        assert!(!has_sufficient_free_space(MIN_APFS_FREE_BYTES - 1, MIN_APFS_FREE_BYTES));
        assert!(has_sufficient_free_space(MIN_APFS_FREE_BYTES, MIN_APFS_FREE_BYTES));

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_ssd_endurance_guard");
        let _ = fs::remove_dir_all(&dir);

        // 2. `< 8 GiB` free space pauses SSD spills cleanly to RAM-only.
        let mut low_space_bank = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 64);
        low_space_bank.set_prefix_pressure_guard(false);
        low_space_bank.set_free_disk_bytes_override(Some(MIN_APFS_FREE_BYTES - 1024));
        low_space_bank.capture_and_store(&[1, 2, 3, 4], true, &state, None, None);
        assert_eq!(low_space_bank.len(), 1, "RAM slot must still be stored");
        assert_eq!(low_space_bank.disk_len(), 0, "SSD spill must pause when free < 8 GiB");
        assert_eq!(low_space_bank.ssd_spills_paused_endurance(), 1);

        // 3. Exhausted 24h TBW budget pauses SSD spills cleanly to RAM-only.
        let mut low_budget_bank = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 64);
        low_budget_bank.set_prefix_pressure_guard(false);
        low_budget_bank.set_free_disk_bytes_override(Some(100 * 1024 * 1024 * 1024));
        low_budget_bank.set_ssd_write_budget_bytes(1024); // smaller than 1 checkpoint
        low_budget_bank.capture_and_store(&[5, 6, 7, 8], true, &state, None, None);
        assert_eq!(low_budget_bank.len(), 1);
        assert_eq!(low_budget_bank.disk_len(), 0, "SSD spill must pause when 24h TBW budget exceeded");
        assert_eq!(low_budget_bank.ssd_spills_paused_endurance(), 1);

        // 4. RAM-first selective persistence: cold (0-hit) evicted RAM slot does NOT spill to SSD,
        //    whereas a hot (`hits >= 1`) evicted RAM slot DOES spill to SSD!
        let mut sel_bank = PrefixCheckpointBank::with_disk_parking(1, Some(dir.clone()), 64);
        sel_bank.set_prefix_pressure_guard(false);
        sel_bank.set_free_disk_bytes_override(Some(100 * 1024 * 1024 * 1024));
        let cold_toks = vec![10u32, 11, 12, 13];
        let hot_toks = vec![20u32, 21, 22, 23];
        let third_toks = vec![30u32, 31, 32, 33];

        sel_bank.capture_and_store(&cold_toks, false, &state, None, None);
        // Evict cold_toks (hits == 0) by inserting hot_toks -> must NOT spill to SSD!
        sel_bank.capture_and_store(&hot_toks, false, &state, None, None);
        assert_eq!(sel_bank.disk_len(), 0, "unhit evicted slot must stay RAM-only");
        assert_eq!(sel_bank.ssd_spills_skipped_cold(), 1);

        // Restore hot_toks once (`hits` becomes 1), then evict it -> MUST spill to SSD!
        let mut restore_state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let idx = sel_bank.find_longest_prefix(&[20, 21, 22, 23, 24]).unwrap();
        let _ = sel_bank.restore(idx, &mut restore_state, None, None);
        sel_bank.capture_and_store(&third_toks, false, &state, None, None);
        assert_eq!(sel_bank.disk_len(), 1, "reused (`hits >= 1`) evicted slot must spill to SSD");
        assert!(sel_bank.ssd_bytes_written_24h() > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apfs_clonefile_session_fork_cow_and_encrypt_fail_closed() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 12;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[3] = 6.25;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_apfs_fork_cow");
        let _ = fs::remove_dir_all(&dir);

        // 1. Plain bank parks a session checkpoint and forks it via O(1) APFS `clonefile()`.
        let toks = vec![101u32, 102, 103, 104, 105];
        let mut bank = PrefixCheckpointBank::with_disk_parking(2, Some(dir.clone()), 64);
        bank.set_prefix_pressure_guard(false);
        bank.set_free_disk_bytes_override(Some(100 * 1024 * 1024 * 1024));
        bank.capture_and_store(&toks, true, &state, None, None);
        assert_eq!(bank.disk_len(), 1);

        let src_id = bank.disk_session_ids()[0].clone();
        let fork = bank
            .fork_session_cow(&src_id, "branch_agent_1")
            .expect("APFS clonefile session fork must succeed");
        assert_eq!(fork.src_id, src_id);
        assert_eq!(fork.dst_id, "branch_agent_1");
        assert!(fork.dst_path.is_file());
        assert_eq!(fork.token_count, toks.len());
        assert!(fork.file_bytes > 0);
        assert_eq!(bank.disk_len(), 2);

        // Verify forked file restores bit-exactly into a clean ModelState!
        let mut restored_state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let restored_toks = restore_disk_streamed(&fork.dst_path, &mut restored_state, None, None)
            .expect("forked checkpoint must restore cleanly");
        assert_eq!(restored_toks, toks);
        assert_eq!(restored_state.seq_pos, 12);
        assert_eq!(restored_state.gdn[0].ssm_state.as_slice::<f32>(16)[3], 6.25);

        // 2. Fail-closed when `--encrypt-cache` is enabled!
        let enc_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_apfs_fork_enc");
        let _ = fs::remove_dir_all(&enc_dir);
        let mut enc_bank = PrefixCheckpointBank::with_encryption(2, Some(enc_dir.clone()), 64, true);
        enc_bank.set_prefix_pressure_guard(false);
        enc_bank.set_free_disk_bytes_override(Some(100 * 1024 * 1024 * 1024));
        enc_bank.capture_and_store(&toks, true, &state, None, None);
        let enc_src_id = enc_bank.disk_session_ids()[0].clone();
        let err = enc_bank
            .fork_session_cow(&enc_src_id, "branch_forbidden")
            .expect_err("fork_session_cow must fail closed when --encrypt-cache is enabled");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        // 3. Reject path traversal & identical src/dst IDs.
        assert!(bank.fork_session_cow("../escape", "dst").is_err());
        assert!(bank.fork_session_cow(&src_id, &src_id).is_err());
        assert!(bank.fork_session_cow("nonexistent_session", "dst").is_err());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&enc_dir);
    }

    #[test]
    fn short_chat_parking_skip_respects_prefill_time_threshold() {
        assert_eq!(parse_park_min_prefill_ms(None), DEFAULT_PARK_MIN_PREFILL_MS);
        assert_eq!(parse_park_min_prefill_ms(Some("0")), 0.0);
        assert_eq!(parse_park_min_prefill_ms(Some("250")), 250.0);

        // At 1000 tok/s: 200-token tail = 200 ms < 500 ms -> skip!
        assert!(should_skip_short_chat_park(200, 1000.0, 500.0));
        // At 1000 tok/s: 600-token tail = 600 ms >= 500 ms -> keep (do not skip)!
        assert!(!should_skip_short_chat_park(600, 1000.0, 500.0));
        // Threshold 0 disables skipping.
        assert!(!should_skip_short_chat_park(10, 1000.0, 0.0));
        // Unknown chip prefill speed (0.0) never skips.
        assert!(!should_skip_short_chat_park(10, 0.0, 500.0));

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let mut bank = PrefixCheckpointBank::new(4);
        bank.set_prefix_pressure_guard(false);
        bank.set_park_min_prefill_ms(500.0);

        let sys: Vec<u32> = (0..1000).collect();
        bank.capture_and_store(&sys, true, &state, None, None);

        // Conversation with 1000-tok shared system prompt + 100-tok tail -> tail = 100ms at 1000 tok/s -> skip!
        let mut short_chat = sys.clone();
        short_chat.extend(10_000..10_100);
        assert!(bank.should_skip_park_for_short_tail(&short_chat, 1000.0));
        assert_eq!(bank.short_chat_park_skips(), 1);

        // Conversation with 1000-tok shared system prompt + 800-tok tail -> tail = 800ms >= 500ms -> park!
        let mut long_chat = sys;
        long_chat.extend(20_000..20_800);
        assert!(!bank.should_skip_park_for_short_tail(&long_chat, 1000.0));
        assert_eq!(bank.short_chat_park_skips(), 1);
    }

    #[test]
    fn two_point_shallow_and_deep_prefix_checkpointing_sessions_a_b_c_and_eviction() {
        // 1. Config & env parsing tests.
        assert_eq!(parse_shallow_prefix_tokens(None), DEFAULT_SHALLOW_PREFIX_TOKENS);
        assert_eq!(parse_shallow_prefix_tokens(Some("0")), 0);
        assert_eq!(parse_shallow_prefix_tokens(Some("2048")), 2048);
        assert_eq!(parse_shallow_prefix_tokens(Some("1024")), 1024);
        assert_eq!(
            parse_shallow_prefix_tokens(Some("bad")),
            DEFAULT_SHALLOW_PREFIX_TOKENS
        );

        // Prompt < 2 * shallow_boundary (4096) does NOT trigger shallow split.
        assert_eq!(plan_shallow_checkpoint_boundary(3000, 0, 2048), None);
        assert_eq!(plan_shallow_checkpoint_boundary(4095, 0, 2048), None);
        // Prompt >= 4096 starting below 2048 triggers shallow split at 2048.
        assert_eq!(plan_shallow_checkpoint_boundary(4096, 0, 2048), Some(2048));
        assert_eq!(plan_shallow_checkpoint_boundary(6000, 512, 2048), Some(2048));
        // Already restored >= 2048 -> no shallow split needed.
        assert_eq!(plan_shallow_checkpoint_boundary(6000, 2048, 2048), None);
        assert_eq!(plan_shallow_checkpoint_boundary(6000, 3200, 2048), None);
        // Disabled (0) -> never splits.
        assert_eq!(plan_shallow_checkpoint_boundary(6000, 0, 0), None);

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();

        let mut bank = PrefixCheckpointBank::new(4);
        bank.set_prefix_pressure_guard(false);
        bank.set_shallow_prefix_tokens(2048);

        // Build Session A (6,000 tokens): shared system+tools (0..2048), shared mid (2048..3200), A-tail (3200..6000).
        let session_a: Vec<u32> = (0u32..6000).collect();

        // Step 1: Session A plans a shallow checkpoint at 2,048 tokens and saves BOTH shallow (2,048) & deep (6,000).
        let plan_a = bank.plan_two_point_prefill(&session_a, 0);
        assert_eq!(plan_a.start_pos, 0);
        assert_eq!(plan_a.shallow_boundary, Some(2048));
        assert_eq!(plan_a.total_len, 6000);

        // Simulate state after prefilling 2,048 tokens.
        state.seq_pos = 12; // distinct marker for shallow checkpoint state
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 2.048;
        assert!(bank.capture_shallow_checkpoint_with_pressure_level(
            &session_a[..2048],
            &state,
            None,
            None,
            0
        ));
        assert_eq!(bank.shallow_captures(), 1);
        assert_eq!(bank.shallow_count(), 1);
        assert!(bank.is_shallow_slot(&session_a[..2048]));
        assert!(bank.has_prefix_hash(&session_a[..2048]));

        // Simulate state after finishing all 6,000 tokens of Session A -> store deep checkpoint.
        state.seq_pos = 24; // distinct marker for deep Session A state
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 6.0;
        assert!(bank.capture_and_store_with_pressure_level(
            &session_a,
            false,
            true,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(bank.len(), 2);
        assert!(bank.has_exact(&session_a[..2048]));
        assert!(bank.has_exact(&session_a));
        assert!(!bank.is_shallow_slot(&session_a));

        // Step 2: Session B (5,000 tokens, sharing the first 3,200 tokens with Session A, diverging at 3,200)
        // MUST hit the 2,048-token shallow checkpoint instead of cold-prefilling from 0!
        let mut session_b: Vec<u32> = (0u32..3200).collect();
        session_b.extend(100_000u32..101_800);
        assert_eq!(session_b.len(), 5000);

        state.reset();
        let (restored_b, from_disk_b) = bank
            .restore_longest_prefix(&session_b, &mut state, None, None)
            .expect("Session B must hit the 2,048-token shallow checkpoint");
        assert!(!from_disk_b);
        assert_eq!(restored_b.len(), 2048);
        assert_eq!(restored_b, session_a[..2048]);
        assert_eq!(state.seq_pos, 12);
        assert!((state.gdn[0].ssm_state.as_slice::<f32>(16)[0] - 2.048).abs() < 0.02);
        assert_eq!(bank.shallow_hits(), 1);
        // Since Session B restored 2,048 tokens, it does NOT re-capture shallow at 2,048.
        assert_eq!(
            bank.plan_two_point_prefill(&session_b, restored_b.len())
                .shallow_boundary,
            None
        );

        // Step 3: Session C (extending Session A's full 6,000-token prefix) MUST still hit the 6,000-token deep checkpoint!
        let mut session_c = session_a.clone();
        session_c.extend(200_000u32..200_256);

        state.reset();
        let (restored_c, from_disk_c) = bank
            .restore_longest_prefix(&session_c, &mut state, None, None)
            .expect("Session C must hit the 6,000-token deep checkpoint");
        assert!(!from_disk_c);
        assert_eq!(restored_c.len(), 6000);
        assert_eq!(restored_c, session_a);
        assert_eq!(state.seq_pos, 24);
        assert_eq!(state.gdn[0].ssm_state.as_slice::<f32>(16)[0], 6.0);
        // Shallow hit counter did not increment for deep restore.
        assert_eq!(bank.shallow_hits(), 1);

        // Step 4: Memory budget / LRU eviction evicts shallow checkpoints cleanly under pressure!
        // 4a. Slot-budget LRU eviction: in a 2-slot bank, filling newer sessions evicts the oldest unpinned shallow slot.
        let mut tight_bank = PrefixCheckpointBank::new(2);
        tight_bank.set_prefix_pressure_guard(false);
        tight_bank.set_shallow_prefix_tokens(2048);
        assert!(tight_bank.capture_shallow_checkpoint_with_pressure_level(
            &session_a[..2048],
            &state,
            None,
            None,
            0
        ));
        assert!(tight_bank.capture_and_store_with_pressure_level(
            &session_a,
            false,
            true,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(tight_bank.len(), 2);
        assert_eq!(tight_bank.shallow_count(), 1);

        // Adding Session B (deep) into the full 2-slot bank evicts the unhit oldest shallow slot cleanly.
        assert!(tight_bank.capture_and_store_with_pressure_level(
            &session_b,
            false,
            true,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(tight_bank.len(), 2);
        assert_eq!(tight_bank.shallow_count(), 0);
        assert!(!tight_bank.has_exact(&session_a[..2048]));
        assert!(tight_bank.has_exact(&session_a));
        assert!(tight_bank.has_exact(&session_b));

        // 4b. OS memory pressure trim (Warn & Critical) evicts shallow checkpoints cleanly.
        let (evicted_warn, freed_warn) = bank.trim_for_memory_pressure(false);
        assert_eq!(evicted_warn, 1);
        assert!(freed_warn > 0);
        assert_eq!(bank.len(), 1);

        let (evicted_crit, freed_crit) = bank.trim_for_memory_pressure(true);
        assert_eq!(evicted_crit, 1);
        assert!(freed_crit > 0);
        assert_eq!(bank.len(), 0);
        assert_eq!(bank.shallow_count(), 0);
    }

    #[test]
    fn model_fingerprint_changes_when_mtime_changes_on_same_size_file_or_shard_dir() {
        // 1. Pure helpers: same size + different mtime_ns -> distinct fingerprint.
        let p = Path::new("weights/model.pupbin");
        let fp_t1 = compute_model_fingerprint_with_mtime(p, 4096, 1_700_000_000_000_000_000, "qwen4", "q4", 8192);
        let fp_t2 = compute_model_fingerprint_with_mtime(p, 4096, 1_700_000_001_000_000_000, "qwen4", "q4", 8192);
        assert_ne!(fp_t1, fp_t2, "same-size weight swap with different mtime_ns must invalidate fingerprint");
        assert_eq!(
            fp_t1,
            compute_model_fingerprint_with_mtime(p, 4096, 1_700_000_000_000_000_000, "qwen4", "q4", 8192)
        );

        // 2. Directory entries: order-independent sorting, sensitive to any shard mtime_ns change.
        let dir_p = Path::new("weights/sharded");
        let e_a = [("shard-00001.safetensors", 1024u64, 100u128), ("shard-00002.safetensors", 1024, 200)];
        let e_b = [("shard-00002.safetensors", 1024u64, 200u128), ("shard-00001.safetensors", 1024, 100)];
        let e_swapped = [("shard-00001.safetensors", 1024u64, 100u128), ("shard-00002.safetensors", 1024, 201)];
        let fp_dir_a = compute_model_fingerprint_with_entries(dir_p, &e_a, "qwen4", "q4", 8192);
        let fp_dir_b = compute_model_fingerprint_with_entries(dir_p, &e_b, "qwen4", "q4", 8192);
        let fp_dir_swapped = compute_model_fingerprint_with_entries(dir_p, &e_swapped, "qwen4", "q4", 8192);
        assert_eq!(fp_dir_a, fp_dir_b, "directory fingerprint must be independent of read_dir order");
        assert_ne!(fp_dir_a, fp_dir_swapped, "same-size shard mtime change must invalidate directory fingerprint");

        // 3. Real filesystem check inside gitignored `target/scratch/` (never `/tmp`).
        let scratch = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_mtime_fingerprint");
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).unwrap();

        let shard1 = scratch.join("model-00001.bin");
        let shard2 = scratch.join("model-00002.bin");
        fs::write(&shard1, b"AAAA1111").unwrap();
        fs::write(&shard2, b"BBBB2222").unwrap();

        let t1 = UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_010);
        let t2 = UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_020);
        fs::OpenOptions::new().write(true).open(&shard1).unwrap().set_modified(t1).unwrap();
        fs::OpenOptions::new().write(true).open(&shard2).unwrap().set_modified(t1).unwrap();

        let file_fp_1 = compute_model_fingerprint_from_path(&shard1, "qwen4", "q4", 4096);
        let dir_fp_1 = compute_model_fingerprint_from_path(&scratch, "qwen4", "q4", 4096);

        // Overwrite `shard1` with exact same byte length (8 bytes) and bumped mtime.
        fs::write(&shard1, b"CCCC3333").unwrap();
        fs::OpenOptions::new().write(true).open(&shard1).unwrap().set_modified(t2).unwrap();

        let file_fp_2 = compute_model_fingerprint_from_path(&shard1, "qwen4", "q4", 4096);
        let dir_fp_2 = compute_model_fingerprint_from_path(&scratch, "qwen4", "q4", 4096);

        assert_ne!(file_fp_1, file_fp_2, "single-file fingerprint must change on same-size mtime bump");
        assert_ne!(dir_fp_1, dir_fp_2, "shard-dir fingerprint must change on same-size shard mtime bump");

        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn mid_speculative_block_stop_preserves_valid_prefix_without_invalidating_bank() {
        // 1. Pure stop-boundary planner tests.
        let block = [10u32, 20, 30, 999, 40, 50];
        let plan_excl = plan_mid_spec_block_stop_commit(100, &block, &[999], None, false);
        assert!(plan_excl.stop_in_block);
        assert_eq!(plan_excl.valid_block_tokens, 3);
        assert_eq!(plan_excl.committed_total_tokens, 103);
        assert_eq!(plan_excl.rollback_tokens, 3);
        assert!(plan_excl.preserve_existing_entry);

        let plan_incl = plan_mid_spec_block_stop_commit(100, &block, &[999], None, true);
        assert!(plan_incl.stop_in_block);
        assert_eq!(plan_incl.valid_block_tokens, 4);
        assert_eq!(plan_incl.committed_total_tokens, 104);
        assert_eq!(plan_incl.rollback_tokens, 2);

        // String/tool stop boundary earlier than token ID stop wins.
        let plan_str = plan_mid_spec_block_stop_commit(100, &block, &[999], Some(2), true);
        assert!(plan_str.stop_in_block);
        assert_eq!(plan_str.valid_block_tokens, 2);
        assert_eq!(plan_str.rollback_tokens, 4);

        // No stop inside block -> commits full block with 0 rollback.
        let plan_full = plan_mid_spec_block_stop_commit(100, &block, &[777], None, false);
        assert!(!plan_full.stop_in_block);
        assert_eq!(plan_full.valid_block_tokens, 6);
        assert_eq!(plan_full.rollback_tokens, 0);

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 4;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 3.5;

        let mut bank = PrefixCheckpointBank::new(4);
        bank.set_prefix_pressure_guard(false);

        // Existing Session Bank entry for base prefix [1, 2, 3, 4].
        let base = vec![1u32, 2, 3, 4];
        assert!(bank.capture_and_store_with_pressure_level(&base, true, false, &state, None, None, 0));

        // Stop fires at index 0 of speculative block -> existing base entry stays intact & preserved!
        assert!(bank.commit_mid_spec_block_prefix_with_pressure_level(
            &base,
            &[999, 50, 60],
            0,
            false,
            true,
            &state,
            None,
            None,
            0,
        ));
        assert!(bank.has_exact(&base));
        assert!(bank.is_live_frontier(&base));
        assert_eq!(bank.mid_spec_block_preservations(), 1);

        // Stop fires mid-block after 3 valid tokens -> commits [1, 2, 3, 4, 10, 20, 30]
        // while keeping the earlier base entry intact!
        state.seq_pos = 7;
        state.gdn[0].ssm_state.as_mut_slice::<f32>(16)[0] = 7.25;
        assert!(bank.commit_mid_spec_block_prefix_with_pressure_level(
            &base,
            &block,
            plan_excl.valid_block_tokens,
            false,
            true,
            &state,
            None,
            None,
            0,
        ));
        let expected_prefix = vec![1u32, 2, 3, 4, 10, 20, 30];
        assert!(bank.has_exact(&base), "existing base Session Bank entry must stay intact");
        assert!(bank.has_exact(&expected_prefix), "mid-block valid prefix must be committed");
        assert!(bank.is_live_frontier(&expected_prefix));
        assert_eq!(bank.mid_spec_block_preservations(), 2);

        // Next turn extends [1, 2, 3, 4, 10, 20, 30, 88] -> restores the exact 7-token mid-block prefix!
        let mut next_state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let (restored, _) = bank
            .restore_longest_prefix(&[1, 2, 3, 4, 10, 20, 30, 88], &mut next_state, None, None)
            .expect("next turn must hit preserved mid-block checkpoint");
        assert_eq!(restored, expected_prefix);
        assert_eq!(next_state.seq_pos, 7);
        assert_eq!(next_state.gdn[0].ssm_state.as_slice::<f32>(16)[0], 7.25);
    }

    #[test]
    fn pressure_idle_tail_trim_preserves_live_frontier_and_pauses_refills() {
        assert_eq!(parse_refill_pause_secs(None), DEFAULT_REFILL_PAUSE_SECS);
        assert_eq!(parse_refill_pause_secs(Some("0")), 0);
        assert_eq!(parse_refill_pause_secs(Some("12")), 12);
        assert_eq!(parse_refill_pause_secs(Some("bad")), DEFAULT_REFILL_PAUSE_SECS);

        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();

        let mut bank = PrefixCheckpointBank::new(4);
        bank.set_prefix_pressure_guard(false);
        bank.set_refill_pause_secs(5);

        let idle_a = vec![10u32, 11, 12, 13];
        let frontier = vec![20u32, 21, 22, 23, 24, 25];
        let idle_b = vec![30u32, 31, 32, 33];
        let idle_c = vec![40u32, 41, 42, 43];

        bank.capture_and_store_with_pressure_level(&idle_a, false, true, &state, None, None, 0);
        bank.capture_and_store_with_pressure_level(&frontier, false, true, &state, None, None, 0);
        bank.capture_and_store_with_pressure_level(&idle_b, false, false, &state, None, None, 0);
        bank.capture_and_store_with_pressure_level(&idle_c, false, false, &state, None, None, 0);
        // Mark `frontier` as the active live frontier session!
        bank.mark_live_frontier(&frontier);
        assert!(bank.is_live_frontier(&frontier));
        assert_eq!(bank.len(), 4);

        let t0 = Instant::now();
        let (evicted, freed) = bank.trim_idle_tail_for_pressure_at(false, t0);
        assert_eq!(evicted, 3, "all 3 idle non-frontier checkpoints must be trimmed");
        assert!(freed > 0);
        assert_eq!(bank.len(), 1);
        assert!(bank.has_exact(&frontier), "active live frontier MUST survive idle-tail trim");
        assert!(!bank.has_exact(&idle_a));
        assert!(!bank.has_exact(&idle_b));
        assert!(!bank.has_exact(&idle_c));
        assert_eq!(bank.idle_tail_trims(), 3);

        // Post-release refill pause is active for 5 s (`PEWTER_REFILL_PAUSE_SECS`)!
        assert!(bank.is_refill_paused_at(t0));
        assert!(bank.is_refill_paused_at(t0 + Duration::from_secs(4)));
        assert!(!bank.allow_background_refill_at(t0 + Duration::from_secs(2)));
        assert_eq!(bank.refill_pause_skips(), 1);

        // Background shallow warmup skips cleanly during cooldown window.
        assert!(!bank.capture_shallow_checkpoint_with_pressure_level(
            &[90, 91, 92, 93],
            &state,
            None,
            None,
            0
        ));
        assert!(bank.refill_pause_skips() >= 2);

        // After cooldown window elapses, background refills resume cleanly!
        assert!(!bank.is_refill_paused_at(t0 + Duration::from_secs(5)));
        assert!(bank.allow_background_refill_at(t0 + Duration::from_secs(5)));

        // Explicit clear_refill_pause + trim_idle_tail_preserving_frontier also preserves frontier
        // even when an idle checkpoint was pinned.
        bank.clear_refill_pause();
        bank.capture_and_store_with_pressure_level(&idle_a, true, false, &state, None, None, 0);
        assert_eq!(bank.len(), 2);
        let (ev2, _) = bank.trim_idle_tail_preserving_frontier(t0 + Duration::from_secs(10));
        assert_eq!(ev2, 1);
        assert!(bank.has_exact(&frontier));
        assert!(!bank.has_exact(&idle_a));
    }

    #[test]
    fn aligned_nocache_reader_16k_alignment_and_arbitrary_reads() {
        assert!(parse_aligned_nocache_env(None));
        assert!(parse_aligned_nocache_env(Some("1")));
        assert!(!parse_aligned_nocache_env(Some("0")));
        assert!(!parse_aligned_nocache_env(Some("false")));

        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_aligned_nocache");
        let _ = fs::create_dir_all(&scratch_dir);
        let file_path = scratch_dir.join("window_test.bin");

        // 100 KiB payload (> 3x 32 KiB test window) with deterministic non-repeating bytes.
        let total = 100 * 1024 + 317;
        let expected: Vec<u8> = (0..total)
            .map(|i: usize| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        fs::write(&file_path, &expected).unwrap();

        let f = fs::File::open(&file_path).unwrap();
        let mut reader = AlignedNoCacheReader::with_window_bytes(f, 32 * 1024).unwrap();
        assert!(reader.is_16k_aligned(), "staging buffer must be 16 KiB aligned");
        assert_eq!(reader.window_bytes(), 32 * 1024);
        #[cfg(target_os = "macos")]
        assert!(reader.nocache_applied(), "F_NOCACHE must succeed on macOS");

        // Slice arbitrary odd-sized reads across window boundaries.
        let mut got = Vec::with_capacity(total);
        let chunk_sizes = [1usize, 7, 13, 4093, 16384, 257, 33333, 509];
        let mut ci = 0usize;
        loop {
            let sz = chunk_sizes[ci % chunk_sizes.len()];
            ci += 1;
            let mut tmp = vec![0u8; sz];
            let n = reader.read(&mut tmp).unwrap();
            if n == 0 {
                break;
            }
            got.extend_from_slice(&tmp[..n]);
        }
        assert_eq!(got, expected);
        assert_eq!(reader.total_bytes_read(), total as u64);

        let _ = fs::remove_dir_all(&scratch_dir);
    }

    #[test]
    fn pure_lru_protects_shared_shallow_prefix_ahead_of_single_session_leaf() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();

        // Disable `protect_recent_turns` to explicitly exercise the pure-LRU fallback path!
        let mut bank = PrefixCheckpointBank::new(2);
        bank.set_prefix_pressure_guard(false);
        bank.set_protect_recent_turns(false);

        let shared_shallow = vec![10u32, 20, 30, 40];
        let leaf_a = vec![10u32, 20, 30, 40, 50, 60];
        let leaf_b = vec![99u32, 98, 97, 96];

        assert!(bank.capture_shallow_checkpoint_with_pressure_level(
            &shared_shallow,
            &state,
            None,
            None,
            0
        ));
        // Hit the shared shallow prefix once so `hits > 0`.
        let restored = bank.restore_longest_prefix(&[10, 20, 30, 40, 77], &mut state, None, None);
        assert!(restored.is_some());

        // Insert leaf_a at a newer tick so `shared_shallow` is older (strictly lower `last_used_tick`).
        assert!(bank.capture_and_store_with_pressure_level(
            &leaf_a,
            false,
            false,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(bank.len(), 2);

        // Inserting leaf_b into the full 2-slot bank under pure-LRU MUST evict `leaf_a` and keep `shared_shallow`!
        assert!(bank.capture_and_store_with_pressure_level(
            &leaf_b,
            false,
            false,
            &state,
            None,
            None,
            0
        ));
        assert!(
            bank.has_exact(&shared_shallow),
            "unexpired shared shallow prefix (hits > 0) must survive pure-LRU eviction"
        );
        assert!(bank.has_exact(&leaf_b));
        assert!(!bank.has_exact(&leaf_a), "single-session leaf must be evicted first");
    }

    #[test]
    fn preflight_disk_checkpoint_header_protects_warm_ram_from_corrupt_or_stale_disk() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_preflight_disk");
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).unwrap();

        let mut state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        state.seq_pos = 4;

        let mut bank = PrefixCheckpointBank::new(1);
        bank.set_prefix_pressure_guard(false);
        let fp = "fp-model-alpha-1234";
        let _ = bank
            .set_session_dir(scratch_dir.clone(), fp.to_string())
            .unwrap();

        let warm_toks = vec![1u32, 2, 3, 4];
        assert!(bank.capture_and_store_with_pressure_level(
            &warm_toks,
            false,
            true,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(bank.len(), 1);
        assert!(bank.has_exact(&warm_toks));

        // Create a valid persisted file and verify preflight accepts matching fp and rejects stale fp.
        let valid_path = scratch_dir.join("valid_check.pupcp");
        let (model_snap, byte_size) = ModelStateSnap::capture(&state);
        let cp = PrefixCheckpoint {
            tokens: vec![1, 2, 3, 4, 5, 6],
            tokens_hash: fnv1a_tokens(&[1, 2, 3, 4, 5, 6]),
            pinned: false,
            completed_turn: false,
            is_shallow: false,
            is_side_request: false,
            last_used_tick: 1,
            hits: 0,
            byte_size,
            model: model_snap,
            dflash: None,
        };
        save_persistent_checkpoint_file(&valid_path, &cp, 1, model_fingerprint_hash(fp)).unwrap();
        assert!(preflight_disk_checkpoint_header(&valid_path, Some(fp)).is_ok());
        assert!(preflight_disk_checkpoint_header(&valid_path, Some("stale-other-model")).is_err());

        // Corrupt file must fail preflight AND leave the warm RAM slot untouched!
        let corrupt_path = scratch_dir.join("corrupt.pupcp");
        fs::write(&corrupt_path, b"NOT_A_VALID_PUPCP_HEADER").unwrap();
        assert!(preflight_disk_checkpoint_header(&corrupt_path, Some(fp)).is_err());

        let mut dst_state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();
        let res = bank.restore_disk_and_promote_to_ram(&corrupt_path, &mut dst_state, None, None);
        assert!(res.is_err());
        assert_eq!(bank.preflight_disk_rejections(), 1);
        assert!(
            bank.has_exact(&warm_toks),
            "corrupt disk preflight failure MUST NOT evict warm RAM slot"
        );

        let _ = fs::remove_dir_all(&scratch_dir);
    }

    #[test]
    fn side_request_isolation_cannot_evict_long_agent_sessions() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();

        let mut bank = PrefixCheckpointBank::new(2);
        bank.set_prefix_pressure_guard(false);

        let agent_a: Vec<u32> = (100..200).collect();
        let agent_b: Vec<u32> = (300..400).collect();
        let side_title = vec![7u32, 8, 9];

        assert!(bank.capture_and_store_with_pressure_level(
            &agent_a, false, true, &state, None, None, 0
        ));
        assert!(bank.capture_and_store_with_pressure_level(
            &agent_b, false, true, &state, None, None, 0
        ));
        assert_eq!(bank.len(), 2);

        // Full bank of long agent sessions: side-request MUST NOT evict either agent session!
        assert!(!bank.capture_side_request_with_pressure_level(
            &side_title,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(bank.side_request_eviction_blocks(), 1);
        assert!(bank.has_exact(&agent_a));
        assert!(bank.has_exact(&agent_b));
        assert!(!bank.has_exact(&side_title));

        // When space exists, a side-request can occupy a slot, and another side-request replaces
        // ONLY the side-request slot — while a new agent session evicts the side-request first!
        let mut bank2 = PrefixCheckpointBank::new(2);
        bank2.set_prefix_pressure_guard(false);
        assert!(bank2.capture_and_store_with_pressure_level(
            &agent_a, false, true, &state, None, None, 0
        ));
        assert!(bank2.capture_side_request_with_pressure_level(
            &side_title,
            &state,
            None,
            None,
            0
        ));
        assert_eq!(bank2.side_request_count(), 1);
        assert!(bank2.is_side_request_slot(&side_title));

        let side_summary = vec![11u32, 12, 13];
        assert!(bank2.capture_side_request_with_pressure_level(
            &side_summary,
            &state,
            None,
            None,
            0
        ));
        assert!(bank2.has_exact(&agent_a));
        assert!(bank2.has_exact(&side_summary));
        assert!(!bank2.has_exact(&side_title));

        // Inserting agent_b evicts side_summary (not agent_a)!
        assert!(bank2.capture_and_store_with_pressure_level(
            &agent_b, false, true, &state, None, None, 0
        ));
        assert!(bank2.has_exact(&agent_a));
        assert!(bank2.has_exact(&agent_b));
        assert_eq!(bank2.side_request_count(), 0);
    }

    #[test]
    fn surrendered_tail_recommit_on_memory_rebound() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let state = ModelState::new_with_options(&ctx.device, 4, 64, 128, false).unwrap();

        let mut bank = PrefixCheckpointBank::new(4);
        bank.set_prefix_pressure_guard(false);
        bank.set_refill_pause_secs(5);

        let frontier = vec![1u32, 2, 3, 4];
        let idle_1 = vec![10u32, 11, 12];
        let idle_2 = vec![20u32, 21, 22];
        let idle_3 = vec![30u32, 31, 32];

        bank.capture_and_store_with_pressure_level(&frontier, false, true, &state, None, None, 0);
        bank.capture_and_store_with_pressure_level(&idle_1, false, false, &state, None, None, 0);
        bank.capture_and_store_with_pressure_level(&idle_2, false, false, &state, None, None, 0);
        bank.capture_and_store_with_pressure_level(&idle_3, false, false, &state, None, None, 0);
        bank.mark_live_frontier(&frontier);

        let t0 = Instant::now();
        let (evicted, freed) = bank.trim_idle_tail_for_pressure_at(false, t0);
        assert_eq!(evicted, 3);
        assert_eq!(bank.surrendered_tail_len(), 3);
        assert_eq!(bank.surrendered_tail_bytes(), freed);

        // During refill pause OR under pressure > 0: recommit must not fire.
        let r_paused = bank.recommit_surrendered_tail_at(2, 0, t0 + Duration::from_secs(2));
        assert_eq!(r_paused.recommitted_segments, 0);
        assert_eq!(r_paused.remaining_surrendered, 3);

        let r_pressured = bank.recommit_surrendered_tail_at(2, 1, t0 + Duration::from_secs(10));
        assert_eq!(r_pressured.recommitted_segments, 0);
        assert_eq!(r_pressured.remaining_surrendered, 3);

        // Once pressure clears and refill pause elapses, contiguous tail segments recommit!
        let r_ok = bank.recommit_surrendered_tail_at(2, 0, t0 + Duration::from_secs(6));
        assert_eq!(r_ok.recommitted_segments, 2);
        assert!(r_ok.recommitted_bytes > 0);
        assert_eq!(r_ok.remaining_surrendered, 1);
        assert_eq!(bank.total_surrendered_recommits(), 2);

        let r_rest = bank.recommit_surrendered_tail_at(4, 0, t0 + Duration::from_secs(7));
        assert_eq!(r_rest.recommitted_segments, 1);
        assert_eq!(r_rest.remaining_surrendered, 0);
        assert_eq!(bank.total_surrendered_recommits(), 3);
    }
}
