//! Per-chip Apple Silicon auto-tuner (`pups tune`), inspired by `incoai/splash`'s
//! hardware-specific tuning workflow and `OraLLMCompress/ora-vllm` (`tune/store.py`,
//! `tune/quick/`, `draft_reserve.py`).
//!
//! Benchmarks key runtime knobs and per-`(fmt, N, K, M-band)` kernels using ABBA noise-gated
//! timing (`>= 1.5%` median win), merges results incrementally under `flock` into
//! `~/.cache/pewter/tune_<chip_slug>.json` (quarantining corrupt JSON to `.corrupt`), and
//! provides draft-first bounded SLRU memory reservation.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Minimum median speedup (%) required by [`AbbaNoiseGate`] before adopting a candidate kernel.
pub const DEFAULT_ABBA_MIN_GAIN_PCT: f64 = 1.5;

/// Default number of interleaved ABBA benchmark rounds (`A, B, B, A`).
pub const DEFAULT_ABBA_MIN_PAIRS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChipTuneProfile {
    pub chip_name: String,
    pub gpu_cores: u32,
    pub prefill_chunk_size: usize,
    pub adaptive_draft: bool,
    pub recommended_engram: String,
    pub recommended_embed: String,
    pub pp512_chunk256_tps: f64,
    pub pp512_chunk512_tps: f64,
    pub dflash_adaptive_tps: f64,
    pub dflash_fixed8_tps: f64,
    #[serde(default)]
    pub ane_split_pct: Option<usize>,
    #[serde(default)]
    pub ane_gpu_probe_ms: Option<f64>,
}

pub fn chip_slug(chip_name: &str) -> String {
    let s: String = chip_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "apple_silicon".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn default_tune_profile_path(chip_name: &str) -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".cache").join("pewter"))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(format!("tune_{}.json", chip_slug(chip_name)))
}

pub fn save_tune_profile(path: &Path, profile: &ChipTuneProfile) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let _lock = acquire_tune_flock(path)?;
    // Preserve any existing per-shape `shape_tunings` entries already merged into the file.
    let existing_shapes = read_existing_shape_tunings_unlocked(path);
    let mut doc = serde_json::to_value(profile)?;
    if let Some(obj) = doc.as_object_mut()
        && !existing_shapes.is_empty()
    {
        obj.insert(
            "shape_tunings".to_string(),
            serde_json::to_value(&existing_shapes)?,
        );
    }
    let json = serde_json::to_string_pretty(&doc)?;
    write_file_atomic(path, json.as_bytes())?;
    Ok(())
}

pub fn load_tune_profile(chip_name: &str) -> Option<ChipTuneProfile> {
    let path = default_tune_profile_path(chip_name);
    load_tune_profile_from_path(&path)
}

/// Load a [`ChipTuneProfile`] from `path`, automatically quarantining corrupt JSON files to
/// `<path>.corrupt` so subsequent runs rebuild cleanly.
pub fn load_tune_profile_from_path(path: &Path) -> Option<ChipTuneProfile> {
    if !path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    match serde_json::from_str::<ChipTuneProfile>(&raw) {
        Ok(prof) => Some(prof),
        Err(_) => {
            // Only quarantine if the file is not valid JSON at all (a shape-only cache file
            // without ChipTuneProfile fields is valid JSON and must not be quarantined!).
            if serde_json::from_str::<serde_json::Value>(&raw).is_err() {
                let _ = quarantine_corrupt_tune_file(path);
            }
            None
        }
    }
}

// =============================================================================
// Per-(fmt, N, K, M-band) ABBA Quick-Autotuner & Flock-Safe JSON Store
// (`OraLLMCompress/ora-vllm` `tune/store.py` & `tune/quick/`)
// =============================================================================

/// Batch-size `M` bucket for per-shape GEMV/GEMM kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MBand {
    /// Single-token decode (`M <= 1`).
    M1,
    /// Small speculative verify block (`2..=8`).
    M2To8,
    /// Speculative tree verify / micro-batch (`9..=32`).
    M9To32,
    /// Bulk-copy / short prefill (`33..=128`).
    M33To128,
    /// Chunked prefill (`M >= 129`).
    M129Plus,
}

impl MBand {
    #[inline]
    pub const fn from_m(m: usize) -> Self {
        match m {
            0..=1 => Self::M1,
            2..=8 => Self::M2To8,
            9..=32 => Self::M9To32,
            33..=128 => Self::M33To128,
            _ => Self::M129Plus,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M1 => "m1",
            Self::M2To8 => "m2_8",
            Self::M9To32 => "m9_32",
            Self::M33To128 => "m33_128",
            Self::M129Plus => "m129p",
        }
    }
}

/// Per-shape kernel tuning key `(fmt, N, K, M-band)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShapeTuningKey {
    pub fmt: String,
    pub n: usize,
    pub k: usize,
    pub m_band: MBand,
}

impl ShapeTuningKey {
    pub fn new(fmt: impl Into<String>, n: usize, k: usize, m_band: MBand) -> Self {
        Self {
            fmt: fmt.into(),
            n,
            k,
            m_band,
        }
    }

    pub fn from_m(fmt: impl Into<String>, n: usize, k: usize, m: usize) -> Self {
        Self::new(fmt, n, k, MBand::from_m(m))
    }

    /// Canonical flat JSON map key (`"<fmt>:<N>:<K>:<m_band>"`).
    pub fn canonical_key(&self) -> String {
        format!("{}:{}:{}:{}", self.fmt, self.n, self.k, self.m_band.as_str())
    }
}

/// Persisted winning kernel entry for one `(fmt, N, K, M-band)` shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeTuningEntry {
    pub key: ShapeTuningKey,
    pub winner_kernel: String,
    pub baseline_kernel: String,
    pub winner_median_us: f64,
    pub baseline_median_us: f64,
    pub gain_pct: f64,
    pub samples: usize,
    pub updated_unix: u64,
}

/// Outcome of an [`AbbaNoiseGate`] paired kernel comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct AbbaVerdict {
    pub accepted: bool,
    pub baseline_median_us: f64,
    pub candidate_median_us: f64,
    pub gain_pct: f64,
    pub pairs_evaluated: usize,
}

/// Interleaved ABBA (`A, B, B, A`) noise gate requiring `>= 1.5%` median speedup before
/// switching from a baseline kernel to a candidate kernel, canceling Apple Silicon linear
/// thermal drift and rejecting sub-noise fluctuations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbbaNoiseGate {
    pub min_gain_pct: f64,
    pub min_pairs: usize,
}

impl Default for AbbaNoiseGate {
    fn default() -> Self {
        Self {
            min_gain_pct: DEFAULT_ABBA_MIN_GAIN_PCT,
            min_pairs: DEFAULT_ABBA_MIN_PAIRS,
        }
    }
}

impl AbbaNoiseGate {
    pub fn new(min_gain_pct: f64, min_pairs: usize) -> Self {
        Self {
            min_gain_pct: if min_gain_pct.is_finite() && min_gain_pct >= 0.0 {
                min_gain_pct
            } else {
                DEFAULT_ABBA_MIN_GAIN_PCT
            },
            min_pairs: min_pairs.max(1),
        }
    }

    /// Evaluate paired baseline (`A`) vs candidate (`B`) microsecond timings using exact
    /// medians; accepts candidate iff `pairs >= min_pairs` and `gain_pct >= min_gain_pct`.
    pub fn evaluate(&self, baseline_a_us: &[f64], candidate_b_us: &[f64]) -> AbbaVerdict {
        let mut a: Vec<f64> = baseline_a_us
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let mut b: Vec<f64> = candidate_b_us
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let pairs = a.len().min(b.len());
        if pairs == 0 {
            return AbbaVerdict {
                accepted: false,
                baseline_median_us: 0.0,
                candidate_median_us: 0.0,
                gain_pct: 0.0,
                pairs_evaluated: 0,
            };
        }
        let base_med = median_f64(&mut a);
        let cand_med = median_f64(&mut b);
        let gain_pct = if base_med > 0.0 {
            ((base_med - cand_med) / base_med) * 100.0
        } else {
            0.0
        };
        let accepted =
            pairs >= self.min_pairs && base_med > 0.0 && cand_med > 0.0 && gain_pct >= self.min_gain_pct;
        AbbaVerdict {
            accepted,
            baseline_median_us: base_med,
            candidate_median_us: cand_med,
            gain_pct,
            pairs_evaluated: pairs,
        }
    }

    /// Execute `rounds` interleaved ABBA (`A, B, B, A`) measurements and evaluate the noise gate.
    pub fn run_abba<FA, FB>(
        &self,
        rounds: usize,
        mut bench_a: FA,
        mut bench_b: FB,
    ) -> AbbaVerdict
    where
        FA: FnMut() -> f64,
        FB: FnMut() -> f64,
    {
        let n = rounds.max(1);
        let mut a_samples = Vec::with_capacity(n * 2);
        let mut b_samples = Vec::with_capacity(n * 2);
        for _ in 0..n {
            a_samples.push(bench_a());
            b_samples.push(bench_b());
            b_samples.push(bench_b());
            a_samples.push(bench_a());
        }
        self.evaluate(&a_samples, &b_samples)
    }

    /// Build a [`ShapeTuningEntry`] if `verdict.accepted` is true.
    pub fn entry_if_accepted(
        key: ShapeTuningKey,
        baseline_kernel: impl Into<String>,
        candidate_kernel: impl Into<String>,
        verdict: &AbbaVerdict,
    ) -> Option<ShapeTuningEntry> {
        if !verdict.accepted {
            return None;
        }
        Some(ShapeTuningEntry {
            key,
            winner_kernel: candidate_kernel.into(),
            baseline_kernel: baseline_kernel.into(),
            winner_median_us: verdict.candidate_median_us,
            baseline_median_us: verdict.baseline_median_us,
            gain_pct: verdict.gain_pct,
            samples: verdict.pairs_evaluated,
            updated_unix: unix_now_secs(),
        })
    }
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_unstable_by(|x, y| x.total_cmp(y));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn quarantine_corrupt_tune_file(path: &Path) -> std::io::Result<PathBuf> {
    let mut os = path.as_os_str().to_os_string();
    os.push(".corrupt");
    let dest = PathBuf::from(os);
    fs::rename(path, &dest)?;
    Ok(dest)
}

fn lock_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

struct TuneFlockGuard {
    file: fs::File,
}

impl Drop for TuneFlockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

fn acquire_tune_flock(path: &Path) -> std::io::Result<TuneFlockGuard> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let lpath = lock_path_for(path);
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lpath)?;
    #[cfg(unix)]
    {
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(TuneFlockGuard { file })
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".{}.{seq}.tmp", std::process::id()));
    let tmp_path = PathBuf::from(tmp_os);
    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

fn read_existing_shape_tunings_unlocked(path: &Path) -> BTreeMap<String, ShapeTuningEntry> {
    let Ok(raw) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return BTreeMap::new();
    };
    val.get("shape_tunings")
        .and_then(|st| serde_json::from_value::<BTreeMap<String, ShapeTuningEntry>>(st.clone()).ok())
        .unwrap_or_default()
}

/// `flock`-safe incremental JSON store for per-`(fmt, N, K, M-band)` shape tuning entries in
/// `~/.cache/pewter/tune_<chip>.json`, with automatic quarantine of corrupt cache files to
/// `.corrupt` and full preservation of legacy [`ChipTuneProfile`] fields.
#[derive(Debug, Clone)]
pub struct ShapeTuningStore {
    path: PathBuf,
}

impl ShapeTuningStore {
    pub fn for_chip(chip_name: &str) -> Self {
        Self {
            path: default_tune_profile_path(chip_name),
        }
    }

    pub fn with_path(path: PathBuf) -> Self {
        Self { path }
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load all persisted [`ShapeTuningEntry`] records under `flock`.
    /// If the cache file contains corrupt JSON, automatically quarantines it to `<path>.corrupt`
    /// and returns an empty map cleanly.
    pub fn load_entries(&self) -> anyhow::Result<BTreeMap<String, ShapeTuningEntry>> {
        if !self.path.is_file() {
            return Ok(BTreeMap::new());
        }
        let _lock = acquire_tune_flock(&self.path)?;
        if !self.path.is_file() {
            return Ok(BTreeMap::new());
        }
        let raw = fs::read_to_string(&self.path)?;
        let val: serde_json::Value = match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) if v.is_object() => v,
            _ => {
                let _ = quarantine_corrupt_tune_file(&self.path);
                return Ok(BTreeMap::new());
            }
        };
        let Some(st_val) = val.get("shape_tunings") else {
            return Ok(BTreeMap::new());
        };
        match serde_json::from_value::<BTreeMap<String, ShapeTuningEntry>>(st_val.clone()) {
            Ok(map) => Ok(map),
            Err(_) => {
                let _ = quarantine_corrupt_tune_file(&self.path);
                Ok(BTreeMap::new())
            }
        }
    }

    /// Atomically merge `updates` into `self.path` under an exclusive `flock`, preserving all
    /// existing `ChipTuneProfile` and unrelated `shape_tunings` entries. If the existing file is
    /// corrupt JSON, quarantines it to `<path>.corrupt` first and writes a clean merged file.
    /// Returns the total number of `shape_tunings` entries stored after merge.
    pub fn merge_entries(&self, updates: &[ShapeTuningEntry]) -> anyhow::Result<usize> {
        let _lock = acquire_tune_flock(&self.path)?;

        let mut root_obj: serde_json::Map<String, serde_json::Value> = if self.path.is_file() {
            match fs::read_to_string(&self.path)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            {
                Some(serde_json::Value::Object(map)) => map,
                _ => {
                    let _ = quarantine_corrupt_tune_file(&self.path);
                    serde_json::Map::new()
                }
            }
        } else {
            serde_json::Map::new()
        };

        let mut entries: BTreeMap<String, ShapeTuningEntry> = match root_obj.get("shape_tunings") {
            Some(st_val) => {
                match serde_json::from_value::<BTreeMap<String, ShapeTuningEntry>>(st_val.clone()) {
                    Ok(map) => map,
                    Err(_) => {
                        if self.path.is_file() {
                            let _ = quarantine_corrupt_tune_file(&self.path);
                        }
                        root_obj.clear();
                        BTreeMap::new()
                    }
                }
            }
            None => BTreeMap::new(),
        };

        for entry in updates {
            let k = entry.key.canonical_key();
            let should_write = match entries.get(&k) {
                Some(existing) => entry.updated_unix >= existing.updated_unix,
                None => true,
            };
            if should_write {
                entries.insert(k, entry.clone());
            }
        }

        let total = entries.len();
        root_obj.insert("shape_tunings".to_string(), serde_json::to_value(&entries)?);
        let serialized = serde_json::to_string_pretty(&serde_json::Value::Object(root_obj))?;
        write_file_atomic(&self.path, serialized.as_bytes())?;
        Ok(total)
    }

    /// Look up one persisted shape tuning entry by `(fmt, N, K, M-band)`.
    pub fn lookup(&self, key: &ShapeTuningKey) -> Option<ShapeTuningEntry> {
        let map = self.load_entries().ok()?;
        map.get(&key.canonical_key()).cloned()
    }
}

// =============================================================================
// Draft-First Bounded SLRU Budget Reservation (`OraLLMCompress/ora-vllm` `draft_reserve.py`)
// =============================================================================

/// Result of reserving speculative drafter memory first out of a bounded SLRU budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftBudgetAllocation {
    pub total_budget_mib: usize,
    pub draft_reserved_mib: usize,
    pub target_slru_budget_mib: usize,
    /// `true` iff the full `draft_footprint_mib` fits resident without ever spilling the drafter.
    pub draft_fully_resident: bool,
}

/// Reserve speculative drafter memory **first** out of a bounded SLRU budget (`total_budget_mib`)
/// while respecting the target model's minimum SLRU floor (`min_target_mib`), so drafters stay
/// 100% resident and never spill to NVMe (`OraLLMCompress/ora-vllm` `draft_reserve.py`).
///
/// Invariants:
/// - `draft_reserved_mib + target_slru_budget_mib == total_budget_mib`,
/// - `draft_reserved_mib <= draft_footprint_mib`,
/// - Whenever `total_budget_mib >= draft_footprint_mib + min_target_mib`,
///   `draft_reserved_mib == draft_footprint_mib`, `draft_fully_resident == true`, and
///   `target_slru_budget_mib == total_budget_mib - draft_footprint_mib >= min_target_mib`.
pub fn reserve_draft_budget_first(
    total_budget_mib: usize,
    draft_footprint_mib: usize,
    min_target_mib: usize,
) -> DraftBudgetAllocation {
    let effective_min_target = min_target_mib.min(total_budget_mib);
    let avail_for_draft = total_budget_mib.saturating_sub(effective_min_target);
    if draft_footprint_mib <= avail_for_draft {
        DraftBudgetAllocation {
            total_budget_mib,
            draft_reserved_mib: draft_footprint_mib,
            target_slru_budget_mib: total_budget_mib - draft_footprint_mib,
            draft_fully_resident: true,
        }
    } else {
        DraftBudgetAllocation {
            total_budget_mib,
            draft_reserved_mib: avail_for_draft,
            target_slru_budget_mib: effective_min_target,
            draft_fully_resident: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chip_slug_normalizes_apple_silicon_names() {
        assert_eq!(chip_slug("Apple M1 Pro"), "apple_m1_pro");
        assert_eq!(chip_slug("Apple M4 Max"), "apple_m4_max");
    }

    #[test]
    fn tune_profile_deserializes_legacy_json_and_roundtrips_ane_fields() {
        // Legacy profile JSON without `ane_split_pct` or `ane_gpu_probe_ms` must default to None.
        let legacy_json = r#"{
            "chip_name": "Apple M3 Max",
            "gpu_cores": 40,
            "prefill_chunk_size": 512,
            "adaptive_draft": true,
            "recommended_engram": "ssd",
            "recommended_embed": "ssd",
            "pp512_chunk256_tps": 900.0,
            "pp512_chunk512_tps": 1150.0,
            "dflash_adaptive_tps": 85.0,
            "dflash_fixed8_tps": 80.0
        }"#;
        let legacy: ChipTuneProfile = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy.ane_split_pct, None);
        assert_eq!(legacy.ane_gpu_probe_ms, None);

        // Updated profile with ANE calibration probe fields round-trips intact.
        let mut with_ane = legacy;
        with_ane.ane_split_pct = Some(37);
        with_ane.ane_gpu_probe_ms = Some(12.45);
        let serialized = serde_json::to_string(&with_ane).unwrap();
        let decoded: ChipTuneProfile = serde_json::from_str(&serialized).unwrap();
        assert_eq!(decoded.ane_split_pct, Some(37));
        assert_eq!(decoded.ane_gpu_probe_ms, Some(12.45));
    }

    struct ScratchDirGuard(PathBuf);

    impl Drop for ScratchDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn abba_noise_gate_enforces_1_5_pct_median_win_and_cancels_linear_drift() {
        let gate = AbbaNoiseGate::default();
        assert_eq!(gate.min_gain_pct, DEFAULT_ABBA_MIN_GAIN_PCT);

        // 1. Sub-noise 1.0% improvement is rejected (< 1.5% threshold).
        let sub = gate.evaluate(&[100.0, 100.0, 100.0, 100.0], &[99.0, 99.0, 99.0, 99.0]);
        assert!(!sub.accepted);
        assert!((sub.gain_pct - 1.0).abs() < 1e-6);

        // 2. Regression is rejected.
        let reg = gate.evaluate(&[100.0; 4], &[105.0; 4]);
        assert!(!reg.accepted);
        assert!(reg.gain_pct < 0.0);

        // 3. Genuine >= 1.5% median win is accepted.
        let win = gate.evaluate(&[100.0, 102.0, 100.0, 101.0], &[98.0, 98.5, 97.5, 98.0]);
        assert!(win.accepted);
        assert!(win.gain_pct >= 1.5);

        // 4. Interleaved ABBA run cancels linear thermal drift cleanly.
        let mut step = 0usize;
        let mut a_call = || {
            step += 1;
            100.0 + (step as f64) * 0.5 // thermal drift +0.5us per sample
        };
        let mut b_step = 0usize;
        let mut b_call = || {
            b_step += 1;
            95.0 + (b_step as f64) * 0.5 // genuine ~5% speedup under identical drift
        };
        let abba_verdict = gate.run_abba(4, &mut a_call, &mut b_call);
        assert!(abba_verdict.accepted);
        assert_eq!(abba_verdict.pairs_evaluated, 8);
        assert!(abba_verdict.gain_pct > 4.0);
    }

    #[test]
    fn shape_tuning_store_flock_merge_preserves_profile_and_quarantines_corrupt() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("tune_store_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let path = dir.join("tune_apple_m4_max.json");
        let store = ShapeTuningStore::with_path(path.clone());

        // 1. Save ChipTuneProfile, then incrementally merge two distinct shape entries
        //    from concurrent threads -> both shape entries AND ChipTuneProfile survive!
        let profile = ChipTuneProfile {
            chip_name: "Apple M4 Max".to_string(),
            gpu_cores: 40,
            prefill_chunk_size: 512,
            adaptive_draft: true,
            recommended_engram: "metal_nocopy".to_string(),
            recommended_embed: "metal".to_string(),
            pp512_chunk256_tps: 1200.0,
            pp512_chunk512_tps: 1550.0,
            dflash_adaptive_tps: 110.0,
            dflash_fixed8_tps: 102.0,
            ane_split_pct: Some(25),
            ane_gpu_probe_ms: Some(8.5),
        };
        save_tune_profile(&path, &profile).unwrap();

        let key_a = ShapeTuningKey::from_m("q4_g64", 4096, 4096, 1);
        let key_b = ShapeTuningKey::from_m("q8_g64", 2048, 8192, 64);
        assert_eq!(key_a.m_band, MBand::M1);
        assert_eq!(key_b.m_band, MBand::M33To128);
        assert_eq!(key_a.canonical_key(), "q4_g64:4096:4096:m1");
        assert_eq!(key_b.canonical_key(), "q8_g64:2048:8192:m33_128");

        let entry_a = ShapeTuningEntry {
            key: key_a.clone(),
            winner_kernel: "gemv_q4_g64_v2".to_string(),
            baseline_kernel: "gemv_q4_g64_v1".to_string(),
            winner_median_us: 42.0,
            baseline_median_us: 48.0,
            gain_pct: 12.5,
            samples: 8,
            updated_unix: 1_700_000_001,
        };
        let entry_b = ShapeTuningEntry {
            key: key_b.clone(),
            winner_kernel: "gemm_q8_g64_simd".to_string(),
            baseline_kernel: "gemm_q8_g64_base".to_string(),
            winner_median_us: 180.0,
            baseline_median_us: 200.0,
            gain_pct: 10.0,
            samples: 8,
            updated_unix: 1_700_000_002,
        };

        let store_t1 = store.clone();
        let store_t2 = store.clone();
        let ea = entry_a.clone();
        let eb = entry_b.clone();
        let t1 = std::thread::spawn(move || store_t1.merge_entries(&[ea]).unwrap());
        let t2 = std::thread::spawn(move || store_t2.merge_entries(&[eb]).unwrap());
        t1.join().unwrap();
        t2.join().unwrap();

        let loaded = store.load_entries().unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(store.lookup(&key_a), Some(entry_a.clone()));
        assert_eq!(store.lookup(&key_b), Some(entry_b));

        // Legacy ChipTuneProfile fields must remain completely intact!
        let prof_after = load_tune_profile_from_path(&path).expect("profile must survive merge");
        assert_eq!(prof_after.chip_name, "Apple M4 Max");
        assert_eq!(prof_after.gpu_cores, 40);
        assert_eq!(prof_after.ane_split_pct, Some(25));

        // Re-saving ChipTuneProfile must also preserve merged shape_tunings!
        save_tune_profile(&path, &profile).unwrap();
        assert_eq!(store.load_entries().unwrap().len(), 2);

        // 2. Corrupt JSON cache is automatically quarantined to `<path>.corrupt` and recovered.
        fs::write(&path, b"{ corrupt json !!!").unwrap();
        let recovered = store.load_entries().unwrap();
        assert!(recovered.is_empty());
        let mut corrupt_os = path.as_os_str().to_os_string();
        corrupt_os.push(".corrupt");
        let corrupt_path = PathBuf::from(corrupt_os);
        assert!(corrupt_path.is_file(), "corrupt tune file must be quarantined to .corrupt");
        assert!(!path.exists(), "corrupt original must be moved away");

        // Subsequent merge into freshly recovered store succeeds cleanly.
        assert_eq!(store.merge_entries(&[entry_a.clone()]).unwrap(), 1);
        assert_eq!(store.lookup(&key_a), Some(entry_a));
    }

    #[test]
    fn reserve_draft_budget_first_never_spills_drafter_when_target_floor_fits() {
        // Ample budget: 12 GiB total, 1.5 GiB drafter, 4 GiB min target -> drafter gets full 1.5 GiB.
        let alloc = reserve_draft_budget_first(12_288, 1_536, 4_096);
        assert_eq!(alloc.draft_reserved_mib, 1_536);
        assert_eq!(alloc.target_slru_budget_mib, 10_752);
        assert!(alloc.draft_fully_resident);
        assert_eq!(
            alloc.draft_reserved_mib + alloc.target_slru_budget_mib,
            alloc.total_budget_mib
        );

        // Exact fit: total == draft + min_target -> drafter still 100% resident.
        let exact = reserve_draft_budget_first(5_632, 1_536, 4_096);
        assert_eq!(exact.draft_reserved_mib, 1_536);
        assert_eq!(exact.target_slru_budget_mib, 4_096);
        assert!(exact.draft_fully_resident);

        // Tight budget below `draft + min_target`: target floor is protected and draft_fully_resident=false.
        let tight = reserve_draft_budget_first(4_608, 1_536, 4_096);
        assert_eq!(tight.target_slru_budget_mib, 4_096);
        assert_eq!(tight.draft_reserved_mib, 512);
        assert!(!tight.draft_fully_resident);
        assert_eq!(
            tight.draft_reserved_mib + tight.target_slru_budget_mib,
            tight.total_budget_mib
        );

        // Zero drafter footprint -> 100% goes to target SLRU.
        let no_draft = reserve_draft_budget_first(8_192, 0, 2_048);
        assert_eq!(no_draft.draft_reserved_mib, 0);
        assert_eq!(no_draft.target_slru_budget_mib, 8_192);
        assert!(no_draft.draft_fully_resident);
    }
}
