//! Per-chip Apple Silicon auto-tuner (`pups tune`), inspired by `incoai/splash`'s
//! hardware-specific tuning workflow.
//!
//! Benchmarks key runtime knobs on the user's actual Apple Silicon chip (`M1 / M2 / M3 / M4 / M5`)
//! and saves the fastest configuration to `~/.cache/pewter/tune_<chip_slug>.json`.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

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
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(profile)?;
    std::fs::write(path, json)?;
    Ok(())
}

pub fn load_tune_profile(chip_name: &str) -> Option<ChipTuneProfile> {
    let path = default_tune_profile_path(chip_name);
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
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
}
