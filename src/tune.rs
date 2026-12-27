//! Per-chip Apple Silicon auto-tuner (`pups tune`), inspired by `incoai/splash`'s
//! hardware-specific tuning workflow.
//!
//! Benchmarks key runtime knobs on the user's actual Apple Silicon chip (`M1 / M2 / M3 / M4 / M5`)
//! and saves the fastest configuration to `~/.cache/pups-metal/tune_<chip_slug>.json`.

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
        .map(|h| PathBuf::from(h).join(".cache").join("pups-metal"))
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
}
