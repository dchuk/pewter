//! Human-friendly named configuration presets for `pewter` (`--pups-low-ram`, `--pups_low_ram`,
//! `--preset glimmer-low-ram`, etc.) plus local model auto-discovery for the TUI model picker.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Args, ValueEnum};

use crate::glimmer;
use crate::neutrino;

/// Supported model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    PackOfPups,
    MuseGlimmer,
    Neutrino2,
}

impl ModelFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::PackOfPups => "Pack-of-Pups 35B MoE",
            Self::MuseGlimmer => "Muse Glimmer 1.5-30B",
            Self::Neutrino2 => "Neutrino-2 26.4B",
        }
    }
}

/// Curated, named model + hardware presets so users never need to memorize low-level flag combos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PresetId {
    /// Pack-of-Pups Q8+DF4 resident (~12.0 GB Metal, ~67 tok/s mean on M1 Pro)
    #[value(name = "pups-fast", alias = "pups_fast")]
    PupsFast,
    /// Pack-of-Pups Q4H/Q6 4 GiB SLRU (~6.0 GB Metal, ~37-45 tok/s on M1 Pro)
    #[value(name = "pups-balanced", alias = "pups_balanced")]
    PupsBalanced,
    /// Pack-of-Pups Q4H 1.5 GiB SLRU (~3.3 GB Metal / 2.0 GB Phys, ~30 tok/s on M1 Pro)
    #[value(name = "pups-low-ram", alias = "pups_low_ram")]
    PupsLowRam,
    /// Pack-of-Pups Q4H 1 GiB SLRU (~2.7 GB Metal / 1.4 GB Phys, ~27 tok/s on M1 Pro)
    #[value(name = "pups-ultra-low", alias = "pups_ultra_low")]
    PupsUltraLow,
    /// Muse Glimmer 1.5-30B Resident + DFlash-2 Tree (~16.8 GB Metal, ~14.7 tok/s on M1 Pro)
    #[value(name = "glimmer-fast", alias = "glimmer_fast")]
    GlimmerFast,
    /// Muse Glimmer 1.5-30B 8 GiB NVMe layer streaming + DFlash-2 (~11.1 GB Metal / 0.9 GB Phys, ~10.3 tok/s)
    #[value(name = "glimmer-low-ram", alias = "glimmer_low_ram")]
    GlimmerLowRam,
    /// Neutrino-2 26.4B k4v2 + EAGLE-3 Tree16, 32K ctx (~5.5 GB RAM, ~30 tok/s on M1 Pro)
    #[value(name = "neutrino-fast", alias = "neutrino_fast")]
    NeutrinoFast,
    /// Neutrino-2 26.4B k3v2 + block-skipping, 32K ctx (~5.4 GB RAM, smallest KV footprint)
    #[value(name = "neutrino-compact", alias = "neutrino_compact")]
    NeutrinoCompact,
}

/// Static metadata & defaults for a [`PresetId`].
#[derive(Debug, Clone, Copy)]
pub struct PresetSpec {
    pub id: PresetId,
    pub slug: &'static str,
    pub flag: &'static str,
    pub family: ModelFamily,
    pub title: &'static str,
    pub mode_tag: &'static str,
    pub ram_summary: &'static str,
    pub speed_summary: &'static str,
    pub description: &'static str,
    pub min_system_ram_gb: u32,
    pub dflash: bool,
    pub engram: &'static str,
    pub embed: &'static str,
    pub expert_cache_mib: Option<usize>,
    pub layer_cache_mib: Option<usize>,
    pub kv_mode: Option<&'static str>,
    pub kv_blk_skip: bool,
    pub default_max_seq: usize,
    pub prefer_q4h: bool,
}

pub const ALL_PRESETS: &[PresetSpec] = &[
    PresetSpec {
        id: PresetId::PupsFast,
        slug: "pups-fast",
        flag: "--pups-fast",
        family: ModelFamily::PackOfPups,
        title: "Pack-of-Pups 35B MoE",
        mode_tag: "Fast · Resident Q8 + DFlash-2",
        ram_summary: "~12.0 GB Metal",
        speed_summary: "67 tok/s mean · 406 tok/s pp",
        description: "Lossless Q8 dense + ternary MoE resident in unified memory. Best coding accuracy & top speed on 24–32+ GB Macs.",
        min_system_ram_gb: 24,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: None,
        layer_cache_mib: None,
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 8192,
        prefer_q4h: false,
    },
    PresetSpec {
        id: PresetId::PupsBalanced,
        slug: "pups-balanced",
        flag: "--pups-balanced",
        family: ModelFamily::PackOfPups,
        title: "Pack-of-Pups 35B MoE",
        mode_tag: "Balanced · 4 GiB SLRU + DFlash-2",
        ram_summary: "~6.0 GB Metal",
        speed_summary: "37–45 tok/s · 381 tok/s pp",
        description: "4 GiB dual-decay SLRU expert cache with 40 KB warm-start profile. Great fit for 16 GB Macs.",
        min_system_ram_gb: 16,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: Some(4096),
        layer_cache_mib: None,
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 4096,
        prefer_q4h: true,
    },
    PresetSpec {
        id: PresetId::PupsLowRam,
        slug: "pups-low-ram",
        flag: "--pups-low-ram",
        family: ModelFamily::PackOfPups,
        title: "Pack-of-Pups 35B MoE",
        mode_tag: "Low RAM · 1.5 GiB SLRU + DFlash-2",
        ram_summary: "~3.3 GB Metal / 2.0 GB Phys",
        speed_summary: "30 tok/s · 378 tok/s pp",
        description: "3.4 GB tier streaming MoE + Engram + embeddings via F_NOCACHE NVMe. Runs comfortably alongside heavy apps on 8–16 GB Macs.",
        min_system_ram_gb: 8,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: Some(1536),
        layer_cache_mib: None,
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 4096,
        prefer_q4h: true,
    },
    PresetSpec {
        id: PresetId::PupsUltraLow,
        slug: "pups-ultra-low",
        flag: "--pups-ultra-low",
        family: ModelFamily::PackOfPups,
        title: "Pack-of-Pups 35B MoE",
        mode_tag: "Ultra-Low RAM · 1 GiB SLRU + DFlash-2",
        ram_summary: "~2.7 GB Metal / 1.4 GB Phys",
        speed_summary: "27 tok/s · 404 tok/s pp1024",
        description: "Minimum-RAM 35B MoE mode with persistent 40 KB expert warm-start profile. Ideal for base 8 GB Macs.",
        min_system_ram_gb: 8,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: Some(1024),
        layer_cache_mib: None,
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 4096,
        prefer_q4h: true,
    },
    PresetSpec {
        id: PresetId::GlimmerFast,
        slug: "glimmer-fast",
        flag: "--glimmer-fast",
        family: ModelFamily::MuseGlimmer,
        title: "Muse Glimmer 1.5-30B",
        mode_tag: "Fast · Resident Q4_K + DFlash-2 Tree",
        ram_summary: "~16.8 GB Metal / 0.4 GB Phys",
        speed_summary: "14.7 tok/s · 63 tok/s pp",
        description: "All 52 dense layers pinned zero-copy with Spine-First DFlash-2 draft-tree verification. Best on 24–32+ GB Macs.",
        min_system_ram_gb: 24,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: None,
        layer_cache_mib: None,
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 4096,
        prefer_q4h: false,
    },
    PresetSpec {
        id: PresetId::GlimmerLowRam,
        slug: "glimmer-low-ram",
        flag: "--glimmer-low-ram",
        family: ModelFamily::MuseGlimmer,
        title: "Muse Glimmer 1.5-30B",
        mode_tag: "Low RAM · 8 GiB NVMe Stream + DFlash-2",
        ram_summary: "~11.1 GB Metal / 0.9 GB Phys",
        speed_summary: "10.3 tok/s · 59 tok/s pp",
        description: "29/52 layers pinned + 519 MiB double-buffered NVMe staging with DFlash-2 (3.75x vs standalone). Fits 16 GB Macs.",
        min_system_ram_gb: 16,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: None,
        layer_cache_mib: Some(8192),
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 4096,
        prefer_q4h: false,
    },
    PresetSpec {
        id: PresetId::NeutrinoFast,
        slug: "neutrino-fast",
        flag: "--neutrino-fast",
        family: ModelFamily::Neutrino2,
        title: "Neutrino-2 26.4B",
        mode_tag: "Fast · k4v2 + EAGLE-3 Tree16 (32K)",
        ram_summary: "~5.5 GB Resident",
        speed_summary: "30.0 tok/s · 201 tok/s pp",
        description: "Compressed looped 26.4B reasoning model with 32K context, 0.08 s load, and Fermion-KV k4v2. Powered by Neutrino, Fermion Research.",
        min_system_ram_gb: 16,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: None,
        layer_cache_mib: None,
        kv_mode: Some("k4v2"),
        kv_blk_skip: false,
        default_max_seq: 32768,
        prefer_q4h: false,
    },
    PresetSpec {
        id: PresetId::NeutrinoCompact,
        slug: "neutrino-compact",
        flag: "--neutrino-compact",
        family: ModelFamily::Neutrino2,
        title: "Neutrino-2 26.4B",
        mode_tag: "Compact KV · k3v2 + Block-Skip (32K)",
        ram_summary: "~5.4 GB Resident (-42 MB KV)",
        speed_summary: "~30 tok/s · 201 tok/s pp",
        description: "Lowest-RAM 32K Neutrino-2 setup with k3v2 KV compression and Fermion-KV block skipping. Powered by Neutrino, Fermion Research.",
        min_system_ram_gb: 8,
        dflash: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: None,
        layer_cache_mib: None,
        kv_mode: Some("k3v2"),
        kv_blk_skip: true,
        default_max_seq: 32768,
        prefer_q4h: false,
    },
];

impl PresetId {
    pub fn spec(self) -> &'static PresetSpec {
        ALL_PRESETS
            .iter()
            .find(|p| p.id == self)
            .expect("all PresetId variants exist in ALL_PRESETS")
    }
}

/// Flattened CLI preset flags shared by `generate`, `chat`, `bench`, `serve`, and `launch`.
/// Supports both `--preset <name>` and direct convenience flags (`--pups-low-ram` / `--pups_low_ram`).
#[derive(Args, Clone, Debug, Default)]
pub struct PresetArgs {
    /// Named model + RAM preset (e.g. `pups-fast`, `pups-low-ram`, `glimmer-low-ram`, `neutrino-fast`)
    #[arg(long, value_enum)]
    pub preset: Option<PresetId>,

    /// Shorthand for `--preset pups-fast` (Pack-of-Pups Q8+DF4 resident, ~12 GB)
    #[arg(long = "pups-fast", alias = "pups_fast")]
    pub pups_fast: bool,

    /// Shorthand for `--preset pups-balanced` (Pack-of-Pups 4 GiB SLRU, ~6 GB)
    #[arg(long = "pups-balanced", alias = "pups_balanced")]
    pub pups_balanced: bool,

    /// Shorthand for `--preset pups-low-ram` (Pack-of-Pups 1.5 GiB SLRU, ~3.3 GB)
    #[arg(long = "pups-low-ram", alias = "pups_low_ram")]
    pub pups_low_ram: bool,

    /// Shorthand for `--preset pups-ultra-low` (Pack-of-Pups 1 GiB SLRU, ~2.7 GB)
    #[arg(long = "pups-ultra-low", alias = "pups_ultra_low")]
    pub pups_ultra_low: bool,

    /// Shorthand for `--preset glimmer-fast` (Muse Glimmer 1.5-30B resident, ~16.8 GB)
    #[arg(long = "glimmer-fast", alias = "glimmer_fast")]
    pub glimmer_fast: bool,

    /// Shorthand for `--preset glimmer-low-ram` (Muse Glimmer 1.5-30B 8 GiB NVMe stream, ~11 GB)
    #[arg(long = "glimmer-low-ram", alias = "glimmer_low_ram")]
    pub glimmer_low_ram: bool,

    /// Shorthand for `--preset neutrino-fast` (Neutrino-2 26.4B k4v2 + EAGLE-3, ~5.5 GB)
    #[arg(long = "neutrino-fast", alias = "neutrino_fast")]
    pub neutrino_fast: bool,

    /// Shorthand for `--preset neutrino-compact` (Neutrino-2 26.4B k3v2 + block-skip, ~5.4 GB)
    #[arg(long = "neutrino-compact", alias = "neutrino_compact")]
    pub neutrino_compact: bool,
}

impl PresetArgs {
    /// Resolve the single selected preset (if any), rejecting conflicting multi-preset flags.
    pub fn resolve(&self) -> Result<Option<PresetId>> {
        let mut chosen: Vec<PresetId> = Vec::new();
        if let Some(p) = self.preset {
            chosen.push(p);
        }
        let pairs = [
            (self.pups_fast, PresetId::PupsFast),
            (self.pups_balanced, PresetId::PupsBalanced),
            (self.pups_low_ram, PresetId::PupsLowRam),
            (self.pups_ultra_low, PresetId::PupsUltraLow),
            (self.glimmer_fast, PresetId::GlimmerFast),
            (self.glimmer_low_ram, PresetId::GlimmerLowRam),
            (self.neutrino_fast, PresetId::NeutrinoFast),
            (self.neutrino_compact, PresetId::NeutrinoCompact),
        ];
        for (flag, id) in pairs {
            if flag && !chosen.contains(&id) {
                chosen.push(id);
            }
        }
        if chosen.len() > 1 {
            let names: Vec<&str> = chosen.iter().map(|p| p.spec().slug).collect();
            bail!(
                "Multiple conflicting presets specified ({}); pick only one.",
                names.join(", ")
            );
        }
        Ok(chosen.into_iter().next())
    }
}

/// Discover the best local `.pupbin` file for a Pack-of-Pups preset.
pub fn discover_pupbin_for_preset(prefer_q4h: bool) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dirs = [
        PathBuf::from(&home).join(".cache").join("pewter"),
        PathBuf::from(home).join(".cache").join("pups-metal"),
    ];
    let preferred_names: &[&str] = if prefer_q4h {
        &[
            "pack-of-pups-q4h-df4.pupbin",
            "pack-of-pups-q4h.pupbin",
            "pack-of-pups-q6-df4.pupbin",
            "pack-of-pups-q8-df4.pupbin",
            "pack-of-pups.pupbin",
        ]
    } else {
        &[
            "pack-of-pups-q8-df4.pupbin",
            "pack-of-pups.pupbin",
            "pack-of-pups-q6-df4.pupbin",
            "pack-of-pups-q4h-df4.pupbin",
            "pack-of-pups-q4h.pupbin",
        ]
    };

    for name in preferred_names {
        for dir in &dirs {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Resolve the concrete model path (or model shortcut) for a preset, plus whether weights are locally installed.
pub fn resolve_preset_model(spec: &PresetSpec) -> (PathBuf, bool) {
    match spec.family {
        ModelFamily::PackOfPups => {
            if let Some(p) = discover_pupbin_for_preset(spec.prefer_q4h) {
                (p, true)
            } else {
                let fallback = if spec.prefer_q4h {
                    PathBuf::from("pack-of-pups-q4h.pupbin")
                } else {
                    PathBuf::from("pack-of-pups.pupbin")
                };
                (fallback, false)
            }
        }
        ModelFamily::MuseGlimmer => {
            if let Some(p) = glimmer::default_glimmer_gguf_path() {
                (p, true)
            } else {
                (PathBuf::from("glimmer"), false)
            }
        }
        ModelFamily::Neutrino2 => {
            if let Some(p) = neutrino::default_neutrino_weights_path() {
                (p, true)
            } else {
                (PathBuf::from("neutrino"), false)
            }
        }
    }
}

/// Effective runtime parameters after overlaying a preset with any explicit CLI overrides.
#[derive(Debug, Clone)]
pub struct ResolvedRunConfig {
    pub model_path: PathBuf,
    pub preset: Option<PresetId>,
    pub dflash: bool,
    pub engram: String,
    pub embed: String,
    pub expert_cache_mib: Option<usize>,
    pub layer_cache_mib: Option<usize>,
    pub kv_mode: Option<String>,
    pub kv_blk_skip: bool,
    pub max_seq: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn apply_preset_overrides(
    explicit_model: Option<PathBuf>,
    preset: Option<PresetId>,
    default_model: &Path,
    cli_dflash: bool,
    cli_engram: &str,
    cli_embed: &str,
    cli_expert_cache_mib: Option<usize>,
    cli_layer_cache_mib: Option<usize>,
    cli_kv_mode: Option<String>,
    cli_kv_blk_skip: bool,
    cli_max_seq: Option<usize>,
    fallback_max_seq: usize,
) -> ResolvedRunConfig {
    if let Some(pid) = preset {
        let spec = pid.spec();
        let (preset_path, _) = resolve_preset_model(spec);
        let model_path = explicit_model.unwrap_or(preset_path);
        ResolvedRunConfig {
            model_path,
            preset: Some(pid),
            dflash: cli_dflash || spec.dflash,
            engram: if cli_engram != "ssd" {
                cli_engram.to_string()
            } else {
                spec.engram.to_string()
            },
            embed: if cli_embed != "ssd" {
                cli_embed.to_string()
            } else {
                spec.embed.to_string()
            },
            expert_cache_mib: cli_expert_cache_mib.or(spec.expert_cache_mib),
            layer_cache_mib: cli_layer_cache_mib.or(spec.layer_cache_mib),
            kv_mode: cli_kv_mode.or_else(|| spec.kv_mode.map(ToString::to_string)),
            kv_blk_skip: cli_kv_blk_skip || spec.kv_blk_skip,
            max_seq: cli_max_seq.unwrap_or(spec.default_max_seq),
        }
    } else {
        ResolvedRunConfig {
            model_path: explicit_model.unwrap_or_else(|| default_model.to_path_buf()),
            preset: None,
            dflash: cli_dflash,
            engram: cli_engram.to_string(),
            embed: cli_embed.to_string(),
            expert_cache_mib: cli_expert_cache_mib,
            layer_cache_mib: cli_layer_cache_mib,
            kv_mode: cli_kv_mode,
            kv_blk_skip: cli_kv_blk_skip,
            max_seq: cli_max_seq.unwrap_or(fallback_max_seq),
        }
    }
}

/// Print a human-readable summary of all named presets and their local install status.
pub fn print_presets_table() {
    println!("pewter Named Config Presets (pass as `--<name>`, `--<name_with_underscores>`, or `--preset <name>`)");
    println!("========================================================================================================");
    println!(
        "{:<18} {:<10} {:<26} {:<28} {}",
        "FLAG", "STATUS", "RAM FOOTPRINT", "M1 PRO REFERENCE", "MODE"
    );
    println!("--------------------------------------------------------------------------------------------------------");
    for spec in ALL_PRESETS {
        let (_, installed) = resolve_preset_model(spec);
        let status = if installed { "[READY]" } else { "[MISSING]" };
        println!(
            "{:<18} {:<10} {:<26} {:<28} {} — {}",
            spec.flag, status, spec.ram_summary, spec.speed_summary, spec.title, spec.mode_tag
        );
    }
    println!("========================================================================================================");
    println!("Examples:");
    println!("  pewter serve --pups-low-ram --tui         # or --pups_low_ram");
    println!("  pewter chat --glimmer-low-ram");
    println!("  pewter launch claude --neutrino-fast");
    println!("  pewter                                    # interactive TUI model & mode picker");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_resolution_and_conflict_detection() {
        let empty = PresetArgs::default();
        assert_eq!(empty.resolve().unwrap(), None);

        let single = PresetArgs {
            pups_low_ram: true,
            ..Default::default()
        };
        assert_eq!(single.resolve().unwrap(), Some(PresetId::PupsLowRam));

        // Duplicate identical preset via `--preset` + shorthand is allowed.
        let same = PresetArgs {
            preset: Some(PresetId::PupsLowRam),
            pups_low_ram: true,
            ..Default::default()
        };
        assert_eq!(same.resolve().unwrap(), Some(PresetId::PupsLowRam));

        // Conflicting presets must return an error.
        let conflict = PresetArgs {
            pups_low_ram: true,
            glimmer_fast: true,
            ..Default::default()
        };
        assert!(conflict.resolve().is_err());
    }

    #[test]
    fn preset_overrides_respect_explicit_flags() {
        let resolved = apply_preset_overrides(
            None,
            Some(PresetId::PupsLowRam),
            Path::new("default.pupbin"),
            false,
            "ssd",
            "ssd",
            None,
            None,
            None,
            false,
            None,
            4096,
        );
        assert!(resolved.dflash);
        assert_eq!(resolved.expert_cache_mib, Some(1536));
        assert_eq!(resolved.max_seq, 4096);

        // Explicit expert_cache_mib and max_seq must override preset defaults.
        let overridden = apply_preset_overrides(
            Some(PathBuf::from("/custom/model.pupbin")),
            Some(PresetId::PupsLowRam),
            Path::new("default.pupbin"),
            false,
            "mmap",
            "ssd",
            Some(2048),
            None,
            None,
            false,
            Some(8192),
            4096,
        );
        assert_eq!(overridden.model_path, PathBuf::from("/custom/model.pupbin"));
        assert_eq!(overridden.engram, "mmap");
        assert_eq!(overridden.expert_cache_mib, Some(2048));
        assert_eq!(overridden.max_seq, 8192);
    }

    #[test]
    fn neutrino_preset_sets_32k_and_kv_mode() {
        let resolved = apply_preset_overrides(
            None,
            Some(PresetId::NeutrinoCompact),
            Path::new("default.pupbin"),
            false,
            "ssd",
            "ssd",
            None,
            None,
            None,
            false,
            None,
            4096,
        );
        assert_eq!(resolved.max_seq, 32768);
        assert_eq!(resolved.kv_mode.as_deref(), Some("k3v2"));
        assert!(resolved.kv_blk_skip);
    }
}
