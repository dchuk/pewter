//! Human-friendly named configuration presets for `pewter` (`--pups-low-ram`, `--pups_low_ram`,
//! `--preset glimmer-low-ram`, etc.) plus local model auto-discovery for the TUI model picker.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Args, ValueEnum};
use serde::Serialize;

use crate::glimmer;
use crate::inkling;
use crate::nemochonk;
use crate::neutrino;
use crate::sysmon::SysMonitor;

/// Supported model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    PackOfPups,
    MuseGlimmer,
    Inkling2,
    NemoChonk,
    Neutrino2,
}

impl ModelFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::PackOfPups => "Pack-of-Pups 35B MoE",
            Self::MuseGlimmer => "Muse Glimmer 1.5-30B",
            Self::Inkling2 => "Inkling-2-Mini 26.4B",
            Self::NemoChonk => "Mistral 5 NemoChonk 95B-A7B",
            Self::Neutrino2 => "Neutrino-2 26.4B",
        }
    }
}

/// Curated, named model + hardware presets so users never need to memorize low-level flag combos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PresetId {
    /// Pack-of-Pups Q8+DF4 resident (~12.0 GB Metal / 0.3 GB Phys, ~61-67 tok/s mean on M1 Pro)
    #[value(name = "pups-fast", alias = "pups_fast")]
    PupsFast,
    /// Pack-of-Pups Q4H/Q6 4 GiB SLRU (~6.0 GB Metal, ~37-45 tok/s on M1 Pro)
    #[value(name = "pups-balanced", alias = "pups_balanced")]
    PupsBalanced,
    /// Pack-of-Pups Q4H 1.5 GiB SLRU (~3.3 GB Metal / 1.9 GB Phys, ~20 tok/s on M1 Pro)
    #[value(name = "pups-low-ram", alias = "pups_low_ram")]
    PupsLowRam,
    /// Pack-of-Pups Q4H 1 GiB SLRU (~2.7 GB Metal / 1.3 GB Phys, ~18 tok/s on M1 Pro)
    #[value(name = "pups-ultra-low", alias = "pups_ultra_low")]
    PupsUltraLow,
    /// Muse Glimmer 1.5-30B Resident + DFlash-2 Tree (~10.3 GB Ora-2.5bpw or ~16.8 GB Q4_K, ~14.2–14.7 tok/s on M1 Pro)
    #[value(name = "glimmer-fast", alias = "glimmer_fast")]
    GlimmerFast,
    /// Muse Glimmer 1.5-30B 8 GiB NVMe layer streaming + DFlash-2 (~11.1 GB Metal / 0.9 GB Phys, ~6.9 tok/s mean / 11.3 math)
    #[value(name = "glimmer-low-ram", alias = "glimmer_low_ram")]
    GlimmerLowRam,
    /// Inkling-2-Mini 26.4B GSQ-RCO-IQ2_S native Metal + Hybrid ANE prefill (~8.5 GB Metal / 0.15 GB Phys, ~19.8 tok/s on M1 Pro)
    #[value(name = "inkling-fast", alias = "inkling_fast")]
    InklingFast,
    /// Mistral 5 NemoChonk 95B-A7B GSQ-RCO-IQ3_XXS auto-sized SLRU (~17 GiB on 32 GB Mac / full resident on 48+ GB) + Hybrid ANE
    #[value(name = "nemochonk-fast", alias = "nemochonk_fast")]
    NemoChonkFast,
    /// Mistral 5 NemoChonk 95B-A7B GSQ-RCO-IQ3_XXS 5 GiB SLRU (~8.0 GB Metal, fits 16 GB Macs)
    #[value(name = "nemochonk-low-ram", alias = "nemochonk_low_ram")]
    NemoChonkLowRam,
    /// Neutrino-2 26.4B k4v2 + EAGLE-3 Tree16, 32K ctx (~5.5 GB RAM, ~27-30 tok/s on M1 Pro)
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
    pub hf_repo: &'static str,
    pub download_size_summary: &'static str,
    pub dflash: bool,
    pub context_copy_only: bool,
    pub visible: bool,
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
        mode_tag: "Fast · Resident Q8 + DFlash-2 + Hybrid ANE",
        ram_summary: "~12.0 GB Metal / 0.3 GB Phys",
        speed_summary: "71.4 tok/s · 424 pp (ANE)",
        description: "Lossless Q8 dense + ternary MoE resident in unified memory with Hybrid ANE prefill. Best coding accuracy & top speed on 24–32+ GB Macs.",
        min_system_ram_gb: 24,
        hf_repo: "LoyalAI/Pack-of-Pups",
        download_size_summary: "~16 GB HF + Q8 pack",
        dflash: true,
        context_copy_only: false,
        visible: true,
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
        speed_summary: "37–45 tok/s · 381 pp",
        description: "4 GiB dual-decay SLRU expert cache with 40 KB warm-start profile. Great fit for 16 GB Macs.",
        min_system_ram_gb: 16,
        hf_repo: "LoyalAI/Pack-of-Pups",
        download_size_summary: "~16 GB HF + Q4H pack",
        dflash: true,
        context_copy_only: false,
        visible: true,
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
        mode_tag: "Low RAM · 1.5 GiB SLRU + Split-Pass MoE",
        ram_summary: "~3.3 GB Metal / 1.9 GB Phys",
        speed_summary: "23.8–25.6 tok/s · 371 pp",
        description: "Streaming 35B MoE via F_NOCACHE NVMe with Split-Pass MoE overlap. Fits comfortably alongside heavy apps on 8–16 GB Macs.",
        min_system_ram_gb: 8,
        hf_repo: "LoyalAI/Pack-of-Pups",
        download_size_summary: "~16 GB HF + Q4H pack",
        dflash: true,
        context_copy_only: false,
        visible: true,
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
        mode_tag: "Ultra-Low RAM · 1 GiB SLRU + DFlash-2 (CLI alias)",
        ram_summary: "~2.7 GB Metal / 1.3 GB Phys",
        speed_summary: "21.2 tok/s · 356 pp",
        description: "Minimum-RAM 1 GiB SLRU mode (legacy CLI alias; use --pups-low-ram or --expert-cache-mib 1024).",
        min_system_ram_gb: 8,
        hf_repo: "LoyalAI/Pack-of-Pups",
        download_size_summary: "~16 GB HF + Q4H pack",
        dflash: true,
        context_copy_only: false,
        visible: false,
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
        mode_tag: "Fast · Resident Ora-2.5bpw + DFlash-2 + Hybrid ANE",
        ram_summary: "~10.2 GB Metal (Ora-2.5bpw)",
        speed_summary: "14.3–15.2 tok/s · 87 pp (ANE)",
        description: "All 52 dense layers pinned zero-copy (~10.2 GB Ora-2.5bpw or ~16.8 GB Q4_K) with DFlash-2 draft trees and Hybrid ANE prefill. Fits 16–32+ GB Macs.",
        min_system_ram_gb: 16,
        hf_repo: "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF",
        download_size_summary: "~11.5 GB (Ora-2.5bpw + DFlash)",
        dflash: true,
        context_copy_only: false,
        visible: true,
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
        mode_tag: "Low RAM · Resident Ora-2.5bpw + ContextCopy (No Drafter)",
        ram_summary: "~8.5 GB Metal (Ora-2.5bpw)",
        speed_summary: "9.1–13.9 tok/s · 87 pp (ANE)",
        description: "Skips loading the DFlash-2 drafter (-1.74 GB RAM, 0.6 s load) while keeping zero-RAM ContextCopy suffix speculation (up to 13.9 tok/s on code edits). Ideal for tight 16 GB Macs.",
        min_system_ram_gb: 16,
        hf_repo: "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF",
        download_size_summary: "~8.88 GB (Ora-2.5bpw)",
        dflash: false,
        context_copy_only: true,
        visible: true,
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
        id: PresetId::InklingFast,
        slug: "inkling-fast",
        flag: "--inkling-fast",
        family: ModelFamily::Inkling2,
        title: "Inkling-2-Mini 26.4B",
        mode_tag: "Fast · GSQ-RCO IQ2_S + Hybrid ANE (Apache-2.0)",
        ram_summary: "~8.5 GB Metal / 0.14 GB Phys",
        speed_summary: "21.9 tok/s · 164 pp (ANE)",
        description: "Open Apache-2.0 looped 26.4B MoE (24 phys / 48 logical layers) in pure Rust + Metal + Hybrid GPU||ANE prefill with SSD-streamed BF16 embeddings.",
        min_system_ram_gb: 16,
        hf_repo: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
        download_size_summary: "~8.98 GB (GSQ-RCO-IQ2_S)",
        dflash: false,
        context_copy_only: false,
        visible: true,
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
        id: PresetId::NemoChonkFast,
        slug: "nemochonk-fast",
        flag: "--nemochonk-fast",
        family: ModelFamily::NemoChonk,
        title: "Mistral 5 NemoChonk 95B-A7B",
        mode_tag: "Fast · Zero-Copy Pin + Sparse W2 + Split-Pass MoE",
        ram_summary: "~20.5 GB Metal / 8.5 GB Phys",
        speed_summary: "15.0–17.4 tok/s · 87–97 pp",
        description: "Mistral 5 NemoChonk Nano 95B-A7B (GSQ-RCO IQ3_XXS) with zero-copy early-layer pinning (8/28 pinned, 1.3 s load, -8.9 GB dirty Phys RAM), wide 1024-tok prefill, sparse ClampedReLU2 w2, fused wide-residual, and optional 342 MB MTP.",
        min_system_ram_gb: 16,
        hf_repo: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        download_size_summary: "~34.5 GiB (GSQ-RCO-IQ3_XXS)",
        dflash: false,
        context_copy_only: true,
        visible: true,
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
        id: PresetId::NemoChonkLowRam,
        slug: "nemochonk-low-ram",
        flag: "--nemochonk-low-ram",
        family: ModelFamily::NemoChonk,
        title: "Mistral 5 NemoChonk 95B-A7B",
        mode_tag: "Low RAM · 5 GiB SLRU + Split-Pass MoE",
        ram_summary: "~8.6 GB Metal / 5.5 GB Phys",
        speed_summary: "10.6–12.7 tok/s · 76–79 pp",
        description: "Mistral 5 NemoChonk Nano 95B-A7B with 5 GiB exact-stride SLRU expert cache, Split-Pass MoE overlap, sparse ClampedReLU2 w2, and SSD-streamed embeddings (~8.6 GB Metal RAM, 0.9 s load). Fits 16 GB Macs.",
        min_system_ram_gb: 16,
        hf_repo: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
        download_size_summary: "~34.5 GiB (GSQ-RCO-IQ3_XXS)",
        dflash: false,
        context_copy_only: true,
        visible: true,
        engram: "ssd",
        embed: "ssd",
        expert_cache_mib: Some(5120),
        layer_cache_mib: None,
        kv_mode: None,
        kv_blk_skip: false,
        default_max_seq: 8192,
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
        speed_summary: "26.8–30.0 tok/s · 184–201 pp",
        description: "Compressed looped 26.4B reasoning model with 32K context, ~0.1 s load, and Fermion-KV k4v2. Powered by Neutrino, Fermion Research.",
        min_system_ram_gb: 8,
        hf_repo: "FermionResearch/Neutrino-2",
        download_size_summary: "~5.5 GB (Target + Draft)",
        dflash: true,
        context_copy_only: false,
        visible: true,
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
        mode_tag: "Compact KV · k3v2 + Block-Skip (CLI alias)",
        ram_summary: "~5.4 GB Resident (-42 MB KV)",
        speed_summary: "~27–30 tok/s · 184–201 pp",
        description: "Legacy CLI alias for Neutrino-2 with k3v2 KV compression and block skipping. Powered by Neutrino, Fermion Research.",
        min_system_ram_gb: 8,
        hf_repo: "FermionResearch/Neutrino-2",
        download_size_summary: "~5.5 GB (Target + Draft)",
        dflash: true,
        context_copy_only: false,
        visible: false,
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

/// Curated visible presets shown in `pewter presets`, the TUI picker, and `Pewter.app`
/// (excluding hidden backward-compatible CLI aliases like `--pups-ultra-low` & `--neutrino-compact`).
pub fn visible_presets() -> impl Iterator<Item = &'static PresetSpec> {
    ALL_PRESETS.iter().filter(|p| p.visible)
}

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

    /// Hidden legacy alias for `--preset pups-ultra-low` (Pack-of-Pups 1 GiB SLRU, ~2.7 GB)
    #[arg(long = "pups-ultra-low", alias = "pups_ultra_low", hide = true)]
    pub pups_ultra_low: bool,

    /// Shorthand for `--preset glimmer-fast` (Muse Glimmer 1.5-30B resident + DFlash-2, ~10.2 GB)
    #[arg(long = "glimmer-fast", alias = "glimmer_fast")]
    pub glimmer_fast: bool,

    /// Shorthand for `--preset glimmer-low-ram` (Muse Glimmer 1.5-30B ContextCopy, no drafter, ~8.5 GB)
    #[arg(long = "glimmer-low-ram", alias = "glimmer_low_ram")]
    pub glimmer_low_ram: bool,

    /// Shorthand for `--preset inkling-fast` (Inkling-2-Mini 26.4B GSQ-RCO-IQ2_S + Hybrid ANE, ~8.5 GB)
    #[arg(long = "inkling-fast", alias = "inkling_fast")]
    pub inkling_fast: bool,

    /// Shorthand for `--preset nemochonk-fast` (Mistral 5 NemoChonk 95B-A7B auto SLRU / full resident)
    #[arg(long = "nemochonk-fast", alias = "nemochonk_fast")]
    pub nemochonk_fast: bool,

    /// Shorthand for `--preset nemochonk-low-ram` (Mistral 5 NemoChonk 95B-A7B 5 GiB SLRU, ~8.0 GB Metal)
    #[arg(long = "nemochonk-low-ram", alias = "nemochonk_low_ram")]
    pub nemochonk_low_ram: bool,

    /// Shorthand for `--preset neutrino-fast` (Neutrino-2 26.4B k4v2 + EAGLE-3, ~5.5 GB)
    #[arg(long = "neutrino-fast", alias = "neutrino_fast")]
    pub neutrino_fast: bool,

    /// Hidden legacy alias for `--preset neutrino-compact` (Neutrino-2 26.4B k3v2 + block-skip, ~5.4 GB)
    #[arg(long = "neutrino-compact", alias = "neutrino_compact", hide = true)]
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
            (self.inkling_fast, PresetId::InklingFast),
            (self.nemochonk_fast, PresetId::NemoChonkFast),
            (self.nemochonk_low_ram, PresetId::NemoChonkLowRam),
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

/// Check the shared HF Hub cache for `oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF` snapshots
/// (Ora-2.5bpw / Ora-3.1bpw) as an additional fallback alongside `glimmer::default_glimmer_gguf_path()`.
fn discover_glimmer_ora_gguf_in_hf_cache() -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        let t = v.trim();
        if !t.is_empty() {
            roots.push(PathBuf::from(t));
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        let t = v.trim();
        if !t.is_empty() {
            let p = PathBuf::from(t).join("hub");
            if !roots.contains(&p) {
                roots.push(p);
            }
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        let p = PathBuf::from(h).join(".cache").join("huggingface").join("hub");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    for root in roots {
        let snapshots = root
            .join("models--oracomputing--Muse-Glimmer-1.5-30B-Ora-GGUF")
            .join("snapshots");
        let Ok(rd) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        dirs.reverse();
        for dir in dirs {
            for preferred in [
                "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf",
                "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf",
            ] {
                let cand = dir.join(preferred);
                if cand.is_file() {
                    return Some(cand);
                }
            }
            if let Ok(files) = std::fs::read_dir(&dir) {
                let mut ggufs: Vec<PathBuf> = files
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.is_file() && glimmer::is_gguf_model(p))
                    .collect();
                ggufs.sort();
                if let Some(found) = ggufs.into_iter().next() {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Format an auto-detected RAM summary for a preset, reflecting the actual installed Glimmer
/// GGUF size (e.g. `~10.3 GB Metal (Ora-2.5bpw)` vs `~16.8 GB Metal (Q4_K)`) when available.
pub fn format_preset_ram_summary(spec: &PresetSpec, model_path: &Path, installed: bool) -> String {
    if matches!(spec.id, PresetId::GlimmerFast | PresetId::GlimmerLowRam)
        && installed
        && let Ok(meta) = std::fs::metadata(model_path)
    {
        let file_gb = meta.len() as f64 / 1e9;
        if file_gb >= 1.0 {
            let fname = model_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let quant_tag = if fname.contains("2.5bpw") {
                "Ora-2.5bpw"
            } else if fname.contains("3.1bpw") {
                "Ora-3.1bpw"
            } else if fname.contains("q4_k") {
                "Q4_K"
            } else {
                "GGUF"
            };
            let overhead_gb = if spec.context_copy_only { -0.42 } else { 1.32 };
            let est_metal_gb = (file_gb + overhead_gb).max(1.0);
            return format!("~{est_metal_gb:.1} GB Metal ({quant_tag})");
        }
    }
    if spec.id == PresetId::NemoChonkFast {
        let sys_ram = crate::memory_plan::detect_system_ram_bytes();
        let plan = crate::memory_plan::plan_preset_memory_for_ram(
            spec,
            model_path,
            installed,
            spec.default_max_seq,
            None,
            sys_ram,
        );
        let gb = plan.total_metal_gb();
        if gb >= 34.0 {
            return format!("~{gb:.1} GB Metal (Resident)");
        }
        return format!("~{gb:.1} GB Metal (Auto)");
    }
    spec.ram_summary.to_string()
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
            if let Some(p) = glimmer::default_glimmer_gguf_path()
                .or_else(discover_glimmer_ora_gguf_in_hf_cache)
            {
                (p, true)
            } else {
                (PathBuf::from("glimmer"), false)
            }
        }
        ModelFamily::Inkling2 => {
            if let Some(p) = inkling::default_inkling_gguf_path() {
                (p, true)
            } else {
                (PathBuf::from("inkling"), false)
            }
        }
        ModelFamily::NemoChonk => {
            if let Some(p) = nemochonk::discover_nemochonk_gguf() {
                (p, true)
            } else {
                (PathBuf::from("nemochonk"), false)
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
    pub context_copy_only: bool,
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
            context_copy_only: spec.context_copy_only && !cli_dflash,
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
            context_copy_only: false,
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

/// Estimate peak unified-memory DRAM bandwidth (GB/s) for an Apple Silicon Mac.
/// Inspired by `LocalMaxxer/engine/src/tuner.rs`.
pub fn estimate_apple_chip_bw_gbs(chip_model: &str, gpu_cores: u32) -> f64 {
    let lower = chip_model.to_ascii_lowercase();
    let chip_gen = if lower.contains("m5") {
        5
    } else if lower.contains("m4") {
        4
    } else if lower.contains("m3") {
        3
    } else if lower.contains("m2") {
        2
    } else if lower.contains("m1") {
        1
    } else {
        0
    };

    if lower.contains("ultra") {
        return match chip_gen {
            5 => 1024.0,
            4 | 3 => 819.0,
            2 | 1 => 800.0,
            _ => 800.0,
        };
    }
    if lower.contains("max") {
        return match chip_gen {
            5 => 614.0,
            4 => {
                if gpu_cores >= 36 {
                    546.0
                } else {
                    410.0
                }
            }
            3 => {
                if gpu_cores >= 36 {
                    400.0
                } else {
                    300.0
                }
            }
            2 | 1 => 400.0,
            _ => 400.0,
        };
    }
    if lower.contains("pro") {
        return match chip_gen {
            5 => 307.0,
            4 => 273.0,
            3 => 150.0,
            2 | 1 => 200.0,
            _ => 200.0,
        };
    }
    match chip_gen {
        5 => 153.0,
        4 => 120.0,
        3 | 2 => 100.0,
        1 => 68.25,
        _ => {
            if gpu_cores >= 60 {
                800.0
            } else if gpu_cores >= 30 {
                400.0
            } else if gpu_cores >= 14 {
                200.0
            } else {
                100.0
            }
        }
    }
}

/// Analytical Zipfian SLRU cache hit-rate law from `LocalMaxxer/engine/src/tuner.rs`:
/// `hit(r) = min(1 - (1 - r)^3.9 + 0.03, 0.97)` where `r` is the fraction of MoE experts resident.
pub fn predict_slru_hit_rate(residency_ratio: f64) -> f64 {
    let r = residency_ratio.clamp(0.0, 1.0);
    if r <= 0.0 {
        return 0.0;
    }
    (1.0 - (1.0 - r).powf(3.9) + 0.03).clamp(0.0, 0.97)
}

/// Predict decode speed (`tok/s`) for `spec` on the user's detected Apple Silicon chip,
/// combining DRAM-bandwidth scaling (with a 15% dispatch-latency floor) and NVMe miss cost.
pub fn estimate_preset_tps(spec: &PresetSpec, chip_model: &str, gpu_cores: u32) -> String {
    let bw = estimate_apple_chip_bw_gbs(chip_model, gpu_cores);
    let bw_scale = (bw / 200.0).clamp(0.30, 5.5);
    // Amdahl damping: 85% DRAM-bandwidth bound, 15% fixed Metal dispatch/sync overhead.
    let eff_scale = 1.0 / (0.85 / bw_scale + 0.15);

    match spec.id {
        PresetId::PupsFast => format!("~{:.0} tok/s", 71.4 * eff_scale),
        PresetId::PupsBalanced | PresetId::PupsLowRam | PresetId::PupsUltraLow => {
            let mib = spec.expert_cache_mib.unwrap_or(1536);
            let total_slots = (mib * 1024 * 1024) / crate::format::EXPERT_STRIDE_BYTES;
            let persist_slots = total_slots.saturating_sub(96);
            let residency = (persist_slots as f64) / 10_240.0;
            let hit = predict_slru_hit_rate(residency);
            // Calibrated to reproducible 3-domain `pewter bench` on M1 Pro (200 GB/s DRAM +
            // ~5.5 GB/s NVMe + Split-Pass Resident/Miss MoE overlap): DRAM compute scales with
            // chip BW, while NVMe miss latency stays anchored to SSD I/O.
            let t_dram_ms = 23.0 / eff_scale;
            let t_nvme_ms = 40.0 * (1.0 - hit);
            let tps = 1000.0 / (t_dram_ms + t_nvme_ms);
            format!("~{:.0} tok/s ({:.0}% hit)", tps, hit * 100.0)
        }
        PresetId::GlimmerFast => {
            let (path, installed) = resolve_preset_model(spec);
            let is_ora_iq = !installed
                || path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|s| {
                        let lo = s.to_ascii_lowercase();
                        lo.contains("2.5bpw") || lo.contains("3.1bpw") || lo.contains("ora-")
                    })
                    .unwrap_or(false);
            let base = if is_ora_iq { 14.3 } else { 14.5 };
            format!("~{:.1} tok/s", base * eff_scale)
        }
        PresetId::GlimmerLowRam => {
            // Resident Ora-2.5bpw without DFlash-2 drafter (~8.5 GB Metal, 9.1 tok/s standalone /
            // up to 13.9 tok/s on code edits via zero-RAM ContextCopyOnly).
            format!("~{:.1} tok/s", 9.1 * eff_scale)
        }
        PresetId::InklingFast => {
            format!("~{:.1} tok/s", 19.7 * eff_scale)
        }
        PresetId::NemoChonkFast => {
            let sys_ram = crate::memory_plan::detect_system_ram_bytes();
            let usable = ((sys_ram as u128) * 70 / 100) as u64;
            let fixed_est = 2_950_000_000u64;
            let budget = crate::memory_plan::auto_metal_cache_budget_bytes(usable, fixed_est, None);
            let all_exp = 32_750_000_000u64;
            let residency = (budget as f64 / all_exp as f64).clamp(0.0, 1.0);
            let t_dram_ms = 35.0 / eff_scale;
            if residency >= 0.99 {
                format!("~{:.1} tok/s (resident)", 1000.0 / t_dram_ms)
            } else {
                let hit = predict_slru_hit_rate(residency);
                let t_nvme_ms = 110.0 * (1.0 - hit);
                let tps = 1000.0 / (t_dram_ms + t_nvme_ms);
                format!("~{:.1} tok/s ({:.0}% hit)", tps, hit * 100.0)
            }
        }
        PresetId::NemoChonkLowRam => {
            let mib = spec.expert_cache_mib.unwrap_or(5120) as f64;
            let residency = (mib / 31_232.0).clamp(0.0, 1.0);
            let hit = predict_slru_hit_rate(residency);
            let t_dram_ms = 35.0 / eff_scale;
            let t_nvme_ms = 110.0 * (1.0 - hit);
            let tps = 1000.0 / (t_dram_ms + t_nvme_ms);
            format!("~{:.1} tok/s ({:.0}% hit)", tps, hit * 100.0)
        }
        PresetId::NeutrinoFast | PresetId::NeutrinoCompact => {
            format!("~{:.0} tok/s", 27.0 * eff_scale)
        }
    }
}

/// Machine-readable preset catalog returned by `pewter presets --json` (and consumed by `pewter-gui`).
#[derive(Debug, Clone, Serialize)]
pub struct PresetJsonItem {
    pub slug: &'static str,
    pub flag: &'static str,
    pub family: &'static str,
    pub family_slug: &'static str,
    pub title: &'static str,
    pub mode_tag: &'static str,
    pub ram_summary: String,
    pub speed_summary: &'static str,
    pub this_mac_est: String,
    pub description: &'static str,
    pub min_system_ram_gb: u32,
    pub fits_ram: bool,
    pub installed: bool,
    pub model_path: String,
    pub hf_repo: &'static str,
    pub download_size_summary: &'static str,
    pub default_max_seq: usize,
    pub expert_cache_mib: Option<usize>,
    pub layer_cache_mib: Option<usize>,
    pub dflash: bool,
    pub kv_bytes_per_4k: u64,
    pub planned_metal_gb: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetsCatalogJson {
    pub chip_model: String,
    pub gpu_cores: u32,
    pub sys_ram_gb: f64,
    pub est_bw_gbs: f64,
    pub presets: Vec<PresetJsonItem>,
}

/// Build the hardware-calibrated JSON preset catalog for this Mac.
pub fn build_presets_catalog_json() -> PresetsCatalogJson {
    let mut mon = SysMonitor::new();
    let hw = mon.sample();
    let chip = if hw.chip_model.is_empty() {
        "Apple Silicon".to_string()
    } else {
        hw.chip_model.clone()
    };
    let sys_ram_gb = hw.sys_ram_total_gb.max(8.0);
    let sys_ram_bytes = (sys_ram_gb * (1024.0 * 1024.0 * 1024.0)).round() as u64;
    let bw = estimate_apple_chip_bw_gbs(&chip, hw.gpu_cores);
    let presets = visible_presets()
        .map(|spec| {
            let (path, installed) = resolve_preset_model(spec);
            let family_slug = match spec.family {
                ModelFamily::PackOfPups => "pups",
                ModelFamily::MuseGlimmer => "glimmer",
                ModelFamily::Inkling2 => "inkling",
                ModelFamily::NemoChonk => "nemochonk",
                ModelFamily::Neutrino2 => "neutrino",
            };
            let ram_summary = format_preset_ram_summary(spec, &path, installed);
            let kv_bytes_per_4k = crate::memory_plan::kv_bytes_per_4k(spec);
            let mem_plan = crate::memory_plan::plan_preset_memory_for_ram(
                spec,
                &path,
                installed,
                spec.default_max_seq,
                None,
                sys_ram_bytes,
            );
            PresetJsonItem {
                slug: spec.slug,
                flag: spec.flag,
                family: spec.family.label(),
                family_slug,
                title: spec.title,
                mode_tag: spec.mode_tag,
                ram_summary,
                speed_summary: spec.speed_summary,
                this_mac_est: estimate_preset_tps(spec, &chip, hw.gpu_cores),
                description: spec.description,
                min_system_ram_gb: spec.min_system_ram_gb,
                fits_ram: (sys_ram_gb.round() as u32) >= spec.min_system_ram_gb,
                installed,
                model_path: path.to_string_lossy().to_string(),
                hf_repo: spec.hf_repo,
                download_size_summary: spec.download_size_summary,
                default_max_seq: spec.default_max_seq,
                expert_cache_mib: spec.expert_cache_mib,
                layer_cache_mib: spec.layer_cache_mib,
                dflash: spec.dflash,
                kv_bytes_per_4k,
                planned_metal_gb: (mem_plan.total_metal_gb() * 100.0).round() / 100.0,
            }
        })
        .collect();
    PresetsCatalogJson {
        chip_model: chip,
        gpu_cores: hw.gpu_cores,
        sys_ram_gb,
        est_bw_gbs: bw,
        presets,
    }
}

/// Print a human-readable summary of all named presets, local install status, and live chip estimate.
pub fn print_presets_table() {
    print_presets_output(false);
}

pub fn print_presets_output(as_json: bool) {
    if as_json {
        let cat = build_presets_catalog_json();
        if let Ok(s) = serde_json::to_string_pretty(&cat) {
            println!("{s}");
        }
        return;
    }
    let mut mon = SysMonitor::new();
    let hw = mon.sample();
    let chip = if hw.chip_model.is_empty() {
        "Apple Silicon".to_string()
    } else {
        hw.chip_model.clone()
    };
    let bw = estimate_apple_chip_bw_gbs(&chip, hw.gpu_cores);
    println!("pewter Named Config Presets (pass as `--<name>`, `--<name_with_underscores>`, or `--preset <name>`)");
    println!(
        "Detected Hardware: {} ({} GPU cores · {:.0} GB Unified RAM · ~{:.0} GB/s DRAM)",
        chip,
        hw.gpu_cores,
        hw.sys_ram_total_gb.max(8.0),
        bw
    );
    println!("========================================================================================================================");
    println!(
        "{:<21} {:<10} {:<26} {:<22} {}",
        "FLAG", "STATUS", "RAM FOOTPRINT", "THIS MAC EST.", "MODE"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");
    for spec in visible_presets() {
        let (path, installed) = resolve_preset_model(spec);
        let status = if installed { "[READY]" } else { "[MISSING]" };
        let ram = format_preset_ram_summary(spec, &path, installed);
        let est = estimate_preset_tps(spec, &chip, hw.gpu_cores);
        println!(
            "{:<21} {:<10} {:<26} {:<22} {} — {}",
            spec.flag, status, ram, est, spec.title, spec.mode_tag
        );
    }
    println!("========================================================================================================================");
    println!("Examples:");
    println!("  pewter download nemochonk-fast            # download into shared ~/.cache/huggingface/hub/");
    println!("  pewter serve --pups-low-ram --tui         # or --pups_low_ram");
    println!("  pewter chat --nemochonk-fast");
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

    #[test]
    fn analytical_chip_bw_and_slru_hit_rate_scale_monotonically() {
        assert!((estimate_apple_chip_bw_gbs("Apple M1", 8) - 68.25).abs() < 1e-6);
        assert!((estimate_apple_chip_bw_gbs("Apple M1 Pro", 14) - 200.0).abs() < 1e-6);
        assert!((estimate_apple_chip_bw_gbs("Apple M4 Pro", 20) - 273.0).abs() < 1e-6);
        assert!((estimate_apple_chip_bw_gbs("Apple M4 Max", 40) - 546.0).abs() < 1e-6);
        assert!((estimate_apple_chip_bw_gbs("Apple M3 Ultra", 80) - 819.0).abs() < 1e-6);

        let h10 = predict_slru_hit_rate(0.10);
        let h20 = predict_slru_hit_rate(0.20);
        let h50 = predict_slru_hit_rate(0.50);
        assert!(h10 > 0.30 && h10 < h20 && h20 < h50 && h50 <= 0.97);

        let est_m1_pro = estimate_preset_tps(PresetId::PupsLowRam.spec(), "Apple M1 Pro", 14);
        assert!(est_m1_pro.contains("tok/s") && est_m1_pro.contains("hit"));
        let est_m4_max = estimate_preset_tps(PresetId::PupsFast.spec(), "Apple M4 Max", 40);
        assert!(est_m4_max.contains("tok/s"));
    }

    #[test]
    fn glimmer_fast_metadata_reflects_ora_2_5bpw_and_hf_repo() {
        let spec = PresetId::GlimmerFast.spec();
        assert_eq!(spec.hf_repo, "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF");
        assert!(spec.ram_summary.contains("10.2 GB"));
        assert_eq!(spec.min_system_ram_gb, 16);
        let fallback = format_preset_ram_summary(spec, Path::new("glimmer"), false);
        assert_eq!(fallback, spec.ram_summary);
    }

    #[test]
    fn presets_catalog_json_exposes_16k_aligned_kv_and_planned_metal_gb() {
        let cat = build_presets_catalog_json();
        assert_eq!(cat.presets.len(), visible_presets().count());
        assert_eq!(cat.presets.len(), 9);
        for item in &cat.presets {
            assert!(
                item.kv_bytes_per_4k > 0
                    && item.kv_bytes_per_4k % crate::memory_plan::APPLE_PAGE_BYTES == 0,
                "kv_bytes_per_4k for {} must be positive and 16 KiB aligned",
                item.slug
            );
            assert!(
                item.planned_metal_gb >= 2.0 && item.planned_metal_gb <= 45.0,
                "planned_metal_gb={} out of sane range for {}",
                item.planned_metal_gb,
                item.slug
            );
        }
        let gf = cat.presets.iter().find(|p| p.slug == "glimmer-fast").unwrap();
        let gl = cat.presets.iter().find(|p| p.slug == "glimmer-low-ram").unwrap();
        assert!(gf.planned_metal_gb > gl.planned_metal_gb);

        let nf = cat.presets.iter().find(|p| p.slug == "nemochonk-fast").unwrap();
        let nl = cat.presets.iter().find(|p| p.slug == "nemochonk-low-ram").unwrap();
        assert_eq!(nf.family_slug, "nemochonk");
        assert_eq!(nl.family_slug, "nemochonk");
        assert_eq!(nf.default_max_seq, 8192);
        assert_eq!(nl.expert_cache_mib, Some(5120));
    }

    #[test]
    fn nemochonk_presets_resolve_and_apply_overrides() {
        let fast = PresetArgs {
            nemochonk_fast: true,
            ..Default::default()
        };
        assert_eq!(fast.resolve().unwrap(), Some(PresetId::NemoChonkFast));

        let low = PresetArgs {
            nemochonk_low_ram: true,
            ..Default::default()
        };
        assert_eq!(low.resolve().unwrap(), Some(PresetId::NemoChonkLowRam));

        let resolved_low = apply_preset_overrides(
            None,
            Some(PresetId::NemoChonkLowRam),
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
        assert_eq!(resolved_low.expert_cache_mib, Some(5120));
        assert_eq!(resolved_low.max_seq, 8192);
        assert!(resolved_low.context_copy_only);
    }
}
