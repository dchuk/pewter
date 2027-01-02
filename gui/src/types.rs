//! Shared data models matching `pewter presets --json` and `GET /v1/metrics`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresetItem {
    pub slug: String,
    pub flag: String,
    pub family: String,
    pub family_slug: String,
    pub title: String,
    pub mode_tag: String,
    pub ram_summary: String,
    pub speed_summary: String,
    pub this_mac_est: String,
    pub description: String,
    pub min_system_ram_gb: u32,
    pub fits_ram: bool,
    pub installed: bool,
    pub model_path: String,
    #[serde(default)]
    pub hf_repo: String,
    #[serde(default)]
    pub download_size_summary: String,
    pub default_max_seq: usize,
    pub expert_cache_mib: Option<usize>,
    pub layer_cache_mib: Option<usize>,
    pub dflash: bool,
    #[serde(default)]
    pub kv_bytes_per_4k: u64,
    #[serde(default)]
    pub planned_metal_gb: f64,
}

impl PresetItem {
    /// Context-adjusted Metal RAM estimate (in GB) for `max_seq` (`4K / 8K / 16K / 32K`),
    /// shifting linearly from `default_max_seq` using `16 KiB`-aligned `kv_bytes_per_4k`.
    /// Returns `None` when static planner metadata is unavailable so callers fall back
    /// cleanly to `ram_summary`.
    pub fn planned_metal_gb_for_seq(&self, max_seq: usize) -> Option<f64> {
        if self.planned_metal_gb <= 0.0 || self.kv_bytes_per_4k == 0 {
            return None;
        }
        let base_seq = self.default_max_seq.max(1) as f64;
        let target_seq = max_seq.max(1) as f64;
        let delta_4k_blocks = (target_seq - base_seq) / 4096.0;
        let delta_gb = (delta_4k_blocks * self.kv_bytes_per_4k as f64) / 1e9;
        Some((self.planned_metal_gb + delta_gb).max(0.1))
    }

    /// Context-adjusted Metal RAM display string for preset cards, with clean fallback to `ram_summary`.
    pub fn format_memory_for_seq(&self, max_seq: usize) -> String {
        if let Some(gb) = self.planned_metal_gb_for_seq(max_seq) {
            let ctx_k = max_seq / 1024;
            if ctx_k > 0 {
                format!("~{gb:.2} GB Metal @ {ctx_k}K")
            } else {
                format!("~{gb:.2} GB Metal")
            }
        } else {
            self.ram_summary.clone()
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresetsCatalog {
    pub chip_model: String,
    pub gpu_cores: u32,
    pub sys_ram_gb: f64,
    pub est_bw_gbs: f64,
    pub presets: Vec<PresetItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FamilyKey {
    Pups,
    Glimmer,
    Inkling,
    NemoChonk,
    Neutrino,
}

impl FamilyKey {
    pub const ALL: &'static [FamilyKey] = &[
        FamilyKey::Pups,
        FamilyKey::Glimmer,
        FamilyKey::Inkling,
        FamilyKey::NemoChonk,
        FamilyKey::Neutrino,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Pups => "pups",
            Self::Glimmer => "glimmer",
            Self::Inkling => "inkling",
            Self::NemoChonk => "nemochonk",
            Self::Neutrino => "neutrino",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Pups => "Pack-of-Pups 35B MoE",
            Self::Glimmer => "Muse Glimmer 1.5-30B",
            Self::Inkling => "Inkling-2-Mini 26.4B",
            Self::NemoChonk => "Mistral 5 NemoChonk 95B-A7B",
            Self::Neutrino => "Neutrino-2 26.4B",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Self::Pups => "LoyalAI · Ternary MoE + GDN/QSA + DFlash-2",
            Self::Glimmer => "Meta / Ora · Dense 52L Ora-2.5bpw / Q4_K + DFlash-2",
            Self::Inkling => "ISTA-DASLab · Apache-2.0 Looped 48L MoE + Hybrid ANE",
            Self::NemoChonk => "Mistral / ISTA-DASLab · 95B-A7B 512E MoE + GDP/DSA + SLRU",
            Self::Neutrino => "Fermion Research · Looped 26.4B + Fermion-KV 32K",
        }
    }

    pub fn ram_range(self) -> &'static str {
        match self {
            Self::Pups => "3.3 – 12.0 GB Metal",
            Self::Glimmer => "8.5 – 10.2 GB Metal",
            Self::Inkling => "8.5 GB Metal",
            Self::NemoChonk => "8.0 – 35.5 GB Metal",
            Self::Neutrino => "5.5 GB Resident",
        }
    }

    pub fn blurb(self) -> &'static str {
        match self {
            Self::Pups => "Fastest all-around coding & reasoning MoE with 3 clear tiers for 8 GB, 16 GB, and 24–32+ GB Macs.",
            Self::Glimmer => "Strong 30B dense model with Hybrid ANE prefill: 10.2 GB w/ DFlash-2 or 8.5 GB ContextCopy (no drafter).",
            Self::Inkling => "Open Apache-2.0 looped 26.4B MoE (GSQ-RCO IQ2_S) in pure Rust + Metal + Hybrid GPU||ANE prefill.",
            Self::NemoChonk => "Mistral 5 NemoChonk Nano 95B-A7B (GSQ-RCO IQ3_XXS) with auto-sized SLRU / full resident and Hybrid GPU||ANE prefill.",
            Self::Neutrino => "Compact 32K-context reasoning model with 0.08 s load and EAGLE-3 speculative decoding.",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineConfigInfo {
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub quant_label: String,
    #[serde(default)]
    pub embed_mode: String,
    #[serde(default)]
    pub engram_mode: String,
    #[serde(default)]
    pub experts_mode: String,
    #[serde(default)]
    pub dflash_enabled: bool,
    #[serde(default)]
    pub adaptive_draft: bool,
    #[serde(default)]
    pub max_seq: usize,
    #[serde(default)]
    pub kv_cache_mb: f64,
    #[serde(default)]
    pub load_ms: f64,
    #[serde(default)]
    pub metal_active_gb: f64,
    #[serde(default)]
    pub metal_max_working_set_gb: f64,
    #[serde(default)]
    pub bind_addr: String,
    #[serde(default)]
    pub stuck_mode: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActivityEvent {
    #[serde(default)]
    pub timestamp_unix: u64,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub level: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StuckTelemetry {
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub trips: u64,
    #[serde(default)]
    pub repeat_trips: u64,
    #[serde(default)]
    pub alt_trips: u64,
    #[serde(default)]
    pub error_trips: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HwMetrics {
    #[serde(default)]
    pub chip_model: String,
    #[serde(default)]
    pub gpu_cores: u32,
    #[serde(default)]
    pub gpu_device_util_pct: u32,
    #[serde(default)]
    pub gpu_renderer_util_pct: u32,
    #[serde(default)]
    pub gpu_tiler_util_pct: u32,
    #[serde(default)]
    pub gpu_in_use_mem_gb: f64,
    #[serde(default)]
    pub gpu_alloc_mem_gb: f64,
    #[serde(default)]
    pub gpu_power_w: Option<f64>,
    #[serde(default)]
    pub cpu_power_w: Option<f64>,
    #[serde(default)]
    pub ane_power_w: Option<f64>,
    #[serde(default)]
    pub proc_phys_gb: f64,
    #[serde(default)]
    pub proc_rss_gb: f64,
    #[serde(default)]
    pub sys_ram_used_gb: f64,
    #[serde(default)]
    pub sys_ram_total_gb: f64,
    #[serde(default)]
    pub swap_used_gb: f64,
    #[serde(default)]
    pub swap_total_gb: f64,
    #[serde(default)]
    pub thermal_state: String,
    #[serde(default)]
    pub mem_pressure: String,
    #[serde(default)]
    pub sys_ram_avail_gb: f64,
    #[serde(default)]
    pub nvme_read_mbs: f64,
    #[serde(default)]
    pub nvme_write_mbs: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    #[serde(default)]
    pub uptime_sec: u64,
    #[serde(default)]
    pub config: EngineConfigInfo,
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub active_requests: u64,
    #[serde(default)]
    pub requests_total: u64,

    #[serde(default)]
    pub live_decode_tps: f64,
    #[serde(default)]
    pub peak_decode_tps: f64,
    #[serde(default)]
    pub avg_decode_tps: f64,
    #[serde(default)]
    pub last_prefill_tps: f64,
    #[serde(default)]
    pub last_ttft_ms: f64,
    #[serde(default)]
    pub total_prompt_tokens: u64,
    #[serde(default)]
    pub total_cached_tokens: u64,
    #[serde(default)]
    pub total_generated_tokens: u64,
    #[serde(default)]
    pub total_decode_sec: f64,

    #[serde(default)]
    pub ctx_pos: usize,
    #[serde(default)]
    pub prefix_cache_hits: u64,
    #[serde(default)]
    pub prefix_cache_misses: u64,
    #[serde(default)]
    pub cp_slots_used: usize,
    #[serde(default)]
    pub cp_slots_max: usize,
    #[serde(default)]
    pub cp_restores: u64,
    #[serde(default)]
    pub cp_ram_mb: f64,

    #[serde(default)]
    pub dflash_cycles: u64,
    #[serde(default)]
    pub dflash_accepted: u64,
    #[serde(default)]
    pub dflash_drafted: u64,
    #[serde(default)]
    pub dflash_last_l: usize,
    #[serde(default)]
    pub dflash_ema_acc: f64,

    #[serde(default)]
    pub slru_enabled: bool,
    #[serde(default)]
    pub slru_hits: u64,
    #[serde(default)]
    pub slru_misses: u64,
    #[serde(default)]
    pub slru_prefetch_hits: u64,

    #[serde(default)]
    pub stuck: StuckTelemetry,
    #[serde(default)]
    pub hw: HwMetrics,

    #[serde(default)]
    pub weights_gb: f64,
    #[serde(default)]
    pub kv_cache_gb: f64,

    #[serde(default)]
    pub decode_tps_hist: Vec<u64>,
    #[serde(default)]
    pub gpu_util_hist: Vec<u64>,
    #[serde(default)]
    pub gpu_power_hist: Vec<u64>,
    #[serde(default)]
    pub events: Vec<ActivityEvent>,
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub id: u64,
    pub role: String, // "user" | "assistant"
    pub raw_content: String,
    pub tok_per_sec: Option<f64>,
    pub completion_tokens: Option<usize>,
    pub streaming: bool,
    pub thinking_expanded: bool,
}

impl ChatTurn {
    pub fn split_thinking(&self) -> (Option<String>, String) {
        split_thinking_blocks(&self.raw_content)
    }

    /// True while the model is actively streaming inside an unclosed `<think>` block.
    pub fn is_thinking_in_progress(&self) -> bool {
        if !self.streaming || self.role != "assistant" {
            return false;
        }
        let trimmed = self.raw_content.trim_start();
        trimmed.starts_with("<think>") && !trimmed.contains("</think>")
    }
}

/// Split optional `<think>...</think>` prefix from visible answer text (handles in-progress streaming).
pub fn split_thinking_blocks(text: &str) -> (Option<String>, String) {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("<think>") {
        if let Some(close_idx) = rest.find("</think>") {
            let think = rest[..close_idx].trim().to_string();
            let ans = rest[close_idx + "</think>".len()..]
                .trim_start_matches(['\r', '\n'])
                .to_string();
            let t_opt = (!think.is_empty()).then_some(think);
            return (t_opt, ans);
        }
        return (Some(rest.trim_start_matches(['\r', '\n']).to_string()), String::new());
    }
    if let Some(close_idx) = text.find("</think>") {
        let think = text[..close_idx].trim().to_string();
        let ans = text[close_idx + "</think>".len()..]
            .trim_start_matches(['\r', '\n'])
            .to_string();
        let t_opt = (!think.is_empty()).then_some(think);
        return (t_opt, ans);
    }
    (None, text.to_string())
}

pub fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h{m:02}m")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

pub fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_progress_detection() {
        let mut turn = ChatTurn {
            id: 1,
            role: "assistant".to_string(),
            raw_content: "<think>step 1".to_string(),
            tok_per_sec: None,
            completion_tokens: None,
            streaming: true,
            thinking_expanded: true,
        };
        assert!(turn.is_thinking_in_progress());

        turn.raw_content.push_str("</think>\nHello **world**!");
        assert!(!turn.is_thinking_in_progress());
        let (think, vis) = turn.split_thinking();
        assert_eq!(think.as_deref(), Some("step 1"));
        assert_eq!(vis, "Hello **world**!");
    }

    #[test]
    fn preset_item_dynamic_memory_scales_monotonically_with_context_and_falls_back() {
        let mut item = PresetItem {
            slug: "glimmer-fast".to_string(),
            ram_summary: "~10.2 GB Metal (Ora-2.5bpw)".to_string(),
            default_max_seq: 4096,
            kv_bytes_per_4k: 83_263_488, // 79.4 MiB (16 KiB aligned)
            planned_metal_gb: 9.65,
            ..Default::default()
        };
        let gb_4k = item.planned_metal_gb_for_seq(4096).unwrap();
        let gb_8k = item.planned_metal_gb_for_seq(8192).unwrap();
        let gb_16k = item.planned_metal_gb_for_seq(16384).unwrap();
        let gb_32k = item.planned_metal_gb_for_seq(32768).unwrap();
        assert!(gb_4k < gb_8k && gb_8k < gb_16k && gb_16k < gb_32k);
        assert!(((gb_32k - gb_4k) - (7.0 * 83_263_488.0 / 1e9)).abs() < 1e-6);
        assert_eq!(item.format_memory_for_seq(4096), "~9.65 GB Metal @ 4K");
        assert!(item.format_memory_for_seq(32768).ends_with("GB Metal @ 32K"));

        // Fallback to `ram_summary` when planner fields are absent (e.g. legacy JSON).
        item.planned_metal_gb = 0.0;
        assert_eq!(item.planned_metal_gb_for_seq(8192), None);
        assert_eq!(item.format_memory_for_seq(8192), "~10.2 GB Metal (Ora-2.5bpw)");
    }
}
