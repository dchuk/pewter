//! Shared live engine telemetry store powering both `pups serve --tui` / `pups bench --tui`
//! and the `GET /v1/metrics` JSON endpoint (for remote `pups monitor` attachment).

use crate::sysmon::HwMetrics;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_HISTORY: usize = 96;
const MAX_EVENTS: usize = 24;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineConfigInfo {
    pub model_id: String,
    pub quant_label: String,
    pub embed_mode: String,
    pub engram_mode: String,
    pub experts_mode: String,
    pub dflash_enabled: bool,
    pub adaptive_draft: bool,
    pub max_seq: usize,
    pub kv_cache_mb: f64,
    pub load_ms: f64,
    pub metal_active_gb: f64,
    pub metal_max_working_set_gb: f64,
    pub bind_addr: String,
    pub stuck_mode: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActivityEvent {
    pub timestamp_unix: u64,
    pub label: String,
    pub detail: String,
    pub level: String, // "info" | "ok" | "warn"
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StuckTelemetry {
    pub mode: String,
    pub trips: u64,
    pub repeat_trips: u64,
    pub alt_trips: u64,
    pub error_trips: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub uptime_sec: u64,
    pub config: EngineConfigInfo,
    pub phase: String, // "IDLE" | "PREFILL" | "DECODE"
    pub active_requests: u64,
    pub requests_total: u64,

    // Throughput & latency
    pub live_decode_tps: f64,
    pub peak_decode_tps: f64,
    pub avg_decode_tps: f64,
    pub last_prefill_tps: f64,
    pub last_ttft_ms: f64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_generated_tokens: u64,
    pub total_decode_sec: f64,

    // Context & Prefix Cache
    pub ctx_pos: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub cp_slots_used: usize,
    pub cp_slots_max: usize,
    pub cp_restores: u64,
    pub cp_ram_mb: f64,

    // DFlash2 Speculative Decoding
    pub dflash_cycles: u64,
    pub dflash_accepted: u64,
    pub dflash_drafted: u64,
    pub dflash_last_l: usize,
    pub dflash_ema_acc: f64,

    // SLRU Expert Cache (if enabled)
    pub slru_enabled: bool,
    pub slru_hits: u64,
    pub slru_misses: u64,
    pub slru_prefetch_hits: u64,

    // Server Stuck-Loop Detector
    pub stuck: StuckTelemetry,

    // Apple Silicon Hardware Telemetry
    pub hw: HwMetrics,

    // Optional live memory breakdown (updated via `TelemetryStore::update_memory_breakdown`)
    #[serde(default)]
    pub weights_gb: f64,
    #[serde(default)]
    pub kv_cache_gb: f64,

    // Sparkline rolling histories (integers scaled for Ratatui Sparkline)
    /// Decode tok/s * 10 (e.g. 671 = 67.1 tok/s)
    pub decode_tps_hist: Vec<u64>,
    /// GPU Device Utilization % (0..=100)
    pub gpu_util_hist: Vec<u64>,
    /// GPU Power Watts * 10 (e.g. 142 = 14.2 W)
    pub gpu_power_hist: Vec<u64>,

    // Scrolling recent events
    pub events: Vec<ActivityEvent>,
}

struct TelemetryInner {
    started_at: Instant,
    config: EngineConfigInfo,
    phase: String,
    active_requests: u64,
    requests_total: u64,

    live_decode_tps: f64,
    peak_decode_tps: f64,
    last_prefill_tps: f64,
    last_ttft_ms: f64,
    total_prompt_tokens: u64,
    total_cached_tokens: u64,
    total_generated_tokens: u64,
    total_decode_sec: f64,

    ctx_pos: usize,
    prefix_cache_hits: u64,
    prefix_cache_misses: u64,
    cp_slots_used: usize,
    cp_slots_max: usize,
    cp_restores: u64,
    cp_ram_mb: f64,

    dflash_cycles: u64,
    dflash_accepted: u64,
    dflash_drafted: u64,
    dflash_last_l: usize,
    dflash_ema_acc: f64,

    slru_enabled: bool,
    slru_hits: u64,
    slru_misses: u64,
    slru_prefetch_hits: u64,

    stuck: StuckTelemetry,
    hw: HwMetrics,
    weights_gb: f64,
    kv_cache_gb: f64,

    decode_tps_hist: VecDeque<u64>,
    gpu_util_hist: VecDeque<u64>,
    gpu_power_hist: VecDeque<u64>,
    events: VecDeque<ActivityEvent>,
}

/// Thread-safe live metrics store shared between the engine, OpenAI server, and TUI.
#[derive(Clone)]
pub struct TelemetryStore {
    inner: Arc<Mutex<TelemetryInner>>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn push_capped<T>(dq: &mut VecDeque<T>, val: T, cap: usize) {
    if dq.len() >= cap {
        dq.pop_front();
    }
    dq.push_back(val);
}

impl TelemetryStore {
    pub fn new(config: EngineConfigInfo) -> Self {
        let stuck_mode = config.stuck_mode.clone();
        let mut events = VecDeque::with_capacity(MAX_EVENTS);
        events.push_back(ActivityEvent {
            timestamp_unix: now_unix(),
            label: "READY".to_string(),
            detail: format!(
                "{} | {} | load {:.0}ms | Metal {:.2} GB",
                config.model_id, config.quant_label, config.load_ms, config.metal_active_gb
            ),
            level: "ok".to_string(),
        });
        Self {
            inner: Arc::new(Mutex::new(TelemetryInner {
                started_at: Instant::now(),
                config,
                phase: "IDLE".to_string(),
                active_requests: 0,
                requests_total: 0,
                live_decode_tps: 0.0,
                peak_decode_tps: 0.0,
                last_prefill_tps: 0.0,
                last_ttft_ms: 0.0,
                total_prompt_tokens: 0,
                total_cached_tokens: 0,
                total_generated_tokens: 0,
                total_decode_sec: 0.0,
                ctx_pos: 0,
                prefix_cache_hits: 0,
                prefix_cache_misses: 0,
                cp_slots_used: 0,
                cp_slots_max: 0,
                cp_restores: 0,
                cp_ram_mb: 0.0,
                dflash_cycles: 0,
                dflash_accepted: 0,
                dflash_drafted: 0,
                dflash_last_l: 8,
                dflash_ema_acc: 0.0,
                slru_enabled: false,
                slru_hits: 0,
                slru_misses: 0,
                slru_prefetch_hits: 0,
                stuck: StuckTelemetry {
                    mode: stuck_mode,
                    ..Default::default()
                },
                hw: HwMetrics::default(),
                weights_gb: 0.0,
                kv_cache_gb: 0.0,
                decode_tps_hist: VecDeque::with_capacity(MAX_HISTORY),
                gpu_util_hist: VecDeque::with_capacity(MAX_HISTORY),
                gpu_power_hist: VecDeque::with_capacity(MAX_HISTORY),
                events,
            })),
        }
    }

    pub fn update_hw(&self, hw: HwMetrics, metal_active_gb: Option<f64>) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some(m) = metal_active_gb {
                g.config.metal_active_gb = m;
            }
            push_capped(&mut g.gpu_util_hist, hw.gpu_device_util_pct as u64, MAX_HISTORY);
            if let Some(pw) = hw.gpu_power_w {
                push_capped(&mut g.gpu_power_hist, (pw * 10.0).round().max(0.0) as u64, MAX_HISTORY);
            }
            g.hw = hw;
        }
    }

    pub fn update_memory_breakdown(&self, weights_gb: f64, kv_cache_gb: f64) {
        if let Ok(mut g) = self.inner.lock() {
            g.weights_gb = weights_gb.max(0.0);
            g.kv_cache_gb = kv_cache_gb.max(0.0);
        }
    }

    pub fn begin_prefill(&self, prompt_tokens: usize, cached_tokens: usize) {
        if let Ok(mut g) = self.inner.lock() {
            g.phase = "PREFILL".to_string();
            g.active_requests += 1;
            g.requests_total += 1;
            g.total_prompt_tokens += prompt_tokens as u64;
            g.total_cached_tokens += cached_tokens as u64;
            if cached_tokens > 0 {
                g.prefix_cache_hits += 1;
            } else if g.requests_total > 1 {
                g.prefix_cache_misses += 1;
            }
        }
    }

    pub fn finish_prefill(&self, prompt_len: usize, cached_tokens: usize, pp_sec: f64) {
        if let Ok(mut g) = self.inner.lock() {
            let new_toks = prompt_len.saturating_sub(cached_tokens);
            g.last_ttft_ms = pp_sec * 1000.0;
            if new_toks > 0 && pp_sec > 0.0 {
                g.last_prefill_tps = new_toks as f64 / pp_sec;
            }
            g.ctx_pos = prompt_len;
            g.phase = "DECODE".to_string();
        }
    }

    pub fn record_decode_tick(
        &self,
        live_tps: f64,
        ctx_pos: usize,
        dflash_delta: Option<(usize, usize, usize, f64)>,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            g.phase = "DECODE".to_string();
            g.live_decode_tps = live_tps;
            if live_tps > g.peak_decode_tps {
                g.peak_decode_tps = live_tps;
            }
            g.ctx_pos = ctx_pos;
            push_capped(
                &mut g.decode_tps_hist,
                (live_tps * 10.0).round().max(0.0) as u64,
                MAX_HISTORY,
            );
            if let Some((acc, drafted, last_l, ema_acc)) = dflash_delta {
                g.dflash_cycles += 1;
                g.dflash_accepted += acc as u64;
                g.dflash_drafted += drafted as u64;
                g.dflash_last_l = last_l;
                g.dflash_ema_acc = ema_acc;
            }
        }
    }

    pub fn update_slru(&self, enabled: bool, hits: u64, misses: u64, prefetch_hits: u64) {
        if let Ok(mut g) = self.inner.lock() {
            g.slru_enabled = enabled;
            g.slru_hits = hits;
            g.slru_misses = misses;
            g.slru_prefetch_hits = prefetch_hits;
        }
    }

    pub fn update_checkpoint_bank(&self, used: usize, max: usize, restores: u64, ram_mb: f64) {
        if let Ok(mut g) = self.inner.lock() {
            g.cp_slots_used = used;
            g.cp_slots_max = max;
            g.cp_restores = restores;
            g.cp_ram_mb = ram_mb;
        }
    }

    pub fn update_stuck(&self, mode: &str, trips: u64, repeat: u64, alt: u64, err: u64) {
        if let Ok(mut g) = self.inner.lock() {
            g.stuck = StuckTelemetry {
                mode: mode.to_string(),
                trips,
                repeat_trips: repeat,
                alt_trips: alt,
                error_trips: err,
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_request(
        &self,
        prompt_len: usize,
        cached_tokens: usize,
        pp_ms: f64,
        gen_tokens: usize,
        dec_sec: f64,
        tps: f64,
        ctx_pos: usize,
        finish_reason: &str,
        dflash_summary: Option<(usize, usize, usize)>,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_requests = g.active_requests.saturating_sub(1);
            if g.active_requests == 0 {
                g.phase = "IDLE".to_string();
            }
            g.total_generated_tokens += gen_tokens as u64;
            g.total_decode_sec += dec_sec;
            if tps > 0.0 {
                g.live_decode_tps = tps;
                if tps > g.peak_decode_tps {
                    g.peak_decode_tps = tps;
                }
                push_capped(
                    &mut g.decode_tps_hist,
                    (tps * 10.0).round().max(0.0) as u64,
                    MAX_HISTORY,
                );
            }
            g.ctx_pos = ctx_pos;

            let new_toks = prompt_len.saturating_sub(cached_tokens);
            let df_part = match dflash_summary {
                Some((cyc, acc, drafted)) if cyc > 0 => {
                    let rate = if drafted > 0 {
                        100.0 * acc as f64 / drafted as f64
                    } else {
                        0.0
                    };
                    format!(" | df {rate:.0}%")
                }
                _ => String::new(),
            };
            push_capped(
                &mut g.events,
                ActivityEvent {
                    timestamp_unix: now_unix(),
                    label: if cached_tokens > 0 {
                        "HIT".to_string()
                    } else {
                        "TURN".to_string()
                    },
                    detail: format!(
                        "pp={prompt_len} (cache={cached_tokens}, +{new_toks} in {pp_ms:.0}ms) | gen={gen_tokens} ({tps:.1} t/s){df_part} | {finish_reason}"
                    ),
                    level: if cached_tokens > 0 {
                        "ok".to_string()
                    } else {
                        "info".to_string()
                    },
                },
                MAX_EVENTS,
            );
        }
    }

    pub fn log_event(&self, label: &str, detail: String, level: &str) {
        if let Ok(mut g) = self.inner.lock() {
            push_capped(
                &mut g.events,
                ActivityEvent {
                    timestamp_unix: now_unix(),
                    label: label.to_string(),
                    detail,
                    level: level.to_string(),
                },
                MAX_EVENTS,
            );
        }
    }

    pub fn set_idle(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.active_requests = 0;
            g.phase = "IDLE".to_string();
        }
    }

    pub fn reset_session_stats(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.requests_total = 0;
            g.live_decode_tps = 0.0;
            g.peak_decode_tps = 0.0;
            g.last_prefill_tps = 0.0;
            g.last_ttft_ms = 0.0;
            g.total_prompt_tokens = 0;
            g.total_cached_tokens = 0;
            g.total_generated_tokens = 0;
            g.total_decode_sec = 0.0;
            g.prefix_cache_hits = 0;
            g.prefix_cache_misses = 0;
            g.dflash_cycles = 0;
            g.dflash_accepted = 0;
            g.dflash_drafted = 0;
            g.decode_tps_hist.clear();
            push_capped(
                &mut g.events,
                ActivityEvent {
                    timestamp_unix: now_unix(),
                    label: "RESET".to_string(),
                    detail: "Session counters cleared".to_string(),
                    level: "info".to_string(),
                },
                MAX_EVENTS,
            );
        }
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let g = self.inner.lock().unwrap();
        let avg_decode_tps = if g.total_decode_sec > 0.0 {
            g.total_generated_tokens as f64 / g.total_decode_sec
        } else {
            0.0
        };
        TelemetrySnapshot {
            uptime_sec: g.started_at.elapsed().as_secs(),
            config: g.config.clone(),
            phase: g.phase.clone(),
            active_requests: g.active_requests,
            requests_total: g.requests_total,
            live_decode_tps: g.live_decode_tps,
            peak_decode_tps: g.peak_decode_tps,
            avg_decode_tps,
            last_prefill_tps: g.last_prefill_tps,
            last_ttft_ms: g.last_ttft_ms,
            total_prompt_tokens: g.total_prompt_tokens,
            total_cached_tokens: g.total_cached_tokens,
            total_generated_tokens: g.total_generated_tokens,
            total_decode_sec: g.total_decode_sec,
            ctx_pos: g.ctx_pos,
            prefix_cache_hits: g.prefix_cache_hits,
            prefix_cache_misses: g.prefix_cache_misses,
            cp_slots_used: g.cp_slots_used,
            cp_slots_max: g.cp_slots_max,
            cp_restores: g.cp_restores,
            cp_ram_mb: g.cp_ram_mb,
            dflash_cycles: g.dflash_cycles,
            dflash_accepted: g.dflash_accepted,
            dflash_drafted: g.dflash_drafted,
            dflash_last_l: g.dflash_last_l,
            dflash_ema_acc: g.dflash_ema_acc,
            slru_enabled: g.slru_enabled,
            slru_hits: g.slru_hits,
            slru_misses: g.slru_misses,
            slru_prefetch_hits: g.slru_prefetch_hits,
            stuck: g.stuck.clone(),
            hw: g.hw.clone(),
            weights_gb: g.weights_gb,
            kv_cache_gb: g.kv_cache_gb,
            decode_tps_hist: g.decode_tps_hist.iter().copied().collect(),
            gpu_util_hist: g.gpu_util_hist.iter().copied().collect(),
            gpu_power_hist: g.gpu_power_hist.iter().copied().collect(),
            events: g.events.iter().cloned().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_store_tracks_prefill_decode_dflash_and_json_roundtrip() {
        let store = TelemetryStore::new(EngineConfigInfo {
            model_id: "LoyalAI/Pack-of-Pups".into(),
            quant_label: "d8/lm8/df4".into(),
            max_seq: 8192,
            dflash_enabled: true,
            ..Default::default()
        });
        store.begin_prefill(1200, 0);
        store.finish_prefill(1200, 0, 3.0);
        store.record_decode_tick(68.5, 1208, Some((5, 7, 8, 5.0)));
        store.update_memory_breakdown(11.8, 0.42);
        store.finish_request(1200, 0, 3000.0, 64, 1.0, 64.0, 1264, "stop", Some((10, 50, 70)));

        let snap = store.snapshot();
        assert_eq!(snap.phase, "IDLE");
        assert_eq!(snap.requests_total, 1);
        assert!((snap.peak_decode_tps - 68.5).abs() < 1e-6);
        assert!((snap.weights_gb - 11.8).abs() < 1e-6);
        assert!((snap.kv_cache_gb - 0.42).abs() < 1e-6);
        assert_eq!(snap.dflash_accepted, 5);
        assert_eq!(snap.dflash_drafted, 7);
        assert_eq!(snap.ctx_pos, 1264);

        let js = serde_json::to_string(&snap).unwrap();
        let back: TelemetrySnapshot = serde_json::from_str(&js).unwrap();
        assert_eq!(back.config.model_id, "LoyalAI/Pack-of-Pups");
        assert_eq!(back.total_generated_tokens, 64);
        assert!((back.weights_gb - 11.8).abs() < 1e-6);
        assert!((back.kv_cache_gb - 0.42).abs() < 1e-6);
    }
}
