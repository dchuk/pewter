//! Lightweight realtime terminal dashboard (`--tui` / `pewter monitor`) built with Ratatui.
//!
//! Layout and telemetry cues adapted from open-source Ratatui / Apple Silicon monitors
//! (`ratatui`, `vladkens/macmon`, `DingoOz/llm-visuals`, `llamamon`).

use crate::sysmon::SysMonitor;
use crate::telemetry::{TelemetrySnapshot, TelemetryStore};
use anyhow::{Context, Result, anyhow};
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, List, ListItem, Paragraph, Sparkline};
use ratatui::{Frame, Terminal};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

// =============================================================================
// Color Palette
// =============================================================================

const C_CYAN: Color = Color::Rgb(86, 212, 221);
const C_GREEN: Color = Color::Rgb(87, 217, 146);
const C_AMBER: Color = Color::Rgb(245, 194, 92);
const C_RED: Color = Color::Rgb(242, 108, 108);
const C_PURPLE: Color = Color::Rgb(178, 148, 245);
const C_MUTED: Color = Color::Rgb(132, 142, 158);
const C_BORDER: Color = Color::Rgb(68, 78, 96);
const C_TEXT: Color = Color::Rgb(230, 236, 244);

// =============================================================================
// RAII Terminal Guard (Always Restores Raw Mode + Alternate Screen)
// =============================================================================

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("Failed to enable terminal raw mode (is stdout a TTY?)")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)
            .context("Failed to enter alternate terminal screen")?;
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend).context("Failed to initialize Ratatui terminal")?;
        terminal.clear()?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

// =============================================================================
// UI Rendering
// =============================================================================

fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

fn phase_style(phase: &str) -> Style {
    match phase {
        "DECODE" => Style::default().fg(Color::Black).bg(C_GREEN).add_modifier(Modifier::BOLD),
        "PREFILL" => Style::default().fg(Color::Black).bg(C_AMBER).add_modifier(Modifier::BOLD),
        _ => Style::default().fg(C_TEXT).bg(Color::Rgb(54, 62, 78)).add_modifier(Modifier::BOLD),
    }
}

fn thermal_color(state: &str) -> Color {
    match state {
        "Nominal" => C_GREEN,
        "Fair" => C_AMBER,
        "Serious" | "Critical" => C_RED,
        _ => C_MUTED,
    }
}

fn pct_color(pct: f64) -> Color {
    if pct >= 88.0 {
        C_RED
    } else if pct >= 70.0 {
        C_AMBER
    } else {
        C_GREEN
    }
}

fn nvme_mbs_color(mbs: f64) -> Color {
    if mbs >= 1000.0 {
        C_RED
    } else if mbs >= 100.0 {
        C_AMBER
    } else if mbs >= 10.0 {
        C_TEXT
    } else {
        C_MUTED
    }
}

fn panel_block<'a>(title: &'a str, accent: Color) -> Block<'a> {
    Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(C_BORDER))
        .title(Span::styled(
            format!(" {title} "),
            Style::default().fg(accent).add_modifier(Modifier::BOLD),
        ))
}

/// Render the full realtime dashboard for a [`TelemetrySnapshot`].
pub fn render_dashboard(
    f: &mut Frame<'_>,
    snap: &TelemetrySnapshot,
    paused: bool,
    status_note: Option<&str>,
) {
    let area = f.area();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),  // Header bar
            Constraint::Length(9),  // Row 1: Throughput | GPU & Power
            Constraint::Length(9),  // Row 2: Unified Memory | Engine Internals
            Constraint::Min(6),     // Row 3: Live Activity Log
            Constraint::Length(1),  // Footer hotkeys
        ])
        .split(area);

    render_header(f, rows[0], snap);

    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(rows[1]);
    render_throughput(f, top_cols[0], snap);
    render_gpu_panel(f, top_cols[1], snap);

    let mid_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(rows[2]);
    render_memory_panel(f, mid_cols[0], snap);
    render_engine_internals(f, mid_cols[1], snap);

    render_activity_log(f, rows[3], snap);
    render_footer(f, rows[4], snap, paused, status_note);
}

fn render_header(f: &mut Frame<'_>, area: Rect, snap: &TelemetrySnapshot) {
    let chip = if snap.hw.chip_model.is_empty() {
        "Apple Silicon".to_string()
    } else if snap.hw.gpu_cores > 0 {
        format!("{} ({}c GPU)", snap.hw.chip_model, snap.hw.gpu_cores)
    } else {
        snap.hw.chip_model.clone()
    };
    let thermal = if snap.hw.thermal_state.is_empty() {
        "Nominal"
    } else {
        snap.hw.thermal_state.as_str()
    };
    let addr_part = if snap.config.bind_addr.contains(':') {
        format!("  {}", snap.config.bind_addr)
    } else {
        String::new()
    };

    let line = Line::from(vec![
        Span::styled(
            " PEWTER ",
            Style::default()
                .fg(Color::Black)
                .bg(C_CYAN)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            &snap.config.model_id,
            Style::default().fg(C_TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" [{}]", snap.config.quant_label),
            Style::default().fg(C_PURPLE),
        ),
        Span::styled(format!("  {chip}"), Style::default().fg(C_MUTED)),
        Span::raw("  "),
        Span::styled(format!(" {} ", snap.phase), phase_style(&snap.phase)),
        Span::raw("  "),
        Span::styled(
            format!("Thermal:{thermal}"),
            Style::default().fg(thermal_color(thermal)),
        ),
        Span::styled(
            format!("  Up:{}", format_uptime(snap.uptime_sec)),
            Style::default().fg(C_MUTED),
        ),
        Span::styled(addr_part, Style::default().fg(C_CYAN)),
    ]);

    let hdr = Paragraph::new(line).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(C_BORDER)),
    );
    f.render_widget(hdr, area);
}

fn render_throughput(f: &mut Frame<'_>, area: Rect, snap: &TelemetrySnapshot) {
    let block = panel_block("Throughput & Latency", C_CYAN);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(3)])
        .split(inner);

    let line1 = Line::from(vec![
        Span::styled("Decode ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:5.1} tok/s", snap.live_decode_tps),
            Style::default().fg(C_GREEN).add_modifier(Modifier::BOLD),
        ),
        Span::styled("   Peak ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:5.1}", snap.peak_decode_tps),
            Style::default().fg(C_CYAN),
        ),
        Span::styled("   Avg ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:5.1}", snap.avg_decode_tps),
            Style::default().fg(C_TEXT),
        ),
    ]);
    let line2 = Line::from(vec![
        Span::styled("Prefill ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:5.1} tok/s", snap.last_prefill_tps),
            Style::default().fg(C_AMBER).add_modifier(Modifier::BOLD),
        ),
        Span::styled("   TTFT ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:6.0} ms", snap.last_ttft_ms),
            Style::default().fg(C_TEXT),
        ),
    ]);
    let line3 = Line::from(vec![
        Span::styled("Reqs ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{} (act {})", snap.requests_total, snap.active_requests),
            Style::default().fg(C_TEXT),
        ),
        Span::styled("   Gen ", Style::default().fg(C_MUTED)),
        Span::styled(
            format_tokens(snap.total_generated_tokens),
            Style::default().fg(C_GREEN),
        ),
        Span::styled("   Prompt ", Style::default().fg(C_MUTED)),
        Span::styled(
            format_tokens(snap.total_prompt_tokens),
            Style::default().fg(C_CYAN),
        ),
    ]);
    f.render_widget(Paragraph::new(vec![line1, line2, line3]), chunks[0]);

    let max_val = snap
        .decode_tps_hist
        .iter()
        .copied()
        .max()
        .unwrap_or(100)
        .max(100);
    let spark = Sparkline::default()
        .block(
            Block::default().title(Span::styled(
                "Decode tok/s history",
                Style::default().fg(C_MUTED),
            )),
        )
        .data(&snap.decode_tps_hist)
        .max(max_val)
        .style(Style::default().fg(C_CYAN));
    f.render_widget(spark, chunks[1]);
}

fn render_gpu_panel(f: &mut Frame<'_>, area: Rect, snap: &TelemetrySnapshot) {
    let block = panel_block("Apple Silicon GPU & Power", C_GREEN);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(2),
            Constraint::Min(3),
        ])
        .split(inner);

    let util = snap.hw.gpu_device_util_pct.min(100);
    let gpu_gauge = Gauge::default()
        .gauge_style(
            Style::default()
                .fg(pct_color(util as f64))
                .bg(Color::Rgb(36, 42, 54)),
        )
        .percent(util as u16)
        .label(format!(
            "GPU Device {:3}%  (Ren {:2}% / Tile {:2}%)",
            util, snap.hw.gpu_renderer_util_pct, snap.hw.gpu_tiler_util_pct
        ));
    f.render_widget(gpu_gauge, chunks[0]);

    let pwr_line = match (snap.hw.gpu_power_w, snap.hw.cpu_power_w, snap.hw.ane_power_w) {
        (Some(g), c, a) => {
            let cpu_s = c.map(|v| format!("{v:4.1}W")).unwrap_or_else(|| "--".into());
            let ane_s = a.map(|v| format!("{v:4.1}W")).unwrap_or_else(|| "--".into());
            let tok_per_j = if g > 0.2 && snap.live_decode_tps > 0.0 {
                format!("   Eff {:.1} tok/J", snap.live_decode_tps / g)
            } else {
                String::new()
            };
            Line::from(vec![
                Span::styled("Power  GPU ", Style::default().fg(C_MUTED)),
                Span::styled(
                    format!("{g:4.1}W"),
                    Style::default().fg(C_AMBER).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("  CPU {cpu_s}  ANE {ane_s}"), Style::default().fg(C_TEXT)),
                Span::styled(tok_per_j, Style::default().fg(C_GREEN)),
            ])
        }
        _ => Line::from(vec![
            Span::styled("Power  ", Style::default().fg(C_MUTED)),
            Span::styled("IOReport sampling...", Style::default().fg(C_MUTED)),
        ]),
    };
    let gpu_mem_line = Line::from(vec![
        Span::styled("IOAccel Mem  In-Use ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:.2} GB", snap.hw.gpu_in_use_mem_gb),
            Style::default().fg(C_TEXT),
        ),
        Span::styled("   Alloc ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{:.2} GB", snap.hw.gpu_alloc_mem_gb),
            Style::default().fg(C_MUTED),
        ),
    ]);
    f.render_widget(Paragraph::new(vec![pwr_line, gpu_mem_line]), chunks[1]);

    let spark = Sparkline::default()
        .block(
            Block::default().title(Span::styled(
                "GPU Utilization % history",
                Style::default().fg(C_MUTED),
            )),
        )
        .data(&snap.gpu_util_hist)
        .max(100)
        .style(Style::default().fg(C_GREEN));
    f.render_widget(spark, chunks[2]);
}

fn render_memory_panel(f: &mut Frame<'_>, area: Rect, snap: &TelemetrySnapshot) {
    let block = panel_block("Unified Memory & Metal Footprint", C_PURPLE);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(2),
        ])
        .split(inner);

    let max_ws = snap.config.metal_max_working_set_gb.max(1.0);
    let metal_pct = ((snap.config.metal_active_gb / max_ws) * 100.0).clamp(0.0, 100.0);
    let metal_gauge = Gauge::default()
        .gauge_style(
            Style::default()
                .fg(C_PURPLE)
                .bg(Color::Rgb(36, 42, 54)),
        )
        .percent(metal_pct.round() as u16)
        .label(format!(
            "Metal Active  {:.2} / {:.1} GB ({:.0}%)",
            snap.config.metal_active_gb, max_ws, metal_pct
        ));
    f.render_widget(metal_gauge, chunks[0]);

    let total_ram = snap.hw.sys_ram_total_gb.max(1.0);
    let ram_pct = ((snap.hw.sys_ram_used_gb / total_ram) * 100.0).clamp(0.0, 100.0);
    let ram_gauge = Gauge::default()
        .gauge_style(
            Style::default()
                .fg(pct_color(ram_pct))
                .bg(Color::Rgb(36, 42, 54)),
        )
        .percent(ram_pct.round() as u16)
        .label(format!(
            "Unified RAM   {:.2} / {:.0} GiB ({:.0}%)",
            snap.hw.sys_ram_used_gb, total_ram, ram_pct
        ));
    f.render_widget(ram_gauge, chunks[2]);

    let detail = vec![
        Line::from(vec![
            Span::styled("Dirty Phys ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{:.2} GB", snap.hw.proc_phys_gb),
                Style::default().fg(C_CYAN).add_modifier(Modifier::BOLD),
            ),
            Span::styled("   RSS ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{:.2} GB", snap.hw.proc_rss_gb),
                Style::default().fg(C_TEXT),
            ),
            Span::styled("   Load ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{:.0} ms", snap.config.load_ms),
                Style::default().fg(C_TEXT),
            ),
        ]),
        Line::from(vec![
            Span::styled("Swap ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{:.2} / {:.2} GiB", snap.hw.swap_used_gb, snap.hw.swap_total_gb),
                Style::default().fg(if snap.hw.swap_used_gb > 0.5 {
                    C_AMBER
                } else {
                    C_GREEN
                }),
            ),
            Span::styled("   Avail ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{:.1} GiB", snap.hw.sys_ram_avail_gb),
                Style::default().fg(C_TEXT),
            ),
            Span::styled("   Press:", Style::default().fg(C_MUTED)),
            Span::styled(
                if snap.hw.mem_pressure.is_empty() {
                    "Normal"
                } else {
                    snap.hw.mem_pressure.as_str()
                },
                Style::default().fg(match snap.hw.mem_pressure.as_str() {
                    "Critical" => C_RED,
                    "Warn" => C_AMBER,
                    _ => C_GREEN,
                }),
            ),
        ]),
        {
            let mut spans = vec![
                Span::styled("NVMe ", Style::default().fg(C_MUTED)),
                Span::styled(
                    format!("↓{:>5.1} MB/s", snap.hw.nvme_read_mbs),
                    Style::default().fg(nvme_mbs_color(snap.hw.nvme_read_mbs)),
                ),
                Span::raw("  "),
                Span::styled(
                    format!("↑{:>4.1} MB/s", snap.hw.nvme_write_mbs),
                    Style::default().fg(nvme_mbs_color(snap.hw.nvme_write_mbs)),
                ),
            ];
            if snap.weights_gb > 0.0 || snap.kv_cache_gb > 0.0 {
                spans.push(Span::styled("   Wts ", Style::default().fg(C_MUTED)));
                spans.push(Span::styled(
                    format!("{:.2}G", snap.weights_gb),
                    Style::default().fg(C_PURPLE),
                ));
                spans.push(Span::styled(" KV ", Style::default().fg(C_MUTED)));
                spans.push(Span::styled(
                    format!("{:.2}G", snap.kv_cache_gb),
                    Style::default().fg(C_CYAN),
                ));
            }
            Line::from(spans)
        },
    ];
    f.render_widget(Paragraph::new(detail), chunks[4]);
}

fn render_engine_internals(f: &mut Frame<'_>, area: Rect, snap: &TelemetrySnapshot) {
    let block = panel_block("Engine Internals (DFlash2 / TQ4 KV / Cache)", C_AMBER);
    let inner = block.inner(area);
    f.render_widget(block, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Min(4)])
        .split(inner);

    let max_seq = snap.config.max_seq.max(1);
    let ctx_pct = ((snap.ctx_pos as f64 / max_seq as f64) * 100.0).clamp(0.0, 100.0);
    let ctx_gauge = Gauge::default()
        .gauge_style(
            Style::default()
                .fg(C_CYAN)
                .bg(Color::Rgb(36, 42, 54)),
        )
        .percent(ctx_pct.round() as u16)
        .label(format!(
            "Ctx {} / {} ({:.0}%)  TQ4 KV {:.1} MB",
            snap.ctx_pos, max_seq, ctx_pct, snap.config.kv_cache_mb
        ));
    f.render_widget(ctx_gauge, chunks[0]);

    // Prefix cache & Session Bank checkpoint summary
    let pfx_total = snap.prefix_cache_hits + snap.prefix_cache_misses;
    let cp_suffix = if snap.cp_slots_max > 0 {
        format!(
            "  Bank {}/{} ({:.0}MB, {}r)",
            snap.cp_slots_used, snap.cp_slots_max, snap.cp_ram_mb, snap.cp_restores
        )
    } else {
        String::new()
    };
    let pfx_line = if pfx_total > 0 {
        let rate = 100.0 * snap.prefix_cache_hits as f64 / pfx_total as f64;
        Line::from(vec![
            Span::styled("Prefix Cache ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{rate:5.1}% ({}/{})", snap.prefix_cache_hits, pfx_total),
                Style::default().fg(if rate >= 80.0 { C_GREEN } else { C_AMBER }),
            ),
            Span::styled("  Saved ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{} tok", format_tokens(snap.total_cached_tokens)),
                Style::default().fg(C_CYAN),
            ),
            Span::styled(cp_suffix, Style::default().fg(C_MUTED)),
        ])
    } else {
        Line::from(vec![
            Span::styled("Prefix Cache ", Style::default().fg(C_MUTED)),
            Span::styled(format!("ready{cp_suffix}"), Style::default().fg(C_MUTED)),
        ])
    };

    // DFlash2 speculative decoding summary
    let dflash_line = if snap.config.dflash_enabled {
        let acc_rate = if snap.dflash_drafted > 0 {
            100.0 * snap.dflash_accepted as f64 / snap.dflash_drafted as f64
        } else {
            0.0
        };
        let avg_keep = if snap.dflash_cycles > 0 {
            (snap.dflash_accepted + snap.dflash_cycles) as f64 / snap.dflash_cycles as f64
        } else {
            0.0
        };
        Line::from(vec![
            Span::styled("DFlash2      ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{acc_rate:4.1}% acc"),
                Style::default().fg(C_GREEN).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  {avg_keep:.2} tok/cyc  L={}  cyc={}", snap.dflash_last_l, snap.dflash_cycles),
                Style::default().fg(C_TEXT),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("DFlash2      ", Style::default().fg(C_MUTED)),
            Span::styled("disabled (standalone decode)", Style::default().fg(C_MUTED)),
        ])
    };

    // Backing modes & SLRU
    let backing_line = if snap.slru_enabled {
        let total = snap.slru_hits + snap.slru_misses;
        let hit_pct = if total > 0 {
            100.0 * snap.slru_hits as f64 / total as f64
        } else {
            0.0
        };
        Line::from(vec![
            Span::styled("SLRU Experts ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{hit_pct:4.1}% hit"),
                Style::default().fg(C_CYAN),
            ),
            Span::styled(
                format!("  pf={}  Emb:{} Eng:{}", snap.slru_prefetch_hits, snap.config.embed_mode, snap.config.engram_mode),
                Style::default().fg(C_TEXT),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("Backing      ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!(
                    "Emb:{}  Eng:{}  Exp:{}",
                    snap.config.embed_mode, snap.config.engram_mode, snap.config.experts_mode
                ),
                Style::default().fg(C_TEXT),
            ),
        ])
    };

    // Stuck-loop guard
    let stuck_line = Line::from(vec![
        Span::styled("Stuck Guard  ", Style::default().fg(C_MUTED)),
        Span::styled(
            format!("{}", snap.stuck.mode),
            Style::default().fg(if snap.stuck.mode == "enforce" {
                C_GREEN
            } else {
                C_MUTED
            }),
        ),
        Span::styled(
            format!(
                "   trips={} (rep:{} alt:{} err:{})",
                snap.stuck.trips,
                snap.stuck.repeat_trips,
                snap.stuck.alt_trips,
                snap.stuck.error_trips
            ),
            Style::default().fg(if snap.stuck.trips > 0 { C_AMBER } else { C_TEXT }),
        ),
    ]);

    f.render_widget(
        Paragraph::new(vec![pfx_line, dflash_line, backing_line, stuck_line]),
        chunks[2],
    );
}

fn render_activity_log(f: &mut Frame<'_>, area: Rect, snap: &TelemetrySnapshot) {
    let block = panel_block("Recent Inference Activity", C_CYAN);
    let items: Vec<ListItem<'_>> = snap
        .events
        .iter()
        .rev()
        .map(|ev| {
            let badge_color = match ev.level.as_str() {
                "ok" => C_GREEN,
                "warn" => C_AMBER,
                _ => C_CYAN,
            };
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("[{:^5}] ", ev.label),
                    Style::default().fg(badge_color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(&ev.detail, Style::default().fg(C_TEXT)),
            ]))
        })
        .collect();
    let list = List::new(items).block(block);
    f.render_widget(list, area);
}

fn render_footer(
    f: &mut Frame<'_>,
    area: Rect,
    _snap: &TelemetrySnapshot,
    paused: bool,
    status_note: Option<&str>,
) {
    let mut spans = vec![
        Span::styled(" [q] ", Style::default().fg(C_CYAN).add_modifier(Modifier::BOLD)),
        Span::styled("Quit   ", Style::default().fg(C_MUTED)),
        Span::styled("[r] ", Style::default().fg(C_CYAN).add_modifier(Modifier::BOLD)),
        Span::styled("Reset Stats   ", Style::default().fg(C_MUTED)),
        Span::styled("[p] ", Style::default().fg(C_CYAN).add_modifier(Modifier::BOLD)),
        Span::styled(
            if paused { "Resume" } else { "Pause " },
            Style::default().fg(if paused { C_AMBER } else { C_MUTED }),
        ),
    ];
    if paused {
        spans.push(Span::styled(
            "   PAUSED",
            Style::default().fg(C_AMBER).add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(note) = status_note {
        spans.push(Span::styled(format!("   {note}"), Style::default().fg(C_MUTED)));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

// =============================================================================
// Local Embedded TUI Loop (`pewter serve --tui`, `pewter bench --tui`)
// =============================================================================

/// Run the realtime TUI attached directly to an in-process [`TelemetryStore`].
/// Exits cleanly when the user presses `q` / `Esc` / `Ctrl-C`, or when `external_stop` is set.
pub fn run_local_tui(
    store: TelemetryStore,
    external_stop: Option<Arc<AtomicBool>>,
    refresh_ms: u64,
    status_note: Option<&str>,
) -> Result<()> {
    let mut guard = TerminalGuard::enter()?;
    let mut sysmon = SysMonitor::new();
    let tick = Duration::from_millis(refresh_ms.max(100));
    let mut last_hw = Instant::now() - tick;
    let mut paused = false;
    let mut cached_snap = store.snapshot();

    loop {
        if let Some(ref stop) = external_stop
            && stop.load(Ordering::Relaxed)
        {
            break;
        }

        if !paused && last_hw.elapsed() >= tick {
            let hw = sysmon.sample();
            store.update_hw(hw, None);
            cached_snap = store.snapshot();
            last_hw = Instant::now();
        } else if !paused {
            cached_snap = store.snapshot();
        }

        guard
            .terminal
            .draw(|f| render_dashboard(f, &cached_snap, paused, status_note))?;

        if event::poll(Duration::from_millis(50))?
            && let Event::Key(k) = event::read()?
        {
            match (k.code, k.modifiers) {
                (KeyCode::Char('q'), _)
                | (KeyCode::Esc, _)
                | (KeyCode::Char('c'), KeyModifiers::CONTROL) => break,
                (KeyCode::Char('r'), _) => store.reset_session_stats(),
                (KeyCode::Char('p'), _) => paused = !paused,
                _ => {}
            }
        }
    }
    Ok(())
}

// =============================================================================
// Remote Attach Mode (`pewter monitor http://127.0.0.1:8080`)
// =============================================================================

fn parse_http_host_port_path(raw: &str) -> Result<(String, u16, String)> {
    let stripped = raw
        .trim()
        .strip_prefix("http://")
        .or_else(|| raw.trim().strip_prefix("https://"))
        .unwrap_or(raw.trim());
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/v1/metrics"),
    };
    let path = if path == "/" || path.is_empty() {
        "/v1/metrics".to_string()
    } else if path.ends_with("/v1/metrics") {
        path.to_string()
    } else {
        format!("{}/v1/metrics", path.trim_end_matches('/'))
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (
            h.to_string(),
            p.parse::<u16>()
                .with_context(|| format!("Invalid port in URL '{raw}'"))?,
        ),
        None => (host_port.to_string(), 8080),
    };
    Ok((host, port, path))
}

fn fetch_remote_metrics(host: &str, port: u16, path: &str) -> Result<TelemetrySnapshot> {
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect_timeout(
        &addr
            .parse()
            .or_else(|_| {
                std::net::ToSocketAddrs::to_socket_addrs(&addr)?
                    .next()
                    .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "resolve failed"))
            })
            .with_context(|| format!("Cannot resolve {addr}"))?,
        Duration::from_millis(800),
    )?;
    stream.set_read_timeout(Some(Duration::from_millis(800)))?;
    stream.set_write_timeout(Some(Duration::from_millis(800)))?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;
    let mut buf = Vec::with_capacity(8192);
    stream.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf);
    let Some((_, body)) = text.split_once("\r\n\r\n") else {
        return Err(anyhow!("Malformed HTTP response from {addr}{path}"));
    };
    serde_json::from_str::<TelemetrySnapshot>(body.trim())
        .with_context(|| format!("Failed to parse /v1/metrics JSON from {addr}{path}"))
}

/// Attach the realtime TUI to a running `pewter serve` instance via `GET /v1/metrics`.
pub fn run_remote_monitor(url: &str, refresh_ms: u64) -> Result<()> {
    let (host, port, path) = parse_http_host_port_path(url)?;
    let mut guard = TerminalGuard::enter()?;
    let tick = Duration::from_millis(refresh_ms.max(100));
    let mut last_poll = Instant::now() - tick;
    let mut paused = false;
    let mut snap = TelemetrySnapshot::default();
    snap.config.model_id = format!("Connecting to {host}:{port}...");
    let mut note = format!("Remote: http://{host}:{port}{path}");

    loop {
        if !paused && last_poll.elapsed() >= tick {
            match fetch_remote_metrics(&host, port, &path) {
                Ok(s) => {
                    snap = s;
                    note = format!("Remote: http://{host}:{port}{path}");
                }
                Err(e) => {
                    note = format!("Disconnected ({host}:{port}): {e}");
                }
            }
            last_poll = Instant::now();
        }

        guard
            .terminal
            .draw(|f| render_dashboard(f, &snap, paused, Some(&note)))?;

        if event::poll(Duration::from_millis(50))?
            && let Event::Key(k) = event::read()?
        {
            match (k.code, k.modifiers) {
                (KeyCode::Char('q'), _)
                | (KeyCode::Esc, _)
                | (KeyCode::Char('c'), KeyModifiers::CONTROL) => break,
                (KeyCode::Char('p'), _) => paused = !paused,
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysmon::HwMetrics;
    use crate::telemetry::{ActivityEvent, EngineConfigInfo, StuckTelemetry};
    use ratatui::backend::TestBackend;

    #[test]
    fn dashboard_renders_cleanly_on_headless_test_backend() {
        let snap = TelemetrySnapshot {
            uptime_sec: 125,
            config: EngineConfigInfo {
                model_id: "LoyalAI/Pack-of-Pups".into(),
                quant_label: "d8/lm8/df4".into(),
                embed_mode: "SsdStream".into(),
                engram_mode: "SsdStream".into(),
                experts_mode: "resident".into(),
                dflash_enabled: true,
                adaptive_draft: true,
                max_seq: 8192,
                kv_cache_mb: 52.4,
                load_ms: 290.0,
                metal_active_gb: 12.20,
                metal_max_working_set_gb: 21.3,
                bind_addr: "127.0.0.1:8080".into(),
                stuck_mode: "enforce".into(),
            },
            phase: "DECODE".into(),
            active_requests: 1,
            requests_total: 6,
            live_decode_tps: 67.4,
            peak_decode_tps: 101.1,
            avg_decode_tps: 58.2,
            last_prefill_tps: 404.3,
            last_ttft_ms: 245.0,
            total_prompt_tokens: 12400,
            total_cached_tokens: 9800,
            total_generated_tokens: 820,
            total_decode_sec: 14.1,
            ctx_pos: 2996,
            prefix_cache_hits: 5,
            prefix_cache_misses: 0,
            cp_slots_used: 2,
            cp_slots_max: 4,
            cp_restores: 2,
            cp_ram_mb: 152.0,
            dflash_cycles: 140,
            dflash_accepted: 680,
            dflash_drafted: 920,
            dflash_last_l: 8,
            dflash_ema_acc: 4.9,
            slru_enabled: false,
            slru_hits: 0,
            slru_misses: 0,
            slru_prefetch_hits: 0,
            stuck: StuckTelemetry {
                mode: "enforce".into(),
                trips: 0,
                ..Default::default()
            },
            hw: HwMetrics {
                chip_model: "Apple M1 Pro".into(),
                gpu_cores: 14,
                gpu_device_util_pct: 94,
                gpu_renderer_util_pct: 92,
                gpu_tiler_util_pct: 12,
                gpu_in_use_mem_gb: 12.4,
                gpu_alloc_mem_gb: 13.1,
                gpu_power_w: Some(14.8),
                cpu_power_w: Some(2.3),
                ane_power_w: Some(0.0),
                proc_phys_gb: 0.32,
                proc_rss_gb: 0.41,
                sys_ram_used_gb: 18.4,
                sys_ram_total_gb: 32.0,
                swap_used_gb: 0.0,
                swap_total_gb: 0.0,
                thermal_state: "Nominal".into(),
                mem_pressure: "Normal".into(),
                sys_ram_avail_gb: 13.6,
                nvme_read_mbs: 245.6,
                nvme_write_mbs: 12.3,
            },
            weights_gb: 11.4,
            kv_cache_gb: 0.8,
            decode_tps_hist: vec![450, 520, 610, 674, 710, 660],
            gpu_util_hist: vec![12, 85, 94, 96, 94],
            gpu_power_hist: vec![21, 134, 148, 151],
            events: vec![ActivityEvent {
                timestamp_unix: 1,
                label: "HIT".into(),
                detail: "pp=2996 (cache=2905, +91 in 419ms) | gen=103 (54.6 t/s) | stop".into(),
                level: "ok".into(),
            }],
        };

        let backend = TestBackend::new(120, 34);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|f| render_dashboard(f, &snap, false, None))
            .unwrap();

        let buf = terminal.backend().buffer();
        let mut rendered = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                rendered.push_str(buf[(x, y)].symbol());
            }
            rendered.push('\n');
        }
        assert!(rendered.contains("PEWTER"));
        assert!(rendered.contains("Throughput & Latency"));
        assert!(rendered.contains("Apple Silicon GPU & Power"));
        assert!(rendered.contains("Unified Memory & Metal Footprint"));
        assert!(rendered.contains("Engine Internals"));
        assert!(rendered.contains("Recent Inference Activity"));
        assert!(rendered.contains("67.4 tok/s"));
        assert!(rendered.contains("14.8W"));
        assert!(rendered.contains("100.0%"));
        assert!(rendered.contains("NVMe ↓245.6 MB/s  ↑12.3 MB/s"));
        assert_eq!(nvme_mbs_color(0.0), C_MUTED);
        assert_eq!(nvme_mbs_color(9.9), C_MUTED);
        assert_eq!(nvme_mbs_color(10.0), C_TEXT);
        assert_eq!(nvme_mbs_color(100.0), C_AMBER);
        assert_eq!(nvme_mbs_color(1000.0), C_RED);
    }

    #[test]
    fn parse_monitor_url_defaults_and_custom_ports() {
        let (h, p, path) = parse_http_host_port_path("http://127.0.0.1:8080").unwrap();
        assert_eq!((h.as_str(), p, path.as_str()), ("127.0.0.1", 8080, "/v1/metrics"));
        let (h2, p2, path2) = parse_http_host_port_path("127.0.0.1:18080/v1/metrics").unwrap();
        assert_eq!((h2.as_str(), p2, path2.as_str()), ("127.0.0.1", 18080, "/v1/metrics"));
    }
}
