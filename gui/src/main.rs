//! Native macOS GPUI desktop interface for `pewter`:
//! 1. Card-based Model Family -> Preset Configuration picker & 1-click HTTP server launcher
//! 2. Built-in streaming Chat UI backed by the running `pewter serve` API
//! 3. Live Telemetry Dashboard with 100% data-point parity to `pewter --tui` / `pewter monitor`,
//!    updating in real time for both built-in Chat and external API requests.

mod api;
mod types;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpui::{
    App, Bounds, ClipboardItem, Context, FocusHandle, KeyBinding, KeyDownEvent, SharedString,
    TitlebarOptions, Window, WindowBounds, WindowOptions, actions, div, prelude::*, px, relative,
    rgb, size,
};
use gpui_platform::application;

use crate::api::{
    ManagedServer, StreamEvent, connect_host_port, discover_pewter_binary, fetch_metrics,
    load_presets_catalog, stream_chat_completion,
};
use crate::types::{
    ChatTurn, FamilyKey, PresetItem, PresetsCatalog, TelemetrySnapshot, format_tokens,
    format_uptime,
};

actions!(pewter_gui, [CloseWindow, QuitApp]);

// Brushed Pewter Dark Palette (matches `pewter --tui` visual identity)
const BG_ROOT: u32 = 0x0d1117;
const BG_SURFACE: u32 = 0x151b23;
const BG_ELEVATED: u32 = 0x1c2430;
const BG_SELECTED: u32 = 0x1e2c3a;
const BG_TRACK: u32 = 0x242a36;
const BORDER_SUBTLE: u32 = 0x2d3748;
const TEXT_PRIMARY: u32 = 0xe6ecf4;
const TEXT_MUTED: u32 = 0x848e9e;
const ACCENT_CYAN: u32 = 0x56d4dd;
const ACCENT_GREEN: u32 = 0x57d992;
const ACCENT_AMBER: u32 = 0xf5c25c;
const ACCENT_RED: u32 = 0xf26c6c;
const ACCENT_PURPLE: u32 = 0xb294f5;

const ADDR_PRESETS: &[&str] = &["127.0.0.1:8080", "127.0.0.1:8081", "0.0.0.0:8080"];
const CTX_PRESETS: &[usize] = &[4096, 8192, 16384, 32768];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Models,
    Chat,
    Dashboard,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ServerStatus {
    Stopped,
    Starting,
    Running,
    External,
    Error(String),
}

struct SharedRuntime {
    server: Mutex<Option<ManagedServer>>,
    metrics: Mutex<Option<TelemetrySnapshot>>,
    metrics_connected: AtomicBool,
    poll_addr: Mutex<String>,
    chat_events: Mutex<Vec<StreamEvent>>,
}

impl SharedRuntime {
    fn new(initial_addr: String) -> Self {
        Self {
            server: Mutex::new(None),
            metrics: Mutex::new(None),
            metrics_connected: AtomicBool::new(false),
            poll_addr: Mutex::new(initial_addr),
            chat_events: Mutex::new(Vec::new()),
        }
    }

    fn stop_server(&self) {
        if let Ok(mut g) = self.server.lock()
            && let Some(mut srv) = g.take()
        {
            srv.stop();
        }
    }
}

struct PewterApp {
    focus_handle: FocusHandle,
    pewter_bin: PathBuf,
    catalog: PresetsCatalog,
    active_tab: ActiveTab,

    // Card picker & server launch configuration
    selected_family: FamilyKey,
    selected_preset_slug: String,
    bind_addr: String,
    max_seq: usize,
    think_leash: bool,
    server_status: ServerStatus,
    status_notice: Option<String>,

    // Chat state
    messages: Vec<ChatTurn>,
    composer_text: String,
    enable_thinking: bool,
    is_streaming: bool,
    stream_cancel: Option<Arc<AtomicBool>>,

    // Live shared runtime (managed child process + background /v1/metrics + SSE deltas)
    shared: Arc<SharedRuntime>,
    last_snapshot: Option<TelemetrySnapshot>,
    recent_server_logs: Vec<String>,
}

impl PewterApp {
    fn new(
        pewter_bin: PathBuf,
        catalog: PresetsCatalog,
        shared: Arc<SharedRuntime>,
        focus_handle: FocusHandle,
        cx: &mut Context<Self>,
    ) -> Self {
        // Pick the first installed preset that fits RAM as default selection.
        let default_preset = catalog
            .presets
            .iter()
            .find(|p| p.installed && p.fits_ram)
            .or_else(|| catalog.presets.iter().find(|p| p.installed))
            .or_else(|| catalog.presets.first());

        let selected_family = match default_preset.map(|p| p.family_slug.as_str()) {
            Some("glimmer") => FamilyKey::Glimmer,
            Some("neutrino") => FamilyKey::Neutrino,
            _ => FamilyKey::Pups,
        };
        let selected_preset_slug = default_preset
            .map(|p| p.slug.clone())
            .unwrap_or_else(|| "pups-low-ram".to_string());
        let max_seq = default_preset.map(|p| p.default_max_seq).unwrap_or(4096);

        // Background OS thread polling `/v1/metrics` every 250ms so GPUI rendering never blocks.
        let poll_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("pewter-gui-metrics".to_string())
            .spawn(move || loop {
                let addr = poll_shared
                    .poll_addr
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_else(|_| "127.0.0.1:8080".to_string());
                match fetch_metrics(&addr) {
                    Ok(snap) => {
                        if let Ok(mut g) = poll_shared.metrics.lock() {
                            *g = Some(snap);
                        }
                        poll_shared.metrics_connected.store(true, Ordering::Release);
                    }
                    Err(_) => {
                        poll_shared.metrics_connected.store(false, Ordering::Release);
                    }
                }
                std::thread::sleep(Duration::from_millis(250));
            })
            .ok();

        // UI refresh timer pulling live metrics & streaming SSE chat deltas onto the GPUI entity.
        cx.spawn(async move |this, cx| loop {
            let alive = this.update(cx, |app, cx| {
                if app.sync_from_shared() {
                    cx.notify();
                }
            });
            if alive.is_err() {
                break;
            }
            cx.background_executor()
                .timer(Duration::from_millis(80))
                .await;
        })
        .detach();

        Self {
            focus_handle,
            pewter_bin,
            catalog,
            active_tab: ActiveTab::Models,
            selected_family,
            selected_preset_slug,
            bind_addr: "127.0.0.1:8080".to_string(),
            max_seq,
            think_leash: false,
            server_status: ServerStatus::Stopped,
            status_notice: None,
            messages: Vec::new(),
            composer_text: String::new(),
            enable_thinking: true,
            is_streaming: false,
            stream_cancel: None,
            shared,
            last_snapshot: None,
            recent_server_logs: Vec::new(),
        }
    }

    fn sync_from_shared(&mut self) -> bool {
        let mut changed = false;

        // 1. Drain any incoming chat SSE deltas.
        let drained: Vec<StreamEvent> = self
            .shared
            .chat_events
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        if !drained.is_empty() {
            changed = true;
            for ev in drained {
                match ev {
                    StreamEvent::Delta(piece) => {
                        if let Some(last) = self.messages.last_mut()
                            && last.role == "assistant"
                        {
                            last.raw_content.push_str(&piece);
                        }
                    }
                    StreamEvent::Done {
                        tok_per_sec,
                        completion_tokens,
                    } => {
                        if let Some(last) = self.messages.last_mut()
                            && last.role == "assistant"
                        {
                            last.streaming = false;
                            last.tok_per_sec = tok_per_sec;
                            last.completion_tokens = completion_tokens;
                        }
                        self.is_streaming = false;
                        self.stream_cancel = None;
                    }
                    StreamEvent::Error(msg) => {
                        if let Some(last) = self.messages.last_mut()
                            && last.role == "assistant"
                        {
                            if last.raw_content.is_empty() {
                                last.raw_content = format!("[Error: {msg}]");
                            } else {
                                last.raw_content.push_str(&format!("\n[Error: {msg}]"));
                            }
                            last.streaming = false;
                        }
                        self.is_streaming = false;
                        self.stream_cancel = None;
                        self.status_notice = Some(msg);
                    }
                }
            }
        }

        // 2. Check managed child process state & stderr logs.
        let mut managed_running = false;
        let mut exited_msg: Option<String> = None;
        let mut new_logs: Vec<String> = Vec::new();
        if let Ok(mut g) = self.shared.server.lock()
            && let Some(ref mut srv) = *g
        {
            new_logs = srv.recent_logs(6);
            if let Some(msg) = srv.is_exited() {
                exited_msg = Some(msg);
                *g = None;
            } else {
                managed_running = true;
            }
        }
        if new_logs != self.recent_server_logs {
            self.recent_server_logs = new_logs;
            changed = true;
        }

        // 3. Pull latest `/v1/metrics` snapshot.
        let connected = self.shared.metrics_connected.load(Ordering::Acquire);
        if connected {
            if let Ok(g) = self.shared.metrics.lock()
                && let Some(ref snap) = *g
            {
                self.last_snapshot = Some(snap.clone());
                changed = true;
            }
        }

        // 4. Update high-level server status cleanly.
        let next_status = if let Some(msg) = exited_msg {
            ServerStatus::Error(msg)
        } else if managed_running {
            if connected {
                ServerStatus::Running
            } else {
                ServerStatus::Starting
            }
        } else if connected {
            ServerStatus::External
        } else {
            match self.server_status {
                ServerStatus::Error(_) => self.server_status.clone(),
                _ => ServerStatus::Stopped,
            }
        };
        if next_status != self.server_status {
            self.server_status = next_status;
            changed = true;
        }

        changed
    }

    fn selected_preset(&self) -> Option<&PresetItem> {
        self.catalog
            .presets
            .iter()
            .find(|p| p.slug == self.selected_preset_slug)
    }

    fn family_presets(&self, fam: FamilyKey) -> Vec<&PresetItem> {
        self.catalog
            .presets
            .iter()
            .filter(|p| p.family_slug == fam.slug())
            .collect()
    }

    fn select_family(&mut self, fam: FamilyKey, cx: &mut Context<Self>) {
        self.selected_family = fam;
        self.status_notice = None;
        let first_slug = self
            .catalog
            .presets
            .iter()
            .find(|p| p.family_slug == fam.slug() && p.installed && p.fits_ram)
            .or_else(|| {
                self.catalog
                    .presets
                    .iter()
                    .find(|p| p.family_slug == fam.slug())
            })
            .map(|p| (p.slug.clone(), p.default_max_seq));
        if let Some((slug, def_ctx)) = first_slug {
            self.selected_preset_slug = slug;
            self.max_seq = def_ctx;
        }
        cx.notify();
    }

    fn select_preset(&mut self, slug: String, default_max_seq: usize, cx: &mut Context<Self>) {
        self.selected_preset_slug = slug;
        self.max_seq = default_max_seq;
        self.status_notice = None;
        cx.notify();
    }

    fn set_bind_addr(&mut self, addr: String, cx: &mut Context<Self>) {
        self.bind_addr = addr.clone();
        if let Ok(mut g) = self.shared.poll_addr.lock() {
            *g = addr;
        }
        self.last_snapshot = None;
        cx.notify();
    }

    fn start_server(&mut self, cx: &mut Context<Self>) {
        let Some(preset) = self.selected_preset().cloned() else {
            self.status_notice = Some("Select a preset first.".to_string());
            cx.notify();
            return;
        };
        if !preset.installed {
            self.status_notice = Some(format!(
                "{} weights are not downloaded locally yet — see README Quick Start.",
                preset.title
            ));
            cx.notify();
            return;
        }

        // Stop any existing managed server before starting a new one.
        self.stop_generation();
        self.shared.stop_server();
        self.last_snapshot = None;
        self.recent_server_logs.clear();
        if let Ok(mut g) = self.shared.poll_addr.lock() {
            *g = self.bind_addr.clone();
        }

        match ManagedServer::spawn(
            &self.pewter_bin,
            &preset.flag,
            &self.bind_addr,
            self.max_seq,
            self.think_leash,
        ) {
            Ok(srv) => {
                if let Ok(mut g) = self.shared.server.lock() {
                    *g = Some(srv);
                }
                self.server_status = ServerStatus::Starting;
                self.status_notice = Some(format!(
                    "Starting `pewter serve {} --addr {} --max-seq {}`...",
                    preset.flag, self.bind_addr, self.max_seq
                ));
            }
            Err(err) => {
                self.server_status = ServerStatus::Error(format!("{err:#}"));
                self.status_notice = Some(format!("{err:#}"));
            }
        }
        cx.notify();
    }

    fn stop_server(&mut self, cx: &mut Context<Self>) {
        self.stop_generation();
        self.shared.stop_server();
        self.shared.metrics_connected.store(false, Ordering::Release);
        if let Ok(mut g) = self.shared.metrics.lock() {
            *g = None;
        }
        self.last_snapshot = None;
        self.server_status = ServerStatus::Stopped;
        self.status_notice = Some("Server stopped and unified memory released.".to_string());
        cx.notify();
    }

    fn server_ready(&self) -> bool {
        matches!(
            self.server_status,
            ServerStatus::Running | ServerStatus::External
        )
    }

    fn stop_generation(&mut self) {
        if let Some(cancel) = self.stream_cancel.take() {
            cancel.store(true, Ordering::Release);
        }
        self.is_streaming = false;
    }

    fn send_chat_message(&mut self, cx: &mut Context<Self>) {
        let prompt = self.composer_text.trim().to_string();
        if prompt.is_empty() || self.is_streaming {
            return;
        }
        if !self.server_ready() {
            self.status_notice =
                Some("Start a model server in Models & Server before chatting.".to_string());
            cx.notify();
            return;
        }

        self.composer_text.clear();
        self.status_notice = None;
        self.messages.push(ChatTurn {
            role: "user".to_string(),
            raw_content: prompt,
            tok_per_sec: None,
            completion_tokens: None,
            streaming: false,
        });

        let wire_messages: Vec<(String, String)> = self
            .messages
            .iter()
            .map(|m| {
                if m.role == "assistant" {
                    let (_, visible) = m.split_thinking();
                    (m.role.clone(), visible)
                } else {
                    (m.role.clone(), m.raw_content.clone())
                }
            })
            .collect();

        self.messages.push(ChatTurn {
            role: "assistant".to_string(),
            raw_content: String::new(),
            tok_per_sec: None,
            completion_tokens: None,
            streaming: true,
        });

        let cancel = Arc::new(AtomicBool::new(false));
        self.stream_cancel = Some(Arc::clone(&cancel));
        self.is_streaming = true;

        let addr = self.bind_addr.clone();
        let thinking = self.enable_thinking;
        let leash = self.think_leash;
        let shared = Arc::clone(&self.shared);

        std::thread::Builder::new()
            .name("pewter-gui-chat".to_string())
            .spawn(move || {
                stream_chat_completion(&addr, &wire_messages, thinking, leash, cancel, |ev| {
                    if let Ok(mut g) = shared.chat_events.lock() {
                        g.push(ev);
                    }
                });
            })
            .ok();

        cx.notify();
    }

    fn handle_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if self.active_tab != ActiveTab::Chat {
            return;
        }
        let ks = &event.keystroke;
        if ks.modifiers.platform && ks.key.eq_ignore_ascii_case("v") {
            if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
                self.composer_text.push_str(&text);
                cx.notify();
            }
            return;
        }
        if ks.modifiers.platform && ks.key.eq_ignore_ascii_case("k") {
            self.composer_text.clear();
            cx.notify();
            return;
        }
        match ks.key.as_str() {
            "backspace" => {
                self.composer_text.pop();
                cx.notify();
            }
            "enter" => {
                if ks.modifiers.shift {
                    self.composer_text.push('\n');
                    cx.notify();
                } else {
                    self.send_chat_message(cx);
                }
            }
            "escape" => {
                if self.is_streaming {
                    self.stop_generation();
                    cx.notify();
                }
            }
            _ => {
                if !ks.modifiers.platform
                    && !ks.modifiers.control
                    && !ks.modifiers.alt
                    && let Some(ref ch) = ks.key_char
                {
                    // Ignore non-printable control characters.
                    if !ch.chars().all(|c| c.is_control()) {
                        self.composer_text.push_str(ch);
                        cx.notify();
                    }
                }
            }
        }
    }

    // =========================================================================
    // Top Header & Navigation
    // =========================================================================

    fn render_top_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (status_label, status_color) = match &self.server_status {
            ServerStatus::Running => ("RUNNING", ACCENT_GREEN),
            ServerStatus::External => ("CONNECTED", ACCENT_CYAN),
            ServerStatus::Starting => ("STARTING...", ACCENT_AMBER),
            ServerStatus::Stopped => ("STOPPED", TEXT_MUTED),
            ServerStatus::Error(_) => ("ERROR", ACCENT_RED),
        };

        let hw_label = format!(
            "{} · {} GPU · {:.0} GB · ~{:.0} GB/s",
            if self.catalog.chip_model.is_empty() {
                "Apple Silicon"
            } else {
                &self.catalog.chip_model
            },
            self.catalog.gpu_cores,
            self.catalog.sys_ram_gb,
            self.catalog.est_bw_gbs
        );

        let live_pill = if let Some(ref snap) = self.last_snapshot {
            format!(
                "{} · {:.1} tok/s · {:.2} GB Metal",
                if snap.phase.is_empty() { "IDLE" } else { &snap.phase },
                snap.live_decode_tps,
                snap.config.metal_active_gb
            )
        } else {
            format!("http://{}", connect_host_port(&self.bind_addr))
        };

        let tab_btn = |id: &'static str, label: &'static str, tab: ActiveTab| {
            let active = self.active_tab == tab;
            div()
                .id(id)
                .px_3()
                .py_1()
                .rounded_md()
                .cursor_pointer()
                .text_sm()
                .font_weight(if active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::NORMAL
                })
                .bg(if active { rgb(BG_SELECTED) } else { rgb(BG_SURFACE) })
                .border_1()
                .border_color(if active {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(BORDER_SUBTLE)
                })
                .text_color(if active {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(TEXT_MUTED)
                })
                .hover(|s| s.bg(rgb(BG_ELEVATED)).text_color(rgb(TEXT_PRIMARY)))
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.active_tab = tab;
                    if tab == ActiveTab::Chat {
                        this.focus_handle.focus(window, cx);
                    }
                    cx.notify();
                }))
                .child(label)
        };

        let has_managed = self
            .shared
            .server
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);

        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .px_4()
            .py_3()
            .bg(rgb(BG_SURFACE))
            .border_b_1()
            .border_color(rgb(BORDER_SUBTLE))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(rgb(ACCENT_CYAN))
                            .text_color(rgb(BG_ROOT))
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .child("PEWTER"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT_MUTED))
                            .child(hw_label),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .ml_4()
                            .child(tab_btn("tab-models", "Models & Server", ActiveTab::Models))
                            .child(tab_btn("tab-chat", "Chat", ActiveTab::Chat))
                            .child(tab_btn("tab-dash", "Live Dashboard", ActiveTab::Dashboard)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT_MUTED))
                            .child(live_pill),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(rgb(BG_ELEVATED))
                            .border_1()
                            .border_color(rgb(status_color))
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(status_color))
                            .child(status_label),
                    )
                    .when(has_managed, |this| {
                        this.child(
                            div()
                                .id("top-stop-btn")
                                .px_3()
                                .py_1()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(BG_ELEVATED))
                                .border_1()
                                .border_color(rgb(ACCENT_RED))
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(ACCENT_RED))
                                .hover(|s| s.bg(rgb(0x3a1d24)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.stop_server(cx);
                                }))
                                .child("Stop Server"),
                        )
                    }),
            )
    }

    // =========================================================================
    // View 1: Models & Server (Card-Based Family -> Preset Selector)
    // =========================================================================

    fn render_models_view(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let family_cards = FamilyKey::ALL.iter().map(|&fam| {
            let selected = self.selected_family == fam;
            let presets = self.family_presets(fam);
            let ready_cnt = presets.iter().filter(|p| p.installed).count();
            let total_cnt = presets.len();
            let badge_color = if ready_cnt > 0 { ACCENT_GREEN } else { TEXT_MUTED };
            let badge_txt = if ready_cnt > 0 {
                format!("{ready_cnt}/{total_cnt} READY")
            } else {
                "NOT DOWNLOADED".to_string()
            };

            div()
                .id(SharedString::from(format!("fam-{}", fam.slug())))
                .flex_1()
                .flex()
                .flex_col()
                .gap_2()
                .p_4()
                .rounded_lg()
                .cursor_pointer()
                .bg(if selected {
                    rgb(BG_SELECTED)
                } else {
                    rgb(BG_SURFACE)
                })
                .border_1()
                .border_color(if selected {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(BORDER_SUBTLE)
                })
                .hover(|s| s.bg(rgb(BG_ELEVATED)))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.select_family(fam, cx);
                }))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_base()
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child(fam.title()),
                        )
                        .child(
                            div()
                                .px_2()
                                .py_0p5()
                                .rounded_sm()
                                .bg(rgb(BG_ROOT))
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(badge_color))
                                .child(badge_txt),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(ACCENT_PURPLE))
                        .child(fam.subtitle()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(TEXT_MUTED))
                        .child(fam.blurb()),
                )
                .child(
                    div()
                        .pt_1()
                        .text_xs()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(ACCENT_CYAN))
                        .child(format!("RAM Range: {}", fam.ram_range())),
                )
        });

        let preset_cards: Vec<_> = self
            .family_presets(self.selected_family)
            .into_iter()
            .cloned()
            .map(|p| {
                let selected = self.selected_preset_slug == p.slug;
                let slug = p.slug.clone();
                let def_ctx = p.default_max_seq;
                let ram_badge_color = if p.fits_ram { ACCENT_CYAN } else { ACCENT_AMBER };
                let ram_badge_txt = if p.fits_ram {
                    format!("FITS {} GB MAC", self.catalog.sys_ram_gb.round() as u32)
                } else {
                    format!("NEEDS {}+ GB", p.min_system_ram_gb)
                };

                div()
                    .id(SharedString::from(format!("preset-{}", p.slug)))
                    .w(px(340.0))
                    .flex()
                    .flex_col()
                    .gap_2()
                    .p_4()
                    .rounded_lg()
                    .cursor_pointer()
                    .bg(if selected {
                        rgb(BG_SELECTED)
                    } else {
                        rgb(BG_SURFACE)
                    })
                    .border_1()
                    .border_color(if selected {
                        rgb(ACCENT_GREEN)
                    } else {
                        rgb(BORDER_SUBTLE)
                    })
                    .hover(|s| s.bg(rgb(BG_ELEVATED)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_preset(slug.clone(), def_ctx, cx);
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(p.mode_tag.clone()),
                            )
                            .child(
                                div()
                                    .px_2()
                                    .py_0p5()
                                    .rounded_sm()
                                    .bg(rgb(BG_ROOT))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(if p.installed {
                                        rgb(ACCENT_GREEN)
                                    } else {
                                        rgb(TEXT_MUTED)
                                    })
                                    .child(if p.installed { "READY" } else { "MISSING" }),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .px_2()
                                    .py_0p5()
                                    .rounded_sm()
                                    .bg(rgb(BG_ROOT))
                                    .text_xs()
                                    .text_color(rgb(ACCENT_PURPLE))
                                    .child(p.flag.clone()),
                            )
                            .child(
                                div()
                                    .px_2()
                                    .py_0p5()
                                    .rounded_sm()
                                    .bg(rgb(BG_ROOT))
                                    .text_xs()
                                    .text_color(rgb(ram_badge_color))
                                    .child(ram_badge_txt),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .pt_1()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(ACCENT_CYAN))
                                    .child(p.ram_summary.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(ACCENT_GREEN))
                                    .child(format!("Est: {}", p.this_mac_est)),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT_MUTED))
                            .child(p.description.clone()),
                    )
            })
            .collect();

        let selected_flag = self
            .selected_preset()
            .map(|p| p.flag.as_str())
            .unwrap_or("--pups-low-ram")
            .to_string();
        let api_url = format!("http://{}/v1", connect_host_port(&self.bind_addr));
        let api_url_copy = api_url.clone();

        let addr_pills = ADDR_PRESETS.iter().map(|&addr| {
            let active = self.bind_addr == addr;
            let addr_s = addr.to_string();
            div()
                .id(SharedString::from(format!("addr-{addr}")))
                .px_2()
                .py_1()
                .rounded_md()
                .cursor_pointer()
                .text_xs()
                .bg(if active { rgb(BG_SELECTED) } else { rgb(BG_ROOT) })
                .border_1()
                .border_color(if active {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(BORDER_SUBTLE)
                })
                .text_color(if active {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(TEXT_MUTED)
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_bind_addr(addr_s.clone(), cx);
                }))
                .child(addr)
        });

        let ctx_pills = CTX_PRESETS.iter().map(|&seq| {
            let active = self.max_seq == seq;
            div()
                .id(SharedString::from(format!("ctx-{seq}")))
                .px_2()
                .py_1()
                .rounded_md()
                .cursor_pointer()
                .text_xs()
                .bg(if active { rgb(BG_SELECTED) } else { rgb(BG_ROOT) })
                .border_1()
                .border_color(if active {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(BORDER_SUBTLE)
                })
                .text_color(if active {
                    rgb(ACCENT_CYAN)
                } else {
                    rgb(TEXT_MUTED)
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.max_seq = seq;
                    cx.notify();
                }))
                .child(format!("{}K", seq / 1024))
        });

        let has_managed = self
            .shared
            .server
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);

        div()
            .id("models-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p_5()
            .flex()
            .flex_col()
            .gap_5()
            // Section 1: Model Families
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("1. Select Model Family"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap_3()
                            .children(family_cards),
                    ),
            )
            // Section 2: Presets for Selected Family
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(format!(
                                "2. Select Configuration Preset — {}",
                                self.selected_family.title()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap_3()
                            .children(preset_cards),
                    ),
            )
            // Section 3: Server Launch & Options Bar
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .p_4()
                    .rounded_lg()
                    .bg(rgb(BG_SURFACE))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("3. Local Inference Server (OpenAI · Anthropic · Ollama)"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!(
                                        "CLI: pewter serve {selected_flag} --addr {} --max-seq {}{}",
                                        self.bind_addr,
                                        self.max_seq,
                                        if self.think_leash { " --think-leash" } else { "" }
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .items_center()
                            .gap_5()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_MUTED))
                                            .child("Bind:"),
                                    )
                                    .children(addr_pills),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_MUTED))
                                            .child("Context:"),
                                    )
                                    .children(ctx_pills),
                            )
                            .child(
                                div()
                                    .id("toggle-think-leash")
                                    .px_3()
                                    .py_1()
                                    .rounded_md()
                                    .cursor_pointer()
                                    .text_xs()
                                    .bg(if self.think_leash {
                                        rgb(BG_SELECTED)
                                    } else {
                                        rgb(BG_ROOT)
                                    })
                                    .border_1()
                                    .border_color(if self.think_leash {
                                        rgb(ACCENT_AMBER)
                                    } else {
                                        rgb(BORDER_SUBTLE)
                                    })
                                    .text_color(if self.think_leash {
                                        rgb(ACCENT_AMBER)
                                    } else {
                                        rgb(TEXT_MUTED)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.think_leash = !this.think_leash;
                                        cx.notify();
                                    }))
                                    .child(if self.think_leash {
                                        "Think Leash: ON"
                                    } else {
                                        "Think Leash: OFF"
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_3()
                            .pt_1()
                            .child(
                                div()
                                    .id("start-server-btn")
                                    .px_4()
                                    .py_2()
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(rgb(ACCENT_GREEN))
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(BG_ROOT))
                                    .hover(|s| s.bg(rgb(0x6ee4a3)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.start_server(cx);
                                    }))
                                    .child(if has_managed {
                                        "Restart with Selected Preset"
                                    } else {
                                        "Start Server"
                                    }),
                            )
                            .when(has_managed, |el| {
                                el.child(
                                    div()
                                        .id("stop-server-btn")
                                        .px_4()
                                        .py_2()
                                        .rounded_md()
                                        .cursor_pointer()
                                        .bg(rgb(BG_ELEVATED))
                                        .border_1()
                                        .border_color(rgb(ACCENT_RED))
                                        .text_sm()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(ACCENT_RED))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.stop_server(cx);
                                        }))
                                        .child("Stop Server"),
                                )
                            })
                            .when(self.server_ready(), |el| {
                                el.child(
                                    div()
                                        .id("open-chat-btn")
                                        .px_4()
                                        .py_2()
                                        .rounded_md()
                                        .cursor_pointer()
                                        .bg(rgb(BG_ELEVATED))
                                        .border_1()
                                        .border_color(rgb(ACCENT_CYAN))
                                        .text_sm()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(ACCENT_CYAN))
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.active_tab = ActiveTab::Chat;
                                            this.focus_handle.focus(window, cx);
                                            cx.notify();
                                        }))
                                        .child("Open Chat →"),
                                )
                            })
                            .child(
                                div()
                                    .id("copy-api-btn")
                                    .px_3()
                                    .py_2()
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(rgb(BG_ROOT))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .hover(|s| s.text_color(rgb(TEXT_PRIMARY)))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        cx.write_to_clipboard(ClipboardItem::new_string(
                                            api_url_copy.clone(),
                                        ));
                                        this.status_notice =
                                            Some(format!("Copied API base URL: {api_url_copy}"));
                                        cx.notify();
                                    }))
                                    .child(format!("Copy API URL ({api_url})")),
                            ),
                    )
                    .when_some(self.status_notice.clone(), |el, note| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(rgb(ACCENT_AMBER))
                                .child(note),
                        )
                    })
                    .when(!self.recent_server_logs.is_empty(), |el| {
                        let log_rows = self.recent_server_logs.iter().map(|line| {
                            div()
                                .text_xs()
                                .text_color(rgb(TEXT_MUTED))
                                .child(line.clone())
                        });
                        el.child(
                            div()
                                .mt_1()
                                .p_2()
                                .rounded_md()
                                .bg(rgb(BG_ROOT))
                                .border_1()
                                .border_color(rgb(BORDER_SUBTLE))
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .children(log_rows),
                        )
                    }),
            )
    }

    // =========================================================================
    // View 2: Built-In Streaming Chat (+ Live Mini-Dashboard Sidebar)
    // =========================================================================

    fn render_chat_view(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let msg_items: Vec<_> = if self.messages.is_empty() {
            vec![
                div()
                    .p_5()
                    .rounded_lg()
                    .bg(rgb(BG_SURFACE))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(if self.server_ready() {
                                "Ready to chat directly with your running pewter server"
                            } else {
                                "No server running yet"
                            }),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT_MUTED))
                            .child(if self.server_ready() {
                                "Type a message below and press Enter (Shift+Enter for newline, Cmd+V to paste). Live performance, GPU, and RAM telemetry updates on the right in real time."
                            } else {
                                "Switch to the Models & Server tab, pick a model family + preset card, and click Start Server."
                            }),
                    ),
            ]
        } else {
            self.messages
                .iter()
                .map(|m| {
                    let is_user = m.role == "user";
                    let (think_opt, visible) = if is_user {
                        (None, m.raw_content.clone())
                    } else {
                        m.split_thinking()
                    };
                    let meta = match (m.tok_per_sec, m.completion_tokens, m.streaming) {
                        (_, _, true) => "streaming...".to_string(),
                        (Some(tps), Some(toks), false) => format!("{tps:.1} tok/s · {toks} tok"),
                        _ => String::new(),
                    };

                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .p_3()
                        .rounded_lg()
                        .bg(if is_user {
                            rgb(BG_SELECTED)
                        } else {
                            rgb(BG_SURFACE)
                        })
                        .border_1()
                        .border_color(if is_user {
                            rgb(ACCENT_CYAN)
                        } else {
                            rgb(BORDER_SUBTLE)
                        })
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .justify_between()
                                .items_center()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(if is_user {
                                            rgb(ACCENT_CYAN)
                                        } else {
                                            rgb(ACCENT_GREEN)
                                        })
                                        .child(if is_user { "You" } else { "Assistant" }),
                                )
                                .when(!meta.is_empty(), |el| {
                                    el.child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_MUTED))
                                            .child(meta),
                                    )
                                }),
                        )
                        .when_some(think_opt, |el, think| {
                            el.child(
                                div()
                                    .p_2()
                                    .rounded_md()
                                    .bg(rgb(BG_ROOT))
                                    .border_l_2()
                                    .border_color(rgb(ACCENT_PURPLE))
                                    .flex()
                                    .flex_col()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(ACCENT_PURPLE))
                                            .child("Thinking"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_MUTED))
                                            .child(think),
                                    ),
                            )
                        })
                        .when(!visible.is_empty() || m.streaming, |el| {
                            let body = if m.streaming && visible.is_empty() {
                                "▍".to_string()
                            } else if m.streaming {
                                format!("{visible}▍")
                            } else {
                                visible
                            };
                            el.child(
                                div()
                                    .text_sm()
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(body),
                            )
                        })
                })
                .collect()
        };

        let composer_display = if self.composer_text.is_empty() {
            "Type your message... (Enter to send, Shift+Enter newline, Cmd+V paste)".to_string()
        } else {
            format!("{}▍", self.composer_text)
        };
        let composer_is_placeholder = self.composer_text.is_empty();

        div()
            .flex_1()
            .flex()
            .flex_row()
            .overflow_hidden()
            // Left: Chat pane
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .p_4()
                    .gap_3()
                    .overflow_hidden()
                    .child(
                        div()
                            .id("chat-messages-scroll")
                            .flex_1()
                            .overflow_y_scroll()
                            .flex()
                            .flex_col()
                            .gap_3()
                            .pr_2()
                            .children(msg_items),
                    )
                    // Composer box
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .p_3()
                            .rounded_lg()
                            .bg(rgb(BG_SURFACE))
                            .border_1()
                            .border_color(rgb(ACCENT_CYAN))
                            .child(
                                div()
                                    .id("chat-composer-input")
                                    .min_h(px(56.0))
                                    .max_h(px(140.0))
                                    .overflow_y_scroll()
                                    .p_2()
                                    .rounded_md()
                                    .bg(rgb(BG_ROOT))
                                    .text_sm()
                                    .text_color(if composer_is_placeholder {
                                        rgb(TEXT_MUTED)
                                    } else {
                                        rgb(TEXT_PRIMARY)
                                    })
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.focus_handle.focus(window, cx);
                                        cx.notify();
                                    }))
                                    .child(composer_display),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .gap_2()
                                            .child(
                                                div()
                                                    .id("chat-toggle-thinking")
                                                    .px_2()
                                                    .py_1()
                                                    .rounded_md()
                                                    .cursor_pointer()
                                                    .text_xs()
                                                    .bg(rgb(BG_ROOT))
                                                    .border_1()
                                                    .border_color(if self.enable_thinking {
                                                        rgb(ACCENT_PURPLE)
                                                    } else {
                                                        rgb(BORDER_SUBTLE)
                                                    })
                                                    .text_color(if self.enable_thinking {
                                                        rgb(ACCENT_PURPLE)
                                                    } else {
                                                        rgb(TEXT_MUTED)
                                                    })
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.enable_thinking = !this.enable_thinking;
                                                        cx.notify();
                                                    }))
                                                    .child(if self.enable_thinking {
                                                        "Thinking: ON"
                                                    } else {
                                                        "Thinking: OFF"
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .id("chat-new-btn")
                                                    .px_2()
                                                    .py_1()
                                                    .rounded_md()
                                                    .cursor_pointer()
                                                    .text_xs()
                                                    .bg(rgb(BG_ROOT))
                                                    .border_1()
                                                    .border_color(rgb(BORDER_SUBTLE))
                                                    .text_color(rgb(TEXT_MUTED))
                                                    .hover(|s| s.text_color(rgb(TEXT_PRIMARY)))
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.stop_generation();
                                                        this.messages.clear();
                                                        this.composer_text.clear();
                                                        cx.notify();
                                                    }))
                                                    .child("New Chat"),
                                            ),
                                    )
                                    .child(if self.is_streaming {
                                        div()
                                            .id("chat-stop-btn")
                                            .px_4()
                                            .py_1()
                                            .rounded_md()
                                            .cursor_pointer()
                                            .bg(rgb(ACCENT_RED))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(BG_ROOT))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.stop_generation();
                                                cx.notify();
                                            }))
                                            .child("Stop")
                                    } else {
                                        div()
                                            .id("chat-send-btn")
                                            .px_4()
                                            .py_1()
                                            .rounded_md()
                                            .cursor_pointer()
                                            .bg(rgb(ACCENT_CYAN))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(BG_ROOT))
                                            .hover(|s| s.bg(rgb(0x72e2ea)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.send_chat_message(cx);
                                            }))
                                            .child("Send ↵")
                                    }),
                            ),
                    ),
            )
            // Right: Compact Live Telemetry Rail
            .child(self.render_live_sidebar())
    }

    fn render_live_sidebar(&self) -> gpui::AnyElement {
        let Some(ref snap) = self.last_snapshot else {
            return div()
                .w(px(330.0))
                .border_l_1()
                .border_color(rgb(BORDER_SUBTLE))
                .bg(rgb(BG_SURFACE))
                .p_4()
                .flex()
                .flex_col()
                .gap_2()
                .child(
                    div()
                        .text_sm()
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(ACCENT_CYAN))
                        .child("Live Telemetry"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(TEXT_MUTED))
                        .child("Start a server (or connect to a running `pewter serve`) to view live GPU, Unified Memory, NVMe, and tok/s telemetry."),
                )
                .into_any_element();
        };

        let max_ws = snap.config.metal_max_working_set_gb.max(1.0);
        let metal_pct = ((snap.config.metal_active_gb / max_ws) * 100.0).clamp(0.0, 100.0);
        let max_seq = snap.config.max_seq.max(1);
        let ctx_pct = ((snap.ctx_pos as f64 / max_seq as f64) * 100.0).clamp(0.0, 100.0);
        let gpu_pct = snap.hw.gpu_device_util_pct.min(100) as f64;
        let gpu_pwr = snap
            .hw
            .gpu_power_w
            .map(|w| format!("{w:.1}W"))
            .unwrap_or_else(|| "--".to_string());
        let dflash_acc = if snap.dflash_drafted > 0 {
            format!(
                "{:.1}% ({:.2}/cyc)",
                100.0 * snap.dflash_accepted as f64 / snap.dflash_drafted as f64,
                (snap.dflash_accepted + snap.dflash_cycles) as f64 / snap.dflash_cycles.max(1) as f64
            )
        } else if snap.config.dflash_enabled {
            "ready".to_string()
        } else {
            "off".to_string()
        };

        div()
            .id("chat-telemetry-sidebar")
            .w(px(330.0))
            .border_l_1()
            .border_color(rgb(BORDER_SUBTLE))
            .bg(rgb(BG_SURFACE))
            .p_4()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(ACCENT_CYAN))
                            .child("Live Telemetry"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(phase_color(&snap.phase)))
                            .child(snap.phase.clone()),
                    ),
            )
            .child(
                div()
                    .p_3()
                    .rounded_md()
                    .bg(rgb(BG_ROOT))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(ACCENT_GREEN))
                                    .child(format!("{:.1} tok/s", snap.live_decode_tps)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!("Peak {:.1}", snap.peak_decode_tps)),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT_MUTED))
                            .child(format!(
                                "PP {:.1} tok/s · TTFT {:.0} ms · Reqs {}",
                                snap.last_prefill_tps, snap.last_ttft_ms, snap.requests_total
                            )),
                    )
                    .child(render_sparkline(&snap.decode_tps_hist, ACCENT_CYAN, 36.0)),
            )
            .child(render_bar_row(
                "GPU Device",
                format!("{}% · GPU {gpu_pwr}", snap.hw.gpu_device_util_pct),
                gpu_pct,
                pct_color(gpu_pct),
            ))
            .child(render_bar_row(
                "Metal Active",
                format!("{:.2} / {:.1} GB", snap.config.metal_active_gb, max_ws),
                metal_pct,
                ACCENT_PURPLE,
            ))
            .child(render_bar_row(
                "Context KV",
                format!("{} / {} ({:.0}%)", snap.ctx_pos, max_seq, ctx_pct),
                ctx_pct,
                ACCENT_CYAN,
            ))
            .child(
                div()
                    .p_3()
                    .rounded_md()
                    .bg(rgb(BG_ROOT))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(kv_line(
                        "Phys / RSS",
                        format!("{:.2} / {:.2} GB", snap.hw.proc_phys_gb, snap.hw.proc_rss_gb),
                        ACCENT_CYAN,
                    ))
                    .child(kv_line(
                        "NVMe I/O",
                        format!(
                            "↓{:.1} / ↑{:.1} MB/s",
                            snap.hw.nvme_read_mbs, snap.hw.nvme_write_mbs
                        ),
                        ACCENT_AMBER,
                    ))
                    .child(kv_line("DFlash-2", dflash_acc, ACCENT_GREEN))
                    .when(snap.slru_enabled, |el| {
                        let tot = snap.slru_hits + snap.slru_misses;
                        let hit = if tot > 0 {
                            100.0 * snap.slru_hits as f64 / tot as f64
                        } else {
                            0.0
                        };
                        el.child(kv_line(
                            "SLRU Cache",
                            format!("{hit:.1}% hit · {} pf", snap.slru_prefetch_hits),
                            ACCENT_CYAN,
                        ))
                    })
                    .child(kv_line(
                        "Thermal",
                        if snap.hw.thermal_state.is_empty() {
                            "Nominal".to_string()
                        } else {
                            snap.hw.thermal_state.clone()
                        },
                        thermal_color(&snap.hw.thermal_state),
                    )),
            )
            .into_any_element()
    }

    // =========================================================================
    // View 3: Full Live Dashboard (100% TUI Data-Point Parity)
    // =========================================================================

    fn render_dashboard_view(&self) -> gpui::AnyElement {
        let Some(ref snap) = self.last_snapshot else {
            return div()
                .flex_1()
                .p_6()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_3()
                .child(
                    div()
                        .text_lg()
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child("Waiting for live pewter telemetry"),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(TEXT_MUTED))
                        .child(format!(
                            "Polling http://{}/v1/metrics — start a server in Models & Server or run `pewter serve` in any terminal.",
                            connect_host_port(&self.bind_addr)
                        )),
                )
                .into_any_element();
        };

        // 1. Header strip
        let chip_str = if snap.hw.chip_model.is_empty() {
            "Apple Silicon".to_string()
        } else {
            format!("{} ({} GPU)", snap.hw.chip_model, snap.hw.gpu_cores)
        };
        let thermal = if snap.hw.thermal_state.is_empty() {
            "Nominal"
        } else {
            &snap.hw.thermal_state
        };

        // 2. GPU & Power details
        let gpu_util = snap.hw.gpu_device_util_pct.min(100) as f64;
        let power_str = match (snap.hw.gpu_power_w, snap.hw.cpu_power_w, snap.hw.ane_power_w) {
            (Some(g), c, a) => {
                let cs = c.map(|v| format!("{v:.1}W")).unwrap_or_else(|| "--".into());
                let as_ = a.map(|v| format!("{v:.1}W")).unwrap_or_else(|| "--".into());
                let eff = if g > 0.2 && snap.live_decode_tps > 0.0 {
                    format!(" · Eff {:.1} tok/J", snap.live_decode_tps / g)
                } else {
                    String::new()
                };
                format!("GPU {g:.1}W · CPU {cs} · ANE {as_}{eff}")
            }
            _ => "IOReport sampling...".to_string(),
        };

        // 3. Memory details
        let max_ws = snap.config.metal_max_working_set_gb.max(1.0);
        let metal_pct = ((snap.config.metal_active_gb / max_ws) * 100.0).clamp(0.0, 100.0);
        let total_ram = snap.hw.sys_ram_total_gb.max(1.0);
        let ram_pct = ((snap.hw.sys_ram_used_gb / total_ram) * 100.0).clamp(0.0, 100.0);
        let wts_kv_str = if snap.weights_gb > 0.0 || snap.kv_cache_gb > 0.0 {
            format!("Wts {:.2} GB · KV {:.2} GB", snap.weights_gb, snap.kv_cache_gb)
        } else {
            format!("KV {:.1} MB", snap.config.kv_cache_mb)
        };

        // 4. Engine Internals
        let max_seq = snap.config.max_seq.max(1);
        let ctx_pct = ((snap.ctx_pos as f64 / max_seq as f64) * 100.0).clamp(0.0, 100.0);
        let pfx_total = snap.prefix_cache_hits + snap.prefix_cache_misses;
        let pfx_str = if pfx_total > 0 {
            format!(
                "{:.1}% ({}/{}) · Saved {} tok · Bank {}/{} ({:.0} MB, {}r)",
                100.0 * snap.prefix_cache_hits as f64 / pfx_total as f64,
                snap.prefix_cache_hits,
                pfx_total,
                format_tokens(snap.total_cached_tokens),
                snap.cp_slots_used,
                snap.cp_slots_max,
                snap.cp_ram_mb,
                snap.cp_restores
            )
        } else {
            format!(
                "ready · Bank {}/{} ({:.0} MB, {}r)",
                snap.cp_slots_used, snap.cp_slots_max, snap.cp_ram_mb, snap.cp_restores
            )
        };
        let dflash_str = if snap.config.dflash_enabled {
            let acc = if snap.dflash_drafted > 0 {
                100.0 * snap.dflash_accepted as f64 / snap.dflash_drafted as f64
            } else {
                0.0
            };
            let keep = if snap.dflash_cycles > 0 {
                (snap.dflash_accepted + snap.dflash_cycles) as f64 / snap.dflash_cycles as f64
            } else {
                0.0
            };
            format!(
                "{acc:.1}% acc · {keep:.2} tok/cyc · L={} · {} cyc",
                snap.dflash_last_l, snap.dflash_cycles
            )
        } else {
            "disabled (standalone decode)".to_string()
        };
        let slru_str = if snap.slru_enabled {
            let tot = snap.slru_hits + snap.slru_misses;
            let hit = if tot > 0 {
                100.0 * snap.slru_hits as f64 / tot as f64
            } else {
                0.0
            };
            format!(
                "{hit:.1}% hit · pf={} · Emb:{} Eng:{}",
                snap.slru_prefetch_hits, snap.config.embed_mode, snap.config.engram_mode
            )
        } else {
            format!(
                "Emb:{} · Eng:{} · Exp:{}",
                snap.config.embed_mode, snap.config.engram_mode, snap.config.experts_mode
            )
        };
        let stuck_str = format!(
            "{} · trips={} (rep:{} alt:{} err:{})",
            snap.stuck.mode,
            snap.stuck.trips,
            snap.stuck.repeat_trips,
            snap.stuck.alt_trips,
            snap.stuck.error_trips
        );

        let event_rows = snap.events.iter().rev().take(12).map(|ev| {
            let lvl_col = match ev.level.as_str() {
                "ok" => ACCENT_GREEN,
                "warn" => ACCENT_AMBER,
                _ => ACCENT_CYAN,
            };
            div()
                .flex()
                .flex_row()
                .gap_3()
                .text_xs()
                .child(
                    div()
                        .w(px(64.0))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(lvl_col))
                        .child(format!("[{}]", ev.label)),
                )
                .child(
                    div()
                        .text_color(rgb(TEXT_PRIMARY))
                        .child(ev.detail.clone()),
                )
        });

        div()
            .id("dashboard-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p_5()
            .flex()
            .flex_col()
            .gap_4()
            // Telemetry Header Strip
            .child(
                div()
                    .p_3()
                    .rounded_lg()
                    .bg(rgb(BG_SURFACE))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(snap.config.model_id.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(ACCENT_PURPLE))
                                    .child(format!("[{}]", snap.config.quant_label)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(chip_str),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .px_2()
                                    .py_0p5()
                                    .rounded_sm()
                                    .bg(rgb(BG_ROOT))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(phase_color(&snap.phase)))
                                    .child(snap.phase.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(thermal_color(thermal)))
                                    .child(format!("Thermal: {thermal}")),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!("Up: {}", format_uptime(snap.uptime_sec))),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(ACCENT_CYAN))
                                    .child(snap.config.bind_addr.clone()),
                            ),
                    ),
            )
            // Row 1: Throughput & Latency | Apple Silicon GPU & Power
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_4()
                    .child(
                        dash_card("Throughput & Latency", ACCENT_CYAN)
                            .flex_1()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_baseline()
                                    .gap_4()
                                    .child(
                                        div()
                                            .text_xl()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(ACCENT_GREEN))
                                            .child(format!("{:.1} tok/s", snap.live_decode_tps)),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(ACCENT_CYAN))
                                            .child(format!("Peak {:.1}", snap.peak_decode_tps)),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child(format!("Avg {:.1}", snap.avg_decode_tps)),
                                    ),
                            )
                            .child(kv_line(
                                "Prefill / TTFT",
                                format!(
                                    "{:.1} tok/s  ·  {:.0} ms",
                                    snap.last_prefill_tps, snap.last_ttft_ms
                                ),
                                ACCENT_AMBER,
                            ))
                            .child(kv_line(
                                "Requests / Tokens",
                                format!(
                                    "{} (act {})  ·  Gen {}  ·  Prompt {}",
                                    snap.requests_total,
                                    snap.active_requests,
                                    format_tokens(snap.total_generated_tokens),
                                    format_tokens(snap.total_prompt_tokens)
                                ),
                                TEXT_PRIMARY,
                            ))
                            .child(render_sparkline(&snap.decode_tps_hist, ACCENT_CYAN, 52.0)),
                    )
                    .child(
                        dash_card("Apple Silicon GPU & Power", ACCENT_GREEN)
                            .flex_1()
                            .child(render_bar_row(
                                "GPU Device",
                                format!(
                                    "{}% (Ren {}% / Tile {}%)",
                                    snap.hw.gpu_device_util_pct,
                                    snap.hw.gpu_renderer_util_pct,
                                    snap.hw.gpu_tiler_util_pct
                                ),
                                gpu_util,
                                pct_color(gpu_util),
                            ))
                            .child(kv_line("Power", power_str, ACCENT_AMBER))
                            .child(kv_line(
                                "IOAccel Mem",
                                format!(
                                    "In-Use {:.2} GB  ·  Alloc {:.2} GB",
                                    snap.hw.gpu_in_use_mem_gb, snap.hw.gpu_alloc_mem_gb
                                ),
                                TEXT_PRIMARY,
                            ))
                            .child(render_sparkline(&snap.gpu_util_hist, ACCENT_GREEN, 52.0)),
                    ),
            )
            // Row 2: Unified Memory & Metal Footprint | Engine Internals
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_4()
                    .child(
                        dash_card("Unified Memory & Metal Footprint", ACCENT_PURPLE)
                            .flex_1()
                            .child(render_bar_row(
                                "Metal Active",
                                format!(
                                    "{:.2} / {:.1} GB ({:.0}%)",
                                    snap.config.metal_active_gb, max_ws, metal_pct
                                ),
                                metal_pct,
                                ACCENT_PURPLE,
                            ))
                            .child(render_bar_row(
                                "Unified RAM",
                                format!(
                                    "{:.2} / {:.0} GiB ({:.0}%)",
                                    snap.hw.sys_ram_used_gb, total_ram, ram_pct
                                ),
                                ram_pct,
                                pct_color(ram_pct),
                            ))
                            .child(kv_line(
                                "Dirty Phys / RSS / Load",
                                format!(
                                    "{:.2} GB  ·  {:.2} GB  ·  {:.0} ms",
                                    snap.hw.proc_phys_gb, snap.hw.proc_rss_gb, snap.config.load_ms
                                ),
                                ACCENT_CYAN,
                            ))
                            .child(kv_line(
                                "Swap / Avail / Pressure",
                                format!(
                                    "{:.2}/{:.2} GiB · {:.1} GiB avail · {}",
                                    snap.hw.swap_used_gb,
                                    snap.hw.swap_total_gb,
                                    snap.hw.sys_ram_avail_gb,
                                    if snap.hw.mem_pressure.is_empty() {
                                        "Normal"
                                    } else {
                                        snap.hw.mem_pressure.as_str()
                                    }
                                ),
                                match snap.hw.mem_pressure.as_str() {
                                    "Critical" => ACCENT_RED,
                                    "Warn" => ACCENT_AMBER,
                                    _ => TEXT_PRIMARY,
                                },
                            ))
                            .child(kv_line(
                                "NVMe I/O / Breakdown",
                                format!(
                                    "↓{:>5.1} ↑{:>4.1} MB/s · {wts_kv_str}",
                                    snap.hw.nvme_read_mbs, snap.hw.nvme_write_mbs
                                ),
                                ACCENT_AMBER,
                            )),
                    )
                    .child(
                        dash_card("Engine Internals (DFlash-2 / KV / SLRU / Guard)", ACCENT_AMBER)
                            .flex_1()
                            .child(render_bar_row(
                                "Context Window",
                                format!(
                                    "{} / {} ({:.0}%) · KV {:.1} MB",
                                    snap.ctx_pos, max_seq, ctx_pct, snap.config.kv_cache_mb
                                ),
                                ctx_pct,
                                ACCENT_CYAN,
                            ))
                            .child(kv_line("Prefix Cache", pfx_str, ACCENT_GREEN))
                            .child(kv_line("DFlash-2", dflash_str, ACCENT_GREEN))
                            .child(kv_line(
                                if snap.slru_enabled {
                                    "SLRU Experts"
                                } else {
                                    "Backing"
                                },
                                slru_str,
                                ACCENT_CYAN,
                            ))
                            .child(kv_line(
                                "Stuck Guard",
                                stuck_str,
                                if snap.stuck.trips > 0 {
                                    ACCENT_AMBER
                                } else {
                                    TEXT_PRIMARY
                                },
                            )),
                    ),
            )
            // Row 3: Recent Inference Activity
            .child(
                dash_card("Recent Inference Activity (Chat + External API)", ACCENT_CYAN)
                    .children(event_rows),
            )
            .into_any_element()
    }
}

impl Render for PewterApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("pewter-root")
            .track_focus(&self.focus_handle)
            .on_action(|_: &CloseWindow, window, _| {
                window.remove_window();
            })
            .on_action(|_: &QuitApp, _, cx| {
                cx.quit();
            })
            .on_key_down(cx.listener(Self::handle_key_down))
            .size_full()
            .bg(rgb(BG_ROOT))
            .text_color(rgb(TEXT_PRIMARY))
            .flex()
            .flex_col()
            .child(self.render_top_bar(cx))
            .child(match self.active_tab {
                ActiveTab::Models => self.render_models_view(cx).into_any_element(),
                ActiveTab::Chat => self.render_chat_view(cx).into_any_element(),
                ActiveTab::Dashboard => self.render_dashboard_view().into_any_element(),
            })
    }
}

fn dash_card(title: &'static str, title_color: u32) -> gpui::Div {
    div()
        .p_4()
        .rounded_lg()
        .bg(rgb(BG_SURFACE))
        .border_1()
        .border_color(rgb(BORDER_SUBTLE))
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(rgb(title_color))
                .child(title),
        )
}

fn kv_line(label: &'static str, val: String, val_color: u32) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .justify_between()
        .gap_2()
        .text_xs()
        .child(div().text_color(rgb(TEXT_MUTED)).child(label))
        .child(div().text_color(rgb(val_color)).child(val))
}

fn render_bar_row(label: &'static str, right_text: String, pct: f64, color: u32) -> impl IntoElement {
    let frac = (pct / 100.0).clamp(0.0, 1.0) as f32;
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .flex()
                .flex_row()
                .justify_between()
                .text_xs()
                .child(div().text_color(rgb(TEXT_MUTED)).child(label))
                .child(div().text_color(rgb(TEXT_PRIMARY)).child(right_text)),
        )
        .child(
            div()
                .w_full()
                .h(px(8.0))
                .rounded_sm()
                .bg(rgb(BG_TRACK))
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(relative(frac))
                        .bg(rgb(color))
                        .rounded_sm(),
                ),
        )
}

fn render_sparkline(data: &[u64], color: u32, height_px: f32) -> impl IntoElement {
    let tail_start = data.len().saturating_sub(48);
    let slice = &data[tail_start..];
    let max_v = slice.iter().copied().max().unwrap_or(100).max(1) as f32;
    let bars = slice.iter().map(|&v| {
        let h = ((v as f32 / max_v) * height_px).clamp(2.0, height_px);
        div()
            .flex_1()
            .h(px(h))
            .bg(rgb(color))
            .rounded_t_sm()
    });
    div()
        .w_full()
        .h(px(height_px + 4.0))
        .p_1()
        .rounded_sm()
        .bg(rgb(BG_ROOT))
        .flex()
        .flex_row()
        .items_end()
        .gap(px(2.0))
        .children(bars)
}

fn phase_color(phase: &str) -> u32 {
    match phase {
        "DECODE" => ACCENT_GREEN,
        "PREFILL" => ACCENT_AMBER,
        _ => TEXT_MUTED,
    }
}

fn pct_color(pct: f64) -> u32 {
    if pct >= 85.0 {
        ACCENT_RED
    } else if pct >= 65.0 {
        ACCENT_AMBER
    } else {
        ACCENT_GREEN
    }
}

fn thermal_color(thermal: &str) -> u32 {
    match thermal {
        "Critical" => ACCENT_RED,
        "Serious" | "Fair" => ACCENT_AMBER,
        _ => ACCENT_GREEN,
    }
}

fn main() {
    let pewter_bin = discover_pewter_binary();
    let catalog = load_presets_catalog(&pewter_bin).unwrap_or_default();
    let shared = Arc::new(SharedRuntime::new("127.0.0.1:8080".to_string()));
    let app_cleanup = Arc::clone(&shared);
    let final_cleanup = Arc::clone(&shared);

    application().run(move |cx: &mut App| {
        cx.bind_keys([
            KeyBinding::new("cmd-w", CloseWindow, None),
            KeyBinding::new("cmd-q", QuitApp, None),
        ]);

        let close_shared = Arc::clone(&app_cleanup);
        cx.on_window_closed(move |cx, _| {
            if cx.windows().is_empty() {
                close_shared.stop_server();
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1240.0), px(820.0)), cx);
        let init_shared = Arc::clone(&shared);
        let init_bin = pewter_bin.clone();
        let init_cat = catalog.clone();

        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("pewter — Apple Silicon Inference Studio".into()),
                    appears_transparent: false,
                    ..Default::default()
                }),
                ..Default::default()
            },
            move |window, cx| {
                cx.new(|cx| {
                    let focus_handle = cx.focus_handle();
                    focus_handle.focus(window, cx);
                    PewterApp::new(init_bin, init_cat, init_shared, focus_handle, cx)
                })
            },
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });

    // Final safety guarantee: never leave a spawned `pewter serve` process running on exit.
    final_cleanup.stop_server();
}
