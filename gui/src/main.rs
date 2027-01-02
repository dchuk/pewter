//! Native macOS GPUI desktop interface for `pewter` built on `gpui-kit`:
//! 1. Native macOS app icon (runtime Dock icon + `.icns` bundle)
//! 2. Card-based Model Family -> Preset Configuration picker & 1-click HTTP server launcher
//! 3. Streaming Chat UI with processed Markdown + syntax-highlighted code blocks,
//!    collapsible Reasoning/Thinking traces, tail-following auto-scroll (`MessageScroller`),
//!    and a multi-line `Textarea` composer
//! 4. Live Telemetry Dashboard with 100% data-point parity to `pewter --tui` / `pewter monitor`

mod api;
mod icon;
mod types;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, IconName, Sizable as _, Theme,
    ThemeMode,
    bubble::{Bubble, BubbleVariant},
    button::{Button, ButtonVariants as _},
    clipboard::Clipboard,
    collapsible::Collapsible,
    h_flex,
    input::{InputEvent, Textarea, TextareaState},
    message::MessageAlignment,
    message_scroller::{MessageScroller, MessageScrollerState},
    progress::Progress,
    scroll::ScrollableElement as _,
    shimmer::ShimmerText,
    switch::Switch,
    tab::{Tab, TabBar},
    tag::Tag,
    text::TextView,
    v_flex,
};
use gpui_kit::{
    AnyElement, App, Bounds, BoxShadow, Context, Entity, FocusHandle, Focusable, Hsla, Image,
    ImageFormat, KeyBinding, KeyDownEvent, SharedString, Subscription, TitlebarOptions, Window,
    WindowBounds, WindowOptions, actions, div, hsla, img, prelude::*, px, rgb, size,
};

use crate::api::{
    DownloadOutcome, ManagedDownload, ManagedServer, StreamEvent, connect_host_port,
    discover_pewter_binary, fetch_metrics, load_presets_catalog, stream_chat_completion,
};
use crate::types::{
    ChatTurn, FamilyKey, PresetItem, PresetsCatalog, TelemetrySnapshot, format_tokens,
    format_uptime,
};

actions!(pewter_gui, [CloseWindow, QuitApp, CancelStreaming]);

// Accent colors aligned with Pewter's brushed-metal dark palette
const ACCENT_CYAN: u32 = 0x56d4dd;
const ACCENT_GREEN: u32 = 0x57d992;
const ACCENT_AMBER: u32 = 0xf5c25c;
const ACCENT_RED: u32 = 0xf26c6c;
const ACCENT_PURPLE: u32 = 0xb294f5;

// Layered dark-pewter surface hierarchy for crisp contrast & depth
const SURFACE_CANVAS: u32 = 0x101216;
const SURFACE_HEADER: u32 = 0x14171c;
const SURFACE_CARD: u32 = 0x181c23;
const SURFACE_CARD_HOVER: u32 = 0x1d222b;
const SURFACE_CARD_SELECTED: u32 = 0x1b222c;
const SURFACE_WELL: u32 = 0x0c0e12;
const SURFACE_PILL_ACTIVE: u32 = 0x252c38;

fn border_subtle() -> Hsla {
    hsla(0.0, 0.0, 1.0, 0.08)
}

fn border_hover() -> Hsla {
    hsla(0.0, 0.0, 1.0, 0.15)
}

fn border_divider() -> Hsla {
    hsla(0.0, 0.0, 1.0, 0.06)
}

/// Crisp GPUI card elevation: 1px top inset specular edge + tight contact shadow + soft lift.
/// Blur radii follow gpui-kit's sigma convention (half CSS blur) to avoid wide grey haze.
fn card_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 1.0, 0.06))
            .blur_radius(px(0.0))
            .inset(),
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 0.0, 0.36)).blur_radius(px(1.5)),
        BoxShadow::new(px(0.0), px(4.0), hsla(0.0, 0.0, 0.0, 0.24))
            .blur_radius(px(4.0))
            .spread_radius(px(-1.5)),
    ]
}

/// Selected card elevation: crisp 1px outer accent ring + stronger top bevel + deeper lift.
fn selected_card_shadow(accent_rgb: u32) -> Vec<BoxShadow> {
    let accent: Hsla = rgb(accent_rgb).into();
    vec![
        BoxShadow::new(px(0.0), px(0.0), accent.alpha(0.24))
            .blur_radius(px(0.0))
            .spread_radius(px(1.0)),
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 1.0, 0.10))
            .blur_radius(px(0.0))
            .inset(),
        BoxShadow::new(px(0.0), px(2.0), hsla(0.0, 0.0, 0.0, 0.42)).blur_radius(px(2.0)),
        BoxShadow::new(px(0.0), px(6.0), hsla(0.0, 0.0, 0.0, 0.28))
            .blur_radius(px(5.5))
            .spread_radius(px(-2.0)),
    ]
}

/// Elevated panel shadow for floating composers, server launcher bar, and hero empty cards.
fn elevated_panel_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 1.0, 0.07))
            .blur_radius(px(0.0))
            .inset(),
        BoxShadow::new(px(0.0), px(2.0), hsla(0.0, 0.0, 0.0, 0.42)).blur_radius(px(2.0)),
        BoxShadow::new(px(0.0), px(8.0), hsla(0.0, 0.0, 0.0, 0.32))
            .blur_radius(px(7.0))
            .spread_radius(px(-2.5)),
    ]
}

/// Subtle downward shadow separating the sticky top navigation bar from the scrolling canvas.
fn top_bar_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 0.0, 0.38)).blur_radius(px(2.0)),
        BoxShadow::new(px(0.0), px(4.0), hsla(0.0, 0.0, 0.0, 0.18)).blur_radius(px(4.0)),
    ]
}

/// Recessed trough shadow for nested command bars, sparkline tracks, logs, and pill groups.
fn inset_well_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 0.0, 0.40))
            .blur_radius(px(2.0))
            .inset(),
    ]
}

/// Tight raised pill shadow (matching gpui-kit's segmented control active thumb).
fn raised_pill_shadow() -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 1.0, 0.08))
            .blur_radius(px(0.0))
            .inset(),
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 0.0, 0.36)).blur_radius(px(1.5)),
        BoxShadow::new(px(0.0), px(1.0), hsla(0.0, 0.0, 0.0, 0.24))
            .blur_radius(px(1.0))
            .spread_radius(px(-1.0)),
    ]
}

const ADDR_PRESETS: &[&str] = &["127.0.0.1:8080", "127.0.0.1:8081", "0.0.0.0:8080"];
const CTX_PRESETS: &[usize] = &[4096, 8192, 16384, 32768];

const STARTER_PROMPTS: &[(&str, &str)] = &[
    (
        "Metal Unified Memory",
        "Explain how Apple Silicon unified memory speeds up local LLM inference in 4 concise bullets with a small comparison table.",
    ),
    (
        "Rust Binary Search",
        "Write a clean generic binary search in Rust with unit tests and briefly explain its time complexity.",
    ),
    (
        "Speculative Decoding",
        "Summarize how DFlash-2 speculative decoding accelerates token generation while staying mathematically lossless.",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Models,
    Chat,
    Dashboard,
}

impl ActiveTab {
    fn index(self) -> usize {
        match self {
            Self::Models => 0,
            Self::Chat => 1,
            Self::Dashboard => 2,
        }
    }

    fn from_index(ix: usize) -> Self {
        match ix {
            1 => Self::Chat,
            2 => Self::Dashboard,
            _ => Self::Models,
        }
    }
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
    download: Mutex<Option<ManagedDownload>>,
    metrics: Mutex<Option<TelemetrySnapshot>>,
    metrics_connected: AtomicBool,
    poll_addr: Mutex<String>,
    chat_events: Mutex<Vec<StreamEvent>>,
}

impl SharedRuntime {
    fn new(initial_addr: String) -> Self {
        Self {
            server: Mutex::new(None),
            download: Mutex::new(None),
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

    fn stop_download(&self) {
        if let Ok(mut g) = self.download.lock()
            && let Some(mut dl) = g.take()
        {
            dl.cancel();
        }
    }

    fn stop_all(&self) {
        self.stop_download();
        self.stop_server();
    }
}

struct PewterApp {
    focus_handle: FocusHandle,
    pewter_bin: PathBuf,
    brand_image: Arc<Image>,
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
    next_turn_id: u64,
    scroller_state: Entity<MessageScrollerState>,
    composer_state: Entity<TextareaState>,
    enable_thinking: bool,
    is_streaming: bool,
    stream_cancel: Option<Arc<AtomicBool>>,
    _subscriptions: Vec<Subscription>,

    // Live shared runtime (managed child process + background /v1/metrics + SSE deltas)
    shared: Arc<SharedRuntime>,
    last_snapshot: Option<TelemetrySnapshot>,
    recent_server_logs: Vec<String>,
    downloading_slug: Option<String>,
    download_logs: Vec<String>,
}

impl PewterApp {
    fn new(
        pewter_bin: PathBuf,
        catalog: PresetsCatalog,
        shared: Arc<SharedRuntime>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        let brand_image = Arc::new(Image::from_bytes(
            ImageFormat::Png,
            icon::BRAND_ICON_PNG.to_vec(),
        ));

        // Pick the first installed preset that fits RAM as default selection.
        let default_preset = catalog
            .presets
            .iter()
            .find(|p| p.installed && p.fits_ram)
            .or_else(|| catalog.presets.iter().find(|p| p.installed))
            .or_else(|| catalog.presets.first());

        let selected_family = match default_preset.map(|p| p.family_slug.as_str()) {
            Some("glimmer") => FamilyKey::Glimmer,
            Some("inkling") => FamilyKey::Inkling,
            Some("nemochonk") => FamilyKey::NemoChonk,
            Some("neutrino") => FamilyKey::Neutrino,
            _ => FamilyKey::Pups,
        };
        let selected_preset_slug = default_preset
            .map(|p| p.slug.clone())
            .unwrap_or_else(|| "pups-low-ram".to_string());
        let max_seq = default_preset.map(|p| p.default_max_seq).unwrap_or(4096);

        let scroller_state = cx.new(|cx| MessageScrollerState::new(0, cx));
        let composer_state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(2, 6)
                .submit_on_enter(true)
                .placeholder("Ask anything… (Enter to send, Shift+Enter for newline, Esc to stop)")
        });

        let sub_composer = cx.subscribe_in(
            &composer_state,
            window,
            |this, _state, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { shift: false, .. } = event {
                    this.send_from_composer(window, cx);
                }
            },
        );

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
                if app.sync_from_shared(cx) {
                    cx.notify();
                }
            });
            if alive.is_err() {
                break;
            }
            cx.background_executor()
                .timer(Duration::from_millis(50))
                .await;
        })
        .detach();

        Self {
            focus_handle,
            pewter_bin,
            brand_image,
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
            next_turn_id: 1,
            scroller_state,
            composer_state,
            enable_thinking: true,
            is_streaming: false,
            stream_cancel: None,
            _subscriptions: vec![sub_composer],
            shared,
            last_snapshot: None,
            recent_server_logs: Vec::new(),
            downloading_slug: None,
            download_logs: Vec::new(),
        }
    }

    fn sync_from_shared(&mut self, cx: &mut Context<Self>) -> bool {
        let mut changed = false;
        let mut last_row_dirty = false;

        // 1. Drain any incoming chat SSE deltas.
        let drained: Vec<StreamEvent> = self
            .shared
            .chat_events
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        if !drained.is_empty() {
            changed = true;
            last_row_dirty = true;
            for ev in drained {
                match ev {
                    StreamEvent::Delta(piece) => {
                        if let Some(last) = self.messages.last_mut()
                            && last.role == "assistant"
                        {
                            let was_thinking = last.is_thinking_in_progress();
                            last.raw_content.push_str(&piece);
                            // Automatically collapse thinking once visible answer starts streaming
                            // so the user immediately sees the answer without extra scrolling.
                            if was_thinking && !last.is_thinking_in_progress() {
                                last.thinking_expanded = false;
                            }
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
                            let (_, vis) = last.split_thinking();
                            if !vis.is_empty() {
                                last.thinking_expanded = false;
                            }
                        }
                        self.is_streaming = false;
                        self.stream_cancel = None;
                    }
                    StreamEvent::Error(msg) => {
                        if let Some(last) = self.messages.last_mut()
                            && last.role == "assistant"
                        {
                            if last.raw_content.is_empty() {
                                last.raw_content = format!("**Error:** {msg}");
                            } else {
                                last.raw_content.push_str(&format!("\n\n**Error:** {msg}"));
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

        // Trigger MessageScroller to re-measure the growing assistant bubble and
        // stay pinned to the bottom whenever FollowMode::Tail is active.
        if last_row_dirty && let Some(last_ix) = self.messages.len().checked_sub(1) {
            self.scroller_state.update(cx, |s, cx| {
                s.remeasure_items(last_ix..last_ix + 1, cx);
            });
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

        // 2b. Check managed background model download state & progress logs.
        let mut dl_finished: Option<(String, DownloadOutcome)> = None;
        let mut new_dl_logs: Option<Vec<String>> = None;
        if let Ok(mut g) = self.shared.download.lock()
            && let Some(ref mut dl) = *g
        {
            new_dl_logs = Some(dl.recent_logs(8));
            let outcome = dl.poll();
            if outcome != DownloadOutcome::Running {
                let slug = dl.preset_slug.clone();
                *g = None;
                dl_finished = Some((slug, outcome));
            }
        }
        if let Some(logs) = new_dl_logs
            && logs != self.download_logs
        {
            self.download_logs = logs;
            changed = true;
        }
        if let Some((slug, outcome)) = dl_finished {
            self.downloading_slug = None;
            changed = true;
            match outcome {
                DownloadOutcome::Succeeded => {
                    if let Ok(cat) = load_presets_catalog(&self.pewter_bin) {
                        self.catalog = cat;
                    }
                    self.status_notice = Some(format!(
                        "Downloaded `{slug}` to shared HuggingFace Hub cache — ready to launch!"
                    ));
                }
                DownloadOutcome::Failed(msg) => {
                    self.status_notice = Some(format!(
                        "Download for `{slug}` failed: {msg}"
                    ));
                }
                DownloadOutcome::Running => {}
            }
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
                "{} weights are not downloaded yet — click \"Download to Shared HF Cache\" to install.",
                preset.title
            ));
            cx.notify();
            return;
        }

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
                    "Starting `pewter serve {} --addr {} --max-seq {}`…",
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

    fn start_download(&mut self, preset_slug: String, cx: &mut Context<Self>) {
        if let Some(ref active) = self.downloading_slug {
            self.status_notice = Some(format!(
                "Download already in progress for `{active}`. Cancel it first to start another."
            ));
            cx.notify();
            return;
        }

        self.download_logs.clear();
        match ManagedDownload::spawn(&self.pewter_bin, &preset_slug) {
            Ok(dl) => {
                if let Ok(mut g) = self.shared.download.lock() {
                    *g = Some(dl);
                }
                self.downloading_slug = Some(preset_slug.clone());
                self.status_notice = Some(format!(
                    "Downloading `{preset_slug}` into shared ~/.cache/huggingface/hub/ (reusable by mlx-lm, omlx, llama.cpp)…"
                ));
            }
            Err(err) => {
                self.status_notice = Some(format!("Failed to start download: {err:#}"));
            }
        }
        cx.notify();
    }

    fn cancel_download(&mut self, cx: &mut Context<Self>) {
        self.shared.stop_download();
        if let Some(slug) = self.downloading_slug.take() {
            self.status_notice = Some(format!("Cancelled download for `{slug}`."));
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
        if let Some(last) = self.messages.last_mut()
            && last.role == "assistant"
            && last.streaming
        {
            last.streaming = false;
        }
    }

    fn clear_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.stop_generation();
        self.messages.clear();
        self.scroller_state.update(cx, |s, cx| s.reset(0, cx));
        self.composer_state.update(cx, |input, cx| {
            input.set_value("", window, cx);
        });
        cx.notify();
    }

    fn send_from_composer(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let prompt = self.composer_state.read(cx).value().trim().to_string();
        if prompt.is_empty() || self.is_streaming {
            return;
        }
        if !self.server_ready() {
            self.status_notice =
                Some("Start a model server in Models & Server before chatting.".to_string());
            cx.notify();
            return;
        }
        self.composer_state.update(cx, |input, cx| {
            input.set_value("", window, cx);
        });
        self.send_prompt(prompt, cx);
    }

    fn send_prompt(&mut self, prompt: String, cx: &mut Context<Self>) {
        if prompt.trim().is_empty() || self.is_streaming || !self.server_ready() {
            return;
        }

        self.status_notice = None;
        let user_id = self.next_turn_id;
        self.next_turn_id += 1;
        self.messages.push(ChatTurn {
            id: user_id,
            role: "user".to_string(),
            raw_content: prompt,
            tok_per_sec: None,
            completion_tokens: None,
            streaming: false,
            thinking_expanded: false,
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

        let asst_id = self.next_turn_id;
        self.next_turn_id += 1;
        self.messages.push(ChatTurn {
            id: asst_id,
            role: "assistant".to_string(),
            raw_content: String::new(),
            tok_per_sec: None,
            completion_tokens: None,
            streaming: true,
            thinking_expanded: true,
        });

        // Append the 2 new rows and lock tail-follow to the streaming assistant reply.
        self.scroller_state.update(cx, |s, cx| {
            s.append(2, cx);
            s.scroll_to_end(cx);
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

    fn focus_composer(&self, window: &mut Window, cx: &mut Context<Self>) {
        let fh = self.composer_state.read(cx).focus_handle(cx);
        fh.focus(window, cx);
    }

    // =========================================================================
    // Top Header & Navigation Bar
    // =========================================================================

    fn render_top_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (status_dot, status_text): (u32, &'static str) = match &self.server_status {
            ServerStatus::Running => (ACCENT_GREEN, "Running"),
            ServerStatus::External => (ACCENT_CYAN, "Connected"),
            ServerStatus::Starting => (ACCENT_AMBER, "Starting…"),
            ServerStatus::Stopped => (0x6e7681, "Stopped"),
            ServerStatus::Error(_) => (ACCENT_RED, "Error"),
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
                if snap.phase.is_empty() {
                    "IDLE"
                } else {
                    &snap.phase
                },
                snap.live_decode_tps,
                snap.config.metal_active_gb
            )
        } else {
            format!("http://{}", connect_host_port(&self.bind_addr))
        };

        let has_managed = self
            .shared
            .server
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);

        let dot_hsla: Hsla = rgb(status_dot).into();

        h_flex()
            .w_full()
            .items_center()
            .justify_between()
            .px_5()
            .py_2()
            .bg(rgb(SURFACE_HEADER))
            .border_b_1()
            .border_color(border_subtle())
            .shadow(top_bar_shadow())
            .child(
                h_flex()
                    .items_center()
                    .gap_5()
                    // Brand mark + chip subtitle
                    .child(
                        h_flex()
                            .items_center()
                            .gap_2p5()
                            .child(
                                div()
                                    .rounded_md()
                                    .border_1()
                                    .border_color(border_subtle())
                                    .shadow(raised_pill_shadow())
                                    .overflow_hidden()
                                    .child(
                                        img(Arc::clone(&self.brand_image))
                                            .size(px(28.0)),
                                    ),
                            )
                            .child(
                                v_flex()
                                    .gap_0()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(theme.foreground)
                                            .child("Pewter"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child(hw_label),
                                    ),
                            ),
                    )
                    // Primary Tab Navigation
                    .child(
                        TabBar::new("main-tabs")
                            .segmented()
                            .small()
                            .selected_index(self.active_tab.index())
                            .on_click(cx.listener(|this, ix: &usize, window, cx| {
                                let tab = ActiveTab::from_index(*ix);
                                this.active_tab = tab;
                                if tab == ActiveTab::Chat {
                                    this.focus_composer(window, cx);
                                }
                                cx.notify();
                            }))
                            .child(
                                Tab::new()
                                    .prefix(Icon::new(IconName::Cpu).xsmall())
                                    .label("Models & Server"),
                            )
                            .child(
                                Tab::new()
                                    .prefix(Icon::new(IconName::Bot).xsmall())
                                    .label("Chat"),
                            )
                            .child(
                                Tab::new()
                                    .prefix(Icon::new(IconName::LayoutDashboard).xsmall())
                                    .label("Live Dashboard"),
                            ),
                    ),
            )
            .child(
                h_flex()
                    .items_center()
                    .gap_2p5()
                    .child(
                        h_flex()
                            .items_center()
                            .gap_2()
                            .px_2p5()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(SURFACE_WELL))
                            .border_1()
                            .border_color(border_divider())
                            .shadow(inset_well_shadow())
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(live_pill),
                            ),
                    )
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1p5()
                            .px_2p5()
                            .py_1()
                            .rounded_md()
                            .bg(dot_hsla.alpha(0.11))
                            .border_1()
                            .border_color(dot_hsla.alpha(0.32))
                            .child(
                                div()
                                    .size(px(6.0))
                                    .rounded_full()
                                    .bg(rgb(status_dot)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                    .text_color(if status_text == "Stopped" {
                                        theme.muted_foreground
                                    } else {
                                        rgb(status_dot).into()
                                    })
                                    .child(status_text),
                            ),
                    )
                    .when(has_managed, |this| {
                        this.child(
                            Button::new("top-stop-btn")
                                .danger()
                                .small()
                                .icon(IconName::Square)
                                .label("Stop")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.stop_server(cx);
                                })),
                        )
                    }),
            )
    }

    // =========================================================================
    // View 1: Models & Server (Card-Based Family -> Preset Selector)
    // =========================================================================

    fn render_models_view(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let cyan_border: Hsla = rgb(ACCENT_CYAN).into();
        let green_border: Hsla = rgb(ACCENT_GREEN).into();

        let family_cards = FamilyKey::ALL.iter().map(|&fam| {
            let selected = self.selected_family == fam;
            let presets = self.family_presets(fam);
            let ready_cnt = presets.iter().filter(|p| p.installed).count();
            let total_cnt = presets.len();
            let badge = if ready_cnt > 0 {
                Tag::success()
                    .outline()
                    .xsmall()
                    .child(format!("{ready_cnt}/{total_cnt} READY"))
            } else {
                Tag::secondary().outline().xsmall().child("NOT DOWNLOADED")
            };

            v_flex()
                .id(SharedString::from(format!("fam-{}", fam.slug())))
                .min_w_0()
                .h_full()
                .justify_between()
                .gap_3()
                .p_4()
                .rounded_lg()
                .cursor_pointer()
                .bg(if selected {
                    rgb(SURFACE_CARD_SELECTED)
                } else {
                    rgb(SURFACE_CARD)
                })
                .border_1()
                .border_color(if selected {
                    cyan_border.alpha(0.75)
                } else {
                    border_subtle()
                })
                .shadow(if selected {
                    selected_card_shadow(ACCENT_CYAN)
                } else {
                    card_shadow()
                })
                .hover(|s| {
                    s.bg(if selected {
                        rgb(SURFACE_CARD_SELECTED)
                    } else {
                        rgb(SURFACE_CARD_HOVER)
                    })
                    .border_color(if selected {
                        cyan_border.alpha(0.90)
                    } else {
                        border_hover()
                    })
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.select_family(fam, cx);
                }))
                .child(
                    v_flex()
                        .min_w_0()
                        .gap_1p5()
                        .child(
                            h_flex()
                                .min_w_0()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .child(
                                    h_flex()
                                        .min_w_0()
                                        .items_center()
                                        .gap_1p5()
                                        .when(selected, |el| {
                                            el.child(
                                                Icon::new(IconName::CircleCheck)
                                                    .xsmall()
                                                    .text_color(rgb(ACCENT_CYAN)),
                                            )
                                        })
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(gpui_kit::FontWeight::BOLD)
                                                .text_color(fg)
                                                .child(fam.title()),
                                        ),
                                )
                                .child(div().flex_shrink_0().child(badge)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui_kit::FontWeight::MEDIUM)
                                .text_color(rgb(ACCENT_PURPLE))
                                .child(fam.subtitle()),
                        )
                        .child(div().text_xs().text_color(muted).child(fam.blurb())),
                )
                .child(
                    h_flex()
                        .pt_2p5()
                        .border_t_1()
                        .border_color(border_divider())
                        .items_center()
                        .justify_between()
                        .child(div().text_xs().text_color(muted).child("RAM Footprint"))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                .text_color(rgb(ACCENT_CYAN))
                                .child(fam.ram_range()),
                        ),
                )
        });

        let preset_cards: Vec<_> = self
            .family_presets(self.selected_family)
            .into_iter()
            .cloned()
            .map(|p| {
                let selected = self.selected_preset_slug == p.slug;
                let slug = p.slug.clone();
                let dl_slug = p.slug.clone();
                let def_ctx = p.default_max_seq;
                let row_is_downloading = self.downloading_slug.as_deref() == Some(p.slug.as_str());
                let any_downloading = self.downloading_slug.is_some();
                let mem_label = p.format_memory_for_seq(self.max_seq);
                let fits_for_ctx = match p.planned_metal_gb_for_seq(self.max_seq) {
                    Some(gb) if self.catalog.sys_ram_gb > 0.0 => {
                        p.fits_ram && gb <= self.catalog.sys_ram_gb * 0.75
                    }
                    _ => p.fits_ram,
                };
                let ram_tag = if fits_for_ctx {
                    Tag::info().outline().xsmall().child(format!(
                        "Fits {} GB Mac",
                        self.catalog.sys_ram_gb.round() as u32
                    ))
                } else {
                    Tag::warning()
                        .outline()
                        .xsmall()
                        .child(format!("Needs {}+ GB", p.min_system_ram_gb))
                };
                let status_cell: AnyElement = if p.installed {
                    Tag::success()
                        .outline()
                        .xsmall()
                        .child("READY")
                        .into_any_element()
                } else if row_is_downloading {
                    Tag::warning()
                        .outline()
                        .xsmall()
                        .child("DOWNLOADING")
                        .into_any_element()
                } else {
                    Button::new(SharedString::from(format!("row-dl-{}", p.slug)))
                        .info()
                        .xsmall()
                        .disabled(any_downloading)
                        .label("Download")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.select_preset(dl_slug.clone(), def_ctx, cx);
                            this.start_download(dl_slug.clone(), cx);
                        }))
                        .into_any_element()
                };

                h_flex()
                    .id(SharedString::from(format!("preset-{}", p.slug)))
                    .w_full()
                    .min_w_0()
                    .items_center()
                    .justify_between()
                    .gap_4()
                    .px_4()
                    .py_3()
                    .rounded_lg()
                    .cursor_pointer()
                    .bg(if selected {
                        rgb(SURFACE_CARD_SELECTED)
                    } else {
                        rgb(SURFACE_CARD)
                    })
                    .border_1()
                    .border_color(if selected {
                        green_border.alpha(0.75)
                    } else {
                        border_subtle()
                    })
                    .shadow(if selected {
                        selected_card_shadow(ACCENT_GREEN)
                    } else {
                        card_shadow()
                    })
                    .hover(|s| {
                        s.bg(if selected {
                            rgb(SURFACE_CARD_SELECTED)
                        } else {
                            rgb(SURFACE_CARD_HOVER)
                        })
                        .border_color(if selected {
                            green_border.alpha(0.90)
                        } else {
                            border_hover()
                        })
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_preset(slug.clone(), def_ctx, cx);
                    }))
                    // Left: selection indicator + title + tags + concise description
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap_1()
                            .child(
                                h_flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap_2()
                                    .when(selected, |el| {
                                        el.child(
                                            Icon::new(IconName::CircleCheck)
                                                .xsmall()
                                                .text_color(rgb(ACCENT_GREEN)),
                                        )
                                    })
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(fg)
                                            .child(p.mode_tag.clone()),
                                    )
                                    .child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(rgb(SURFACE_WELL))
                                            .border_1()
                                            .border_color(border_divider())
                                            .text_xs()
                                            .text_color(muted)
                                            .child(p.flag.clone()),
                                    )
                                    .child(ram_tag),
                            )
                            .child(div().text_xs().text_color(muted).child(p.description.clone())),
                    )
                    // Right: aligned stat columns (Memory | This Mac Est. | Ready)
                    .child(
                        h_flex()
                            .flex_shrink_0()
                            .items_center()
                            .gap_5()
                            .pl_4()
                            .border_l_1()
                            .border_color(border_divider())
                            .child(
                                v_flex()
                                    .w(px(200.0))
                                    .gap_0p5()
                                    .child(div().text_xs().text_color(muted).child("Memory"))
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                            .text_color(rgb(ACCENT_CYAN))
                                            .child(mem_label),
                                    ),
                            )
                            .child(
                                v_flex()
                                    .w(px(148.0))
                                    .gap_0p5()
                                    .child(div().text_xs().text_color(muted).child("This Mac Est."))
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(rgb(ACCENT_GREEN))
                                            .child(p.this_mac_est.clone()),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .w(px(96.0))
                                    .justify_end()
                                    .child(status_cell),
                            ),
                    )
            })
            .collect();

        let selected_preset_opt = self.selected_preset().cloned();
        let selected_flag = selected_preset_opt
            .as_ref()
            .map(|p| p.flag.as_str())
            .unwrap_or("--pups-low-ram")
            .to_string();
        let selected_slug = selected_preset_opt
            .as_ref()
            .map(|p| p.slug.clone())
            .unwrap_or_else(|| self.selected_preset_slug.clone());
        let selected_installed = selected_preset_opt
            .as_ref()
            .map(|p| p.installed)
            .unwrap_or(false);
        let selected_dl_hint = selected_preset_opt
            .as_ref()
            .filter(|p| !p.hf_repo.is_empty())
            .map(|p| {
                if p.download_size_summary.is_empty() {
                    format!("HF: {}", p.hf_repo)
                } else {
                    format!("HF: {} ({})", p.hf_repo, p.download_size_summary)
                }
            });
        let is_downloading = self.downloading_slug.is_some();
        let api_url = format!("http://{}/v1", connect_host_port(&self.bind_addr));

        let addr_pills = ADDR_PRESETS.iter().map(|&addr| {
            let active = self.bind_addr == addr;
            let addr_s = addr.to_string();
            div()
                .id(SharedString::from(format!("addr-{addr}")))
                .px_2p5()
                .py_1()
                .rounded_sm()
                .cursor_pointer()
                .text_xs()
                .font_weight(if active {
                    gpui_kit::FontWeight::SEMIBOLD
                } else {
                    gpui_kit::FontWeight::NORMAL
                })
                .text_color(if active { fg } else { muted })
                .when(active, |el| {
                    el.bg(rgb(SURFACE_PILL_ACTIVE))
                        .border_1()
                        .border_color(border_hover())
                        .shadow(raised_pill_shadow())
                })
                .when(!active, |el| {
                    el.border_1()
                        .border_color(hsla(0.0, 0.0, 0.0, 0.0))
                        .hover(|s| s.text_color(fg))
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
                .px_2p5()
                .py_1()
                .rounded_sm()
                .cursor_pointer()
                .text_xs()
                .font_weight(if active {
                    gpui_kit::FontWeight::SEMIBOLD
                } else {
                    gpui_kit::FontWeight::NORMAL
                })
                .text_color(if active { fg } else { muted })
                .when(active, |el| {
                    el.bg(rgb(SURFACE_PILL_ACTIVE))
                        .border_1()
                        .border_color(border_hover())
                        .shadow(raised_pill_shadow())
                })
                .when(!active, |el| {
                    el.border_1()
                        .border_color(hsla(0.0, 0.0, 0.0, 0.0))
                        .hover(|s| s.text_color(fg))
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

        let cli_preview = format!(
            "$ pewter serve {selected_flag} --addr {} --max-seq {}{}",
            self.bind_addr,
            self.max_seq,
            if self.think_leash {
                " --think-leash"
            } else {
                ""
            }
        );

        let total_ready = self.catalog.presets.iter().filter(|p| p.installed).count();
        let total_presets = self.catalog.presets.len();

        v_flex()
            .id("models-scroll")
            .flex_1()
            .overflow_y_scrollbar()
            .p_5()
            .pb_8()
            .child(
                v_flex()
                    .w_full()
                    .max_w(px(1160.0))
                    .mx_auto()
                    .gap_5()
                    // Section 1: Model Families (2x2 balanced grid for 4 model families)
                    .child(
                        v_flex()
                            .w_full()
                            .gap_2p5()
                            .child(step_heading(
                                "1",
                                "Select Model Family",
                                format!("{} families · {total_ready}/{total_presets} presets ready", FamilyKey::ALL.len()),
                                cx,
                            ))
                            .child(
                                div()
                                    .grid()
                                    .grid_cols(2)
                                    .gap_3p5()
                                    .w_full()
                                    .children(family_cards),
                            ),
                    )
                    // Section 2: Presets for Selected Family (horizontal row cards)
                    .child(
                        v_flex()
                            .w_full()
                            .gap_2p5()
                            .child(step_heading(
                                "2",
                                format!(
                                    "Select Configuration Preset — {}",
                                    self.selected_family.title()
                                ),
                                format!("RAM planned @ {}K context", self.max_seq / 1024),
                                cx,
                            ))
                            .child(v_flex().w_full().gap_2p5().children(preset_cards)),
                    )
                    // Section 3: Server Launch & Options Bar
                    .child(
                        v_flex()
                            .gap_3p5()
                            .p_4()
                            .rounded_lg()
                            .bg(rgb(SURFACE_CARD))
                            .border_1()
                            .border_color(border_subtle())
                            .shadow(elevated_panel_shadow())
                            .child(
                                h_flex()
                                    .items_center()
                                    .justify_between()
                                    .flex_wrap()
                                    .gap_2()
                                    .child(step_heading(
                                        "3",
                                        "Local Inference Server",
                                        "OpenAI · Anthropic · Ollama · /v1/responses",
                                        cx,
                                    )),
                            )
                            // Recessed CLI command preview bar
                            .child(
                                h_flex()
                                    .w_full()
                                    .items_center()
                                    .justify_between()
                                    .px_3()
                                    .py_2()
                                    .rounded_md()
                                    .bg(rgb(SURFACE_WELL))
                                    .border_1()
                                    .border_color(border_divider())
                                    .shadow(inset_well_shadow())
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(ACCENT_CYAN))
                                            .child(cli_preview),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap_5()
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .gap_2()
                                            .child(div().text_xs().text_color(muted).child("Bind"))
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_0p5()
                                                    .p_0p5()
                                                    .rounded_md()
                                                    .bg(rgb(SURFACE_WELL))
                                                    .border_1()
                                                    .border_color(border_divider())
                                                    .shadow(inset_well_shadow())
                                                    .children(addr_pills),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .gap_2()
                                            .child(
                                                div().text_xs().text_color(muted).child("Context"),
                                            )
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_0p5()
                                                    .p_0p5()
                                                    .rounded_md()
                                                    .bg(rgb(SURFACE_WELL))
                                                    .border_1()
                                                    .border_color(border_divider())
                                                    .shadow(inset_well_shadow())
                                                    .children(ctx_pills),
                                            ),
                                    )
                                    .child(
                                        Switch::new("toggle-think-leash")
                                            .small()
                                            .checked(self.think_leash)
                                            .label("Think Leash")
                                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                                this.think_leash = *checked;
                                                cx.notify();
                                            })),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .items_center()
                                    .flex_wrap()
                                    .gap_2p5()
                                    .pt_2p5()
                                    .border_t_1()
                                    .border_color(border_divider())
                                    .child(
                                        Button::new("start-server-btn")
                                            .primary()
                                            .small()
                                            .icon(IconName::Play)
                                            .disabled(!selected_installed || is_downloading)
                                            .label(if has_managed {
                                                "Restart with Selected Preset"
                                            } else {
                                                "Start Server"
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.start_server(cx);
                                            })),
                                    )
                                    .when(!selected_installed && !is_downloading, |el| {
                                        let dl_slug = selected_slug.clone();
                                        el.child(
                                            Button::new("download-hf-btn")
                                                .info()
                                                .small()
                                                .icon(IconName::ArrowDown)
                                                .label("Download to Shared HF Cache")
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.start_download(dl_slug.clone(), cx);
                                                })),
                                        )
                                    })
                                    .when(is_downloading, |el| {
                                        el.child(
                                            Button::new("cancel-download-btn")
                                                .danger()
                                                .small()
                                                .icon(IconName::Square)
                                                .label("Cancel Download")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.cancel_download(cx);
                                                })),
                                        )
                                    })
                                    .when(has_managed, |el| {
                                        el.child(
                                            Button::new("stop-server-btn")
                                                .danger()
                                                .small()
                                                .icon(IconName::Square)
                                                .label("Stop Server")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.stop_server(cx);
                                                })),
                                        )
                                    })
                                    .when(self.server_ready(), |el| {
                                        el.child(
                                            Button::new("open-chat-btn")
                                                .info()
                                                .small()
                                                .icon(IconName::Bot)
                                                .label("Open Chat →")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.active_tab = ActiveTab::Chat;
                                                    this.focus_composer(window, cx);
                                                    cx.notify();
                                                })),
                                        )
                                    })
                                    .child(
                                        Clipboard::new("copy-api-btn")
                                            .small()
                                            .value(api_url.clone())
                                            .label(format!("Copy API URL ({api_url})"))
                                            .tooltip("Copy OpenAI-compatible base URL"),
                                    ),
                            )
                            .when(!selected_installed, |el| {
                                if let Some(hint) = selected_dl_hint.clone() {
                                    el.child(
                                        div()
                                            .text_xs()
                                            .text_color(muted)
                                            .child(format!(
                                                "{hint} · Downloaded into ~/.cache/huggingface/hub/ (shared with mlx-lm, omlx, llama.cpp)"
                                            )),
                                    )
                                } else {
                                    el
                                }
                            })
                            .when_some(self.status_notice.clone(), |el, note| {
                                el.child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(ACCENT_AMBER))
                                        .child(note),
                                )
                            })
                            .when(!self.download_logs.is_empty(), |el| {
                                let dl_rows = self.download_logs.iter().map(|line| {
                                    div()
                                        .text_xs()
                                        .text_color(fg)
                                        .child(line.clone())
                                });
                                el.child(
                                    v_flex()
                                        .mt_1()
                                        .p_3()
                                        .rounded_md()
                                        .bg(rgb(SURFACE_WELL))
                                        .border_1()
                                        .border_color(if is_downloading {
                                            cyan_border.alpha(0.65)
                                        } else {
                                            border_divider()
                                        })
                                        .shadow(inset_well_shadow())
                                        .gap_1()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                                .text_color(rgb(ACCENT_CYAN))
                                                .child(if let Some(ref s) = self.downloading_slug {
                                                    format!("Downloading `{s}` to Shared HF Hub Cache…")
                                                } else {
                                                    "Last Download Output".to_string()
                                                }),
                                        )
                                        .children(dl_rows),
                                )
                            })
                            .when(!self.recent_server_logs.is_empty(), |el| {
                                let log_rows = self.recent_server_logs.iter().map(|line| {
                                    div()
                                        .text_xs()
                                        .text_color(muted)
                                        .child(line.clone())
                                });
                                el.child(
                                    v_flex()
                                        .mt_1()
                                        .p_3()
                                        .rounded_md()
                                        .bg(rgb(SURFACE_WELL))
                                        .border_1()
                                        .border_color(border_divider())
                                        .shadow(inset_well_shadow())
                                        .gap_0p5()
                                        .children(log_rows),
                                )
                            }),
                    ),
            )
    }

    // =========================================================================
    // View 2: Built-In Streaming Chat (Markdown + Auto-Scroll + Telemetry Rail)
    // =========================================================================

    fn render_chat_view(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg_root: Hsla = rgb(SURFACE_CANVAS).into();
        let fg = theme.foreground;
        let muted = theme.muted_foreground;

        let chat_body: AnyElement = if self.messages.is_empty() {
            let ready = self.server_ready();
            let prompt_chips = STARTER_PROMPTS.iter().enumerate().map(|(i, &(title, prompt))| {
                let prompt_owned = prompt.to_string();
                h_flex()
                    .id(SharedString::from(format!("starter-{i}")))
                    .items_center()
                    .gap_1p5()
                    .px_3()
                    .py_1p5()
                    .rounded_md()
                    .bg(rgb(SURFACE_WELL))
                    .border_1()
                    .border_color(border_subtle())
                    .shadow(raised_pill_shadow())
                    .when(ready, |el| {
                        el.cursor_pointer()
                            .hover(|s| {
                                s.bg(rgb(SURFACE_CARD_HOVER))
                                    .border_color(border_hover())
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.send_prompt(prompt_owned.clone(), cx);
                            }))
                    })
                    .child(
                        Icon::new(IconName::ArrowUp)
                            .xsmall()
                            .text_color(rgb(ACCENT_CYAN)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui_kit::FontWeight::MEDIUM)
                            .text_color(if ready { fg } else { muted })
                            .child(title),
                    )
            });

            v_flex()
                .flex_1()
                .items_center()
                .justify_center()
                .p_6()
                .child(
                    v_flex()
                        .max_w(px(580.0))
                        .p_6()
                        .rounded_lg()
                        .bg(rgb(SURFACE_CARD))
                        .border_1()
                        .border_color(border_subtle())
                        .shadow(elevated_panel_shadow())
                        .gap_3p5()
                        .child(
                            h_flex()
                                .items_center()
                                .gap_3()
                                .child(
                                    div()
                                        .rounded_md()
                                        .border_1()
                                        .border_color(border_subtle())
                                        .shadow(raised_pill_shadow())
                                        .overflow_hidden()
                                        .child(
                                            img(Arc::clone(&self.brand_image)).size(px(34.0)),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_base()
                                        .font_weight(gpui_kit::FontWeight::BOLD)
                                        .text_color(fg)
                                        .child(if ready {
                                            "Ready to chat with your local pewter model"
                                        } else {
                                            "No local model server running yet"
                                        }),
                                ),
                        )
                        .child(
                            div()
                                .text_sm()
                                .text_color(muted)
                                .child(if ready {
                                    "Responses stream with full Markdown rendering, syntax-highlighted code blocks, collapsible reasoning traces, and automatic tail-following scroll."
                                } else {
                                    "Switch to Models & Server, pick a model family + preset card, and click Start Server."
                                }),
                        )
                        .when(ready, |el| {
                            el.child(
                                h_flex()
                                    .flex_wrap()
                                    .gap_2()
                                    .pt_2()
                                    .border_t_1()
                                    .border_color(border_divider())
                                    .children(prompt_chips),
                            )
                        })
                        .when(!ready, |el| {
                            el.child(
                                Button::new("empty-go-models")
                                    .primary()
                                    .small()
                                    .icon(IconName::Cpu)
                                    .label("Go to Models & Server")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = ActiveTab::Models;
                                        cx.notify();
                                    })),
                            )
                        }),
                )
                .into_any_element()
        } else {
            let app_entity = cx.entity();
            let scroller_for_rows = self.scroller_state.clone();
            MessageScroller::new(
                "chat-message-scroller",
                self.scroller_state.clone(),
                move |ix, _window, cx| {
                    render_chat_row(ix, &app_entity, &scroller_for_rows, cx)
                },
            )
            .flex_1()
            .with_bottom_fade(bg_root)
            .with_jump_button_label("Jump to latest")
            .into_any_element()
        };

        h_flex()
            .flex_1()
            .overflow_hidden()
            // Left: Chat transcript + composer
            .child(
                v_flex()
                    .flex_1()
                    .h_full()
                    .overflow_hidden()
                    .child(chat_body)
                    // Floating elevated composer container
                    .child(
                        v_flex()
                            .mx_5()
                            .mb_4()
                            .mt_2()
                            .p_3()
                            .gap_2()
                            .rounded_lg()
                            .bg(rgb(SURFACE_CARD))
                            .border_1()
                            .border_color(border_hover())
                            .shadow(elevated_panel_shadow())
                            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                if event.keystroke.key == "escape" && this.is_streaming {
                                    this.stop_generation();
                                    cx.stop_propagation();
                                    cx.notify();
                                }
                            }))
                            .child(
                                Textarea::new(&self.composer_state)
                                    .appearance(false)
                                    .bordered(false),
                            )
                            .child(
                                h_flex()
                                    .items_center()
                                    .justify_between()
                                    .pt_2()
                                    .border_t_1()
                                    .border_color(border_divider())
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .gap_3()
                                            .child(
                                                Switch::new("chat-toggle-thinking")
                                                    .small()
                                                    .checked(self.enable_thinking)
                                                    .label("Thinking")
                                                    .on_click(cx.listener(
                                                        |this, checked: &bool, _, cx| {
                                                            this.enable_thinking = *checked;
                                                            cx.notify();
                                                        },
                                                    )),
                                            )
                                            .child(
                                                Button::new("chat-new-btn")
                                                    .ghost()
                                                    .xsmall()
                                                    .icon(IconName::Plus)
                                                    .label("New Chat")
                                                    .on_click(cx.listener(|this, _, window, cx| {
                                                        this.clear_chat(window, cx);
                                                    })),
                                            ),
                                    )
                                    .child(if self.is_streaming {
                                        Button::new("chat-stop-btn")
                                            .danger()
                                            .small()
                                            .icon(IconName::Square)
                                            .label("Stop")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.stop_generation();
                                                cx.notify();
                                            }))
                                    } else {
                                        Button::new("chat-send-btn")
                                            .primary()
                                            .small()
                                            .icon(IconName::ArrowUp)
                                            .label("Send")
                                            .disabled(!self.server_ready())
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.send_from_composer(window, cx);
                                            }))
                                    }),
                            ),
                    ),
            )
            // Right: Compact Live Telemetry Rail
            .child(self.render_live_sidebar(cx))
    }

    fn render_live_sidebar(&self, cx: &App) -> AnyElement {
        let theme = cx.theme();
        let muted = theme.muted_foreground;

        let Some(ref snap) = self.last_snapshot else {
            return v_flex()
                .w(px(312.0))
                .h_full()
                .border_l_1()
                .border_color(border_subtle())
                .bg(rgb(SURFACE_HEADER))
                .p_4()
                .gap_2p5()
                .child(section_heading(
                    IconName::LayoutDashboard,
                    "Live Telemetry",
                    cx,
                ))
                .child(
                    div()
                        .text_xs()
                        .text_color(muted)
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
                (snap.dflash_accepted + snap.dflash_cycles) as f64
                    / snap.dflash_cycles.max(1) as f64
            )
        } else if snap.config.dflash_enabled {
            "ready".to_string()
        } else {
            "off".to_string()
        };

        v_flex()
            .id("chat-telemetry-sidebar")
            .w(px(312.0))
            .h_full()
            .border_l_1()
            .border_color(border_subtle())
            .bg(rgb(SURFACE_HEADER))
            .p_4()
            .overflow_y_scrollbar()
            .gap_3()
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .child(section_heading(
                        IconName::LayoutDashboard,
                        "Live Telemetry",
                        cx,
                    ))
                    .child(phase_tag(&snap.phase)),
            )
            .child(
                v_flex()
                    .p_3()
                    .rounded_lg()
                    .bg(rgb(SURFACE_CARD))
                    .border_1()
                    .border_color(border_subtle())
                    .shadow(card_shadow())
                    .gap_1p5()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_baseline()
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(gpui_kit::FontWeight::BOLD)
                                    .text_color(rgb(ACCENT_GREEN))
                                    .child(format!("{:.1} tok/s", snap.live_decode_tps)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(muted)
                                    .child(format!("Peak {:.1}", snap.peak_decode_tps)),
                            ),
                    )
                    .child(div().text_xs().text_color(muted).child(format!(
                        "PP {:.1} tok/s · TTFT {:.0} ms · Reqs {}",
                        snap.last_prefill_tps, snap.last_ttft_ms, snap.requests_total
                    )))
                    .child(render_sparkline(
                        &snap.decode_tps_hist,
                        ACCENT_CYAN,
                        36.0,
                        rgb(SURFACE_WELL).into(),
                    )),
            )
            .child(render_bar_row(
                "side-gpu",
                "GPU Device",
                format!("{}% · GPU {gpu_pwr}", snap.hw.gpu_device_util_pct),
                gpu_pct,
                pct_color(gpu_pct),
                cx,
            ))
            .child(render_bar_row(
                "side-metal",
                "Metal Active",
                format!("{:.2} / {:.1} GB", snap.config.metal_active_gb, max_ws),
                metal_pct,
                ACCENT_PURPLE,
                cx,
            ))
            .child(render_bar_row(
                "side-ctx",
                "Context KV",
                format!("{} / {} ({:.0}%)", snap.ctx_pos, max_seq, ctx_pct),
                ctx_pct,
                ACCENT_CYAN,
                cx,
            ))
            .child(
                v_flex()
                    .p_3()
                    .rounded_lg()
                    .bg(rgb(SURFACE_CARD))
                    .border_1()
                    .border_color(border_subtle())
                    .shadow(card_shadow())
                    .gap_1p5()
                    .child(kv_line(
                        "Phys / RSS",
                        format!(
                            "{:.2} / {:.2} GB",
                            snap.hw.proc_phys_gb, snap.hw.proc_rss_gb
                        ),
                        rgb(ACCENT_CYAN).into(),
                        cx,
                    ))
                    .child(kv_line(
                        "NVMe I/O",
                        format!(
                            "↓{:.1} / ↑{:.1} MB/s",
                            snap.hw.nvme_read_mbs, snap.hw.nvme_write_mbs
                        ),
                        rgb(ACCENT_AMBER).into(),
                        cx,
                    ))
                    .child(kv_line("DFlash-2", dflash_acc, rgb(ACCENT_GREEN).into(), cx))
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
                            rgb(ACCENT_CYAN).into(),
                            cx,
                        ))
                    })
                    .child(kv_line(
                        "Thermal",
                        if snap.hw.thermal_state.is_empty() {
                            "Nominal".to_string()
                        } else {
                            snap.hw.thermal_state.clone()
                        },
                        rgb(thermal_color(&snap.hw.thermal_state)).into(),
                        cx,
                    )),
            )
            .into_any_element()
    }

    // =========================================================================
    // View 3: Full Live Dashboard (100% TUI Data-Point Parity)
    // =========================================================================

    fn render_dashboard_view(&self, cx: &App) -> AnyElement {
        let theme = cx.theme();
        let fg = theme.foreground;
        let muted = theme.muted_foreground;

        let Some(ref snap) = self.last_snapshot else {
            return v_flex()
                .flex_1()
                .p_6()
                .items_center()
                .justify_center()
                .gap_3()
                .child(Icon::new(IconName::LayoutDashboard).large().text_color(muted))
                .child(
                    div()
                        .text_lg()
                        .font_weight(gpui_kit::FontWeight::BOLD)
                        .text_color(fg)
                        .child("Waiting for live pewter telemetry"),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(muted)
                        .child(format!(
                            "Polling http://{}/v1/metrics — start a server in Models & Server or run `pewter serve` in any terminal.",
                            connect_host_port(&self.bind_addr)
                        )),
                )
                .into_any_element();
        };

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
            _ => "IOReport sampling…".to_string(),
        };

        let max_ws = snap.config.metal_max_working_set_gb.max(1.0);
        let metal_pct = ((snap.config.metal_active_gb / max_ws) * 100.0).clamp(0.0, 100.0);
        let total_ram = snap.hw.sys_ram_total_gb.max(1.0);
        let ram_pct = ((snap.hw.sys_ram_used_gb / total_ram) * 100.0).clamp(0.0, 100.0);
        let wts_kv_str = if snap.weights_gb > 0.0 || snap.kv_cache_gb > 0.0 {
            format!(
                "Wts {:.2} GB · KV {:.2} GB",
                snap.weights_gb, snap.kv_cache_gb
            )
        } else {
            format!("KV {:.1} MB", snap.config.kv_cache_mb)
        };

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
            h_flex()
                .gap_3()
                .text_xs()
                .child(
                    div()
                        .w(px(68.0))
                        .font_weight(gpui_kit::FontWeight::BOLD)
                        .text_color(rgb(lvl_col))
                        .child(format!("[{}]", ev.label)),
                )
                .child(div().text_color(fg).child(ev.detail.clone()))
        });

        let bg_well: Hsla = rgb(SURFACE_WELL).into();

        v_flex()
            .id("dashboard-scroll")
            .flex_1()
            .overflow_y_scrollbar()
            .p_5()
            .pb_8()
            .child(
                v_flex()
                    .w_full()
                    .max_w(px(1240.0))
                    .mx_auto()
                    .gap_4()
                    // Telemetry Header Strip
                    .child(
                        h_flex()
                            .px_4()
                            .py_3()
                            .rounded_lg()
                            .bg(rgb(SURFACE_CARD))
                            .border_1()
                            .border_color(border_subtle())
                            .shadow(card_shadow())
                            .items_center()
                            .justify_between()
                            .child(
                                h_flex()
                                    .items_center()
                                    .gap_3()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(gpui_kit::FontWeight::BOLD)
                                            .text_color(fg)
                                            .child(snap.config.model_id.clone()),
                                    )
                                    .child(Tag::secondary().xsmall().child(snap.config.quant_label.clone()))
                                    .child(div().text_xs().text_color(muted).child(chip_str)),
                            )
                            .child(
                                h_flex()
                                    .items_center()
                                    .gap_3()
                                    .child(phase_tag(&snap.phase))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(thermal_color(thermal)))
                                            .child(format!("Thermal: {thermal}")),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(muted)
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
                            .grid()
                            .grid_cols(2)
                            .gap_4()
                            .w_full()
                            .child(
                                dash_card(IconName::ChartPie, "Throughput & Latency", ACCENT_CYAN, cx)
                                    .min_w_0()
                                    .h_full()
                                    .child(
                                        h_flex()
                                            .items_baseline()
                                            .gap_4()
                                            .child(
                                                div()
                                                    .text_xl()
                                                    .font_weight(gpui_kit::FontWeight::BOLD)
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
                                                    .text_color(fg)
                                                    .child(format!("Avg {:.1}", snap.avg_decode_tps)),
                                            ),
                                    )
                                    .child(kv_line(
                                        "Prefill / TTFT",
                                        format!(
                                            "{:.1} tok/s  ·  {:.0} ms",
                                            snap.last_prefill_tps, snap.last_ttft_ms
                                        ),
                                        rgb(ACCENT_AMBER).into(),
                                        cx,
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
                                        fg,
                                        cx,
                                    ))
                                    .child(render_sparkline(
                                        &snap.decode_tps_hist,
                                        ACCENT_CYAN,
                                        52.0,
                                        bg_well,
                                    )),
                            )
                            .child(
                                dash_card(IconName::Cpu, "Apple Silicon GPU & Power", ACCENT_GREEN, cx)
                                    .min_w_0()
                                    .h_full()
                                    .child(render_bar_row(
                                        "dash-gpu",
                                        "GPU Device",
                                        format!(
                                            "{}% (Ren {}% / Tile {}%)",
                                            snap.hw.gpu_device_util_pct,
                                            snap.hw.gpu_renderer_util_pct,
                                            snap.hw.gpu_tiler_util_pct
                                        ),
                                        gpu_util,
                                        pct_color(gpu_util),
                                        cx,
                                    ))
                                    .child(kv_line("Power", power_str, rgb(ACCENT_AMBER).into(), cx))
                                    .child(kv_line(
                                        "IOAccel Mem",
                                        format!(
                                            "In-Use {:.2} GB  ·  Alloc {:.2} GB",
                                            snap.hw.gpu_in_use_mem_gb, snap.hw.gpu_alloc_mem_gb
                                        ),
                                        fg,
                                        cx,
                                    ))
                                    .child(render_sparkline(
                                        &snap.gpu_util_hist,
                                        ACCENT_GREEN,
                                        52.0,
                                        bg_well,
                                    )),
                            ),
                    )
                    // Row 2: Unified Memory & Metal Footprint | Engine Internals
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap_4()
                            .w_full()
                            .child(
                                dash_card(
                                    IconName::MemoryStick,
                                    "Unified Memory & Metal Footprint",
                                    ACCENT_PURPLE,
                                    cx,
                                )
                                .min_w_0()
                                .h_full()
                                .child(render_bar_row(
                                    "dash-metal",
                                    "Metal Active",
                                    format!(
                                        "{:.2} / {:.1} GB ({:.0}%)",
                                        snap.config.metal_active_gb, max_ws, metal_pct
                                    ),
                                    metal_pct,
                                    ACCENT_PURPLE,
                                    cx,
                                ))
                                .child(render_bar_row(
                                    "dash-ram",
                                    "Unified RAM",
                                    format!(
                                        "{:.2} / {:.0} GiB ({:.0}%)",
                                        snap.hw.sys_ram_used_gb, total_ram, ram_pct
                                    ),
                                    ram_pct,
                                    pct_color(ram_pct),
                                    cx,
                                ))
                                .child(kv_line(
                                    "Dirty Phys / RSS / Load",
                                    format!(
                                        "{:.2} GB  ·  {:.2} GB  ·  {:.0} ms",
                                        snap.hw.proc_phys_gb, snap.hw.proc_rss_gb, snap.config.load_ms
                                    ),
                                    rgb(ACCENT_CYAN).into(),
                                    cx,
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
                                        "Critical" => rgb(ACCENT_RED).into(),
                                        "Warn" => rgb(ACCENT_AMBER).into(),
                                        _ => fg,
                                    },
                                    cx,
                                ))
                                .child(kv_line(
                                    "NVMe I/O / Breakdown",
                                    format!(
                                        "↓{:>5.1} ↑{:>4.1} MB/s · {wts_kv_str}",
                                        snap.hw.nvme_read_mbs, snap.hw.nvme_write_mbs
                                    ),
                                    rgb(ACCENT_AMBER).into(),
                                    cx,
                                )),
                            )
                            .child(
                                dash_card(
                                    IconName::HardDrive,
                                    "Engine Internals (DFlash-2 / KV / SLRU / Guard)",
                                    ACCENT_AMBER,
                                    cx,
                                )
                                .min_w_0()
                                .h_full()
                                .child(render_bar_row(
                                    "dash-ctx",
                                    "Context Window",
                                    format!(
                                        "{} / {} ({:.0}%) · KV {:.1} MB",
                                        snap.ctx_pos, max_seq, ctx_pct, snap.config.kv_cache_mb
                                    ),
                                    ctx_pct,
                                    ACCENT_CYAN,
                                    cx,
                                ))
                                .child(kv_line("Prefix Cache", pfx_str, rgb(ACCENT_GREEN).into(), cx))
                                .child(kv_line("DFlash-2", dflash_str, rgb(ACCENT_GREEN).into(), cx))
                                .child(kv_line(
                                    if snap.slru_enabled {
                                        "SLRU Experts"
                                    } else {
                                        "Backing"
                                    },
                                    slru_str,
                                    rgb(ACCENT_CYAN).into(),
                                    cx,
                                ))
                                .child(kv_line(
                                    "Stuck Guard",
                                    stuck_str,
                                    if snap.stuck.trips > 0 {
                                        rgb(ACCENT_AMBER).into()
                                    } else {
                                        fg
                                    },
                                    cx,
                                )),
                            ),
                    )
                    // Row 3: Recent Inference Activity
                    .child(
                        dash_card(
                            IconName::SquareTerminal,
                            "Recent Inference Activity (Chat + External API)",
                            ACCENT_CYAN,
                            cx,
                        )
                        .child(
                            v_flex()
                                .p_2p5()
                                .rounded_md()
                                .bg(rgb(SURFACE_WELL))
                                .border_1()
                                .border_color(border_divider())
                                .shadow(inset_well_shadow())
                                .gap_1()
                                .children(event_rows),
                        ),
                    ),
            )
            .into_any_element()
    }
}

/// Render a single chat message row inside `MessageScroller`:
/// - User turns: right-aligned tinted `Bubble` with processed Markdown.
/// - Assistant turns: full-width clean layout with collapsible Thinking trace
///   (`Collapsible` + `ShimmerText`), processed Markdown (`TextView::markdown` with
///   `syntect` code syntax highlighting + streaming word fade), and a Copy footer.
fn render_chat_row(
    ix: usize,
    app_entity: &Entity<PewterApp>,
    scroller_state: &Entity<MessageScrollerState>,
    cx: &App,
) -> AnyElement {
    let Some(turn) = app_entity.read(cx).messages.get(ix).cloned() else {
        return div().into_any_element();
    };
    let theme = cx.theme();
    let is_user = turn.role == "user";

    if is_user {
        return v_flex()
            .w_full()
            .items_end()
            .child(
                Bubble::new()
                    .alignment(MessageAlignment::End)
                    .with_variant(BubbleVariant::Tinted)
                    .child(
                        TextView::markdown(("user-md", turn.id), turn.raw_content.clone())
                            .selectable(true)
                            .scrollable(false),
                    ),
            )
            .into_any_element();
    }

    let (think_opt, visible) = turn.split_thinking();
    let thinking_now = turn.is_thinking_in_progress();
    let meta = match (turn.tok_per_sec, turn.completion_tokens, turn.streaming) {
        (_, _, true) => "streaming…".to_string(),
        (Some(tps), Some(toks), false) => format!("{tps:.1} tok/s · {toks} tok"),
        _ => String::new(),
    };

    let mut card = v_flex()
        .w_full()
        .min_w_0()
        .gap_2p5()
        .p_4()
        .rounded_lg()
        .bg(rgb(SURFACE_CARD))
        .border_1()
        .border_color(border_subtle())
        .shadow(card_shadow());

    // Header row (Assistant icon + label + live/completed speed metadata + Copy button)
    card = card.child(
        h_flex()
            .items_center()
            .justify_between()
            .child(
                h_flex()
                    .items_center()
                    .gap_2()
                    .child(
                        Icon::new(IconName::Bot)
                            .xsmall()
                            .text_color(rgb(ACCENT_GREEN)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui_kit::FontWeight::BOLD)
                            .text_color(rgb(ACCENT_GREEN))
                            .child("Assistant"),
                    ),
            )
            .child(
                h_flex()
                    .items_center()
                    .gap_2()
                    .when(!meta.is_empty(), |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(meta),
                        )
                    })
                    .when(!turn.streaming && !visible.is_empty(), |el| {
                        el.child(
                            Clipboard::new(("copy-msg", turn.id))
                                .xsmall()
                                .value(visible.clone())
                                .tooltip("Copy markdown response"),
                        )
                    }),
            ),
    );

    // Collapsible Thinking / Reasoning trace (gpui-ai inspired)
    if let Some(think) = think_opt {
        let expanded = turn.thinking_expanded;
        let ent = app_entity.clone();
        let scroller = scroller_state.clone();
        let chevron = if expanded {
            IconName::ChevronDown
        } else {
            IconName::ChevronRight
        };

        let header_label: AnyElement = if thinking_now {
            ShimmerText::new("Thinking…")
                .text_xs()
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(rgb(ACCENT_PURPLE))
                .into_any_element()
        } else {
            div()
                .text_xs()
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(rgb(ACCENT_PURPLE))
                .child(format!(
                    "Thought process ({} chars)",
                    think.chars().count()
                ))
                .into_any_element()
        };

        let purple_border: Hsla = rgb(ACCENT_PURPLE).into();
        card = card.child(
            div()
                .rounded_md()
                .bg(rgb(SURFACE_WELL))
                .border_1()
                .border_color(border_divider())
                .border_l_2()
                .border_color(purple_border.alpha(0.45))
                .shadow(inset_well_shadow())
                .p_2p5()
                .child(
                    Collapsible::new()
                        .open(expanded)
                        .child(
                            h_flex()
                                .id(("think-toggle", turn.id))
                                .cursor_pointer()
                                .items_center()
                                .gap_1p5()
                                .on_click(move |_, _, cx| {
                                    ent.update(cx, |app, cx| {
                                        if let Some(m) = app.messages.get_mut(ix) {
                                            m.thinking_expanded = !m.thinking_expanded;
                                        }
                                        cx.notify();
                                    });
                                    scroller.update(cx, |s, cx| {
                                        s.remeasure_items(ix..ix + 1, cx);
                                    });
                                })
                                .child(Icon::new(chevron).xsmall().text_color(rgb(ACCENT_PURPLE)))
                                .child(header_label),
                        )
                        .content(
                            div()
                                .pt_2()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(
                                    TextView::markdown(("think-md", turn.id), think)
                                        .selectable(true)
                                        .scrollable(false),
                                ),
                        ),
                ),
        );
    }

    // Rendered Markdown answer body (or shimmer placeholder while waiting for first answer token)
    if !visible.is_empty() {
        card = card.child(
            div()
                .w_full()
                .min_w_0()
                .text_sm()
                .text_color(theme.foreground)
                .child(
                    TextView::markdown(("asst-md", turn.id), visible)
                        .selectable(true)
                        .scrollable(false)
                        .stream_fade(turn.streaming),
                ),
        );
    } else if turn.streaming && !thinking_now {
        card = card.child(
            ShimmerText::new("Generating response…")
                .text_sm()
                .text_color(theme.muted_foreground),
        );
    }

    card.into_any_element()
}

impl Render for PewterApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        v_flex()
            .id("pewter-root")
            .track_focus(&self.focus_handle)
            .on_action(|_: &CloseWindow, window, _| {
                window.remove_window();
            })
            .on_action(|_: &QuitApp, _, cx| {
                cx.quit();
            })
            .on_action(cx.listener(|this, _: &CancelStreaming, _, cx| {
                if this.is_streaming {
                    this.stop_generation();
                    cx.notify();
                }
            }))
            .size_full()
            .bg(rgb(SURFACE_CANVAS))
            .text_color(theme.foreground)
            .child(self.render_top_bar(cx))
            .child(match self.active_tab {
                ActiveTab::Models => self.render_models_view(cx).into_any_element(),
                ActiveTab::Chat => self.render_chat_view(cx).into_any_element(),
                ActiveTab::Dashboard => self.render_dashboard_view(cx),
            })
    }
}

fn step_heading(
    step: &'static str,
    title: impl Into<SharedString>,
    right_hint: impl Into<SharedString>,
    cx: &App,
) -> impl IntoElement {
    let cyan: Hsla = rgb(ACCENT_CYAN).into();
    h_flex()
        .w_full()
        .items_center()
        .justify_between()
        .gap_2()
        .child(
            h_flex()
                .items_center()
                .gap_2()
                .child(
                    h_flex()
                        .size(px(20.0))
                        .items_center()
                        .justify_center()
                        .rounded_sm()
                        .bg(cyan.alpha(0.14))
                        .border_1()
                        .border_color(cyan.alpha(0.35))
                        .text_xs()
                        .font_weight(gpui_kit::FontWeight::BOLD)
                        .text_color(rgb(ACCENT_CYAN))
                        .child(step),
                )
                .child(
                    div()
                        .text_sm()
                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                        .text_color(cx.theme().foreground)
                        .child(title.into()),
                ),
        )
        .child(
            div()
                .text_xs()
                .text_color(cx.theme().muted_foreground)
                .child(right_hint.into()),
        )
}

fn section_heading(icon: IconName, title: impl Into<SharedString>, cx: &App) -> impl IntoElement {
    h_flex()
        .items_center()
        .gap_2()
        .child(Icon::new(icon).small().text_color(rgb(ACCENT_CYAN)))
        .child(
            div()
                .text_sm()
                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                .text_color(cx.theme().foreground)
                .child(title.into()),
        )
}

fn dash_card(
    icon: IconName,
    title: &'static str,
    title_color: u32,
    cx: &App,
) -> gpui_kit::Div {
    let _ = cx;
    v_flex()
        .p_4()
        .rounded_lg()
        .bg(rgb(SURFACE_CARD))
        .border_1()
        .border_color(border_subtle())
        .shadow(card_shadow())
        .gap_2p5()
        .child(
            h_flex()
                .items_center()
                .gap_2()
                .pb_2()
                .border_b_1()
                .border_color(border_divider())
                .child(Icon::new(icon).xsmall().text_color(rgb(title_color)))
                .child(
                    div()
                        .text_xs()
                        .font_weight(gpui_kit::FontWeight::BOLD)
                        .text_color(rgb(title_color))
                        .child(title),
                ),
        )
}

fn kv_line(label: &'static str, val: String, val_color: Hsla, cx: &App) -> impl IntoElement {
    h_flex()
        .justify_between()
        .gap_2()
        .text_xs()
        .child(div().text_color(cx.theme().muted_foreground).child(label))
        .child(div().text_color(val_color).child(val))
}

fn render_bar_row(
    id: &'static str,
    label: &'static str,
    right_text: String,
    pct: f64,
    color: u32,
    cx: &App,
) -> impl IntoElement {
    v_flex()
        .gap_1()
        .child(
            h_flex()
                .justify_between()
                .text_xs()
                .child(div().text_color(cx.theme().muted_foreground).child(label))
                .child(div().text_color(cx.theme().foreground).child(right_text)),
        )
        .child(
            Progress::new(id)
                .small()
                .value(pct.clamp(0.0, 100.0) as f32)
                .color(rgb(color)),
        )
}

fn render_sparkline(data: &[u64], color: u32, height_px: f32, track_bg: Hsla) -> impl IntoElement {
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
    h_flex()
        .w_full()
        .h(px(height_px + 6.0))
        .p_1p5()
        .rounded_md()
        .bg(track_bg)
        .border_1()
        .border_color(border_divider())
        .shadow(inset_well_shadow())
        .items_end()
        .gap(px(2.0))
        .children(bars)
}

fn phase_tag(phase: &str) -> Tag {
    match phase {
        "DECODE" => Tag::success().outline().xsmall().child("DECODE"),
        "PREFILL" => Tag::warning().outline().xsmall().child("PREFILL"),
        other => Tag::secondary()
            .outline()
            .xsmall()
            .child(if other.is_empty() { "IDLE" } else { other }.to_string()),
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

    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(move |cx: &mut App| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);
            icon::install_macos_dock_icon();

            cx.bind_keys([
                KeyBinding::new("cmd-w", CloseWindow, None),
                KeyBinding::new("cmd-q", QuitApp, None),
                KeyBinding::new("escape", CancelStreaming, None),
            ]);

            let close_shared = Arc::clone(&app_cleanup);
            cx.on_window_closed(move |cx, _| {
                if cx.windows().is_empty() {
                    close_shared.stop_all();
                    cx.quit();
                }
            })
            .detach();

            let bounds = Bounds::centered(None, size(px(1280.0), px(840.0)), cx);
            let init_shared = Arc::clone(&shared);
            let init_bin = pewter_bin.clone();
            let init_cat = catalog.clone();

            gpui_kit::open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: Some(TitlebarOptions {
                        title: Some("Pewter — Apple Silicon Inference Studio".into()),
                        appears_transparent: false,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                cx,
                move |window, cx| {
                    cx.new(|cx| PewterApp::new(init_bin, init_cat, init_shared, window, cx))
                },
            )
            .detach_and_log_err(cx);
            cx.activate(true);
        });

    // Final safety guarantee: never leave a spawned `pewter serve` or `pewter download` process running on exit.
    final_cleanup.stop_all();
}
