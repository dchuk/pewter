//! Interactive Ratatui TUI Model & Mode Picker launched when `pewter` is invoked without a model.

use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::{Frame, Terminal};

use crate::presets::{
    ALL_PRESETS, PresetId, PresetSpec, estimate_apple_chip_bw_gbs, estimate_preset_tps,
    resolve_preset_model,
};
use crate::sysmon::SysMonitor;

const C_CYAN: Color = Color::Rgb(86, 212, 221);
const C_GREEN: Color = Color::Rgb(87, 217, 146);
const C_AMBER: Color = Color::Rgb(245, 194, 92);
const C_RED: Color = Color::Rgb(242, 108, 108);
const C_PURPLE: Color = Color::Rgb(178, 148, 245);
const C_MUTED: Color = Color::Rgb(132, 142, 158);
const C_BORDER: Color = Color::Rgb(68, 78, 96);
const C_TEXT: Color = Color::Rgb(230, 236, 244);
const C_SEL_BG: Color = Color::Rgb(34, 44, 60);

/// High-level action chosen in the interactive TUI picker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerAction {
    Chat,
    ServeTui,
    ServeHeadless,
    LaunchClaude,
    LaunchPi,
    LaunchOpencode,
    BenchTui,
}

impl PickerAction {
    pub const ALL: &'static [PickerAction] = &[
        PickerAction::Chat,
        PickerAction::ServeTui,
        PickerAction::ServeHeadless,
        PickerAction::LaunchClaude,
        PickerAction::LaunchPi,
        PickerAction::LaunchOpencode,
        PickerAction::BenchTui,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Chat => "Interactive Chat",
            Self::ServeTui => "Serve API + Live TUI",
            Self::ServeHeadless => "Serve API (Headless)",
            Self::LaunchClaude => "Launch Claude Code",
            Self::LaunchPi => "Launch Pi Agent",
            Self::LaunchOpencode => "Launch OpenCode",
            Self::BenchTui => "Run Benchmark + TUI",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::Chat => "Streaming multi-turn terminal chat",
            Self::ServeTui => "OpenAI + Anthropic + Ollama HTTP server + dashboard",
            Self::ServeHeadless => "HTTP API on 127.0.0.1:8080 without TUI",
            Self::LaunchClaude => "Starts ephemeral pewter server + launches `claude`",
            Self::LaunchPi => "Starts ephemeral pewter server + launches `pi`",
            Self::LaunchOpencode => "Starts ephemeral pewter server + launches `opencode`",
            Self::BenchTui => "Prompt processing + 3-domain decode benchmark",
        }
    }

    pub fn cli_example(self, preset_flag: &str) -> String {
        match self {
            Self::Chat => format!("pewter chat {preset_flag}"),
            Self::ServeTui => format!("pewter serve {preset_flag} --tui"),
            Self::ServeHeadless => format!("pewter serve {preset_flag}"),
            Self::LaunchClaude => format!("pewter launch claude {preset_flag}"),
            Self::LaunchPi => format!("pewter launch pi {preset_flag}"),
            Self::LaunchOpencode => format!("pewter launch opencode {preset_flag}"),
            Self::BenchTui => format!("pewter bench {preset_flag} --tui"),
        }
    }
}

/// User selection returned from the interactive TUI picker.
#[derive(Debug, Clone)]
pub struct PickerSelection {
    pub preset: PresetId,
    pub model_path: PathBuf,
    pub action: PickerAction,
}

struct PickerEntry {
    spec: &'static PresetSpec,
    model_path: PathBuf,
    installed: bool,
    fits_ram: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FocusPane {
    Models,
    Actions,
}

struct PickerState {
    entries: Vec<PickerEntry>,
    model_idx: usize,
    action_idx: usize,
    focus: FocusPane,
    locked_action: Option<PickerAction>,
    sys_ram_gb: f64,
    gpu_cores: u32,
    chip_model: String,
    status_msg: Option<String>,
}

impl PickerState {
    fn new(locked_action: Option<PickerAction>) -> Self {
        let mut mon = SysMonitor::new();
        let hw = mon.sample();
        let sys_ram_gb = hw.sys_ram_total_gb.max(8.0);
        let gpu_cores = hw.gpu_cores;
        let chip_model = if hw.chip_model.is_empty() {
            "Apple Silicon".to_string()
        } else {
            hw.chip_model
        };

        let entries: Vec<PickerEntry> = ALL_PRESETS
            .iter()
            .map(|spec| {
                let (model_path, installed) = resolve_preset_model(spec);
                let fits_ram = (sys_ram_gb.round() as u32) >= spec.min_system_ram_gb;
                PickerEntry {
                    spec,
                    model_path,
                    installed,
                    fits_ram,
                }
            })
            .collect();

        // Default highlight: first installed preset that fits this Mac's RAM, else first installed, else 0.
        let model_idx = entries
            .iter()
            .position(|e| e.installed && e.fits_ram)
            .or_else(|| entries.iter().position(|e| e.installed))
            .unwrap_or(0);

        let action_idx = locked_action
            .and_then(|a| PickerAction::ALL.iter().position(|&x| x == a))
            .unwrap_or(0);

        Self {
            entries,
            model_idx,
            action_idx,
            focus: FocusPane::Models,
            locked_action,
            sys_ram_gb,
            gpu_cores,
            chip_model,
            status_msg: None,
        }
    }

    fn selected_entry(&self) -> &PickerEntry {
        &self.entries[self.model_idx]
    }

    fn selected_action(&self) -> PickerAction {
        self.locked_action
            .unwrap_or(PickerAction::ALL[self.action_idx])
    }

    fn move_up(&mut self) {
        self.status_msg = None;
        match self.focus {
            FocusPane::Models => {
                if self.model_idx == 0 {
                    self.model_idx = self.entries.len().saturating_sub(1);
                } else {
                    self.model_idx -= 1;
                }
            }
            FocusPane::Actions => {
                if self.action_idx == 0 {
                    self.action_idx = PickerAction::ALL.len() - 1;
                } else {
                    self.action_idx -= 1;
                }
            }
        }
    }

    fn move_down(&mut self) {
        self.status_msg = None;
        match self.focus {
            FocusPane::Models => {
                self.model_idx = (self.model_idx + 1) % self.entries.len();
            }
            FocusPane::Actions => {
                self.action_idx = (self.action_idx + 1) % PickerAction::ALL.len();
            }
        }
    }

    fn toggle_focus(&mut self) {
        if self.locked_action.is_some() {
            return;
        }
        self.focus = match self.focus {
            FocusPane::Models => FocusPane::Actions,
            FocusPane::Actions => FocusPane::Models,
        };
    }
}

struct PickerTerminalGuard {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
}

impl PickerTerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("Failed to enable terminal raw mode")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen).context("Failed to enter alternate screen")?;
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend).context("Failed to create Ratatui terminal")?;
        terminal.clear()?;
        Ok(Self { terminal })
    }
}

impl Drop for PickerTerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

/// Returns `true` when both stdin and stdout are interactive terminals.
pub fn is_interactive_tty() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

/// Run the interactive Ratatui model & mode picker.
///
/// - When `locked_action` is `None` (bare `pewter`), lets the user choose both the model preset and action.
/// - When `locked_action` is `Some(act)` (e.g. `pewter serve` with no model), lets the user choose the model preset and immediately returns `act`.
/// - Returns `Ok(None)` if the user pressed `q` / `Esc` / `Ctrl-C`.
pub fn run_model_picker(locked_action: Option<PickerAction>) -> Result<Option<PickerSelection>> {
    let mut state = PickerState::new(locked_action);
    let mut guard = PickerTerminalGuard::enter()?;

    loop {
        guard.terminal.draw(|f| draw_picker(f, &state))?;

        if event::poll(Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                return Ok(None);
            }
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(None),
                KeyCode::Up | KeyCode::Char('k') => state.move_up(),
                KeyCode::Down | KeyCode::Char('j') => state.move_down(),
                KeyCode::Tab | KeyCode::BackTab => state.toggle_focus(),
                KeyCode::Right | KeyCode::Char('l') if state.locked_action.is_none() => {
                    state.focus = FocusPane::Actions;
                }
                KeyCode::Left | KeyCode::Char('h') => {
                    state.focus = FocusPane::Models;
                }
                KeyCode::Char(c) if ('1'..='8').contains(&c) => {
                    let idx = (c as usize) - ('1' as usize);
                    if idx < state.entries.len() {
                        state.model_idx = idx;
                        state.status_msg = None;
                    }
                }
                KeyCode::Enter => {
                    let entry = state.selected_entry();
                    if !entry.installed {
                        state.status_msg = Some(format!(
                            "{} weights not found locally yet — see README Quick Start to download/pack.",
                            entry.spec.title
                        ));
                        continue;
                    }
                    if state.locked_action.is_none() && state.focus == FocusPane::Models {
                        // First Enter advances smoothly from Models -> Actions so users pick both!
                        state.focus = FocusPane::Actions;
                        continue;
                    }
                    let sel = PickerSelection {
                        preset: entry.spec.id,
                        model_path: entry.model_path.clone(),
                        action: state.selected_action(),
                    };
                    return Ok(Some(sel));
                }
                _ => {}
            }
        }
    }
}

fn draw_picker(f: &mut Frame<'_>, state: &PickerState) {
    let area = f.area();
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(12),
            Constraint::Length(5),
            Constraint::Length(2),
        ])
        .split(area);

    draw_header(f, root[0], state);

    if state.locked_action.is_some() {
        draw_models_pane(f, root[1], state, true);
    } else {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(66), Constraint::Percentage(34)])
            .split(root[1]);
        draw_models_pane(f, body[0], state, state.focus == FocusPane::Models);
        draw_actions_pane(f, body[1], state, state.focus == FocusPane::Actions);
    }

    draw_details(f, root[2], state);
    draw_footer(f, root[3], state);
}

fn draw_header(f: &mut Frame<'_>, area: Rect, state: &PickerState) {
    let mode_banner = match state.locked_action {
        Some(act) => format!("Select Model & Mode for: {}", act.label()),
        None => "Select Model, Mode & Action".to_string(),
    };
    let line = Line::from(vec![
        Span::styled(
            " PEWTER ",
            Style::default()
                .fg(Color::Rgb(13, 17, 23))
                .bg(C_CYAN)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("  {mode_banner}  "),
            Style::default().fg(C_TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "|  {} ({} GPU · {:.0} GB RAM · ~{:.0} GB/s)",
                state.chip_model,
                state.gpu_cores,
                state.sys_ram_gb,
                estimate_apple_chip_bw_gbs(&state.chip_model, state.gpu_cores)
            ),
            Style::default().fg(C_MUTED),
        ),
    ]);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(C_BORDER));
    f.render_widget(Paragraph::new(line).block(block), area);
}

fn draw_models_pane(f: &mut Frame<'_>, area: Rect, state: &PickerState, focused: bool) {
    let items: Vec<ListItem<'_>> = state
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let badge = if e.installed {
                Span::styled("[READY]  ", Style::default().fg(C_GREEN).add_modifier(Modifier::BOLD))
            } else {
                Span::styled("[MISSING]", Style::default().fg(C_MUTED))
            };
            let ram_color = if e.fits_ram { C_CYAN } else { C_AMBER };
            let line = Line::from(vec![
                Span::styled(format!(" {} ", i + 1), Style::default().fg(C_MUTED)),
                badge,
                Span::raw(" "),
                Span::styled(
                    format!("{:<17}", e.spec.flag),
                    Style::default().fg(C_PURPLE).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{:<24}", e.spec.title),
                    Style::default().fg(if e.installed { C_TEXT } else { C_MUTED }),
                ),
                Span::styled(
                    format!(" {:<24}", e.spec.ram_summary),
                    Style::default().fg(ram_color),
                ),
                Span::styled(
                    format!(" {}", e.spec.mode_tag),
                    Style::default().fg(C_MUTED),
                ),
            ]);
            ListItem::new(line)
        })
        .collect();

    let border_color = if focused { C_CYAN } else { C_BORDER };
    let title = if state.locked_action.is_some() {
        " 1. Model & Preset (↑/↓ or 1-8, Enter to run) "
    } else {
        " 1. Model & Preset (↑/↓ or 1-8, Enter → Action) "
    };
    let list = List::new(items)
        .block(
            Block::default()
                .title(Span::styled(
                    title,
                    Style::default()
                        .fg(if focused { C_CYAN } else { C_MUTED })
                        .add_modifier(Modifier::BOLD),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border_color)),
        )
        .highlight_style(
            Style::default()
                .bg(C_SEL_BG)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▶");

    let mut ls = ListState::default();
    ls.select(Some(state.model_idx));
    f.render_stateful_widget(list, area, &mut ls);
}

fn draw_actions_pane(f: &mut Frame<'_>, area: Rect, state: &PickerState, focused: bool) {
    let items: Vec<ListItem<'_>> = PickerAction::ALL
        .iter()
        .map(|&act| {
            let line = Line::from(vec![
                Span::styled(
                    format!(" {:<22}", act.label()),
                    Style::default().fg(C_TEXT).add_modifier(Modifier::BOLD),
                ),
            ]);
            let sub = Line::from(vec![Span::styled(
                format!("   {}", act.hint()),
                Style::default().fg(C_MUTED),
            )]);
            ListItem::new(vec![line, sub])
        })
        .collect();

    let border_color = if focused { C_GREEN } else { C_BORDER };
    let list = List::new(items)
        .block(
            Block::default()
                .title(Span::styled(
                    " 2. Action (Enter to launch) ",
                    Style::default()
                        .fg(if focused { C_GREEN } else { C_MUTED })
                        .add_modifier(Modifier::BOLD),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border_color)),
        )
        .highlight_style(
            Style::default()
                .bg(C_SEL_BG)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▶");

    let mut ls = ListState::default();
    ls.select(Some(state.action_idx));
    f.render_stateful_widget(list, area, &mut ls);
}

fn draw_details(f: &mut Frame<'_>, area: Rect, state: &PickerState) {
    let entry = state.selected_entry();
    let action = state.selected_action();
    let cli_cmd = action.cli_example(entry.spec.flag);
    let mac_est = estimate_preset_tps(entry.spec, &state.chip_model, state.gpu_cores);
    let mut lines = vec![
        Line::from(vec![
            Span::styled(" Preset: ", Style::default().fg(C_MUTED)),
            Span::styled(
                format!("{} — {}", entry.spec.title, entry.spec.mode_tag),
                Style::default().fg(C_TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("   |   This Mac Est: {mac_est}"),
                Style::default().fg(C_GREEN).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled(" Notes : ", Style::default().fg(C_MUTED)),
            Span::styled(entry.spec.description, Style::default().fg(C_TEXT)),
        ]),
    ];

    if let Some(ref warn) = state.status_msg {
        lines.push(Line::from(vec![
            Span::styled(" Alert : ", Style::default().fg(C_RED).add_modifier(Modifier::BOLD)),
            Span::styled(warn.as_str(), Style::default().fg(C_AMBER)),
        ]));
    } else {
        lines.push(Line::from(vec![
            Span::styled(" CLI   : ", Style::default().fg(C_MUTED)),
            Span::styled(
                cli_cmd,
                Style::default().fg(C_CYAN).add_modifier(Modifier::BOLD),
            ),
        ]));
    }

    let block = Block::default()
        .title(Span::styled(" Selection Preview ", Style::default().fg(C_MUTED)))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(C_BORDER));
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }).block(block), area);
}

fn draw_footer(f: &mut Frame<'_>, area: Rect, state: &PickerState) {
    let nav = if state.locked_action.is_some() {
        "  ↑/↓ or j/k: Select model   1-8: Quick jump   Enter: Run   q/Esc: Cancel"
    } else {
        "  ↑/↓ or j/k: Navigate   ←/→ or Tab: Switch pane   1-8: Quick jump   Enter: Confirm   q/Esc: Quit"
    };
    let p = Paragraph::new(Line::from(Span::styled(nav, Style::default().fg(C_MUTED))));
    f.render_widget(p, area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    #[test]
    fn picker_renders_cleanly_on_headless_test_backend() {
        let state = PickerState::new(None);
        assert_eq!(state.entries.len(), ALL_PRESETS.len());

        let backend = TestBackend::new(120, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw_picker(f, &state)).unwrap();

        let locked = PickerState::new(Some(PickerAction::ServeTui));
        terminal.draw(|f| draw_picker(f, &locked)).unwrap();
    }

    #[test]
    fn picker_action_cli_examples_use_named_flags() {
        assert_eq!(
            PickerAction::ServeTui.cli_example("--pups-low-ram"),
            "pewter serve --pups-low-ram --tui"
        );
        assert_eq!(
            PickerAction::LaunchClaude.cli_example("--neutrino-fast"),
            "pewter launch claude --neutrino-fast"
        );
    }
}
