//! Native Rust + Metal backend for **FermionResearch/Neutrino-2** via dynamic FFI
//! (`libfermion_n2.dylib` + `fermion_n2[_m32].metallib`).
//!
//! Powered by Neutrino, Fermion Research.
//!
//! Architecture:
//! - [`Fv51Lib`]: Safe dynamic `dlopen`/`dlsym` bridge to Fermion's compiled Metal runtime
//!   with automatic RAII teardown (`fv51_destroy` before `dlclose`).
//! - [`NeutrinoTokenizer`]: HuggingFace `tokenizers` BPE + exact Neutrino-2 chat/tool template
//!   renderer (`minijinja` + exact native Jinja2 fallback) and UTF-8 safe streaming decoder.
//! - [`NeutrinoEngine`]: High-performance native speculative engine combining:
//!   1. **Hybrid Rust Prompt-Lookup** (`crate::prompt_lookup`) linear verify trees (up to 15
//!      draft tokens on Metal 4 / MPP, or 7 on Metal 3.2) skipping the neural drafter on
//!      high-confidence code/JSON/tool-call spans.
//!   2. **Online-calibrated EAGLE-3 Tree16 / Tree8** (`fv51_eagle3_draft_tree16` /
//!      `fv51_eagle3_draft_tree`) with thermal-invariant 4-feature ratio RLS latency modeling
//!      and per-depth online Platt acceptance calibration.
//!   3. **Mathematically 100% lossless verification**: exact bit-identical greedy
//!      ([`verify_tree_greedy_lossless`]) and exact multi-child without-replacement
//!      Leviathan/SpecInfer probabilistic sampling ([`verify_tree_probabilistic_lossless`]).
//!   4. **In-memory KV prefix snapshot caching** via `fv51_snapshot_save` /
//!      `fv51_snapshot_restore` (slot 0 system/tool prefix + slot 1 turn checkpoint).
//! - [`NeutrinoBundle`]: Implements [`crate::server::InferenceBackend`] with live
//!   [`crate::telemetry::TelemetryStore`] metrics, plus CLI entrypoints [`run_generate`],
//!   [`run_bench`], and [`run_chat`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use minijinja::{Environment, Error as MiniJinjaError, ErrorKind, Value as JinjaValue, context};
use serde_json::{Value as JsonValue, json};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::prompt_lookup::{
    MAX_PROMPT_LOOKUP_DRAFT, PromptLookupConfig, propose_prompt_lookup,
    propose_prompt_lookup_with_config,
};
use crate::sampling::{Rng64, SamplingParams};
use crate::server::{GenChunk, GenRequest, InferenceBackend};
use crate::sysmon;
use crate::telemetry::{EngineConfigInfo, TelemetryStore};

// =============================================================================
// Public Constants & Attribution (Fermion Community License v1.1 Section 6)
// =============================================================================

/// Required attribution string under Fermion Community License v1.1 Section 6.
pub const NEUTRINO_ATTRIBUTION: &str = "Powered by Neutrino, Fermion Research";

/// Default model identifier reported by `/v1/models` and telemetry.
pub const NEUTRINO_MODEL_ID: &str = "FermionResearch/Neutrino-2";

/// Fixed vocabulary size of the Neutrino-2 native Metal runtime.
pub const NEUTRINO_VOCAB_SIZE: usize = 200_058;

/// Default maximum context length.
pub const NEUTRINO_DEFAULT_MAX_SEQ: usize = 32_768;

/// Default KV cache quantization mode (`k4v2` = balanced Fermion-KV).
pub const NEUTRINO_DEFAULT_KV_MODE: &str = "k4v2";

/// Default prefill chunk size (matches Fermion M5 A/B tuning: single-chunk up to 512 tokens).
pub const NEUTRINO_DEFAULT_PREFILL_CHUNK: usize = 512;

/// Binary magic header for Apple Silicon Neutrino-2 target weights.
pub const NEUTRINO_MODEL_MAGIC: &[u8; 8] = b"FV51MAC1";

/// Binary magic headers for Apple Silicon Neutrino-2 EAGLE-3 draft heads.
pub const NEUTRINO_DRAFT_MAGIC_V1: &[u8; 8] = b"FEAG3M01";
pub const NEUTRINO_DRAFT_MAGIC_V2: &[u8; 8] = b"FEAG3M02";

/// Neutrino-2 special token IDs.
pub const TOK_MESSAGE_USER: u32 = 200_000;
pub const TOK_MESSAGE_MODEL: u32 = 200_001;
pub const TOK_MESSAGE_SYSTEM: u32 = 200_002;
pub const TOK_MESSAGE_TOOL: u32 = 200_003;
pub const TOK_CONTENT_TEXT: u32 = 200_004;
pub const TOK_CONTENT_IMAGE: u32 = 200_005;
pub const TOK_MODEL_END_SAMPLING: u32 = 200_006;
pub const TOK_CONTENT_THINKING: u32 = 200_008;
pub const TOK_END_MESSAGE: u32 = 200_010;
pub const TOK_UNUSED_EOS_200011: u32 = 200_011;
pub const TOK_CONTENT_XML: u32 = 200_024;
pub const TOK_CONTENT_INVOKE_TOOL_JSON: u32 = 200_049;

/// Default Neutrino-2 EOS/stop token IDs (`<|content_model_end_sampling|>`, `<|unused_200011|>`).
pub const NEUTRINO_EOS_IDS: [u32; 2] = [TOK_MODEL_END_SAMPLING, TOK_UNUSED_EOS_200011];

const DEFAULT_IDENTITY_LINE: &str = "You are Neutrino-2, a model by Fermion Research.";
const MODEL_FILENAME: &str = "neutrino-2-mac.weights";
const DRAFT_FILENAMES: [&str; 2] = [
    "neutrino-2-draft-mac-v4.weights",
    "neutrino-2-draft-mac.weights",
];
const DYLIB_FILENAME: &str = "libfermion_n2.dylib";
const METALLIB_M4_FILENAME: &str = "fermion_n2.metallib";
const METALLIB_M32_FILENAME: &str = "fermion_n2_m32.metallib";
const SHORTLIST_WIDTH: usize = 128;

// =============================================================================
// Weight Detection & Generic Runtime Asset Discovery (Zero Hardcoded User Paths)
// =============================================================================

/// Returns `true` if `path` is a Neutrino-2 Apple Silicon target weights file.
///
/// If the file exists and has at least 8 bytes, verifies the exact `FV51MAC1` magic header
/// (preventing draft files like `FEAG3M01` or unrelated binaries from matching). If the path
/// does not exist yet or cannot be opened, falls back to checking the `.weights` extension
/// while excluding `-draft-` filenames.
pub fn is_neutrino_weights(path: &Path) -> bool {
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_ok() {
            return &magic == NEUTRINO_MODEL_MAGIC;
        }
    }
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("weights"));
    if !ext_ok {
        return false;
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    !name.contains("draft")
}

/// Resolve the Fermion models directory via `FERMION_MODELS_DIR`, `FERMION_HOME/models`,
/// or `$HOME/.fermion/models`.
pub fn fermion_models_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("FERMION_MODELS_DIR") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(v) = std::env::var("FERMION_HOME") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("models"));
        }
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".fermion").join("models"))
}

/// Return candidate shared HuggingFace Hub cache roots (`HF_HUB_CACHE` > `$HF_HOME/hub` >
/// `$HOME/.cache/huggingface/hub`).
fn neutrino_hf_hub_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !roots.contains(&p) {
            roots.push(p);
        }
    };
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        let t = v.trim();
        if !t.is_empty() {
            push_unique(PathBuf::from(t));
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        let t = v.trim();
        if !t.is_empty() {
            push_unique(PathBuf::from(t).join("hub"));
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        push_unique(PathBuf::from(h).join(".cache").join("huggingface").join("hub"));
    }
    roots
}

/// Collect snapshot directories for `models--<org>--<repo>/snapshots/*` across `roots`,
/// preferring `refs/main` when present.
fn neutrino_hf_snapshot_dirs_in_roots(roots: &[PathBuf], org: &str, repo: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in roots {
        let repo_dir = root.join(format!("models--{org}--{repo}"));
        let snapshots_dir = repo_dir.join("snapshots");
        if !snapshots_dir.is_dir() {
            continue;
        }
        if let Ok(rev) = fs::read_to_string(repo_dir.join("refs").join("main")) {
            let rev = rev.trim();
            if !rev.is_empty() {
                let main_snap = snapshots_dir.join(rev);
                if main_snap.is_dir() && !out.contains(&main_snap) {
                    out.push(main_snap);
                }
            }
        }
        if let Ok(rd) = fs::read_dir(&snapshots_dir) {
            let mut dirs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                if !out.contains(&d) {
                    out.push(d);
                }
            }
        }
    }
    out
}

fn find_neutrino_weights_in_hf_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    let snaps = neutrino_hf_snapshot_dirs_in_roots(roots, "FermionResearch", "Neutrino-2");
    for dir in &snaps {
        let preferred = dir.join(MODEL_FILENAME);
        if preferred.is_file() {
            return Some(preferred);
        }
    }
    for dir in &snaps {
        if let Ok(rd) = fs::read_dir(dir) {
            let mut cands: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && is_neutrino_weights(p))
                .collect();
            cands.sort();
            if let Some(found) = cands.into_iter().next() {
                return Some(found);
            }
        }
    }
    None
}

fn find_neutrino_draft_in_hf_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    let mut snaps =
        neutrino_hf_snapshot_dirs_in_roots(roots, "FermionResearch", "Neutrino-2-Draft");
    snaps.extend(neutrino_hf_snapshot_dirs_in_roots(
        roots,
        "FermionResearch",
        "Neutrino-2",
    ));
    for fname in DRAFT_FILENAMES {
        for dir in &snaps {
            let cand = dir.join(fname);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for dir in &snaps {
        if let Ok(rd) = fs::read_dir(dir) {
            let mut cands: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("weights"))
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().contains("draft"))
                })
                .collect();
            cands.sort();
            if let Some(found) = cands.into_iter().next() {
                return Some(found);
            }
        }
    }
    None
}

/// Discover the default `neutrino-2-mac.weights` path if present on disk.
///
/// Checks `NEUTRINO_WEIGHTS` first, then `<fermion_models_dir>/neutrino-2-mac.weights`,
/// then the shared HuggingFace Hub cache (`models--FermionResearch--Neutrino-2/snapshots/*`).
pub fn default_neutrino_weights_path() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("NEUTRINO_WEIGHTS") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = fermion_models_dir() {
        let candidate = dir.join(MODEL_FILENAME);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let hf_roots = neutrino_hf_hub_roots();
    find_neutrino_weights_in_hf_roots(&hf_roots)
}

/// Discover matching EAGLE-3 draft weights (`neutrino-2-draft-mac-v4.weights`, fallback
/// `neutrino-2-draft-mac.weights`) via `NEUTRINO_DRAFT_WEIGHTS`, model sibling dir,
/// Fermion models dir, or the shared HuggingFace Hub cache
/// (`models--FermionResearch--Neutrino-2-Draft/snapshots/*`).
pub fn discover_draft_weights(model_path: &Path) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("NEUTRINO_DRAFT_WEIGHTS") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs = Vec::new();
    if let Some(parent) = model_path.parent() {
        dirs.push(parent.to_path_buf());
    }
    if let Some(models_dir) = fermion_models_dir()
        && !dirs.contains(&models_dir)
    {
        dirs.push(models_dir);
    }
    for dir in dirs {
        for fname in DRAFT_FILENAMES {
            let p = dir.join(fname);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let hf_roots = neutrino_hf_hub_roots();
    find_neutrino_draft_in_hf_roots(&hf_roots)
}

/// Query macOS product major version (e.g. `15`, `26`) via `sysctl kern.osproductversion`,
/// falling back to `sw_vers -productVersion`.
fn detect_macos_major_version() -> Option<u32> {
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    if let Ok(name) = CString::new("kern.osproductversion") {
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr() as *mut c_void,
                &mut len,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len > 0 {
            let s = String::from_utf8_lossy(&buf[..len]);
            if let Some(major) = s
                .trim_matches('\0')
                .trim()
                .split('.')
                .next()
                .and_then(|p| p.parse::<u32>().ok())
            {
                return Some(major);
            }
        }
    }
    let out = Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().split('.').next()?.parse::<u32>().ok()
}

/// Returns `true` if the Metal 3.2 library (`fermion_n2_m32.metallib`) should be preferred.
fn prefer_metal32() -> bool {
    if let Ok(v) = std::env::var("FERMION_METAL32") {
        let low = v.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "1" | "true" | "yes") {
            return true;
        }
        if matches!(low.as_str(), "0" | "false" | "no") {
            return false;
        }
    }
    detect_macos_major_version().is_some_and(|major| major < 26)
}

/// Probe a virtualenv root (`<venv>/lib/python*/site-packages/fermion/_neutrino2`) for the
/// Fermion `_neutrino2` package directory.
fn probe_venv_for_fermion(venv_root: &Path) -> Option<PathBuf> {
    let lib_dir = venv_root.join("lib");
    let entries = fs::read_dir(&lib_dir).ok()?;
    let mut py_dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("python"))
        })
        .collect();
    py_dirs.sort();
    py_dirs.reverse(); // prefer newest Python version first
    for py_dir in py_dirs {
        let cand = py_dir
            .join("site-packages")
            .join("fermion")
            .join("_neutrino2");
        if cand.join("native").join(DYLIB_FILENAME).is_file() {
            return Some(cand);
        }
    }
    None
}

/// Normalize a candidate `FERMION_PACKAGE_DIR` (accepts either `.../fermion/_neutrino2`
/// or `.../fermion`).
fn normalize_package_dir(p: &Path) -> Option<PathBuf> {
    if p.join("native").join(DYLIB_FILENAME).is_file() {
        return Some(p.to_path_buf());
    }
    let nested = p.join("_neutrino2");
    if nested.join("native").join(DYLIB_FILENAME).is_file() {
        return Some(nested);
    }
    None
}

/// Dynamically discover the installed `fermion/_neutrino2` package directory using only
/// environment variables, `$PATH`, virtualenvs, and relative sibling directory searches.
fn discover_fermion_package_dir() -> Option<PathBuf> {
    // 1. Explicit env var
    if let Ok(v) = std::env::var("FERMION_PACKAGE_DIR") {
        let p = PathBuf::from(v.trim());
        if let Some(found) = normalize_package_dir(&p) {
            return Some(found);
        }
    }

    // 2. Active virtualenv
    if let Ok(venv) = std::env::var("VIRTUAL_ENV")
        && let Some(found) = probe_venv_for_fermion(Path::new(venv.trim()))
    {
        return Some(found);
    }

    // 3. Scan PATH for `fermion` executable and check its enclosing venv
    if let Some(path_var) = std::env::var_os("PATH") {
        for bin_dir in std::env::split_paths(&path_var) {
            let exe = bin_dir.join("fermion");
            if exe.is_file() {
                let resolved = fs::canonicalize(&exe).unwrap_or(exe);
                if let Some(venv_root) = resolved.parent().and_then(|p| p.parent())
                    && let Some(found) = probe_venv_for_fermion(venv_root)
                {
                    return Some(found);
                }
            }
        }
    }

    // 4. Relative search around CWD, CWD parent, and executable ancestors (e.g. sibling `neutrino-2/.venv`)
    let mut base_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        base_dirs.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            base_dirs.push(parent.to_path_buf());
            if let Some(gp) = parent.parent() {
                base_dirs.push(gp.to_path_buf());
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(dir) = cur {
                let pb = dir.to_path_buf();
                if !base_dirs.contains(&pb) {
                    base_dirs.push(pb);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }

    for base in &base_dirs {
        for rel in [".venv", "venv", "neutrino-2/.venv", "neutrino-2/venv"] {
            let cand = base.join(rel);
            if cand.is_dir()
                && let Some(found) = probe_venv_for_fermion(&cand)
            {
                return Some(found);
            }
        }
        // Scan immediate sibling directories for a `.venv` containing fermion
        if let Ok(entries) = fs::read_dir(base) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let venv = p.join(".venv");
                    if venv.is_dir()
                        && let Some(found) = probe_venv_for_fermion(&venv)
                    {
                        return Some(found);
                    }
                }
            }
        }
    }

    // 5. Standard user tool installs under $HOME (uv tools, pipx, ~/.fermion)
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        for rel in [
            ".local/share/uv/tools/fermion-research",
            ".local/pipx/venvs/fermion-research",
            ".fermion/venv",
            ".fermion/.venv",
        ] {
            let cand = home.join(rel);
            if cand.is_dir()
                && let Some(found) = probe_venv_for_fermion(&cand)
            {
                return Some(found);
            }
        }
    }

    // 6. Last resort: ask `python3` in PATH if `fermion._neutrino2` is importable
    if let Ok(out) = Command::new("python3")
        .args([
            "-c",
            "import fermion._neutrino2 as m, pathlib; print(pathlib.Path(m.__file__).parent)",
        ])
        .output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout);
        let p = PathBuf::from(s.trim());
        if let Some(found) = normalize_package_dir(&p) {
            return Some(found);
        }
    }

    None
}

/// Resolved runtime asset paths for Neutrino-2.
#[derive(Debug, Clone)]
pub struct ResolvedNeutrinoAssets {
    pub model_path: PathBuf,
    pub draft_path: Option<PathBuf>,
    pub dylib_path: PathBuf,
    pub metallib_path: PathBuf,
    pub tokenizer_dir: PathBuf,
}

/// Resolve all required Neutrino-2 assets from `cfg`, env vars, and runtime discovery.
pub fn resolve_assets(cfg: &NeutrinoConfig) -> Result<ResolvedNeutrinoAssets> {
    let model_path = cfg.model_path.clone();
    if !model_path.is_file() {
        bail!(
            "Neutrino-2 weights not found at '{}'. Set NEUTRINO_WEIGHTS or pass path explicitly.",
            model_path.display()
        );
    }

    let pkg_dir = discover_fermion_package_dir();
    let hf_snaps = neutrino_hf_snapshot_dirs_in_roots(
        &neutrino_hf_hub_roots(),
        "FermionResearch",
        "Neutrino-2",
    );

    let find_metallib_in_dir = |dir: &Path| -> Option<PathBuf> {
        let m4 = dir.join(METALLIB_M4_FILENAME);
        let m32 = dir.join(METALLIB_M32_FILENAME);
        if prefer_metal32() && m32.is_file() {
            Some(m32)
        } else if m4.is_file() {
            Some(m4)
        } else if m32.is_file() {
            Some(m32)
        } else {
            None
        }
    };

    // 1. libfermion_n2.dylib
    let dylib_path = cfg
        .dylib_path
        .clone()
        .or_else(|| {
            std::env::var("NEUTRINO_DYLIB")
                .ok()
                .map(|s| PathBuf::from(s.trim()))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            pkg_dir
                .as_ref()
                .map(|d| d.join("native").join(DYLIB_FILENAME))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            let parent = model_path.parent()?;
            let native = parent.join("native").join(DYLIB_FILENAME);
            if native.is_file() {
                return Some(native);
            }
            let direct = parent.join(DYLIB_FILENAME);
            direct.is_file().then_some(direct)
        })
        .or_else(|| {
            for snap in &hf_snaps {
                let native = snap.join("native").join(DYLIB_FILENAME);
                if native.is_file() {
                    return Some(native);
                }
                let direct = snap.join(DYLIB_FILENAME);
                if direct.is_file() {
                    return Some(direct);
                }
            }
            None
        })
        .ok_or_else(|| {
            anyhow!(
                "Could not locate '{DYLIB_FILENAME}'. Install `fermion-research` or set NEUTRINO_DYLIB / FERMION_PACKAGE_DIR."
            )
        })?;

    // 2. fermion_n2.metallib or fermion_n2_m32.metallib
    let metallib_path = cfg
        .metallib_path
        .clone()
        .or_else(|| {
            std::env::var("NEUTRINO_METALLIB")
                .ok()
                .map(|s| PathBuf::from(s.trim()))
                .filter(|p| p.is_file())
        })
        .or_else(|| find_metallib_in_dir(dylib_path.parent()?))
        .or_else(|| {
            let parent = model_path.parent()?;
            find_metallib_in_dir(&parent.join("native")).or_else(|| find_metallib_in_dir(parent))
        })
        .or_else(|| {
            for snap in &hf_snaps {
                if let Some(m) =
                    find_metallib_in_dir(&snap.join("native")).or_else(|| find_metallib_in_dir(snap))
                {
                    return Some(m);
                }
            }
            None
        })
        .ok_or_else(|| {
            anyhow!(
                "Could not locate '{METALLIB_M4_FILENAME}' or '{METALLIB_M32_FILENAME}'. Set NEUTRINO_METALLIB / FERMION_PACKAGE_DIR."
            )
        })?;

    // 3. tokenizer directory
    let tokenizer_dir = cfg
        .tokenizer_dir
        .clone()
        .or_else(|| {
            std::env::var("NEUTRINO_TOKENIZER_DIR")
                .ok()
                .map(|s| PathBuf::from(s.trim()))
                .filter(|p| p.join("tokenizer.json").is_file())
        })
        .or_else(|| {
            pkg_dir
                .as_ref()
                .map(|d| d.join("tokenizer"))
                .filter(|p| p.join("tokenizer.json").is_file())
        })
        .or_else(|| {
            let parent = model_path.parent()?;
            let sub = parent.join("tokenizer");
            if sub.join("tokenizer.json").is_file() {
                Some(sub)
            } else if parent.join("tokenizer.json").is_file() {
                Some(parent.to_path_buf())
            } else {
                None
            }
        })
        .or_else(|| {
            for snap in &hf_snaps {
                let sub = snap.join("tokenizer");
                if sub.join("tokenizer.json").is_file() {
                    return Some(sub);
                }
                if snap.join("tokenizer.json").is_file() {
                    return Some(snap.clone());
                }
            }
            None
        })
        .ok_or_else(|| {
            anyhow!(
                "Could not locate Neutrino-2 tokenizer.json. Set NEUTRINO_TOKENIZER_DIR / FERMION_PACKAGE_DIR."
            )
        })?;

    // 4. Optional draft weights
    let draft_path = if cfg.spec_enabled {
        cfg.draft_path
            .clone()
            .filter(|p| p.is_file())
            .or_else(|| discover_draft_weights(&model_path))
    } else {
        None
    };

    Ok(ResolvedNeutrinoAssets {
        model_path,
        draft_path,
        dylib_path,
        metallib_path,
        tokenizer_dir,
    })
}

/// Normalize public or internal KV cache mode aliases (`auto`/`balanced` -> `k4v2`,
/// `compact` -> `k3v2`, `k2qjl`, `fp16`).
pub fn resolve_kv_mode(mode: &str, max_seq: usize) -> Result<&'static str> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => {
            if max_seq >= 98_304 {
                Ok("k3v2")
            } else {
                Ok("k4v2")
            }
        }
        "balanced" | "k4v2" | "4bit" => Ok("k4v2"),
        "compact" | "k3v2" => Ok("k3v2"),
        "k2qjl" | "ultra" | "ultra-compact" => Ok("k2qjl"),
        "k4v3" => Ok("k4v3"),
        "fp16" | "f16" => Ok("fp16"),
        other => bail!(
            "Unsupported Neutrino-2 kv_mode '{other}' (expected: auto, k4v2, k3v2, k2qjl, fp16)"
        ),
    }
}

// =============================================================================
// 1. Dynamic FFI Bridge (`Fv51Lib` via `libc::dlopen` / `libc::dlsym`)
// =============================================================================

type FnFv51CreateEx = unsafe extern "C" fn(
    model_path: *const c_char,
    metallib_path: *const c_char,
    max_seq: u32,
    kv_mode: *const c_char,
    kv_blk_skip: c_int,
) -> *mut c_void;
type FnFv51Destroy = unsafe extern "C" fn(ctx: *mut c_void);
type FnFv51ResetCache = unsafe extern "C" fn(ctx: *mut c_void);
type FnFv51GetPos = unsafe extern "C" fn(ctx: *mut c_void) -> u32;
type FnFv51KvBytes = unsafe extern "C" fn(ctx: *mut c_void) -> u64;
type FnFv51GetKvMode = unsafe extern "C" fn(ctx: *mut c_void) -> *const c_char;
type FnFv51GetKvBlkSkip = unsafe extern "C" fn(ctx: *mut c_void) -> c_int;
type FnFv51SetKvBlkSkip = unsafe extern "C" fn(ctx: *mut c_void, enabled: c_int);
type FnFv51PhysFootprint = unsafe extern "C" fn() -> u64;
type FnFv51ResidentBytes = unsafe extern "C" fn(ctx: *mut c_void) -> u64;
type FnFv51LoadTimeS = unsafe extern "C" fn(ctx: *mut c_void) -> f64;
type FnFv51StepToken =
    unsafe extern "C" fn(ctx: *mut c_void, token_id: u32, logits_out: *mut f32) -> c_int;
type FnFv51PrefillTokens = unsafe extern "C" fn(
    ctx: *mut c_void,
    tokens: *const u32,
    n: u32,
    logits_out: *mut f32,
) -> c_int;
type FnFv51LastDouble = unsafe extern "C" fn(ctx: *mut c_void) -> f64;
type FnFv51LastVerifyMargins = unsafe extern "C" fn(ctx: *mut c_void, out: *mut f32, m: u32);
type FnFv51LoadSpec = unsafe extern "C" fn(ctx: *mut c_void, spec_path: *const c_char) -> c_int;
type FnFv51SetSpecEnabled = unsafe extern "C" fn(ctx: *mut c_void, enabled: c_int);
type FnFv51CtxInt = unsafe extern "C" fn(ctx: *mut c_void) -> c_int;
type FnFv51VerifyTree = unsafe extern "C" fn(
    ctx: *mut c_void,
    token_ids: *const u32,
    parent_idx: *const i32,
    m: u32,
    argmax_out: *mut u32,
    logits_out: *mut f32,
) -> c_int;
type FnFv51CommitTreePath =
    unsafe extern "C" fn(ctx: *mut c_void, path_indices: *const u32, plen: u32) -> c_int;

/// Exact 29-argument ABI for both `fv51_eagle3_draft_tree` (M<=8) and
/// `fv51_eagle3_draft_tree16` (M<=16).
type FnFv51Eagle3DraftTree = unsafe extern "C" fn(
    ctx: *mut c_void,
    anchor_token: u32,
    max_depth: u32,
    k_cap: u32,
    allow_branch: c_int,
    temperature: f32,
    top_p: f32,
    need_shortlist: c_int,
    t_ver_ms: *const f32,
    cal_a: *const f32,
    cal_b: *const f32,
    step1_cost_ms: f32,
    step2_cost_ms: f32,
    min_steady_gain: f32,
    min_steady_k1: f32,
    urand_root: *const f32,
    urand_branch: *const f32,
    out_m: *mut u32,
    out_steps: *mut u32,
    out_s0_conf: *mut f32,
    out_exp_tps: *mut f32,
    out_toks: *mut u32,
    out_parents: *mut i32,
    out_depths: *mut u32,
    out_top1_child: *mut i32,
    out_raw_confs: *mut f32,
    out_sl_slots: *mut i32,
    out_sl_ids: *mut u32,
    out_sl_probs: *mut f32,
) -> c_int;

type FnFv51SnapshotSave =
    unsafe extern "C" fn(ctx: *mut c_void, slot: u32, full_global: c_int) -> c_int;
type FnFv51SnapshotRestore = unsafe extern "C" fn(ctx: *mut c_void, slot: u32) -> c_int;
type FnFv51SnapshotClear = unsafe extern "C" fn(ctx: *mut c_void, slot: c_int);
type FnFv51SnapshotPos = unsafe extern "C" fn(ctx: *mut c_void, slot: u32) -> u32;
type FnFv51SnapshotBytes = unsafe extern "C" fn(ctx: *mut c_void, slot: u32) -> u64;
type FnFv51LastError = unsafe extern "C" fn(ctx: *mut c_void) -> *const c_char;
type FnFv51GpuMem =
    unsafe extern "C" fn(ctx: *mut c_void, alloc_bytes: *mut u64, budget_bytes: *mut u64);
type FnFv51TryRecover = unsafe extern "C" fn(ctx: *mut c_void, timeout_s: f64) -> c_int;

/// Dynamically loaded `libfermion_n2.dylib` handle and bound `fv51_*` function table.
///
/// Wrapped in `Arc<Fv51Lib>` by [`NeutrinoEngine`] so `fv51_destroy` is always invoked
/// before `dlclose` runs when the final `Arc` reference drops.
pub struct Fv51Lib {
    handle: *mut c_void,
    pub fv51_create_ex: FnFv51CreateEx,
    pub fv51_destroy: FnFv51Destroy,
    pub fv51_reset_cache: FnFv51ResetCache,
    pub fv51_get_pos: FnFv51GetPos,
    pub fv51_kv_bytes: FnFv51KvBytes,
    pub fv51_get_kv_mode: FnFv51GetKvMode,
    pub fv51_get_kv_blk_skip: FnFv51GetKvBlkSkip,
    pub fv51_set_kv_blk_skip: FnFv51SetKvBlkSkip,
    pub fv51_phys_footprint: FnFv51PhysFootprint,
    pub fv51_resident_bytes: FnFv51ResidentBytes,
    pub fv51_load_time_s: FnFv51LoadTimeS,
    pub fv51_step_token: FnFv51StepToken,
    pub fv51_prefill_tokens: FnFv51PrefillTokens,
    pub fv51_last_gpu_ms: FnFv51LastDouble,
    pub fv51_last_margin: Option<FnFv51LastDouble>,
    pub fv51_last_verify_margins: Option<FnFv51LastVerifyMargins>,
    pub fv51_last_draft_ms: FnFv51LastDouble,
    pub fv51_last_verify_ms: FnFv51LastDouble,
    pub fv51_last_verify_avg_unique_experts: Option<FnFv51LastDouble>,
    pub fv51_load_spec: FnFv51LoadSpec,
    pub fv51_set_spec_enabled: FnFv51SetSpecEnabled,
    pub fv51_has_spec: FnFv51CtxInt,
    pub fv51_spec_kind: Option<FnFv51CtxInt>,
    pub fv51_has_mpp: Option<FnFv51CtxInt>,
    pub fv51_eagle3_draft_tree: Option<FnFv51Eagle3DraftTree>,
    pub fv51_eagle3_draft_tree16: Option<FnFv51Eagle3DraftTree>,
    pub fv51_verify_tree: FnFv51VerifyTree,
    pub fv51_commit_tree_path: FnFv51CommitTreePath,
    pub fv51_snapshot_save: Option<FnFv51SnapshotSave>,
    pub fv51_snapshot_restore: Option<FnFv51SnapshotRestore>,
    pub fv51_snapshot_clear: Option<FnFv51SnapshotClear>,
    pub fv51_snapshot_pos: Option<FnFv51SnapshotPos>,
    pub fv51_snapshot_bytes: Option<FnFv51SnapshotBytes>,
    pub fv51_is_poisoned: Option<FnFv51CtxInt>,
    pub fv51_last_error: Option<FnFv51LastError>,
    pub fv51_gpu_mem: Option<FnFv51GpuMem>,
    pub fv51_try_recover: Option<FnFv51TryRecover>,
}

// SAFETY: `Fv51Lib` holds immutable function pointers into a dlopen'd shared library.
// Mutating operations on a native context are serialized by `&mut NeutrinoEngine` / `Mutex`.
unsafe impl Send for Fv51Lib {}
unsafe impl Sync for Fv51Lib {}

impl Drop for Fv51Lib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

fn dlerror_string() -> String {
    unsafe {
        let err = libc::dlerror();
        if err.is_null() {
            "unknown dlerror".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        }
    }
}

unsafe fn load_sym_opt<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let sym = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }
}

unsafe fn load_sym_req<T>(handle: *mut c_void, name: &str) -> Result<T> {
    unsafe { load_sym_opt(handle, name) }
        .ok_or_else(|| anyhow!("Missing required symbol '{name}' in libfermion_n2.dylib"))
}

impl Fv51Lib {
    /// Dynamically load `libfermion_n2.dylib` from `dylib_path` and bind all `fv51_*` symbols.
    pub fn load(dylib_path: &Path) -> Result<Arc<Self>> {
        let cpath = CString::new(dylib_path.to_string_lossy().as_bytes())
            .with_context(|| format!("Invalid dylib path '{}'", dylib_path.display()))?;
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            bail!(
                "Failed to dlopen '{}': {}",
                dylib_path.display(),
                dlerror_string()
            );
        }

        let res = unsafe {
            Ok(Arc::new(Self {
                handle,
                fv51_create_ex: load_sym_req(handle, "fv51_create_ex")?,
                fv51_destroy: load_sym_req(handle, "fv51_destroy")?,
                fv51_reset_cache: load_sym_req(handle, "fv51_reset_cache")?,
                fv51_get_pos: load_sym_req(handle, "fv51_get_pos")?,
                fv51_kv_bytes: load_sym_req(handle, "fv51_kv_bytes")?,
                fv51_get_kv_mode: load_sym_req(handle, "fv51_get_kv_mode")?,
                fv51_get_kv_blk_skip: load_sym_req(handle, "fv51_get_kv_blk_skip")?,
                fv51_set_kv_blk_skip: load_sym_req(handle, "fv51_set_kv_blk_skip")?,
                fv51_phys_footprint: load_sym_req(handle, "fv51_phys_footprint")?,
                fv51_resident_bytes: load_sym_req(handle, "fv51_resident_bytes")?,
                fv51_load_time_s: load_sym_req(handle, "fv51_load_time_s")?,
                fv51_step_token: load_sym_req(handle, "fv51_step_token")?,
                fv51_prefill_tokens: load_sym_req(handle, "fv51_prefill_tokens")?,
                fv51_last_gpu_ms: load_sym_req(handle, "fv51_last_gpu_ms")?,
                fv51_last_margin: load_sym_opt(handle, "fv51_last_margin"),
                fv51_last_verify_margins: load_sym_opt(handle, "fv51_last_verify_margins"),
                fv51_last_draft_ms: load_sym_req(handle, "fv51_last_draft_ms")?,
                fv51_last_verify_ms: load_sym_req(handle, "fv51_last_verify_ms")?,
                fv51_last_verify_avg_unique_experts: load_sym_opt(
                    handle,
                    "fv51_last_verify_avg_unique_experts",
                ),
                fv51_load_spec: load_sym_req(handle, "fv51_load_spec")?,
                fv51_set_spec_enabled: load_sym_req(handle, "fv51_set_spec_enabled")?,
                fv51_has_spec: load_sym_req(handle, "fv51_has_spec")?,
                fv51_spec_kind: load_sym_opt(handle, "fv51_spec_kind"),
                fv51_has_mpp: load_sym_opt(handle, "fv51_has_mpp"),
                fv51_eagle3_draft_tree: load_sym_opt(handle, "fv51_eagle3_draft_tree"),
                fv51_eagle3_draft_tree16: load_sym_opt(handle, "fv51_eagle3_draft_tree16"),
                fv51_verify_tree: load_sym_req(handle, "fv51_verify_tree")?,
                fv51_commit_tree_path: load_sym_req(handle, "fv51_commit_tree_path")?,
                fv51_snapshot_save: load_sym_opt(handle, "fv51_snapshot_save"),
                fv51_snapshot_restore: load_sym_opt(handle, "fv51_snapshot_restore"),
                fv51_snapshot_clear: load_sym_opt(handle, "fv51_snapshot_clear"),
                fv51_snapshot_pos: load_sym_opt(handle, "fv51_snapshot_pos"),
                fv51_snapshot_bytes: load_sym_opt(handle, "fv51_snapshot_bytes"),
                fv51_is_poisoned: load_sym_opt(handle, "fv51_is_poisoned"),
                fv51_last_error: load_sym_opt(handle, "fv51_last_error"),
                fv51_gpu_mem: load_sym_opt(handle, "fv51_gpu_mem"),
                fv51_try_recover: load_sym_opt(handle, "fv51_try_recover"),
            }))
        };
        if res.is_err() {
            unsafe {
                libc::dlclose(handle);
            }
        }
        res
    }
}

// =============================================================================
// 2. Tokenizer, Chat Template & Streaming Decoder (`NeutrinoTokenizer`)
// =============================================================================

/// HuggingFace BPE tokenizer + Neutrino-2 chat/tool template renderer.
pub struct NeutrinoTokenizer {
    tokenizer: Tokenizer,
    chat_template: Option<String>,
    eos_ids: Vec<u32>,
}

impl NeutrinoTokenizer {
    /// Load `tokenizer.json`, `chat_template.jinja`, and `config.json` from `tok_dir`.
    pub fn from_dir(tok_dir: &Path) -> Result<Self> {
        let tok_path = tok_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("Failed to load '{}': {e}", tok_path.display()))?;

        let jinja_path = tok_dir.join("chat_template.jinja");
        let chat_template = fs::read_to_string(&jinja_path).ok();

        let mut eos_ids = NEUTRINO_EOS_IDS.to_vec();
        let cfg_path = tok_dir.join("config.json");
        if cfg_path.is_file()
            && let Ok(raw) = fs::read_to_string(&cfg_path)
            && let Ok(val) = serde_json::from_str::<JsonValue>(&raw)
        {
            if let Some(id) = val.get("eos_token_id").and_then(|v| v.as_u64()) {
                let id_u32 = id as u32;
                if !eos_ids.contains(&id_u32) {
                    eos_ids.push(id_u32);
                }
            } else if let Some(arr) = val.get("eos_token_id").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(id) = item.as_u64() {
                        let id_u32 = id as u32;
                        if !eos_ids.contains(&id_u32) {
                            eos_ids.push(id_u32);
                        }
                    }
                }
            }
        }

        Ok(Self {
            tokenizer,
            chat_template,
            eos_ids,
        })
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| anyhow!("Neutrino-2 encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|e| anyhow!("Neutrino-2 decode failed: {e}"))
    }

    /// Render chat messages `(role, content)` with optional OpenAI `tools` and `enable_thinking`.
    pub fn render_chat_pairs(
        &self,
        messages: &[(String, String)],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
    ) -> Result<String> {
        let json_msgs: Vec<JsonValue> = messages
            .iter()
            .map(|(role, content)| json!({ "role": role, "content": content }))
            .collect();
        self.render_chat(&json_msgs, tools, enable_thinking)
    }

    /// Render OpenAI-format JSON messages + optional `tools` using `chat_template.jinja`
    /// (via `minijinja` when compatible) with an exact byte-for-byte native Neutrino-2
    /// template renderer matching Fermion's `chat_template.jinja` (which uses Jinja2
    /// `namespace(...)` attribute mutation unsupported by `minijinja`).
    pub fn render_chat(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
    ) -> Result<String> {
        self.render_chat_with_effort(messages, tools, enable_thinking, None)
    }

    /// Render OpenAI-format JSON messages + optional `tools`, `enable_thinking`, and
    /// per-request `reasoning_effort` (`none|low|medium|high|xhigh`).
    pub fn render_chat_with_effort(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String> {
        let norm_msgs = normalize_messages_for_neutrino(messages);
        let non_empty_tools = tools.filter(|t| !t.is_empty());

        // Attempt minijinja if a custom template without Jinja2 `namespace(` mutation is loaded.
        if let Some(ref tmpl_src) = self.chat_template
            && !tmpl_src.contains("namespace(")
            && let Ok(rendered) = render_minijinja_template(
                tmpl_src,
                &norm_msgs,
                non_empty_tools,
                enable_thinking,
                reasoning_effort,
            )
        {
            return Ok(rendered);
        }

        render_neutrino_template_native_with_effort(
            &norm_msgs,
            non_empty_tools,
            enable_thinking,
            reasoning_effort,
            true,
        )
    }

    /// Render and encode messages + tools into `(prompt_ids, sys_prefix_len)` where
    /// `sys_prefix_len` marks the reusable static tool-declaration + system prefix boundary
    /// for KV snapshot slot 0 caching.
    pub fn encode_chat_with_prefix(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
    ) -> Result<(Vec<u32>, usize)> {
        self.encode_chat_with_prefix_and_effort(messages, tools, enable_thinking, None)
    }

    /// Variant of [`Self::encode_chat_with_prefix`] accepting per-request `reasoning_effort`.
    pub fn encode_chat_with_prefix_and_effort(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<(Vec<u32>, usize)> {
        let norm_msgs = normalize_messages_for_neutrino(messages);
        let non_empty_tools = tools.filter(|t| !t.is_empty());
        let rendered = self.render_chat_with_effort(
            &norm_msgs,
            non_empty_tools,
            enable_thinking,
            reasoning_effort,
        )?;
        let mut ids = self.encode(&rendered, false)?;

        // Match Fermion `runtime.py`: when tools are declared and thinking is off, drop the
        // trailing `<|content_text|>` (200004) after `<|message_model|>` (200001) so the model
        // can choose either a tool invocation or a text answer.
        if non_empty_tools.is_some()
            && ids.len() >= 2
            && ids[ids.len() - 1] == TOK_CONTENT_TEXT
            && ids[ids.len() - 2] == TOK_MESSAGE_MODEL
        {
            ids.pop();
        }

        let mut sys_prefix_len = 0usize;
        if let Some(ts) = non_empty_tools {
            let tool_block = render_tool_declare_block(ts);
            if let Ok(t_ids) = self.encode(&tool_block, false)
                && !t_ids.is_empty()
                && t_ids.len() < ids.len()
                && ids.starts_with(&t_ids)
            {
                sys_prefix_len = t_ids.len();
            }
        }

        // Extend static prefix to include invariant system prompt (stopping before dynamic markers)
        let has_sys = norm_msgs
            .first()
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            .is_some_and(|r| r == "system" || r == "developer");
        if has_sys
            && let Some(sc) = norm_msgs[0].get("content").and_then(|c| c.as_str())
            && sc.len() >= 64
        {
            let dyn_markers = [
                "\nHost:",
                "\nCurrent working directory:",
                "\nConversation started:",
                "\nSession ID:",
                "\n# Memory",
            ];
            let mut cut_pos = sc.len();
            for mk in dyn_markers {
                if let Some(idx) = sc.find(mk)
                    && idx < cut_pos
                {
                    cut_pos = idx;
                }
            }
            let static_sys = &sc[..cut_pos];
            if !static_sys.is_empty() {
                let cand_msgs = vec![
                    json!({ "role": "system", "content": static_sys }),
                    json!({ "role": "user", "content": "\0" }),
                ];
                if let Ok(cand_rendered) = render_neutrino_template_native_with_effort(
                    &cand_msgs,
                    non_empty_tools,
                    enable_thinking,
                    reasoning_effort,
                    false,
                ) && let Ok(cand_ids) = self.encode(&cand_rendered, false)
                {
                    let lim = cand_ids.len().min(ids.len().saturating_sub(1));
                    let mut lcp = 0usize;
                    while lcp < lim && ids[lcp] == cand_ids[lcp] {
                        lcp += 1;
                    }
                    if lcp > sys_prefix_len {
                        sys_prefix_len = lcp;
                    }
                }
            }
        }

        Ok((ids, sys_prefix_len))
    }
}

/// Map per-request `reasoning_effort` (`none|low|medium|high|xhigh`) and `enable_thinking`
/// onto Neutrino-2's numeric thinking effort in `[0.0, 1.0]`:
/// `none -> 0.0`, `low -> 0.2`, `medium -> 0.45`, `high -> 0.75`, `xhigh -> 1.0`.
pub fn neutrino_reasoning_effort_value(
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
) -> f32 {
    if let Some(raw) = reasoning_effort {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => return 0.0,
            "low" | "minimal" => return 0.2,
            "medium" | "med" => return 0.45,
            "high" => return 0.75,
            "xhigh" | "max" | "extra_high" => return 1.0,
            other => {
                if let Ok(v) = other.parse::<f32>()
                    && v.is_finite()
                {
                    return v.clamp(0.0, 1.0);
                }
            }
        }
    }
    if enable_thinking { 0.45 } else { 0.0 }
}

fn format_neutrino_effort_level(effort: f32) -> String {
    if effort <= 0.0 {
        "0".to_string()
    } else if (effort - 0.2).abs() < 1e-6 {
        "0.2".to_string()
    } else if (effort - 0.45).abs() < 1e-6 {
        "0.45".to_string()
    } else if (effort - 0.75).abs() < 1e-6 {
        "0.75".to_string()
    } else if (effort - 1.0).abs() < 1e-6 {
        "1.0".to_string()
    } else {
        format!("{effort:.2}")
    }
}

/// Strip `{% generation %}` / `{% endgeneration %}` tags and render via `minijinja`.
fn render_minijinja_template(
    tmpl_src: &str,
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Result<String> {
    let cleaned = strip_generation_tags(tmpl_src);
    let mut env = Environment::new();
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, MiniJinjaError> {
            Err(MiniJinjaError::new(ErrorKind::InvalidOperation, msg))
        },
    );
    env.add_filter(
        "tojson",
        |v: JinjaValue| -> std::result::Result<String, MiniJinjaError> {
            let jv = serde_json::to_value(&v)
                .map_err(|e| MiniJinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(to_compact_sorted_json(&jv))
        },
    );
    env.add_template("chat", &cleaned)
        .map_err(|e| anyhow!("minijinja compile error: {e}"))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| anyhow!("minijinja lookup error: {e}"))?;
    let eff = reasoning_effort
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if enable_thinking { "medium" } else { "none" });
    let eff_enabled = neutrino_reasoning_effort_value(reasoning_effort, enable_thinking) > 0.0;
    let msg_vals = JinjaValue::from_serialize(messages);
    let tools_val = match tools {
        Some(ts) => JinjaValue::from_serialize(ts),
        None => JinjaValue::from(()),
    };
    let out = tmpl
        .render(context! {
            messages => msg_vals,
            tools => tools_val,
            add_generation_prompt => true,
            enable_thinking => eff_enabled,
            reasoning_effort => eff,
        })
        .map_err(|e| anyhow!("minijinja render error: {e}"))?;
    Ok(out)
}

fn strip_generation_tags(src: &str) -> String {
    let mut out = src.to_string();
    for pat in [
        "{%- generation -%}",
        "{%- endgeneration -%}",
        "{% generation %}",
        "{% endgeneration %}",
    ] {
        out = out.replace(pat, "");
    }
    out
}

/// Serialize a `serde_json::Value` as compact JSON (`","`, `":"`) with recursively sorted
/// object keys — matching Python `json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
fn to_compact_sorted_json(v: &JsonValue) -> String {
    fn write_val(v: &JsonValue, out: &mut String) {
        match v {
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_val(item, out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Ok(ks) = serde_json::to_string(k) {
                        out.push_str(&ks);
                    }
                    out.push(':');
                    write_val(&map[*k], out);
                }
                out.push('}');
            }
            other => {
                if let Ok(s) = serde_json::to_string(other) {
                    out.push_str(&s);
                }
            }
        }
    }
    let mut out = String::new();
    write_val(v, &mut out);
    out
}

/// Serialize a `serde_json::Value` as compact JSON preserving inner key order (matching
/// `value | tojson(separators=(",", ":"))` in `chat_template.jinja`).
fn to_compact_json(v: &JsonValue) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".to_string())
}

fn normalize_messages_for_neutrino(messages: &[JsonValue]) -> Vec<JsonValue> {
    let mut norm = Vec::with_capacity(messages.len());
    let mut injected_sys_id = false;
    for m in messages {
        let mut d = m.clone();
        if let Some(obj) = d.as_object_mut() {
            let role = obj
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if role == "developer" {
                obj.insert("role".to_string(), JsonValue::String("system".to_string()));
            }
            let eff_role = if role == "developer" {
                "system"
            } else {
                role.as_str()
            };
            if eff_role == "system" && !injected_sys_id {
                if let Some(c) = obj.get("content").and_then(|v| v.as_str()) {
                    let cl = c.to_ascii_lowercase();
                    if !cl.contains("neutrino") && !cl.contains("fermion research") {
                        let trimmed = c.trim_start();
                        if !trimmed.is_empty()
                            && !trimmed.to_ascii_lowercase().starts_with("you are")
                        {
                            let new_c = format!("{DEFAULT_IDENTITY_LINE}\n\n{c}");
                            obj.insert("content".to_string(), JsonValue::String(new_c));
                        }
                    }
                }
                injected_sys_id = true;
            }
            if eff_role == "assistant"
                && let Some(JsonValue::Array(tcs)) = obj.get_mut("tool_calls")
            {
                for tc in tcs.iter_mut() {
                    if let Some(tc_obj) = tc.as_object_mut()
                        && let Some(JsonValue::Object(fn_obj)) = tc_obj.get_mut("function")
                    {
                        let parsed = match fn_obj.get("arguments") {
                            Some(JsonValue::Object(map)) => JsonValue::Object(map.clone()),
                            Some(JsonValue::String(s)) => {
                                let trimmed = s.trim();
                                if trimmed.is_empty() {
                                    json!({})
                                } else {
                                    match serde_json::from_str::<JsonValue>(trimmed) {
                                        Ok(JsonValue::Object(map)) => JsonValue::Object(map),
                                        Ok(other) => json!({ "value": other }),
                                        Err(_) => json!({ "raw": s }),
                                    }
                                }
                            }
                            Some(JsonValue::Null) | None => json!({}),
                            Some(other) => json!({ "value": other.clone() }),
                        };
                        fn_obj.insert("arguments".to_string(), parsed);
                    }
                }
            }
            if obj.get("content").is_none_or(|v| v.is_null()) {
                obj.insert("content".to_string(), JsonValue::String(String::new()));
            }
        }
        norm.push(d);
    }
    norm
}

fn render_tool_declare_block(tools: &[JsonValue]) -> String {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        let desc = fn_val
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let name = fn_val.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let params = fn_val.get("parameters").cloned().unwrap_or_else(|| json!({}));
        let ty = tool
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("function");
        specs.push(json!({
            "description": desc,
            "name": name,
            "parameters": params,
            "type": ty,
        }));
    }
    let arr = JsonValue::Array(specs);
    format!(
        "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
        to_compact_sorted_json(&arr)
    )
}

/// Exact native Rust implementation of Fermion's `tokenizer/chat_template.jinja`.
pub fn render_neutrino_template_native(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    enable_thinking: bool,
    add_generation_prompt: bool,
) -> Result<String> {
    render_neutrino_template_native_with_effort(
        messages,
        tools,
        enable_thinking,
        None,
        add_generation_prompt,
    )
}

/// Variant of [`render_neutrino_template_native`] accepting per-request `reasoning_effort`
/// (`none|low|medium|high|xhigh`).
pub fn render_neutrino_template_native_with_effort(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    add_generation_prompt: bool,
) -> Result<String> {
    let mut out = String::with_capacity(512);
    let effort_val = neutrino_reasoning_effort_value(reasoning_effort, enable_thinking);
    let suppress_thinking = effort_val <= 0.0;
    let effort_str = format_neutrino_effort_level(effort_val);
    let effort_block = format!(
        "<|message_system|><|content_text|>Thinking effort level: {effort_str}<|end_message|>"
    );

    if let Some(ts) = tools
        && !ts.is_empty()
    {
        out.push_str(&render_tool_declare_block(ts));
    }

    let has_sys = messages.iter().any(|m| {
        matches!(
            m.get("role").and_then(|r| r.as_str()),
            Some("system" | "developer")
        )
    });
    if !has_sys {
        out.push_str("<|message_system|><|content_text|>");
        out.push_str(DEFAULT_IDENTITY_LINE);
        out.push_str("<|end_message|>");
    }

    let mut effort_emitted = false;
    let mut sys_id_done = false;

    for (idx, msg) in messages.iter().enumerate() {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Message missing 'role' field"))?;
        let base_tok = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" | "developer" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            other => bail!("Unknown message role: {other}"),
        };

        if !effort_emitted && !matches!(role, "system" | "developer") {
            out.push_str(&effort_block);
            effort_emitted = true;
        }

        let mut header = String::from(base_tok);
        if role == "tool" {
            if let Some(name) = msg
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                header.push_str(name);
            } else if let Some(tc_id) = msg
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                'find_tc: for prev in messages[..idx].iter().rev() {
                    if prev.get("role").and_then(|r| r.as_str()) == Some("assistant")
                        && let Some(tcs) = prev.get("tool_calls").and_then(|v| v.as_array())
                    {
                        for tc in tcs {
                            if tc.get("id").and_then(|v| v.as_str()) == Some(tc_id)
                                && let Some(fname) = tc
                                    .get("function")
                                    .and_then(|f| f.get("name"))
                                    .and_then(|v| v.as_str())
                            {
                                header.push_str(fname);
                                break 'find_tc;
                            }
                        }
                    }
                }
            }
        } else if role == "assistant"
            && let Some(name) = msg
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        {
            header.push_str(name);
        }

        let has_reasoning = role == "assistant"
            && msg
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty());
        if has_reasoning
            && let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str())
        {
            out.push_str(&header);
            out.push_str("<|content_thinking|>");
            out.push_str(rc);
            out.push_str("<|end_message|>");
        }

        let has_tool_calls = role == "assistant"
            && msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty());

        match msg.get("content") {
            Some(JsonValue::String(s)) => {
                if !s.is_empty() || !(role == "assistant" && (has_tool_calls || has_reasoning)) {
                    if matches!(role, "system" | "developer") && !sys_id_done {
                        sys_id_done = true;
                        let c_trim = s.trim();
                        let c_low = c_trim.to_ascii_lowercase();
                        out.push_str(&header);
                        out.push_str("<|content_text|>");
                        if c_trim.is_empty() {
                            out.push_str(DEFAULT_IDENTITY_LINE);
                        } else if !c_low.contains("neutrino") {
                            out.push_str(DEFAULT_IDENTITY_LINE);
                            out.push_str("\n\n");
                            out.push_str(s);
                        } else {
                            out.push_str(s);
                        }
                        out.push_str("<|end_message|>");
                    } else {
                        out.push_str(&header);
                        out.push_str("<|content_text|>");
                        out.push_str(s);
                        out.push_str("<|end_message|>");
                    }
                }
            }
            Some(JsonValue::Array(parts)) if !parts.is_empty() => {
                if matches!(role, "system" | "developer") && !sys_id_done {
                    sys_id_done = true;
                    let mut joined = String::new();
                    for part in parts {
                        if let Some(s) = part.as_str() {
                            joined.push_str(s);
                        } else if let Some(s) = part.get("text").and_then(|v| v.as_str()) {
                            joined.push_str(s);
                        }
                    }
                    if !joined.trim().to_ascii_lowercase().contains("neutrino") {
                        out.push_str(&header);
                        out.push_str("<|content_text|>");
                        out.push_str(DEFAULT_IDENTITY_LINE);
                        out.push_str("<|end_message|>");
                    }
                }
                for part in parts {
                    if let Some(s) = part.as_str() {
                        out.push_str(&header);
                        out.push_str("<|content_text|>");
                        out.push_str(s);
                        out.push_str("<|end_message|>");
                    } else {
                        let ptype = part.get("type").and_then(|v| v.as_str());
                        match ptype {
                            None | Some("text" | "input_text") => {
                                let text_part =
                                    part.get("text").and_then(|v| v.as_str()).unwrap_or("");
                                out.push_str(&header);
                                out.push_str("<|content_text|>");
                                out.push_str(text_part);
                                out.push_str("<|end_message|>");
                            }
                            Some("image" | "input_image" | "image_url") => {
                                if !matches!(role, "user" | "tool") {
                                    bail!("Image content is only supported for user and tool messages");
                                }
                                out.push_str(&header);
                                out.push_str("<|content_image|><|unused_200054|><|end_message|>");
                            }
                            Some("audio" | "input_audio" | "audio_url") => {
                                bail!("Neutrino-2 does not accept audio input");
                            }
                            Some(other) => {
                                bail!("Unsupported content part type: {other}");
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if has_tool_calls && let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let fn_val = tc
                    .get("function")
                    .ok_or_else(|| anyhow!("tool_call missing 'function'"))?;
                let fname = fn_val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("tool call function name must be a string"))?;
                let args_map = match fn_val.get("arguments") {
                    Some(JsonValue::Object(m)) => m.clone(),
                    None | Some(JsonValue::Null) => serde_json::Map::new(),
                    Some(JsonValue::String(s)) => serde_json::from_str::<JsonValue>(s)
                        .ok()
                        .and_then(|v| v.as_object().cloned())
                        .unwrap_or_default(),
                    Some(_) => bail!("tool call arguments must be an object"),
                };
                out.push_str("<|message_model|>");
                out.push_str(fname);
                out.push_str("<|content_invoke_tool_json|>{\"name\":");
                out.push_str(&to_compact_sorted_json(&JsonValue::String(
                    fname.to_string(),
                )));
                out.push_str(",\"args\":{");
                let mut keys: Vec<&String> = args_map.keys().collect();
                keys.sort();
                for (ki, k) in keys.iter().enumerate() {
                    if ki > 0 {
                        out.push(',');
                    }
                    out.push_str(&to_compact_json(&JsonValue::String((*k).clone())));
                    out.push(':');
                    out.push_str(&to_compact_json(&args_map[*k]));
                }
                out.push_str("}}<|end_message|>");
            }
        }

        if role == "assistant" {
            out.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        out.push_str(&effort_block);
    }

    let last_is_assistant = messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("assistant");
    if add_generation_prompt && suppress_thinking && !last_is_assistant {
        out.push_str("<|message_model|><|content_text|>");
    }

    Ok(out)
}

/// Incremental UTF-8 safe token stream decoder for Neutrino-2.
///
/// Uses an O(1)-amortized sliding window to decode tokens without tearing multi-byte UTF-8
/// characters (`\u{FFFD}` buffering) and optionally translates Neutrino-2 special control tags
/// (`<|content_thinking|>`, `<|content_invoke_tool_json|>`, `<|end_message|>`,
/// `<|message_model|>`, `<|content_text|>`) into `<think>...</think>` and
/// `<tool_call>{"name":...,"arguments":...}</tool_call>` for seamless `server.rs` integration.
pub struct NeutrinoStreamDecoder {
    gen_ids: Vec<u32>,
    dec_anchor: usize,
    prev_win_text: String,
    translate_tags: bool,
    in_thinking: bool,
    in_tool_json: bool,
    tool_buf: String,
    pending_header: bool,
}

impl NeutrinoStreamDecoder {
    pub fn new(translate_tags: bool) -> Self {
        Self {
            gen_ids: Vec::with_capacity(256),
            dec_anchor: 0,
            prev_win_text: String::new(),
            translate_tags,
            in_thinking: false,
            in_tool_json: false,
            tool_buf: String::new(),
            pending_header: false,
        }
    }

    /// Push one generated token and return any newly-complete UTF-8 text delta.
    pub fn push_token(&mut self, tok: &NeutrinoTokenizer, id: u32) -> String {
        if !self.translate_tags {
            self.gen_ids.push(id);
            return self.decode_raw_delta(tok);
        }

        // Control tokens handled explicitly before BPE delta decoding
        match id {
            TOK_MESSAGE_MODEL => {
                // Model turn opener; may be followed by tool name before <|content_invoke_tool_json|>
                self.pending_header = true;
                return String::new();
            }
            TOK_CONTENT_THINKING => {
                self.pending_header = false;
                if !self.in_thinking {
                    self.in_thinking = true;
                    return "<think>".to_string();
                }
                return String::new();
            }
            TOK_CONTENT_TEXT => {
                self.pending_header = false;
                return String::new();
            }
            TOK_CONTENT_INVOKE_TOOL_JSON => {
                self.pending_header = false;
                self.in_tool_json = true;
                self.tool_buf.clear();
                return String::new();
            }
            TOK_END_MESSAGE => {
                self.pending_header = false;
                if self.in_thinking {
                    self.in_thinking = false;
                    return "</think>\n".to_string();
                }
                if self.in_tool_json {
                    self.in_tool_json = false;
                    let raw = std::mem::take(&mut self.tool_buf);
                    return format_neutrino_tool_call_as_openai_tag(&raw);
                }
                return String::new();
            }
            TOK_MODEL_END_SAMPLING | TOK_UNUSED_EOS_200011 => {
                return String::new();
            }
            _ => {}
        }

        // Skip function name tokens between `<|message_model|>` and `<|content_invoke_tool_json|>`
        if self.pending_header {
            // Buffer into tool_buf just in case, or wait until content token arrives.
            return String::new();
        }

        self.gen_ids.push(id);
        let delta = self.decode_raw_delta(tok);
        if self.in_tool_json {
            self.tool_buf.push_str(&delta);
            String::new()
        } else {
            delta
        }
    }

    /// Flush any buffered unclosed tool-call JSON at stream EOF / `length` limit.
    ///
    /// When `in_tool_json` is still open at EOF (e.g. `max_tokens` hit mid-JSON before
    /// `<|end_message|>`), half-written JSON is NEVER dropped silently and NEVER emitted as
    /// a broken `<tool_call>` — on `hit_length` (or invalid JSON) it is demoted to plain text.
    pub fn flush_eof(&mut self, hit_length: bool) -> String {
        if self.in_tool_json {
            self.in_tool_json = false;
            let raw = std::mem::take(&mut self.tool_buf);
            if raw.is_empty() {
                return String::new();
            }
            if hit_length {
                return raw;
            }
            if is_valid_neutrino_tool_json(&raw) {
                return format_neutrino_tool_call_as_openai_tag(&raw);
            }
            return raw;
        }
        String::new()
    }

    fn decode_raw_delta(&mut self, tok: &NeutrinoTokenizer) -> String {
        let win_ids = &self.gen_ids[self.dec_anchor..];
        let Ok(win_text) = tok.decode(win_ids, false) else {
            return String::new();
        };
        // Hold back incomplete trailing UTF-8 sequences (replacement char U+FFFD)
        if win_text.ends_with('\u{FFFD}') {
            return String::new();
        }
        let delta = if win_text.len() >= self.prev_win_text.len()
            && win_text.starts_with(&self.prev_win_text)
        {
            win_text[self.prev_win_text.len()..].to_string()
        } else {
            String::new()
        };
        self.prev_win_text = win_text.clone();

        // Slide anchor forward in O(1) amortized steps when UTF-8 boundary is clean
        if win_ids.len() >= 32 && !win_text.contains('\u{FFFD}') {
            let mid = win_ids.len() - 16;
            if let (Ok(head_t), Ok(tail_t)) = (
                tok.decode(&win_ids[..mid], false),
                tok.decode(&win_ids[mid..], false),
            ) && head_t.len() + tail_t.len() == win_text.len()
                && win_text.starts_with(&head_t)
                && win_text.ends_with(&tail_t)
            {
                self.dec_anchor += mid;
                self.prev_win_text = tail_t;
            }
        }
        delta
    }
}

fn is_valid_neutrino_tool_json(raw: &str) -> bool {
    let trimmed = raw.trim();
    let Ok(JsonValue::Object(obj)) = serde_json::from_str::<JsonValue>(trimmed) else {
        return false;
    };
    let has_name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());
    if !has_name {
        return false;
    }
    match obj.get("args").or_else(|| obj.get("arguments")) {
        Some(JsonValue::Object(_)) | None => true,
        Some(JsonValue::String(s)) => {
            let st = s.trim();
            st.is_empty()
                || matches!(serde_json::from_str::<JsonValue>(st), Ok(JsonValue::Object(_)))
        }
        _ => false,
    }
}

/// Convert Neutrino-2 `{"name":"foo","args":{...}}` payload into `<tool_call>{"name":"foo","arguments":{...}}</tool_call>`
/// so `crate::server::parse_assistant_output` extracts OpenAI `tool_calls` cleanly.
/// Returns plain text (without `<tool_call>` tags) if `raw` is not a valid complete tool JSON object.
fn format_neutrino_tool_call_as_openai_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if is_valid_neutrino_tool_json(trimmed)
        && let Ok(JsonValue::Object(mut obj)) = serde_json::from_str::<JsonValue>(trimmed)
    {
        if let Some(args) = obj.remove("args") {
            obj.insert("arguments".to_string(), args);
        }
        if let Ok(s) = serde_json::to_string(&JsonValue::Object(obj)) {
            return format!("<tool_call>{s}</tool_call>");
        }
    }
    trimmed.to_string()
}

// =============================================================================
// 3. Exact Lossless Tree Verification & Prompt-Lookup Tree Construction
// =============================================================================

/// Exact bit-identical greedy tree verification (certified 0-mismatch vs plain decode).
///
/// - `tree_tokens`: `M` tokens `[anchor, draft_1, ..., draft_{M-1}]`.
/// - `parent_idx`: `M` parent indices where `parent_idx[0] == -1` and `0 <= parent_idx[m] < m`.
/// - `target_argmax`: `M` target argmax token IDs from `fv51_verify_tree`.
///
/// Returns `(emitted_tokens, win_path_indices, n_accepted_draft)` where
/// `win_path_indices[0] == 0` and `emitted_tokens.len() == win_path_indices.len() == n_accepted_draft + 1`.
pub fn verify_tree_greedy_lossless(
    tree_tokens: &[u32],
    parent_idx: &[i32],
    target_argmax: &[u32],
) -> (Vec<u32>, Vec<u32>, usize) {
    let m = tree_tokens.len();
    assert!(
        m >= 1 && parent_idx.len() == m && target_argmax.len() == m && parent_idx[0] == -1,
        "Invalid tree dimensions for verify_tree_greedy_lossless (m={m})"
    );
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 1..m {
        let p = parent_idx[i];
        assert!(
            p >= 0 && (p as usize) < i,
            "Invalid parent_idx[{i}] = {p} (must satisfy 0 <= parent < i)"
        );
        children[p as usize].push(i);
    }

    let mut cur = 0usize;
    let mut win_path = Vec::with_capacity(m);
    let mut emitted = Vec::with_capacity(m);
    win_path.push(0u32);

    loop {
        let tgt = target_argmax[cur];
        emitted.push(tgt);
        let mut matched: Option<usize> = None;
        for &ch in &children[cur] {
            if tree_tokens[ch] == tgt {
                matched = Some(ch);
                break;
            }
        }
        if let Some(ch) = matched {
            cur = ch;
            win_path.push(ch as u32);
        } else {
            break;
        }
    }

    let n_acc = win_path.len() - 1;
    (emitted, win_path, n_acc)
}

/// Threshold-filtered exact sparse top-p target distribution matching Fermion's
/// `_sparse_target_top_p_probs`: filters `logits >= max - 18*T` (< 1.5e-8 tail truncation),
/// reducing 200,058 vocab rows to ~10-200 candidates in < 0.1 ms.
pub fn sparse_target_top_p_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<(u32, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let t = temperature.max(1e-5) as f64;
    let mut max_l = f32::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() && x > max_l {
            max_l = x;
        }
    }
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }

    let thresh = max_l - 18.0 * (t as f32);
    let mut cands: Vec<(u32, f64)> = Vec::with_capacity(64);
    let mut sum = 0.0f64;
    for (i, &x) in logits.iter().enumerate() {
        if x >= thresh {
            let p = (((x - max_l) as f64) / t).exp();
            cands.push((i as u32, p));
            sum += p;
        }
    }
    if cands.is_empty() || sum <= 0.0 || !sum.is_finite() {
        return vec![(0, 1.0)];
    }
    if cands.len() == 1 {
        cands[0].1 = 1.0;
        return cands;
    }
    let inv = 1.0 / sum;
    for (_, p) in &mut cands {
        *p *= inv;
    }

    if top_p > 0.0 && top_p < 1.0 {
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        let tp = top_p as f64;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= tp {
                break;
            }
        }
        cands.truncate(keep.max(1));
        let inv_k = 1.0 / cum.max(1e-12);
        for (_, p) in &mut cands {
            *p *= inv_k;
        }
    }

    cands
}

/// Sample one token from a single logits row using threshold-filtered exact `(temperature, top_p)`.
pub fn sample_sparse_logits(logits: &[f32], params: SamplingParams, rng: &mut Rng64) -> u32 {
    if params.is_greedy() {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let dist = sparse_target_top_p_probs(logits, params.temperature, params.top_p);
    sample_pairs(&dist, rng)
}

fn sample_pairs(dist: &[(u32, f64)], rng: &mut Rng64) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    if dist.len() == 1 {
        return dist[0].0;
    }
    let u = rng.next_f32() as f64;
    let mut cum = 0.0f64;
    for &(tid, p) in dist {
        cum += p;
        if u < cum {
            return tid;
        }
    }
    dist.last().map(|&(tid, _)| tid).unwrap_or(0)
}

fn sample_btree(pmap: &BTreeMap<u32, f64>, rng: &mut Rng64) -> u32 {
    if pmap.is_empty() {
        return 0;
    }
    if pmap.len() == 1 {
        return *pmap.keys().next().unwrap();
    }
    let tot: f64 = pmap.values().sum();
    let u = (rng.next_f32() as f64) * tot.max(1e-12);
    let mut cum = 0.0f64;
    let mut last_id = 0u32;
    for (&tid, &p) in pmap {
        last_id = tid;
        cum += p;
        if u < cum {
            return tid;
        }
    }
    last_id
}

/// Exact sequential multi-child without-replacement Leviathan/SpecInfer tree verifier!
///
/// Mathematically 100.000% lossless (`P(output = y) == p_target(y)` identically for EVERY
/// token `y`, even when sibling children `c_0, c_1, ...` are drawn without replacement from
/// `q_0`, or when `node_q_maps[cur]` is `None` for point-mass prompt-lookup drafts).
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_probabilistic_lossless(
    tree_tokens: &[u32],
    parent_idx: &[i32],
    target_logits: &[f32],
    vocab_size: usize,
    node_q_maps: &[Option<HashMap<u32, f32>>],
    temperature: f32,
    top_p: f32,
    rng: &mut Rng64,
) -> (Vec<u32>, Vec<u32>, usize) {
    let m = tree_tokens.len();
    assert!(
        m >= 1
            && parent_idx.len() == m
            && target_logits.len() >= m * vocab_size
            && parent_idx[0] == -1,
        "Invalid dimensions for verify_tree_probabilistic_lossless"
    );

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 1..m {
        let p = parent_idx[i];
        assert!(p >= 0 && (p as usize) < i);
        children[p as usize].push(i);
    }

    let mut cur = 0usize;
    let mut win_path = Vec::with_capacity(m);
    let mut emitted = Vec::with_capacity(m);
    win_path.push(0u32);

    loop {
        let row = &target_logits[cur * vocab_size..(cur + 1) * vocab_size];
        let t_dist = sparse_target_top_p_probs(row, temperature, top_p);
        let mut p_rem: BTreeMap<u32, f64> = t_dist.into_iter().collect();

        if children[cur].is_empty() {
            emitted.push(sample_btree(&p_rem, rng));
            break;
        }

        let base_q = node_q_maps.get(cur).and_then(|o| o.as_ref());
        let mut excl: HashSet<u32> = HashSet::new();
        let mut accepted_child: Option<usize> = None;
        let mut sampled_fallback: Option<u32> = None;

        for &ch in &children[cur] {
            let x = tree_tokens[ch];
            let q_r: HashMap<u32, f64> = if let Some(bq) = base_q {
                if excl.is_empty() {
                    bq.iter().map(|(&k, &v)| (k, v as f64)).collect()
                } else {
                    let mut tmp = HashMap::with_capacity(bq.len());
                    let mut qs = 0.0f64;
                    for (&tid, &pv) in bq {
                        if pv > 0.0 && !excl.contains(&tid) {
                            let pf = pv as f64;
                            tmp.insert(tid, pf);
                            qs += pf;
                        }
                    }
                    if qs > 1e-12 {
                        let inv_q = 1.0 / qs;
                        for v in tmp.values_mut() {
                            *v *= inv_q;
                        }
                        tmp
                    } else {
                        let mut pm = HashMap::with_capacity(1);
                        pm.insert(x, 1.0);
                        pm
                    }
                }
            } else {
                let mut pm = HashMap::with_capacity(1);
                pm.insert(x, 1.0);
                pm
            };

            let px = p_rem.get(&x).copied().unwrap_or(0.0);
            let qx = q_r.get(&x).copied().unwrap_or(0.0);
            let acc_p = if qx <= 0.0 {
                0.0
            } else {
                (px / qx).min(1.0)
            };

            if (rng.next_f32() as f64) < acc_p {
                accepted_child = Some(ch);
                break;
            }

            // Rejected `ch`: exact residual `p_next = norm(max(0, p_rem - q_r))`
            let mut res = BTreeMap::new();
            let mut rsum = 0.0f64;
            for (&tid, &tp) in &p_rem {
                let qv = q_r.get(&tid).copied().unwrap_or(0.0);
                let diff = tp - qv;
                if diff > 0.0 {
                    res.insert(tid, diff);
                    rsum += diff;
                }
            }
            if rsum <= 1e-12 {
                sampled_fallback = Some(sample_btree(&p_rem, rng));
                break;
            }
            let inv_r = 1.0 / rsum;
            for v in res.values_mut() {
                *v *= inv_r;
            }
            p_rem = res;
            excl.insert(x);
        }

        if let Some(ch) = accepted_child {
            emitted.push(tree_tokens[ch]);
            cur = ch;
            win_path.push(ch as u32);
        } else {
            emitted.push(sampled_fallback.unwrap_or_else(|| sample_btree(&p_rem, rng)));
            break;
        }
    }

    let n_acc = win_path.len() - 1;
    (emitted, win_path, n_acc)
}

/// Build a linear speculative verify tree from Rust prompt-lookup (`crate::prompt_lookup`).
///
/// - Probes `propose_prompt_lookup` (4..=5-gram) first; if `pl_clean` is true (recent
///   prompt-lookup acceptance is clean) and no 4-gram hit is found, probes 3-gram with a
///   minimum threshold of 3 continuation tokens.
/// - Requires at least `min_accept_len` (`4` normally, `3` when `pl_clean`) continuation
///   tokens so short false positives never preempt EAGLE-3.
/// - When `max_draft > 7` (e.g. `15` on Metal 4 / MPP) and a full 7-token match is found,
///   extends the verbatim continuation up to `max_draft` tokens from the matched non-overlapping
///   source span in `fed_tokens`.
/// - Returns `Some((tree_tokens, parent_idx))` where `tree_tokens = [anchor_tok, d0, ..., d_{k-1}]`
///   and `parent_idx = [-1, 0, 1, ..., (k-1) as i32]`.
pub fn build_prompt_lookup_tree(
    fed_tokens: &[u32],
    anchor_tok: u32,
    max_draft: usize,
    pl_clean: bool,
) -> Option<(Vec<u32>, Vec<i32>)> {
    let cap = max_draft.min(15);
    if cap < 3 || fed_tokens.len() < 8 {
        return None;
    }

    let min_required = if pl_clean { 3 } else { 4 };
    let probe_k = cap.min(MAX_PROMPT_LOOKUP_DRAFT);

    let (base_drafts, base_len) =
        if let Some(hit) = propose_prompt_lookup(fed_tokens, anchor_tok, probe_k) {
            hit
        } else if pl_clean {
            let cfg3 = PromptLookupConfig {
                min_ngram: 3,
                max_ngram: 5,
                max_scan_window: Some(32_768),
            };
            propose_prompt_lookup_with_config(fed_tokens, anchor_tok, probe_k.min(4), cfg3)?
        } else {
            return None;
        };

    if base_len < min_required.min(cap) {
        return None;
    }

    let mut drafts = Vec::with_capacity(cap);
    drafts.extend_from_slice(&base_drafts[..base_len]);

    // If Metal 4 MPP allows up to 15 draft tokens and we got a full 7-token prompt-lookup hit,
    // extend the verbatim continuation from the same non-overlapping source span in `fed_tokens`.
    if cap > MAX_PROMPT_LOOKUP_DRAFT && base_len == MAX_PROMPT_LOOKUP_DRAFT {
        let needle_prefix = &fed_tokens[fed_tokens.len().saturating_sub(3)..];
        let search_limit = fed_tokens.len().saturating_sub(4 + MAX_PROMPT_LOOKUP_DRAFT);
        for end in (3..=search_limit).rev() {
            if fed_tokens[end] == anchor_tok
                && fed_tokens[end - 3..end] == *needle_prefix
                && fed_tokens[end + 1..end + 1 + MAX_PROMPT_LOOKUP_DRAFT]
                    == base_drafts[..MAX_PROMPT_LOOKUP_DRAFT]
            {
                let suffix_start = fed_tokens.len() - 3;
                let cont_start = end + 1;
                let avail = suffix_start.saturating_sub(cont_start);
                let take = avail.min(cap);
                if take > drafts.len() {
                    drafts.clear();
                    drafts.extend_from_slice(&fed_tokens[cont_start..cont_start + take]);
                }
                break;
            }
        }
    }

    let m = 1 + drafts.len();
    let mut tree_tokens = Vec::with_capacity(m);
    let mut parent_idx = Vec::with_capacity(m);
    tree_tokens.push(anchor_tok);
    parent_idx.push(-1i32);
    for (i, &tok) in drafts.iter().enumerate() {
        tree_tokens.push(tok);
        parent_idx.push(i as i32);
    }
    Some((tree_tokens, parent_idx))
}

/// Strict longest-suffix verbatim matcher used when EAGLE-3 is active so short 3..5-gram
/// structural collisions never hijack high-acceptance neural tree drafting.
///
/// Mirrors Fermion `SuffixAutomatonDrafter::should_skip_neural_for_suffix`:
/// - Requires `pl_clean` (no recent failed suffix verification).
/// - Requires an exact suffix match of length `>= min_match_len` (default `8` with EAGLE-3).
/// - Requires step-0 unanimity across up to the 16 most recent occurrences of the longest match.
/// - Requires at least 4 non-overlapping continuation tokens (`cap.min(avail) >= 4`).
/// - Runs in O(window) over `&[u32]` with zero heap allocation on miss (~0.005 ms at 32K ctx).
pub fn build_strict_suffix_tree(
    fed_tokens: &[u32],
    anchor_tok: u32,
    max_draft: usize,
    min_match_len: usize,
    pl_clean: bool,
) -> Option<(Vec<u32>, Vec<i32>)> {
    let cap = max_draft.min(15);
    let min_m = min_match_len.max(4);
    let n = fed_tokens.len();
    if !pl_clean || cap < 4 || n < min_m + 4 {
        return None;
    }

    let prefix_req = min_m - 1; // tokens before `anchor_tok` that must match
    let scan_start = n.saturating_sub(32_768).max(prefix_req);
    // Non-overlapping guard: continuation starts at `end + 1` and must have >= 4 tokens before the query suffix
    let query_start = n - prefix_req;
    if query_start <= scan_start + 4 {
        return None;
    }
    let scan_end = query_start - 4;
    let req_slice = &fed_tokens[query_start..n];

    let max_probe_k = 12usize.min(n + 1);
    let mut best_k = 0usize;
    let mut best_ends = [0usize; 16];
    let mut best_cnt = 0usize;

    for end in (scan_start..=scan_end).rev() {
        if fed_tokens[end] != anchor_tok {
            continue;
        }
        if &fed_tokens[end - prefix_req..end] != req_slice {
            continue;
        }
        // Extend match length backward up to `max_probe_k`
        let mut k = min_m;
        while k < max_probe_k && end >= k && n >= k {
            if fed_tokens[end - k] == fed_tokens[n - k] {
                k += 1;
            } else {
                break;
            }
        }
        if k > best_k {
            best_k = k;
            best_ends[0] = end;
            best_cnt = 1;
        } else if k == best_k && best_cnt < best_ends.len() {
            best_ends[best_cnt] = end;
            best_cnt += 1;
        }
    }

    if best_k < min_m || best_cnt == 0 {
        return None;
    }

    // Require unanimous step-0 continuation across all recent occurrences of `best_k`
    let most_recent = best_ends[0];
    let next0 = fed_tokens[most_recent + 1];
    for &end in &best_ends[1..best_cnt] {
        if fed_tokens[end + 1] != next0 {
            return None;
        }
    }

    let cont_start = most_recent + 1;
    let avail = query_start.saturating_sub(cont_start);
    // Match-length-adaptive continuation cap: an 8..11-token prompt echo typically continues for
    // 4..7 tokens (so cap at M<=8 to avoid paying 6x M=16 verify cost on wrong tail tokens),
    // while a >= 12-token verbatim match unlocks the full 15-token Metal 4 MPP window.
    let eff_cap = if best_k >= 12 { cap } else { cap.min(7) };
    let take = avail.min(eff_cap);
    if take < 4 {
        return None;
    }

    let m = 1 + take;
    let mut tree_tokens = Vec::with_capacity(m);
    let mut parent_idx = Vec::with_capacity(m);
    tree_tokens.push(anchor_tok);
    parent_idx.push(-1i32);
    for (i, &tok) in fed_tokens[cont_start..cont_start + take].iter().enumerate() {
        tree_tokens.push(tok);
        parent_idx.push(i as i32);
    }
    Some((tree_tokens, parent_idx))
}

// =============================================================================
// 4. Online AdaSpark Latency, Chip Calibration & Gain Guard (Pure Rust)
// =============================================================================

#[inline]
fn expected_unique_units(m: usize) -> f64 {
    if m <= 1 {
        return 8.0;
    }
    let m_eff = 1.0 + 0.58 * ((m - 1) as f64).powf(0.74);
    128.0 * (1.0 - (120.0f64 / 128.0).powf(m_eff))
}

/// Depth-dependent coherent-expert discount applied to synthetic-token calibration ratios.
///
/// Calibration uses diverse non-coherent tokens which activate slightly more unique MoE experts
/// at `M >= 4` than coherent code/math spans, while `M = 2` activates ~12 experts regardless.
#[inline]
fn coherent_ratio_discount(m: usize) -> f64 {
    match m {
        0 | 1 | 2 => 1.00,
        3 => 0.96,
        4 => 0.93,
        5..=7 => 0.90,
        _ => 0.88,
    }
}

/// Measured-gain safety guard (mirrors Fermion `SpecGainGuard`): compares rolling wall time
/// per emitted token on speculative steps against plain decode and temporarily backs off if
/// speculation chronically loses on an adversarial/high-entropy prompt.
struct SpecGainGuard {
    plain_ms: Option<f64>,
    window: usize,
    min_gain: f64,
    backoff0: usize,
    backoff_max: usize,
    decay: f64,
    backoff: usize,
    block_left: usize,
    s_ms: f64,
    s_tok: f64,
    n_spec: usize,
}

impl SpecGainGuard {
    fn new(plain_ms: Option<f64>) -> Self {
        let backoff0 = 48;
        Self {
            plain_ms,
            window: 24,
            min_gain: 0.98,
            backoff0,
            backoff_max: 512,
            decay: 0.94,
            backoff: backoff0,
            block_left: 0,
            s_ms: 0.0,
            s_tok: 0.0,
            n_spec: 0,
        }
    }

    fn reset_request(&mut self) {
        self.block_left = 0;
        self.backoff = self.backoff0;
        self.s_ms = 0.0;
        self.s_tok = 0.0;
        self.n_spec = 0;
    }

    fn note_plain(&mut self, ms: f64) {
        if ms <= 0.0 {
            return;
        }
        self.plain_ms = Some(match self.plain_ms {
            Some(prev) => 0.8 * prev + 0.2 * ms,
            None => ms,
        });
    }

    fn note_spec(&mut self, ms: f64, n_tok: usize) {
        if ms <= 0.0 || n_tok == 0 {
            return;
        }
        self.s_ms = self.decay * self.s_ms + ms;
        self.s_tok = self.decay * self.s_tok + (n_tok as f64);
        self.n_spec += 1;
        if self.n_spec < self.window || self.s_ms <= 0.0 {
            return;
        }
        let Some(pms) = self.plain_ms else {
            return;
        };
        let gain = (self.s_tok / self.s_ms) * pms;
        if gain < self.min_gain {
            self.block_left = self.backoff;
            self.backoff = (self.backoff * 2).min(self.backoff_max);
            self.s_ms = 0.0;
            self.s_tok = 0.0;
            self.n_spec = 0;
        } else if gain >= self.min_gain * 1.05 {
            self.backoff = self.backoff0;
        }
    }

    fn blocked(&mut self) -> bool {
        if self.block_left > 0 {
            self.block_left -= 1;
            true
        } else {
            false
        }
    }
}

struct AdaSparkState {
    w_ratio: [f64; 4],
    p_ratio: [[f64; 4]; 4],
    w_lo: [f64; 4],
    w_hi: [f64; 4],
    calibrated: bool,
    cal_ratio_table: [f64; 16],
    ratio_table: [f64; 16],
    t1_ema: f64,
    r_draft_ema: f64,
    t_draft_ema: f64,
    r_step_hi: f64,
    n_lat_obs: u64,
    n_t1_obs: u64,
    rls_forgetting: f64,
    cal_lr: f64,
    cal_a: [f32; 16],
    cal_b: [f32; 16],
    min_steady_gain: f32,
    min_steady_k1: f32,
}

impl AdaSparkState {
    fn new() -> Self {
        let prior_t_base = 19.6f64;
        let prior_t_draft = 1.41f64;
        let mut table = [1.0f64; 16];
        for m in 2..=16 {
            let u_d = (expected_unique_units(m) - 8.0).max(0.0);
            table[m - 1] = (1.0 + 0.095 * u_d + 0.038 * (m - 1) as f64).max(1.05);
        }
        Self {
            w_ratio: [0.095, 0.038, -0.004, 0.0],
            p_ratio: [
                [0.02, 0.0, 0.0, 0.0],
                [0.0, 0.01, 0.0, 0.0],
                [0.0, 0.0, 0.005, 0.0],
                [0.0, 0.0, 0.0, 0.05],
            ],
            w_lo: [0.040, 0.015, -0.015, -0.38],
            w_hi: [0.300, 0.350, 0.015, 0.50],
            calibrated: false,
            cal_ratio_table: table,
            ratio_table: table,
            t1_ema: prior_t_base,
            r_draft_ema: prior_t_draft / prior_t_base,
            t_draft_ema: prior_t_draft,
            r_step_hi: 0.12,
            n_lat_obs: 0,
            n_t1_obs: 0,
            rls_forgetting: 0.97,
            cal_lr: 0.06,
            cal_a: [1.0; 16],
            cal_b: [0.0; 16],
            min_steady_gain: 1.012,
            min_steady_k1: 1.035,
        }
    }

    /// Seed this scheduler with chip-measured `step_token` (`t1_wall_ms`) and `verify_tree(M)`
    /// wall-clock latencies (`measured_ver_ms`), interpolating all `M = 1..=16` ratios.
    fn apply_calibration(
        &mut self,
        t1_wall_ms: f64,
        measured_ver_ms: &[(usize, f64)],
        draft_step_ms: Option<f64>,
    ) {
        if t1_wall_ms <= 0.5 || measured_ver_ms.is_empty() {
            return;
        }
        let mut pts: Vec<(usize, f64)> = Vec::with_capacity(measured_ver_ms.len() + 1);
        pts.push((1, 1.0));
        for &(m, vms) in measured_ver_ms {
            if (2..=16).contains(&m) && vms > 0.5 {
                pts.push((m, (vms / t1_wall_ms).clamp(1.05, 12.0)));
            }
        }
        pts.sort_by_key(|&(m, _)| m);
        pts.dedup_by_key(|p| p.0);
        if pts.len() < 2 {
            return;
        }

        let mut table = [1.0f64; 16];
        for m in 2..=16 {
            let r = if let Some(&(_, rv)) = pts.iter().find(|&&(pm, _)| pm == m) {
                rv
            } else if m > pts.last().unwrap().0 {
                // Linear extrapolation from the top two measured points
                let (m0, r0) = pts[pts.len() - 2];
                let (m1, r1) = pts[pts.len() - 1];
                let slope = ((r1 - r0) / ((m1 - m0) as f64)).max(0.05);
                r1 + slope * ((m - m1) as f64)
            } else {
                // Piecewise linear interpolation between bracketing measured points
                let mut interp = pts.last().unwrap().1;
                for win in pts.windows(2) {
                    let (m0, r0) = win[0];
                    let (m1, r1) = win[1];
                    if m0 <= m && m <= m1 {
                        let frac = (m - m0) as f64 / (m1 - m0) as f64;
                        interp = r0 + frac * (r1 - r0);
                        break;
                    }
                }
                interp
            };
            table[m - 1] = r.max(table[m - 2] + 0.04).clamp(1.05, 12.0);
        }

        self.cal_ratio_table = table;
        self.ratio_table = table;
        self.calibrated = true;
        self.t1_ema = t1_wall_ms;
        self.n_t1_obs = self.n_t1_obs.max(3);
        self.r_step_hi = 0.60;
        if let Some(dm) = draft_step_ms
            && dm > 0.1
        {
            self.t_draft_ema = dm;
            self.r_draft_ema = (dm / t1_wall_ms).clamp(0.02, 0.50);
        }
    }

    fn reset_turn_calibration(&mut self, temperature: f32) {
        self.cal_a.fill(1.0);
        let b0 = if temperature > 0.25 { -0.10 } else { 0.0 };
        self.cal_b.fill(b0);
    }

    #[inline]
    fn ratio_features(m: usize, ctx_len: usize, u_actual: Option<f64>) -> [f64; 4] {
        if m <= 1 {
            return [0.0; 4];
        }
        let u_delta = (u_actual.unwrap_or_else(|| expected_unique_units(m)) - 8.0).max(0.0);
        [
            u_delta,
            (m - 1) as f64,
            ctx_len as f64 / 1024.0,
            if m > 4 { 1.0 } else { 0.0 },
        ]
    }

    #[inline]
    fn predict_verify_ratio(&self, m: usize, ctx_len: usize) -> f64 {
        if m <= 1 {
            return 1.0;
        }
        let m_clamped = m.min(16);
        if self.calibrated {
            let base = self.ratio_table[m_clamped - 1] * coherent_ratio_discount(m_clamped);
            let ctx_adj = (-0.003 * (ctx_len as f64 / 1024.0)).max(-0.08);
            return (base + ctx_adj).max(1.05);
        }
        let x = Self::ratio_features(m_clamped, ctx_len, None);
        let dot = self.w_ratio[0] * x[0]
            + self.w_ratio[1] * x[1]
            + self.w_ratio[2] * x[2]
            + self.w_ratio[3] * x[3];
        (1.0 + dot).max(1.05)
    }

    #[inline]
    fn predict_verify_ms(&self, m: usize, ctx_len: usize) -> f64 {
        self.t1_ema * self.predict_verify_ratio(m, ctx_len)
    }

    #[inline]
    fn draft_step_cost_ms(&self, width: usize) -> f32 {
        let r_base = self.r_draft_ema.clamp(0.030, self.r_step_hi);
        let mult = if width <= 1 {
            1.0
        } else if width == 2 {
            1.02
        } else {
            1.95
        };
        (self.t1_ema * r_base * mult) as f32
    }

    fn observe_latency(
        &mut self,
        m: usize,
        ctx_len: usize,
        verify_ms: f64,
        draft_ms: Option<f64>,
        u_actual: Option<f64>,
    ) {
        let vm = verify_ms.max(1.0);
        if m <= 1 {
            let alpha_t1 = if self.n_t1_obs < 3 { 0.50 } else { 0.20 };
            self.t1_ema = if self.n_t1_obs == 0 {
                vm
            } else {
                (1.0 - alpha_t1) * self.t1_ema + alpha_t1 * vm
            };
            self.n_t1_obs += 1;
        } else {
            let m_c = m.min(16);
            let pred_r = self.predict_verify_ratio(m_c, ctx_len);
            let implied_t1 = vm / pred_r;
            if self.n_lat_obs == 0 && !self.calibrated {
                self.t1_ema = implied_t1;
            } else {
                let alpha_t = if self.calibrated { 0.10 } else { 0.20 };
                self.t1_ema = (1.0 - alpha_t) * self.t1_ema + alpha_t * implied_t1;
            }

            if self.calibrated {
                let obs_r = (vm / self.t1_ema.max(1.0)).clamp(1.05, 12.0);
                let cal_r = self.cal_ratio_table[m_c - 1];
                let target_r = obs_r.clamp(0.75 * cal_r, 1.25 * cal_r);
                self.ratio_table[m_c - 1] = 0.92 * self.ratio_table[m_c - 1] + 0.08 * target_r;
            } else if self.n_t1_obs >= 1 {
                let x = Self::ratio_features(m_c, ctx_len, u_actual);
                let obs_excess = ((vm / self.t1_ema.max(1.0)) - 1.0).max(0.05);
                let lam = self.rls_forgetting;
                let mut px = [0.0f64; 4];
                for i in 0..4 {
                    px[i] = self.p_ratio[i][0] * x[0]
                        + self.p_ratio[i][1] * x[1]
                        + self.p_ratio[i][2] * x[2]
                        + self.p_ratio[i][3] * x[3];
                }
                let xpx = x[0] * px[0] + x[1] * px[1] + x[2] * px[2] + x[3] * px[3];
                let denom = (lam + xpx).max(1e-9);
                let mut k_gain = [0.0f64; 4];
                for i in 0..4 {
                    k_gain[i] = px[i] / denom;
                }
                let pred = self.w_ratio[0] * x[0]
                    + self.w_ratio[1] * x[1]
                    + self.w_ratio[2] * x[2]
                    + self.w_ratio[3] * x[3];
                let err = obs_excess - pred;
                for i in 0..4 {
                    self.w_ratio[i] = (self.w_ratio[i] + k_gain[i] * err)
                        .clamp(self.w_lo[i], self.w_hi[i]);
                }
                for i in 0..4 {
                    for j in 0..4 {
                        self.p_ratio[i][j] = (self.p_ratio[i][j] - k_gain[i] * px[j]) / lam;
                    }
                }
            }
        }

        if let Some(dm) = draft_ms
            && dm > 0.0
        {
            let alpha = if self.n_lat_obs < 10 { 0.20 } else { 0.08 };
            self.t_draft_ema = (1.0 - alpha) * self.t_draft_ema + alpha * dm;
            self.r_draft_ema =
                (1.0 - alpha) * self.r_draft_ema + alpha * (dm / self.t1_ema.max(1.0));
        }
        self.n_lat_obs += 1;
    }

    fn observe_tree_accept_outcomes(&mut self, obs: &[(usize, f32, f32)]) {
        let lr = self.cal_lr;
        for &(depth, raw_p, hit) in obs {
            let idx = depth.min(self.cal_a.len() - 1);
            let pc = (raw_p as f64).clamp(1e-5, 1.0 - 1e-5);
            let logit = (pc / (1.0 - pc)).ln();
            let a = self.cal_a[idx] as f64;
            let b = self.cal_b[idx] as f64;
            let z = (a * logit + b).clamp(-20.0, 20.0);
            let pred = 1.0 / (1.0 + (-z).exp());
            let grad = pred - (hit as f64);
            let a_new = a - lr * (grad * logit + 0.05 * (a - 1.0));
            let b_new = b - lr * (grad + 0.05 * b);
            self.cal_a[idx] = a_new.clamp(0.5, 2.0) as f32;
            self.cal_b[idx] = b_new.clamp(-0.9, 0.9) as f32;
        }
    }
}

// =============================================================================
// 5. Native Rust Speculative Engine (`NeutrinoConfig` & `NeutrinoEngine`)
// =============================================================================

/// Runtime configuration for [`NeutrinoEngine`].
#[derive(Debug, Clone)]
pub struct NeutrinoConfig {
    pub model_path: PathBuf,
    pub draft_path: Option<PathBuf>,
    pub dylib_path: Option<PathBuf>,
    pub metallib_path: Option<PathBuf>,
    pub tokenizer_dir: Option<PathBuf>,
    pub kv_mode: String,
    pub kv_blk_skip: bool,
    pub prefill_chunk: Option<usize>,
    pub max_seq: usize,
    pub spec_enabled: bool,
    pub prompt_lookup_enabled: bool,
    pub quiet: bool,
}

impl NeutrinoConfig {
    pub fn for_model(model_path: PathBuf) -> Self {
        Self {
            model_path,
            draft_path: None,
            dylib_path: None,
            metallib_path: None,
            tokenizer_dir: None,
            kv_mode: NEUTRINO_DEFAULT_KV_MODE.to_string(),
            kv_blk_skip: false,
            prefill_chunk: Some(NEUTRINO_DEFAULT_PREFILL_CHUNK),
            max_seq: NEUTRINO_DEFAULT_MAX_SEQ,
            spec_enabled: true,
            prompt_lookup_enabled: true,
            quiet: false,
        }
    }
}

/// Statistics returned from a single Neutrino-2 decode run.
#[derive(Debug, Clone, Default)]
pub struct NeutrinoDecodeStats {
    pub tokens: Vec<u32>,
    pub elapsed_sec: f64,
    pub steps: usize,
    pub total_accepted: usize,
    pub total_drafted: usize,
    pub prompt_lookup_hits: usize,
    pub eagle3_steps: usize,
    pub plain_steps: usize,
    pub hit_eos: bool,
}

impl NeutrinoDecodeStats {
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n_dec = self.tokens.len().saturating_sub(1);
        if n_dec > 0 && self.elapsed_sec > 0.0 {
            n_dec as f64 / self.elapsed_sec
        } else {
            0.0
        }
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        let n_dec = self.tokens.len().saturating_sub(1);
        if self.steps > 0 {
            n_dec as f64 / self.steps as f64
        } else {
            0.0
        }
    }

    pub fn acceptance_pct(&self) -> f64 {
        if self.total_drafted > 0 {
            100.0 * (self.total_accepted as f64) / (self.total_drafted as f64)
        } else {
            0.0
        }
    }
}

struct DraftTreeResult {
    tree_tokens: Vec<u32>,
    tree_parents: Vec<i32>,
    node_q_maps: Vec<Option<HashMap<u32, f32>>>,
    node_raw_confs: Vec<Option<f32>>,
    node_top1_child: Vec<i32>,
    node_depths: Vec<usize>,
    draft_ms: f64,
    step0_conf: f32,
    n_steps: usize,
}

/// Native Rust engine wrapping Fermion's `libfermion_n2.dylib` Metal context.
pub struct NeutrinoEngine {
    lib: Arc<Fv51Lib>,
    ctx: *mut c_void,
    pub assets: ResolvedNeutrinoAssets,
    pub max_seq: usize,
    pub kv_mode: String,
    pub kv_blk_skip: bool,
    pub kv_bytes: u64,
    pub load_time_s: f64,
    pub resident_bytes: u64,
    pub spec_loaded: bool,
    pub spec_enabled: bool,
    pub prompt_lookup_enabled: bool,
    has_mpp_cached: bool,

    // Live KV & snapshot prefix tracking
    cached_ids: Vec<u32>,
    snap_sys_ids: Vec<u32>,
    snap_turn_ids: Vec<u32>,

    // Online AdaSpark scheduler & measured-gain safety guard
    scheduler: AdaSparkState,
    spec_guard: SpecGainGuard,

    // Pre-allocated FFI scratch buffers (zero per-step allocations)
    logits_buf: Vec<f32>,
    batch_logits_buf: Vec<f32>,
    batch_argmax_buf: [u32; 16],
    batch_margins_buf: [f32; 16],
    cb_tver: [f32; 16],
    cb_ur64: [f32; 64],
    cb_ub32: [f32; 32],
    cb_toks: [u32; 16],
    cb_par: [i32; 16],
    cb_dep: [u32; 16],
    cb_t1: [i32; 16],
    cb_rc: [f32; 16],
    cb_sl: [i32; 16],
    cb_sl_ids: Vec<u32>,
    cb_sl_p: Vec<f32>,
}

// SAFETY: `NeutrinoEngine` owns `ctx` exclusively and is always accessed through `&mut self`
// (or behind a `Mutex<NeutrinoEngine>`).
unsafe impl Send for NeutrinoEngine {}

impl Drop for NeutrinoEngine {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.lib.fv51_destroy)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
        // `self.lib` (`Arc<Fv51Lib>`) drops AFTER `fv51_destroy`, calling `dlclose` safely.
    }
}

impl NeutrinoEngine {
    /// Load `libfermion_n2.dylib`, initialize the Metal context, and optionally load the
    /// EAGLE-3 draft head.
    pub fn load(cfg: &NeutrinoConfig) -> Result<Self> {
        let assets = resolve_assets(cfg)?;
        let kv_mode_norm = resolve_kv_mode(&cfg.kv_mode, cfg.max_seq)?;

        if let Some(chunk) = cfg.prefill_chunk {
            let chunk_str = chunk.max(64).to_string();
            // SAFETY: invoked during engine initialization before worker threads run FFI.
            unsafe {
                std::env::set_var("FV51_PREFILL_CHUNK", chunk_str);
            }
        } else if std::env::var_os("FV51_PREFILL_CHUNK").is_none() {
            unsafe {
                std::env::set_var(
                    "FV51_PREFILL_CHUNK",
                    NEUTRINO_DEFAULT_PREFILL_CHUNK.to_string(),
                );
            }
        }

        let lib = Fv51Lib::load(&assets.dylib_path)?;
        let c_model = CString::new(assets.model_path.to_string_lossy().as_bytes())?;
        let c_metallib = CString::new(assets.metallib_path.to_string_lossy().as_bytes())?;
        let c_kv = CString::new(kv_mode_norm)?;

        let ctx = unsafe {
            (lib.fv51_create_ex)(
                c_model.as_ptr(),
                c_metallib.as_ptr(),
                cfg.max_seq as u32,
                c_kv.as_ptr(),
                if cfg.kv_blk_skip { 1 } else { 0 },
            )
        };
        if ctx.is_null() {
            bail!(
                "fv51_create_ex failed for '{}' (metallib='{}', kv='{kv_mode_norm}', max_seq={})",
                assets.model_path.display(),
                assets.metallib_path.display(),
                cfg.max_seq
            );
        }

        let kv_mode = unsafe {
            let p = (lib.fv51_get_kv_mode)(ctx);
            if p.is_null() {
                kv_mode_norm.to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        let kv_blk_skip = unsafe { (lib.fv51_get_kv_blk_skip)(ctx) != 0 };
        let kv_bytes = unsafe { (lib.fv51_kv_bytes)(ctx) };
        let load_time_s = unsafe { (lib.fv51_load_time_s)(ctx) };
        let mut resident_bytes = unsafe { (lib.fv51_resident_bytes)(ctx) };
        let has_mpp_cached = match lib.fv51_has_mpp {
            Some(f) => unsafe { f(ctx) != 0 },
            None => true,
        };

        let mut spec_loaded = false;
        if let Some(ref draft_path) = assets.draft_path {
            let c_spec = CString::new(draft_path.to_string_lossy().as_bytes())?;
            let rc = unsafe { (lib.fv51_load_spec)(ctx, c_spec.as_ptr()) };
            if rc == 0 {
                spec_loaded = true;
                resident_bytes = unsafe { (lib.fv51_resident_bytes)(ctx) };
            } else if !cfg.quiet {
                eprintln!(
                    "[neutrino] Warning: failed to load draft head '{}' (rc={rc}); continuing standalone",
                    draft_path.display()
                );
            }
        }

        let spec_enabled = spec_loaded && cfg.spec_enabled;
        unsafe {
            (lib.fv51_set_spec_enabled)(ctx, if spec_enabled { 1 } else { 0 });
        }

        let mut eng = Self {
            lib,
            ctx,
            assets,
            max_seq: cfg.max_seq,
            kv_mode,
            kv_blk_skip,
            kv_bytes,
            load_time_s,
            resident_bytes,
            spec_loaded,
            spec_enabled,
            prompt_lookup_enabled: cfg.prompt_lookup_enabled,
            has_mpp_cached,
            cached_ids: Vec::with_capacity(4096),
            snap_sys_ids: Vec::new(),
            snap_turn_ids: Vec::new(),
            scheduler: AdaSparkState::new(),
            spec_guard: SpecGainGuard::new(None),
            logits_buf: vec![0.0f32; NEUTRINO_VOCAB_SIZE],
            batch_logits_buf: vec![0.0f32; 16 * NEUTRINO_VOCAB_SIZE],
            batch_argmax_buf: [0u32; 16],
            batch_margins_buf: [0.0f32; 16],
            cb_tver: [0.0f32; 16],
            cb_ur64: [0.5f32; 64],
            cb_ub32: [0.5f32; 32],
            cb_toks: [0u32; 16],
            cb_par: [0i32; 16],
            cb_dep: [0u32; 16],
            cb_t1: [-1i32; 16],
            cb_rc: [-1.0f32; 16],
            cb_sl: [-1i32; 16],
            cb_sl_ids: vec![0u32; 32 * SHORTLIST_WIDTH],
            cb_sl_p: vec![0.0f32; 32 * SHORTLIST_WIDTH],
        };

        let skip_cal = std::env::var("NEUTRINO_NO_CALIBRATE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        if eng.spec_enabled && eng.max_seq >= 128 && !skip_cal {
            eng.calibrate_spec_costs(cfg.quiet);
        }

        if !cfg.quiet {
            let spec_tag = if eng.spec_loaded {
                if eng.has_mpp() {
                    "EAGLE-3 Tree16 + PromptLookup"
                } else {
                    "EAGLE-3 Tree8 + PromptLookup"
                }
            } else if eng.prompt_lookup_enabled {
                "PromptLookup"
            } else {
                "Standalone"
            };
            eprintln!(
                "[neutrino] {NEUTRINO_ATTRIBUTION} | kv={} ({:.1} MB, blk_skip={}) | ctx={} | spec={spec_tag} | phys={:.2} GB, res={:.2} GB | load={:.2}s",
                eng.kv_mode,
                eng.kv_bytes as f64 / (1024.0 * 1024.0),
                eng.kv_blk_skip,
                eng.max_seq,
                eng.phys_footprint_gb(),
                eng.resident_gb(),
                eng.load_time_s,
            );
        }

        Ok(eng)
    }

    /// Run a fast, chip-agnostic startup micro-calibration measuring this Apple Silicon GPU's
    /// actual `step_token(M=1)` and `verify_tree(M=2,4,8[,12])` latencies, seeding
    /// `AdaSparkState` and `SpecGainGuard`, and leaving the KV cache cleanly reset.
    ///
    /// Warms up Metal pipelines and mmap'd weights FIRST (via M=8 verify + M=2 verify + 2 plain
    /// steps) and uses minimum GPU execution times (`fv51_last_gpu_ms` / `fv51_last_verify_ms`
    /// plus fixed dispatch overhead) so cold page faults or OS jitter never distort ratios.
    fn calibrate_spec_costs(&mut self, quiet: bool) {
        // Diverse BPE token IDs spanning Neutrino-2's full 200K vocab (< TOK_MESSAGE_USER) so
        // MoE routing activates a realistic expert spread matching real English/code/math text.
        const CAL_IDS: [u32; 48] = [
            1334, 3828, 4115, 149878, 151679, 159852, 70849, 66373, 18421, 92410, 44120, 128904,
            7823, 163410, 31902, 114205, 55812, 174920, 22410, 88315, 139402, 11904, 182311, 47290,
            61204, 142890, 9512, 168432, 36781, 105420, 73819, 191024, 15420, 121908, 52340,
            156780, 28910, 96420, 134510, 8210, 178920, 41230, 67890, 147210, 19820, 112340, 84510,
            162390,
        ];
        const STEP_DISPATCH_MS: f64 = 0.8;
        const VERIFY_DISPATCH_MS: f64 = 0.6;

        let t_cal0 = Instant::now();
        self.reset_cache();
        if self.prefill_tokens(&CAL_IDS[..32], false).is_err() {
            self.reset_cache();
            return;
        }
        // 1. Warm up pipelines and page in mmap'd weights BEFORE timing anything
        let _ = self.verify_tree_raw(&CAL_IDS[8..16], None, false);
        let _ = self.verify_tree_raw(&CAL_IDS[8..10], None, false);
        if self.step_token(CAL_IDS[32], false).is_err()
            || self.step_token(CAL_IDS[33], false).is_err()
        {
            self.reset_cache();
            return;
        }

        // 2. Measure clean M=1 step latency (min of 3 GPU times + dispatch overhead)
        let mut t1_best = f64::INFINITY;
        for i in 0..3 {
            let t0 = Instant::now();
            if self.step_token(CAL_IDS[34 + i], false).is_err() {
                self.reset_cache();
                return;
            }
            let wall = t0.elapsed().as_secs_f64() * 1000.0;
            let gpu = self.last_gpu_ms();
            let sample = if gpu > 1.0 {
                (gpu + STEP_DISPATCH_MS).min(wall)
            } else {
                wall
            };
            if sample < t1_best {
                t1_best = sample;
            }
        }

        // 3. Measure verify_tree(M) at M = 2, 4, 8 [, 12] (min of 2 clean samples with physical
        // upper-bound filtering so transient external GPU load can never corrupt the ratio curve).
        let widths: &[usize] = if self.has_mpp() {
            &[2, 4, 8, 12]
        } else {
            &[2, 4, 8]
        };
        let mut measured = Vec::with_capacity(widths.len());
        for &m in widths {
            let max_plausible_ms = t1_best * (1.35 + 0.52 * (m as f64));
            let mut v_best = f64::INFINITY;
            for rep in 0..3 {
                let off = 14 + (rep % 2) * 6;
                let t0 = Instant::now();
                if self.verify_tree_raw(&CAL_IDS[off..off + m], None, false).is_ok() {
                    let wall = t0.elapsed().as_secs_f64() * 1000.0;
                    let gpu = self.last_verify_ms();
                    let sample = if gpu > 1.0 {
                        (gpu + VERIFY_DISPATCH_MS).min(wall)
                    } else {
                        wall
                    };
                    if sample < v_best {
                        v_best = sample;
                    }
                    // Two clean samples are enough; only take a 3rd retry if a spike occurred
                    if rep >= 1 && v_best <= max_plausible_ms {
                        break;
                    }
                }
            }
            if v_best.is_finite() && v_best <= max_plausible_ms {
                measured.push((m, v_best));
            }
        }

        // Re-check M=1 once after verify sweeps (guards against early cold-cache skew)
        let t0 = Instant::now();
        if self.step_token(CAL_IDS[38], false).is_ok() {
            let wall = t0.elapsed().as_secs_f64() * 1000.0;
            let gpu = self.last_gpu_ms();
            let sample = if gpu > 1.0 {
                (gpu + STEP_DISPATCH_MS).min(wall)
            } else {
                wall
            };
            if sample < t1_best {
                t1_best = sample;
            }
        }

        // 4. Measure one draft step cost
        let mut draft_step_ms: Option<f64> = None;
        let mut dummy_rng = Rng64::new(1);
        if let Ok(Some(dres)) = self.draft_eagle3_tree(
            CAL_IDS[39],
            4,
            false,
            SamplingParams::default(),
            false,
            &mut dummy_rng,
        ) && dres.draft_ms > 0.0
        {
            draft_step_ms = Some(dres.draft_ms / (dres.n_steps.max(1) as f64));
        }

        // Only apply calibration if measured R(2) is physically plausible (>= 1.25x)
        let r2_ok = measured
            .first()
            .is_some_and(|&(m, v)| m == 2 && t1_best > 1.0 && (v / t1_best) >= 1.25);
        if r2_ok && t1_best.is_finite() {
            self.scheduler
                .apply_calibration(t1_best, &measured, draft_step_ms);
            self.spec_guard = SpecGainGuard::new(Some(t1_best));
        }
        self.reset_cache();

        if !quiet && self.scheduler.calibrated {
            let r2 = self.scheduler.cal_ratio_table[1];
            let r4 = self.scheduler.cal_ratio_table[3];
            let r8 = self.scheduler.cal_ratio_table[7];
            let r16 = self.scheduler.cal_ratio_table[15];
            eprintln!(
                "[neutrino] chip-cal ({:.0}ms): t1={:.1}ms | R(2/4/8/16)={:.2}/{:.2}/{:.2}/{:.2}x | draft={:.2}ms",
                t_cal0.elapsed().as_secs_f64() * 1000.0,
                t1_best,
                r2,
                r4,
                r8,
                r16,
                self.scheduler.t_draft_ema,
            );
        }
    }

    // ---- Introspection & health ----

    pub fn get_pos(&self) -> u32 {
        unsafe { (self.lib.fv51_get_pos)(self.ctx) }
    }

    pub fn has_spec(&self) -> bool {
        self.spec_loaded && unsafe { (self.lib.fv51_has_spec)(self.ctx) != 0 }
    }

    pub fn has_mpp(&self) -> bool {
        self.has_mpp_cached
    }

    pub fn has_snapshots(&self) -> bool {
        self.lib.fv51_snapshot_save.is_some()
            && self.lib.fv51_snapshot_restore.is_some()
            && self.lib.fv51_snapshot_pos.is_some()
    }

    pub fn set_spec_enabled(&mut self, enabled: bool) {
        self.spec_enabled = enabled && self.spec_loaded;
        unsafe {
            (self.lib.fv51_set_spec_enabled)(self.ctx, if self.spec_enabled { 1 } else { 0 });
        }
    }

    pub fn set_kv_blk_skip(&mut self, enabled: bool) -> bool {
        unsafe {
            (self.lib.fv51_set_kv_blk_skip)(self.ctx, if enabled { 1 } else { 0 });
            self.kv_blk_skip = (self.lib.fv51_get_kv_blk_skip)(self.ctx) != 0;
        }
        self.kv_blk_skip
    }

    pub fn phys_footprint_bytes(&self) -> u64 {
        unsafe { (self.lib.fv51_phys_footprint)() }
    }

    pub fn phys_footprint_gb(&self) -> f64 {
        self.phys_footprint_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn resident_gb(&self) -> f64 {
        self.resident_bytes as f64 / 1e9
    }

    pub fn gpu_mem_bytes(&self) -> Option<(u64, u64)> {
        let f = self.lib.fv51_gpu_mem?;
        let mut alloc = 0u64;
        let mut budget = 0u64;
        unsafe { f(self.ctx, &mut alloc, &mut budget) };
        Some((alloc, budget))
    }

    pub fn is_poisoned(&self) -> bool {
        self.lib
            .fv51_is_poisoned
            .is_some_and(|f| unsafe { f(self.ctx) != 0 })
    }

    pub fn last_error(&self) -> String {
        let Some(f) = self.lib.fv51_last_error else {
            return String::new();
        };
        unsafe {
            let p = f(self.ctx);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn try_recover(&mut self, timeout_s: f64) -> bool {
        if !self.is_poisoned() {
            return true;
        }
        let Some(f) = self.lib.fv51_try_recover else {
            return false;
        };
        let ok = unsafe { f(self.ctx, timeout_s) == 0 };
        if ok {
            self.cached_ids.clear();
            self.snap_sys_ids.clear();
            self.snap_turn_ids.clear();
        }
        ok
    }

    fn native_err(&self, what: &str) -> anyhow::Error {
        let detail = self.last_error();
        let poisoned = if self.is_poisoned() {
            " [GPU context poisoned]"
        } else {
            ""
        };
        if detail.is_empty() {
            anyhow!("{what}{poisoned}")
        } else {
            anyhow!("{what}: {detail}{poisoned}")
        }
    }

    pub fn last_gpu_ms(&self) -> f64 {
        unsafe { (self.lib.fv51_last_gpu_ms)(self.ctx) }
    }

    pub fn last_draft_ms(&self) -> f64 {
        unsafe { (self.lib.fv51_last_draft_ms)(self.ctx) }
    }

    pub fn last_verify_ms(&self) -> f64 {
        unsafe { (self.lib.fv51_last_verify_ms)(self.ctx) }
    }

    fn last_margin(&self) -> f64 {
        self.lib
            .fv51_last_margin
            .map_or(5.0, |f| unsafe { f(self.ctx) })
    }

    fn last_verify_margins(&mut self, m: usize) -> &[f32] {
        let m = m.min(16);
        if let Some(f) = self.lib.fv51_last_verify_margins {
            unsafe { f(self.ctx, self.batch_margins_buf.as_mut_ptr(), m as u32) };
        } else {
            self.batch_margins_buf[..m].fill(5.0);
        }
        &self.batch_margins_buf[..m]
    }

    fn last_verify_avg_unique_experts(&self) -> f64 {
        self.lib
            .fv51_last_verify_avg_unique_experts
            .map_or(8.0, |f| unsafe { f(self.ctx) })
    }

    pub fn cached_len(&self) -> usize {
        self.cached_ids.len()
    }

    // ---- KV cache & snapshot primitives ----

    pub fn reset_cache(&mut self) {
        unsafe {
            (self.lib.fv51_reset_cache)(self.ctx);
        }
        self.cached_ids.clear();
    }

    pub fn snapshot_save(&mut self, slot: u32, full_global: bool) -> bool {
        let Some(f) = self.lib.fv51_snapshot_save else {
            return false;
        };
        unsafe { f(self.ctx, slot, if full_global { 1 } else { 0 }) == 0 }
    }

    pub fn snapshot_restore(&mut self, slot: u32) -> bool {
        let Some(f) = self.lib.fv51_snapshot_restore else {
            return false;
        };
        unsafe { f(self.ctx, slot) == 0 }
    }

    pub fn snapshot_clear(&mut self, slot: i32) {
        if let Some(f) = self.lib.fv51_snapshot_clear {
            unsafe { f(self.ctx, slot) };
        }
        if slot < 0 || slot == 0 {
            self.snap_sys_ids.clear();
        }
        if slot < 0 || slot == 1 {
            self.snap_turn_ids.clear();
        }
    }

    pub fn snapshot_pos(&self, slot: u32) -> u32 {
        self.lib
            .fv51_snapshot_pos
            .map_or(0, |f| unsafe { f(self.ctx, slot) })
    }

    // ---- Low-level Metal step / prefill / verify / draft calls ----

    pub fn prefill_tokens(&mut self, tokens: &[u32], need_logits: bool) -> Result<u32> {
        if tokens.is_empty() {
            bail!("prefill_tokens called with empty token slice");
        }
        let lptr = if need_logits {
            self.logits_buf.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let tok = unsafe {
            (self.lib.fv51_prefill_tokens)(self.ctx, tokens.as_ptr(), tokens.len() as u32, lptr)
        };
        if tok < 0 {
            return Err(self.native_err(&format!(
                "fv51_prefill_tokens failed (pos={}, n={}, max_seq={})",
                self.get_pos(),
                tokens.len(),
                self.max_seq
            )));
        }
        Ok(tok as u32)
    }

    pub fn step_token(&mut self, token_id: u32, need_logits: bool) -> Result<u32> {
        let lptr = if need_logits {
            self.logits_buf.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let tok = unsafe { (self.lib.fv51_step_token)(self.ctx, token_id, lptr) };
        if tok < 0 {
            return Err(self.native_err(&format!(
                "fv51_step_token failed (pos={}, max_seq={})",
                self.get_pos(),
                self.max_seq
            )));
        }
        Ok(tok as u32)
    }

    fn verify_tree_raw(
        &mut self,
        tokens: &[u32],
        parents: Option<&[i32]>,
        need_logits: bool,
    ) -> Result<usize> {
        let m = tokens.len();
        if m == 0 || m > 16 {
            bail!("fv51_verify_tree requires 1 <= M <= 16, got {m}");
        }
        let par_ptr = match parents {
            Some(p) => {
                debug_assert_eq!(p.len(), m);
                p.as_ptr()
            }
            None => ptr::null(),
        };
        let lptr = if need_logits {
            self.batch_logits_buf.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let rc = unsafe {
            (self.lib.fv51_verify_tree)(
                self.ctx,
                tokens.as_ptr(),
                par_ptr,
                m as u32,
                self.batch_argmax_buf.as_mut_ptr(),
                lptr,
            )
        };
        if rc != 0 {
            return Err(self.native_err(&format!(
                "fv51_verify_tree failed (pos={}, M={m}, max_seq={})",
                self.get_pos(),
                self.max_seq
            )));
        }
        Ok(m)
    }

    fn commit_tree_path_raw(&mut self, path: &[u32]) -> Result<()> {
        let rc = unsafe {
            (self.lib.fv51_commit_tree_path)(self.ctx, path.as_ptr(), path.len() as u32)
        };
        if rc != 0 {
            return Err(self.native_err(&format!("fv51_commit_tree_path failed (path={path:?})")));
        }
        Ok(())
    }

    fn draft_eagle3_tree(
        &mut self,
        anchor_tok: u32,
        k_cap: usize,
        allow_branch: bool,
        sampling: SamplingParams,
        is_backoff_probe: bool,
        rng: &mut Rng64,
    ) -> Result<Option<DraftTreeResult>> {
        let use16 = self.has_mpp() && self.lib.fv51_eagle3_draft_tree16.is_some();
        let (fn_ptr, m_cap, sl_cap) = if use16 {
            (self.lib.fv51_eagle3_draft_tree16.unwrap(), 16usize, 32usize)
        } else if let Some(f8) = self.lib.fv51_eagle3_draft_tree {
            (f8, 8usize, 16usize)
        } else {
            return Ok(None);
        };

        let ctx_len = self.cached_ids.len();
        for m in 1..=m_cap {
            self.cb_tver[m - 1] = self.scheduler.predict_verify_ms(m, ctx_len) as f32;
        }
        let probe_depth = if self.scheduler.predict_verify_ratio(3, ctx_len) >= 2.1 {
            4usize
        } else {
            2usize
        };
        let max_depth = k_cap
            .min(if is_backoff_probe { probe_depth } else { m_cap - 1 })
            .max(1);
        let eff_k_cap = k_cap.min(m_cap - 1).max(1);
        let need_sl = !sampling.is_greedy();

        let (ur_ptr, ub_ptr) = if need_sl {
            let n_ur = if use16 { 64 } else { 32 };
            let n_ub = if use16 { 32 } else { 16 };
            for v in &mut self.cb_ur64[..n_ur] {
                *v = rng.next_f32();
            }
            for v in &mut self.cb_ub32[..n_ub] {
                *v = rng.next_f32();
            }
            (self.cb_ur64.as_ptr(), self.cb_ub32.as_ptr())
        } else {
            (ptr::null(), ptr::null())
        };

        let (sl_ids_ptr, sl_p_ptr) = if need_sl {
            (self.cb_sl_ids.as_mut_ptr(), self.cb_sl_p.as_mut_ptr())
        } else {
            (ptr::null_mut(), ptr::null_mut())
        };

        let mut out_m = 0u32;
        let mut out_steps = 1u32;
        let mut out_s0_conf = 0.0f32;
        let mut out_exp_tps = 0.0f32;

        let rc = unsafe {
            fn_ptr(
                self.ctx,
                anchor_tok,
                max_depth as u32,
                eff_k_cap as u32,
                if allow_branch { 1 } else { 0 },
                if need_sl { sampling.temperature } else { 0.0 },
                sampling.top_p,
                if need_sl { 1 } else { 0 },
                self.cb_tver.as_ptr(),
                self.scheduler.cal_a.as_ptr(),
                self.scheduler.cal_b.as_ptr(),
                self.scheduler.draft_step_cost_ms(1),
                self.scheduler.draft_step_cost_ms(2),
                self.scheduler.min_steady_gain,
                self.scheduler.min_steady_k1,
                ur_ptr,
                ub_ptr,
                &mut out_m,
                &mut out_steps,
                &mut out_s0_conf,
                &mut out_exp_tps,
                self.cb_toks.as_mut_ptr(),
                self.cb_par.as_mut_ptr(),
                self.cb_dep.as_mut_ptr(),
                self.cb_t1.as_mut_ptr(),
                self.cb_rc.as_mut_ptr(),
                self.cb_sl.as_mut_ptr(),
                sl_ids_ptr,
                sl_p_ptr,
            )
        };
        if rc != 0 {
            return Err(self.native_err(&format!(
                "fv51_eagle3_draft_tree failed (pos={}, rc={rc})",
                self.get_pos()
            )));
        }

        let draft_ms = self.last_draft_ms();
        let n_steps = (out_steps as usize).max(1);
        let m_tree = (out_m as usize).min(m_cap);

        if m_tree <= 1 {
            return Ok(Some(DraftTreeResult {
                tree_tokens: Vec::new(),
                tree_parents: Vec::new(),
                node_q_maps: Vec::new(),
                node_raw_confs: Vec::new(),
                node_top1_child: Vec::new(),
                node_depths: Vec::new(),
                draft_ms,
                step0_conf: out_s0_conf,
                n_steps,
            }));
        }

        let node_q_maps = if need_sl {
            let mut maps = Vec::with_capacity(m_tree);
            for i in 0..m_tree {
                let slot = self.cb_sl[i];
                if slot >= 0 && (slot as usize) < sl_cap {
                    let base = (slot as usize) * SHORTLIST_WIDTH;
                    let mut map = HashMap::new();
                    for j in 0..SHORTLIST_WIDTH {
                        let p = self.cb_sl_p[base + j];
                        if p > 0.0 {
                            map.insert(self.cb_sl_ids[base + j], p);
                        }
                    }
                    maps.push(Some(map));
                } else {
                    maps.push(None);
                }
            }
            maps
        } else {
            Vec::new()
        };

        Ok(Some(DraftTreeResult {
            tree_tokens: self.cb_toks[..m_tree].to_vec(),
            tree_parents: self.cb_par[..m_tree].to_vec(),
            node_q_maps,
            node_raw_confs: (0..m_tree)
                .map(|i| {
                    let c = self.cb_rc[i];
                    if c >= 0.0 { Some(c) } else { None }
                })
                .collect(),
            node_top1_child: self.cb_t1[..m_tree].to_vec(),
            node_depths: self.cb_dep[..m_tree].iter().map(|&d| d as usize).collect(),
            draft_ms,
            step0_conf: out_s0_conf,
            n_steps,
        }))
    }

    // ---- High-level Prefill (with In-Memory KV Prefix Snapshot Cache) ----

    /// Prefill `prompt_ids`, reusing live KV cache or in-memory snapshots (slot 0 system/tool
    /// prefix, slot 1 turn checkpoint) whenever possible.
    ///
    /// Returns `(first_generated_token, prefill_seconds, cached_tokens_reused)`.
    pub fn prefill_cached(
        &mut self,
        prompt_ids: &[u32],
        sys_prefix_len: usize,
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(u32, f64, usize)> {
        self.prefill_cached_ex(prompt_ids, sys_prefix_len, sampling, rng, true)
    }

    /// Variant of [`Self::prefill_cached`] that can suppress overwriting KV snapshots
    /// (`allow_snapshot_write = false`) for auxiliary side-requests (e.g. Claude Code
    /// title/safety probes) so the active conversation's 8K–32K KV slots remain intact.
    pub fn prefill_cached_ex(
        &mut self,
        prompt_ids: &[u32],
        sys_prefix_len: usize,
        sampling: SamplingParams,
        rng: &mut Rng64,
        allow_snapshot_write: bool,
    ) -> Result<(u32, f64, usize)> {
        if prompt_ids.is_empty() {
            bail!("Cannot prefill an empty prompt");
        }
        if prompt_ids.len() >= self.max_seq {
            bail!(
                "Prompt length {} exceeds Neutrino-2 max_seq {}",
                prompt_ids.len(),
                self.max_seq
            );
        }
        if self.is_poisoned() && !self.try_recover(15.0) {
            bail!("Neutrino-2 Metal context is poisoned and could not recover");
        }

        let p_len = prompt_ids.len();
        let live_pos = self.get_pos() as usize;

        // Pick best prefix match among live cache, slot 1 (turn snapshot), and slot 0 (system snapshot)
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CacheSrc {
            Cold,
            Live,
            SnapTurn,
            SnapSys,
        }
        let mut best_src = CacheSrc::Cold;
        let mut best_len = 0usize;

        if !self.cached_ids.is_empty()
            && self.cached_ids.len() == live_pos
            && self.cached_ids.len() < p_len
            && prompt_ids.starts_with(&self.cached_ids)
        {
            best_src = CacheSrc::Live;
            best_len = self.cached_ids.len();
        }

        if self.has_snapshots() {
            let t_len = self.snap_turn_ids.len();
            if t_len > best_len
                && t_len < p_len
                && self.snapshot_pos(1) as usize == t_len
                && prompt_ids.starts_with(&self.snap_turn_ids)
            {
                best_src = CacheSrc::SnapTurn;
                best_len = t_len;
            }
            let s_len = self.snap_sys_ids.len();
            if s_len > best_len
                && s_len < p_len
                && self.snapshot_pos(0) as usize == s_len
                && prompt_ids.starts_with(&self.snap_sys_ids)
            {
                best_src = CacheSrc::SnapSys;
                best_len = s_len;
            }
        }

        let mut cached_hit = 0usize;
        match best_src {
            CacheSrc::Live => {
                cached_hit = best_len;
            }
            CacheSrc::SnapTurn => {
                if self.snapshot_restore(1) && self.get_pos() as usize == self.snap_turn_ids.len() {
                    self.cached_ids = self.snap_turn_ids.clone();
                    cached_hit = self.cached_ids.len();
                } else {
                    self.reset_cache();
                    self.scheduler.reset_turn_calibration(sampling.temperature);
                }
            }
            CacheSrc::SnapSys => {
                if self.snapshot_restore(0) && self.get_pos() as usize == self.snap_sys_ids.len() {
                    self.cached_ids = self.snap_sys_ids.clone();
                    cached_hit = self.cached_ids.len();
                } else {
                    self.reset_cache();
                    self.scheduler.reset_turn_calibration(sampling.temperature);
                }
            }
            CacheSrc::Cold => {
                self.reset_cache();
                self.scheduler.reset_turn_calibration(sampling.temperature);
            }
        }

        let need_logits = !sampling.is_greedy();
        let t0 = Instant::now();

        // Save slot 0 (full global system/tool prefix snapshot) when crossing `sys_prefix_len`
        let new_tokens = &prompt_ids[cached_hit..];
        let argmax_tok = if allow_snapshot_write
            && self.has_snapshots()
            && sys_prefix_len >= 64
            && sys_prefix_len <= 28_672
            && sys_prefix_len < p_len
            && cached_hit < sys_prefix_len
            && self.snap_sys_ids != prompt_ids[..sys_prefix_len]
        {
            let cut = sys_prefix_len - cached_hit;
            let part_a = &new_tokens[..cut];
            let part_b = &new_tokens[cut..];
            let _ = self.prefill_tokens(part_a, false)?;
            self.cached_ids.extend_from_slice(part_a);
            if self.snapshot_save(0, true) {
                self.snap_sys_ids = self.cached_ids.clone();
            }
            self.prefill_with_turn_snapshot(part_b, need_logits, allow_snapshot_write)?
        } else {
            self.prefill_with_turn_snapshot(new_tokens, need_logits, allow_snapshot_write)?
        };

        let first_tok = if need_logits {
            sample_sparse_logits(&self.logits_buf, sampling, rng)
        } else {
            argmax_tok
        };

        let elapsed = t0.elapsed().as_secs_f64();
        Ok((first_tok, elapsed, cached_hit))
    }

    /// Prefill `tokens` and save a lightweight turn checkpoint in snapshot slot 1 (just before
    /// a trailing `<|message_model|><|content_text|>` opener when present, matching Fermion).
    fn prefill_with_turn_snapshot(
        &mut self,
        tokens: &[u32],
        need_logits: bool,
        allow_snapshot_write: bool,
    ) -> Result<u32> {
        let has_opener = tokens.len() >= 3
            && tokens[tokens.len() - 2] == TOK_MESSAGE_MODEL
            && tokens[tokens.len() - 1] == TOK_CONTENT_TEXT;

        // Only split before the 2-token assistant opener on longer prompts (>= 128 tokens)
        // where saving a turn snapshot amortizes the extra prefill dispatch; short prompts
        // run faster in a single shot and avoid mid-block KV seal shifts.
        if allow_snapshot_write && self.has_snapshots() && has_opener && tokens.len() >= 128 {
            let cut = tokens.len() - 2;
            let _ = self.prefill_tokens(&tokens[..cut], false)?;
            self.cached_ids.extend_from_slice(&tokens[..cut]);
            if self.cached_ids.len() >= 8 && self.snapshot_save(1, false) {
                self.snap_turn_ids = self.cached_ids.clone();
            }
            let tok = self.prefill_tokens(&tokens[cut..], need_logits)?;
            self.cached_ids.extend_from_slice(&tokens[cut..]);
            Ok(tok)
        } else {
            let tok = self.prefill_tokens(tokens, need_logits)?;
            self.cached_ids.extend_from_slice(tokens);
            if allow_snapshot_write
                && self.has_snapshots()
                && self.cached_ids.len() >= 8
                && self.snapshot_save(1, false)
            {
                self.snap_turn_ids = self.cached_ids.clone();
            }
            Ok(tok)
        }
    }

    // ---- High-level Speculative Decode Loop (Prompt-Lookup + EAGLE-3 Tree16/Tree8) ----

    /// Decode up to `max_tokens` tokens starting from `first_tok` (returned by `prefill_cached`),
    /// invoking `on_token(tok_id)` as each token is committed.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_tokens<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_spec: bool,
        stop_on_eos: bool,
        eos_ids: &[u32],
        sampling: SamplingParams,
        rng: &mut Rng64,
        mut on_token: F,
    ) -> Result<NeutrinoDecodeStats>
    where
        F: FnMut(u32) -> bool, // return `false` to stop early (e.g. custom stop sequence / dropped receiver)
    {
        let mut stats = NeutrinoDecodeStats {
            tokens: Vec::with_capacity(max_tokens.min(4096)),
            ..Default::default()
        };
        if max_tokens == 0 {
            return Ok(stats);
        }

        if stop_on_eos && eos_ids.contains(&first_tok) {
            stats.hit_eos = true;
            return Ok(stats);
        }
        stats.tokens.push(first_tok);
        if !on_token(first_tok) || stats.tokens.len() >= max_tokens {
            return Ok(stats);
        }

        let t0 = Instant::now();
        let need_logits = !sampling.is_greedy();
        let max_k_hw = if self.has_mpp() { 15usize } else { 7usize };
        let allow_eagle3 = use_spec && self.has_spec() && self.spec_enabled;
        let allow_pl = use_spec && self.prompt_lookup_enabled;
        let is_quant_kv = self.kv_mode != "fp16";

        self.spec_guard.reset_request();

        let mut anchor_tok = first_tok;
        let mut pl_fail_cooldown: usize = 0;

        // Margin-aware neural backoff state (tuned for Apple Silicon verify cost curves)
        let mut margin_ema = 5.0f64;
        let mut high_margin_streak = 0usize;
        let mut draft_win_ema = 0.72f64;
        let mut fail_streak = 0usize;
        let mut skip_n = 0usize;
        let mut skip_left = 0usize;
        let mut defer_cnt = 0usize;

        while stats.tokens.len() < max_tokens {
            let iter_t0 = Instant::now();
            let room_ctx = self.max_seq.saturating_sub(self.cached_ids.len() + 2);
            if room_ctx == 0 {
                break;
            }
            let remaining = max_tokens - stats.tokens.len();
            let mut k_cap = max_k_hw.min(remaining.saturating_sub(1)).min(room_ctx);
            let mut can_spec = k_cap >= 1 && (allow_eagle3 || allow_pl);

            // Fermion-KV dual seal-boundary guard: never span sliding (64*b) or global (4 + 128*b)
            // block seals in a single verify_tree call (preserves 100% lossless greedy parity!).
            if can_spec && is_quant_kv {
                let cur_pos = self.cached_ids.len();
                let rem_sl = 64 - (cur_pos % 64);
                let rem_gl = if cur_pos >= 4 {
                    128 - ((cur_pos - 4) % 128)
                } else {
                    132 - cur_pos
                };
                k_cap = k_cap.min(rem_sl.saturating_sub(1)).min(rem_gl.saturating_sub(1));
                if k_cap == 0 {
                    can_spec = false;
                }
            }

            // Skip doomed 1-draft-token verifies on chips where R(2) >= 1.75x (e.g. M1 Pro R(2)=1.96x)
            if can_spec
                && k_cap == 1
                && self.scheduler.predict_verify_ratio(2, self.cached_ids.len()) >= 1.75
            {
                can_spec = false;
            }

            // Measured-gain safety guard for long high-entropy runs
            if can_spec && self.spec_guard.blocked() {
                can_spec = false;
            }

            // Fast plain-step path when speculation is disabled, capped out, or guarded
            if !can_spec {
                let step_t0 = Instant::now();
                let argmax_tok = self.step_token(anchor_tok, need_logits)?;
                let step_wall_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                let last_m = self.last_margin();
                self.cached_ids.push(anchor_tok);
                self.scheduler
                    .observe_latency(1, self.cached_ids.len(), step_wall_ms, None, Some(8.0));
                self.spec_guard
                    .note_plain(iter_t0.elapsed().as_secs_f64() * 1000.0);
                stats.steps += 1;
                stats.plain_steps += 1;

                let nxt = if need_logits {
                    sample_sparse_logits(&self.logits_buf, sampling, rng)
                } else {
                    argmax_tok
                };
                if nxt < TOK_MESSAGE_USER {
                    margin_ema = 0.75 * margin_ema + 0.25 * last_m.min(8.0);
                    high_margin_streak = if last_m >= 5.0 {
                        high_margin_streak + 1
                    } else {
                        0
                    };
                }
                if stop_on_eos && eos_ids.contains(&nxt) {
                    stats.hit_eos = true;
                    break;
                }
                stats.tokens.push(nxt);
                if !on_token(nxt) {
                    break;
                }
                anchor_tok = nxt;
                continue;
            }

            // 1. Hybrid Rust Prompt-Lookup probe (< 0.01 ms CPU) BEFORE calling EAGLE-3!
            // When EAGLE-3 is active, require a unanimous >= 8-token verbatim suffix match so
            // short 3..5-gram collisions never hijack high-acceptance neural tree drafting.
            let pl_clean = pl_fail_cooldown == 0;
            let pl_hit = if allow_pl {
                if allow_eagle3 {
                    build_strict_suffix_tree(&self.cached_ids, anchor_tok, k_cap, 8, pl_clean)
                } else {
                    build_prompt_lookup_tree(&self.cached_ids, anchor_tok, k_cap, pl_clean)
                }
            } else {
                None
            };

            let mut v_toks: Vec<u32> = Vec::new();
            let mut v_parents: Vec<i32> = Vec::new();
            let mut v_q_maps: Vec<Option<HashMap<u32, f32>>> = Vec::new();
            let mut v_raw_confs: Vec<Option<f32>> = Vec::new();
            let mut v_top1_child: Vec<i32> = Vec::new();
            let mut v_depths: Vec<usize> = Vec::new();
            let mut is_prompt_lookup = false;
            let mut obs_draft_ms: Option<f64> = None;
            let mut step0_conf_val = 1.0f32;
            let mut ran_eagle3 = false;

            if let Some((pl_toks, pl_pars)) = pl_hit {
                let m = pl_toks.len();
                v_toks = pl_toks;
                v_parents = pl_pars;
                if need_logits {
                    v_q_maps = vec![None; m]; // point-mass q(x) = 1.0 (lossless under temp > 0)
                }
                is_prompt_lookup = true;
            } else if allow_eagle3 {
                if skip_n == 0
                    && stats.tokens.len() >= 6
                    && margin_ema < 2.5
                    && high_margin_streak == 0
                    && fail_streak >= 1
                {
                    skip_n = 4;
                    skip_left = 4;
                    defer_cnt = 0;
                }
                let deep_prose = (fail_streak >= 3 && margin_ema < 3.4)
                    || (draft_win_ema < 0.35 && margin_ema < 3.4);
                let wake_high_cert =
                    (high_margin_streak >= 2 && margin_ema >= 3.8) || margin_ema >= 4.2;
                let defer_low_cert = skip_n >= 2
                    && margin_ema < (if deep_prose { 3.2 } else { 2.5 })
                    && high_margin_streak == 0
                    && defer_cnt < (if deep_prose { 3 * skip_n } else { skip_n });

                if skip_left > 0 && !wake_high_cert {
                    skip_left -= 1;
                } else if skip_left == 0 && defer_low_cert {
                    defer_cnt += 1;
                } else {
                    if skip_left > 0 && wake_high_cert {
                        skip_left = 0;
                    }
                    defer_cnt = 0;
                    let greedy_branch = std::env::var("NEUTRINO_GREEDY_BRANCH")
                        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
                        .unwrap_or(false);
                    let allow_branch = (skip_n < 4) && (k_cap >= 3) && (need_logits || greedy_branch);
                    if let Some(dres) = self.draft_eagle3_tree(
                        anchor_tok,
                        k_cap,
                        allow_branch,
                        sampling,
                        skip_n >= 4,
                        rng,
                    )? {
                        ran_eagle3 = true;
                        obs_draft_ms = Some(dres.draft_ms / (dres.n_steps as f64));
                        step0_conf_val = dres.step0_conf;
                        if dres.tree_tokens.len() > 1 {
                            v_toks = dres.tree_tokens;
                            v_parents = dres.tree_parents;
                            v_q_maps = dres.node_q_maps;
                            v_raw_confs = dres.node_raw_confs;
                            v_top1_child = dres.node_top1_child;
                            v_depths = dres.node_depths;
                        }
                    }
                }
            }

            // Fallback to single plain `fv51_step_token` if drafter declined to speculate
            if v_toks.len() <= 1 {
                if ran_eagle3 {
                    draft_win_ema *= 0.80;
                    fail_streak += 1;
                    if (fail_streak >= 2 && margin_ema < 3.0)
                        || (step0_conf_val < 0.45 && margin_ema < 2.6)
                        || (draft_win_ema < 0.35 && margin_ema < 3.0)
                    {
                        skip_n = if skip_n == 0 { 2 } else { (skip_n * 2).min(8) };
                        skip_left = skip_n;
                        defer_cnt = 0;
                    }
                }
                let step_t0 = Instant::now();
                let argmax_tok = self.step_token(anchor_tok, need_logits)?;
                let step_wall_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                let last_m = self.last_margin();
                self.cached_ids.push(anchor_tok);
                self.scheduler.observe_latency(
                    1,
                    self.cached_ids.len(),
                    step_wall_ms,
                    obs_draft_ms,
                    Some(8.0),
                );
                let iter_ms = iter_t0.elapsed().as_secs_f64() * 1000.0;
                if ran_eagle3 {
                    self.spec_guard.note_spec(iter_ms, 1);
                } else {
                    self.spec_guard.note_plain(iter_ms);
                }
                stats.steps += 1;
                stats.plain_steps += 1;

                let nxt = if need_logits {
                    sample_sparse_logits(&self.logits_buf, sampling, rng)
                } else {
                    argmax_tok
                };
                if nxt < TOK_MESSAGE_USER {
                    margin_ema = 0.75 * margin_ema + 0.25 * last_m.min(8.0);
                    high_margin_streak = if last_m >= 5.0 {
                        high_margin_streak + 1
                    } else {
                        0
                    };
                }
                if stop_on_eos && eos_ids.contains(&nxt) {
                    stats.hit_eos = true;
                    break;
                }
                stats.tokens.push(nxt);
                if !on_token(nxt) {
                    break;
                }
                anchor_tok = nxt;
                continue;
            }

            // 2. Verify proposed tree in a single GPU forward pass (`fv51_verify_tree`)
            let m_ver = v_toks.len();
            let k_drafted = m_ver - 1;
            let is_linear = v_parents.iter().enumerate().all(|(i, &p)| p == (i as i32) - 1);
            let ver_t0 = Instant::now();
            self.verify_tree_raw(
                &v_toks,
                if is_linear { None } else { Some(&v_parents) },
                need_logits,
            )?;
            let verify_wall_ms = ver_t0.elapsed().as_secs_f64() * 1000.0;
            let u_emp = self.last_verify_avg_unique_experts();

            // 3. Exact lossless verification (greedy or multi-child probabilistic)
            let (emitted, win_path, n_acc_draft) = if !need_logits {
                verify_tree_greedy_lossless(
                    &v_toks,
                    &v_parents,
                    &self.batch_argmax_buf[..m_ver],
                )
            } else {
                verify_tree_probabilistic_lossless(
                    &v_toks,
                    &v_parents,
                    &self.batch_logits_buf,
                    NEUTRINO_VOCAB_SIZE,
                    &v_q_maps,
                    sampling.temperature,
                    sampling.top_p,
                    rng,
                )
            };

            // 4. Online calibration & backoff telemetry updates (zero heap allocation)
            let mut vmargins = [5.0f32; 16];
            vmargins[..m_ver].copy_from_slice(self.last_verify_margins(m_ver));
            for (j_m, &v_idx) in win_path.iter().enumerate() {
                if emitted[j_m] < TOK_MESSAGE_USER {
                    let mvf = vmargins[v_idx as usize] as f64;
                    margin_ema = 0.75 * margin_ema + 0.25 * mvf.min(8.0);
                    high_margin_streak = if mvf >= 5.0 {
                        high_margin_streak + 1
                    } else {
                        0
                    };
                }
            }

            self.scheduler.observe_latency(
                m_ver,
                self.cached_ids.len(),
                verify_wall_ms,
                if !is_prompt_lookup { obs_draft_ms } else { None },
                Some(u_emp),
            );

            if is_prompt_lookup {
                stats.prompt_lookup_hits += 1;
                if n_acc_draft == 0 {
                    pl_fail_cooldown = 3;
                } else if n_acc_draft >= 2 {
                    pl_fail_cooldown = 0;
                    draft_win_ema = draft_win_ema.max(0.65);
                    fail_streak = 0;
                    skip_n = 0;
                    skip_left = 0;
                    defer_cnt = 0;
                } else {
                    pl_fail_cooldown = pl_fail_cooldown.saturating_sub(1);
                }
            } else {
                stats.eagle3_steps += 1;
                let mut cal_obs = [(0usize, 0.0f32, 0.0f32); 16];
                let mut n_cal_obs = 0usize;
                for (step_i, &v_idx_u32) in win_path.iter().enumerate() {
                    let v_idx = v_idx_u32 as usize;
                    if let Some(rcf) = v_raw_confs.get(v_idx).copied().flatten() {
                        let t1_ch = v_top1_child.get(v_idx).copied().unwrap_or(-1);
                        if t1_ch >= 0 && n_cal_obs < cal_obs.len() {
                            let hit = if step_i + 1 < win_path.len()
                                && win_path[step_i + 1] == (t1_ch as u32)
                            {
                                1.0f32
                            } else {
                                0.0f32
                            };
                            let depth = v_depths.get(v_idx).copied().unwrap_or(step_i);
                            cal_obs[n_cal_obs] = (depth, rcf, hit);
                            n_cal_obs += 1;
                        }
                    }
                }
                if n_cal_obs > 0 {
                    self.scheduler
                        .observe_tree_accept_outcomes(&cal_obs[..n_cal_obs]);
                }

                if n_acc_draft == 0 {
                    draft_win_ema *= 0.80;
                    fail_streak += 1;
                    if (fail_streak >= 2 && margin_ema < 2.8)
                        || (draft_win_ema < 0.30 && margin_ema < 2.8)
                    {
                        skip_n = if skip_n == 0 { 2 } else { (skip_n * 2).min(8) };
                        skip_left = skip_n;
                        defer_cnt = 0;
                    }
                } else if n_acc_draft >= 2 {
                    draft_win_ema = (0.78 * draft_win_ema + 0.22 * 1.0).max(0.68);
                    fail_streak = 0;
                    skip_n = 0;
                    skip_left = 0;
                    defer_cnt = 0;
                } else {
                    draft_win_ema = 0.78 * draft_win_ema + 0.22 * 0.68;
                    fail_streak = 0;
                    skip_n = 0;
                    skip_left = 0;
                    defer_cnt = 0;
                }
            }

            stats.steps += 1;
            stats.total_drafted += k_drafted;
            stats.total_accepted += n_acc_draft;

            // 5. Commit winning path to Metal KV cache (truncating cleanly at EOS if present)
            let eos_pos = if stop_on_eos {
                emitted.iter().position(|t| eos_ids.contains(t))
            } else {
                None
            };

            if let Some(eos_idx) = eos_pos {
                let commit_path = &win_path[..=eos_idx];
                self.commit_tree_path_raw(commit_path)?;
                self.spec_guard
                    .note_spec(iter_t0.elapsed().as_secs_f64() * 1000.0, eos_idx.max(1));
                for &idx in commit_path {
                    self.cached_ids.push(v_toks[idx as usize]);
                }
                for &etok in &emitted[..eos_idx] {
                    stats.tokens.push(etok);
                    if !on_token(etok) {
                        break;
                    }
                }
                stats.hit_eos = true;
                break;
            }

            self.commit_tree_path_raw(&win_path)?;
            self.spec_guard
                .note_spec(iter_t0.elapsed().as_secs_f64() * 1000.0, emitted.len());
            for &idx in &win_path {
                self.cached_ids.push(v_toks[idx as usize]);
            }

            let mut stopped_by_cb = false;
            for &etok in &emitted {
                stats.tokens.push(etok);
                if !on_token(etok) {
                    stopped_by_cb = true;
                    break;
                }
            }
            if stopped_by_cb {
                break;
            }
            anchor_tok = *emitted.last().unwrap();
        }

        stats.elapsed_sec = t0.elapsed().as_secs_f64();
        Ok(stats)
    }
}

// =============================================================================
// 6. Unified `InferenceBackend` Implementation (`NeutrinoBundle`)
// =============================================================================

/// Thread-safe Neutrino-2 backend implementing [`crate::server::InferenceBackend`].
pub struct NeutrinoBundle {
    pub model_id: String,
    pub engine: Arc<Mutex<NeutrinoEngine>>,
    pub tokenizer: Arc<NeutrinoTokenizer>,
    pub telemetry: Option<Arc<TelemetryStore>>,
    pub quiet_stderr: bool,
    sysmon: Mutex<sysmon::SysMonitor>,
}

impl NeutrinoBundle {
    /// Load Neutrino-2 engine + tokenizer into a ready-to-serve [`NeutrinoBundle`].
    pub fn load(cfg: NeutrinoConfig) -> Result<Self> {
        let engine = NeutrinoEngine::load(&cfg)?;
        let tokenizer = NeutrinoTokenizer::from_dir(&engine.assets.tokenizer_dir)?;
        Ok(Self {
            model_id: NEUTRINO_MODEL_ID.to_string(),
            engine: Arc::new(Mutex::new(engine)),
            tokenizer: Arc::new(tokenizer),
            telemetry: None,
            quiet_stderr: cfg.quiet,
            sysmon: Mutex::new(sysmon::SysMonitor::new()),
        })
    }

    pub fn with_telemetry(mut self, telemetry: Arc<TelemetryStore>) -> Self {
        self.telemetry = Some(telemetry);
        self
    }

    /// Build an [`EngineConfigInfo`] snapshot for `pups serve --tui` / `/v1/metrics`.
    pub fn build_config_info(&self, bind_addr: &str, stuck_mode: &str) -> EngineConfigInfo {
        let g = self.engine.lock().unwrap();
        let (metal_active_gb, metal_max_gb) = match g.gpu_mem_bytes() {
            Some((a, b)) => (a as f64 / 1e9, b as f64 / 1e9),
            None => (g.resident_gb(), 0.0),
        };
        EngineConfigInfo {
            model_id: self.model_id.clone(),
            quant_label: format!("neutrino2/kv={}", g.kv_mode),
            embed_mode: "metal".to_string(),
            engram_mode: "none".to_string(),
            experts_mode: "resident".to_string(),
            dflash_enabled: g.spec_enabled,
            adaptive_draft: g.spec_enabled,
            max_seq: g.max_seq,
            kv_cache_mb: g.kv_bytes as f64 / (1024.0 * 1024.0),
            load_ms: g.load_time_s * 1000.0,
            metal_active_gb,
            metal_max_working_set_gb: metal_max_gb,
            bind_addr: bind_addr.to_string(),
            stuck_mode: stuck_mode.to_string(),
        }
    }
}

impl InferenceBackend for NeutrinoBundle {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate_stream(
        &self,
        req: GenRequest,
        tx: mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()> {
        let mut eng = self
            .engine
            .lock()
            .map_err(|_| anyhow!("NeutrinoEngine mutex poisoned"))?;

        let raw_msgs: Vec<JsonValue> = if !req.raw_messages.is_empty() {
            req.raw_messages.clone()
        } else {
            req.messages
                .iter()
                .map(|(r, c)| json!({ "role": r, "content": c }))
                .collect()
        };

        let (prompt_ids, sys_prefix_len) = if let Some(ref raw) = req.raw_prompt {
            (self.tokenizer.encode(raw, false)?, 0)
        } else {
            self.tokenizer.encode_chat_with_prefix_and_effort(
                &raw_msgs,
                req.tools.as_deref(),
                req.enable_thinking,
                req.reasoning_effort.as_deref(),
            )?
        };
        let prompt_len = prompt_ids.len();

        let sampling = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
        };
        let mut rng = Rng64::from_entropy();
        let use_spec = eng.spec_enabled || eng.prompt_lookup_enabled;

        if let Some(ref store) = self.telemetry {
            store.begin_prefill(prompt_len, 0);
        }

        let (first_tok, pp_sec, cached_hit) = eng.prefill_cached_ex(
            &prompt_ids,
            sys_prefix_len,
            sampling,
            &mut rng,
            !req.is_aux_request,
        )?;

        if let Some(ref store) = self.telemetry {
            store.finish_prefill(prompt_len, cached_hit, pp_sec);
        }

        let tok_ref = self.tokenizer.clone();
        let eos_ids: Vec<u32> = tok_ref.eos_token_ids().to_vec();
        let stop_seqs = req.stop.clone();
        let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);

        let mut stream_dec = NeutrinoStreamDecoder::new(true);
        let mut full_emitted = String::new();
        let mut emitted_len = 0usize;
        let mut hit_custom_stop = false;
        let mut leash = crate::think_leash::ThinkLeashDetector::new(
            crate::think_leash::ThinkLeashConfig::from_env().with_enabled(req.think_leash),
            req.enable_thinking,
        );
        let t_dec = Instant::now();
        let mut token_count = 0usize;
        let mut last_tick_count = 0usize;
        let tele_ref = self.telemetry.clone();
        let base_ctx = prompt_len;

        let stats = eng.decode_tokens(
            first_tok,
            req.max_tokens,
            use_spec,
            true,
            &eos_ids,
            sampling,
            &mut rng,
            |tid| {
                token_count += 1;
                let piece = stream_dec.push_token(&tok_ref, tid);
                if !piece.is_empty() {
                    full_emitted.push_str(&piece);

                    if let Some(trip) = leash.feed_delta(&piece) {
                        let tail = format!("{}\n</think>\n", &full_emitted[emitted_len..]);
                        emitted_len = full_emitted.len();
                        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                        let _ = tx.send(Ok(GenChunk {
                            text: tail,
                            finish_reason: None,
                            prompt_tokens: prompt_len,
                            completion_tokens: token_count,
                            tok_per_sec: token_count as f64 / elapsed,
                            token_logprobs: None,
                        }));
                        if let Some(ref store) = tele_ref {
                            store.log_event(
                                "LEASH",
                                format!("Closed runaway <think> ({})", trip.reason),
                                "warn",
                            );
                        }
                        hit_custom_stop = true;
                        return false;
                    }

                    // Check custom stop sequences
                    if !stop_seqs.is_empty() {
                        for stop in &stop_seqs {
                            if !stop.is_empty()
                                && let Some(pos) = full_emitted[emitted_len..].find(stop.as_str())
                            {
                                let cut = emitted_len + pos;
                                if cut > emitted_len {
                                    let safe_delta = full_emitted[emitted_len..cut].to_string();
                                    emitted_len = cut;
                                    let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                                    let _ = tx.send(Ok(GenChunk {
                                        text: safe_delta,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: token_count,
                                        tok_per_sec: token_count as f64 / elapsed,
                                        token_logprobs: None,
                                    }));
                                }
                                hit_custom_stop = true;
                                return false;
                            }
                        }
                    }

                    // Flush up to safe boundary (holding back `max_stop_len - 1` bytes when stop seqs active)
                    let flush_end = if max_stop_len > 1 {
                        let mut target = full_emitted.len().saturating_sub(max_stop_len - 1);
                        while target > emitted_len && !full_emitted.is_char_boundary(target) {
                            target -= 1;
                        }
                        target
                    } else {
                        full_emitted.len()
                    };

                    if flush_end > emitted_len {
                        let delta = full_emitted[emitted_len..flush_end].to_string();
                        emitted_len = flush_end;
                        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                        let tps = token_count as f64 / elapsed;
                        if tx
                            .send(Ok(GenChunk {
                                text: delta,
                                finish_reason: None,
                                prompt_tokens: prompt_len,
                                completion_tokens: token_count,
                                tok_per_sec: tps,
                                token_logprobs: None,
                            }))
                            .is_err()
                        {
                            return false;
                        }
                        if let Some(ref store) = tele_ref
                            && token_count.saturating_sub(last_tick_count) >= 4
                        {
                            last_tick_count = token_count;
                            store.record_decode_tick(tps, base_ctx + token_count, None);
                        }
                    }
                }
                true
            },
        )?;

        let finish = if stats.hit_eos || hit_custom_stop {
            "stop"
        } else {
            "length"
        };

        // Flush any unclosed tool JSON buffered at EOF / max_tokens limit so half-written
        // JSON is neither silently dropped nor emitted as a broken tool call.
        if !hit_custom_stop {
            let eof_tail = stream_dec.flush_eof(finish == "length");
            if !eof_tail.is_empty() {
                full_emitted.push_str(&eof_tail);
            }
        }

        // Flush any remaining held-back bytes if not terminated by custom stop sequence
        if !hit_custom_stop && full_emitted.len() > emitted_len {
            let tail = full_emitted[emitted_len..].to_string();
            let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
            let _ = tx.send(Ok(GenChunk {
                text: tail,
                finish_reason: None,
                prompt_tokens: prompt_len,
                completion_tokens: stats.tokens.len(),
                tok_per_sec: stats.tokens.len() as f64 / elapsed,
                token_logprobs: None,
            }));
        }

        let tps = stats.decode_tok_per_sec();

        if let Some(ref store) = self.telemetry {
            let spec_summary = if use_spec && stats.total_drafted > 0 {
                Some((stats.steps, stats.total_accepted, stats.total_drafted))
            } else {
                None
            };
            if stats.total_drafted > 0 {
                let acc_ratio = stats.total_accepted as f64 / stats.total_drafted as f64;
                store.record_decode_tick(
                    tps,
                    eng.cached_len(),
                    Some((
                        stats.total_accepted,
                        stats.total_drafted,
                        if eng.has_mpp() { 16 } else { 8 },
                        acc_ratio,
                    )),
                );
            }
            let metal_gb = eng
                .gpu_mem_bytes()
                .map(|(a, _)| a as f64 / 1e9)
                .unwrap_or_else(|| eng.resident_gb());
            let kv_gb = eng.kv_bytes as f64 / 1e9;
            store.update_memory_breakdown((metal_gb - kv_gb).max(0.0), kv_gb);
            if let Ok(mut mon) = self.sysmon.lock() {
                let mut hw = mon.sample();
                hw.proc_phys_gb = eng.phys_footprint_gb();
                store.update_hw(hw, Some(metal_gb));
            }
            store.finish_request(
                prompt_len,
                cached_hit,
                pp_sec * 1000.0,
                stats.tokens.len(),
                stats.elapsed_sec,
                tps,
                eng.cached_len(),
                finish,
                spec_summary,
            );
        }

        if !self.quiet_stderr {
            eprintln!(
                "[neutrino-serve] prompt={prompt_len} (cached={cached_hit}, new={} in {:.0}ms) | gen={} ({:.1} tok/s, {:.2} tok/step, acc={:.0}%, pl={}) | finish={finish}",
                prompt_len.saturating_sub(cached_hit),
                pp_sec * 1000.0,
                stats.tokens.len(),
                tps,
                stats.avg_tokens_per_step(),
                stats.acceptance_pct(),
                stats.prompt_lookup_hits,
            );
        }

        let _ = tx.send(Ok(GenChunk {
            text: String::new(),
            finish_reason: Some(finish.to_string()),
            prompt_tokens: prompt_len,
            completion_tokens: stats.tokens.len(),
            tok_per_sec: tps,
            token_logprobs: None,
        }));
        Ok(())
    }
}

// =============================================================================
// 7. CLI Entrypoints (`run_generate`, `run_bench`, `run_chat`)
// =============================================================================

/// Single-prompt streaming CLI generation for Neutrino-2.
#[allow(clippy::too_many_arguments)]
pub fn run_generate(
    cfg: NeutrinoConfig,
    prompt: &str,
    max_tokens: usize,
    thinking: bool,
    raw: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let mut engine = NeutrinoEngine::load(&cfg)?;
    let tokenizer = NeutrinoTokenizer::from_dir(&engine.assets.tokenizer_dir)?;
    let (prompt_ids, sys_prefix_len) = if raw {
        (tokenizer.encode(prompt, false)?, 0)
    } else {
        let msgs = vec![json!({ "role": "user", "content": prompt })];
        tokenizer.encode_chat_with_prefix(&msgs, None, thinking)?
    };

    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();
    let use_spec = engine.spec_enabled || engine.prompt_lookup_enabled;
    let (first_tok, pp_sec, _) =
        engine.prefill_cached(&prompt_ids, sys_prefix_len, sampling, &mut rng)?;

    let mut dec = NeutrinoStreamDecoder::new(!raw);
    let eos_ids = tokenizer.eos_token_ids().to_vec();
    let mut stdout = io::stdout();

    let stats = engine.decode_tokens(
        first_tok,
        max_tokens,
        use_spec,
        true,
        &eos_ids,
        sampling,
        &mut rng,
        |tid| {
            let delta = dec.push_token(&tokenizer, tid);
            if !delta.is_empty() {
                let _ = stdout.write_all(delta.as_bytes());
                let _ = stdout.flush();
            }
            true
        },
    )?;

    let eof_tail = dec.flush_eof(!stats.hit_eos);
    if !eof_tail.is_empty() {
        let _ = stdout.write_all(eof_tail.as_bytes());
        let _ = stdout.flush();
    }
    println!();
    eprintln!(
        "\n[neutrino] {NEUTRINO_ATTRIBUTION} | prefill={} tok ({:.1} tok/s, {:.0}ms) | decode={} tok ({:.1} tok/s, {:.2} tok/step, acc={:.1}%, pl_hits={}) | phys={:.2} GB, res={:.2} GB",
        prompt_ids.len(),
        prompt_ids.len() as f64 / pp_sec.max(1e-6),
        pp_sec * 1000.0,
        stats.tokens.len(),
        stats.decode_tok_per_sec(),
        stats.avg_tokens_per_step(),
        stats.acceptance_pct(),
        stats.prompt_lookup_hits,
        engine.phys_footprint_gb(),
        engine.resident_gb(),
    );
    Ok(())
}

/// Comprehensive Neutrino-2 benchmark (`pp512`, 3-domain `tg128` standalone vs
/// EAGLE-3 Tree + Rust Prompt-Lookup, acceptance rate, avg tokens/step, KV & RAM stats).
pub fn run_bench(cfg: NeutrinoConfig, pp_len: usize, tg_len: usize) -> Result<()> {
    let mut engine = NeutrinoEngine::load(&cfg)?;
    let tokenizer = NeutrinoTokenizer::from_dir(&engine.assets.tokenizer_dir)?;
    let eos_ids = tokenizer.eos_token_ids().to_vec();
    let sampling = SamplingParams::default(); // greedy
    let mut rng = Rng64::new(42);

    // Warmup GPU pipelines
    eprintln!("[Bench] Warming up Neutrino-2 Metal pipelines...");
    let warm_ids = tokenizer.encode("Hello world, warming up Metal kernels.", false)?;
    let (w_tok, _, _) = engine.prefill_cached(&warm_ids, 0, sampling, &mut rng)?;
    let _ = engine.decode_tokens(
        w_tok,
        8,
        engine.spec_enabled,
        false,
        &eos_ids,
        sampling,
        &mut rng,
        |_| true,
    )?;

    // 1. Prompt processing benchmark (pp_len tokens)
    let base_prompt = "Explain the architecture of modern Mixture-of-Experts transformers, including rotary positional embeddings, quantized KV caches, speculative tree verification, and unified-memory Apple Silicon execution. ";
    let base_ids = tokenizer.encode(base_prompt, false)?;
    let mut pp_ids = Vec::with_capacity(pp_len + base_ids.len());
    while pp_ids.len() < pp_len {
        pp_ids.extend_from_slice(&base_ids);
    }
    pp_ids.truncate(pp_len);
    engine.reset_cache();
    let (_, pp_sec, _) = engine.prefill_cached(&pp_ids, 0, sampling, &mut rng)?;
    let pp_tps = pp_len as f64 / pp_sec.max(1e-9);

    // 2. 3-Domain decode benchmark (code, math, prose)
    let domains: [(&str, &str); 3] = [
        (
            "code ",
            "Write a complete, well-structured Python implementation of an LRU Cache using a doubly linked list and hash map with O(1) get and put operations, type annotations, and a small self-test suite.",
        ),
        (
            "math ",
            "Solve step by step and verify your answer: A bakery makes 14 trays of 24 croissants each morning. On Monday it sells 5/8 of the croissants at $3.50 each and donates the remainder. On Tuesday it bakes 25% more croissants and sells 3/4 of them at $3.20 each. What is the total revenue across Monday and Tuesday, and how many croissants were donated?",
        ),
        (
            "prose",
            "Explain how memory bandwidth, cache hierarchy, and speculative decoding interact on unified-memory laptop GPUs during large language model inference in clear technical prose.",
        ),
    ];

    let mut domain_ids = Vec::with_capacity(domains.len());
    for (label, prompt) in domains {
        let msgs = vec![json!({ "role": "user", "content": prompt })];
        let (ids, _) = tokenizer.encode_chat_with_prefix(&msgs, None, false)?;
        domain_ids.push((label, ids));
    }

    println!("========================================================================");
    println!(
        "pewter Neutrino-2 Benchmark — {NEUTRINO_ATTRIBUTION}\n  kv={} ({:.1} MB, blk_skip={}) | max_seq={} | mpp={} | spec_loaded={}",
        engine.kv_mode,
        engine.kv_bytes as f64 / (1024.0 * 1024.0),
        engine.kv_blk_skip,
        engine.max_seq,
        engine.has_mpp(),
        engine.has_spec(),
    );
    println!(
        "  Prompt Processing (pp{pp_len})  : {:8.2} tok/s  ({pp_sec:.3}s)",
        pp_tps
    );

    // 2a. Standalone (no spec)
    let orig_spec = engine.spec_enabled;
    engine.set_spec_enabled(false);
    let mut standalone_sum = 0.0f64;
    let mut standalone_tokens: Vec<Vec<u32>> = Vec::with_capacity(domain_ids.len());
    println!("  --- Standalone (no speculation) ---");
    for (label, ids) in &domain_ids {
        engine.reset_cache();
        let (first_tok, _, _) = engine.prefill_cached(ids, 0, sampling, &mut rng)?;
        let st = engine.decode_tokens(
            first_tok,
            tg_len,
            false,
            false,
            &eos_ids,
            sampling,
            &mut rng,
            |_| true,
        )?;
        let tps = st.decode_tok_per_sec();
        standalone_sum += tps;
        standalone_tokens.push(st.tokens);
        println!("  Decode tg{tg_len} [{label}]       : {:8.2} tok/s", tps);
    }
    let standalone_mean = standalone_sum / domains.len() as f64;
    println!(
        "  Standalone 3-Domain Mean   : {:8.2} tok/s",
        standalone_mean
    );

    // 2b. Speculative (EAGLE-3 Tree16/Tree8 + Rust Prompt-Lookup)
    if engine.has_spec() || engine.prompt_lookup_enabled {
        engine.set_spec_enabled(orig_spec);
        let spec_label = if engine.has_spec() && engine.spec_enabled {
            if engine.has_mpp() {
                "EAGLE-3 Tree16 + PromptLookup"
            } else {
                "EAGLE-3 Tree8 + PromptLookup"
            }
        } else {
            "Rust PromptLookup only"
        };
        println!("  --- Speculative ({spec_label}) ---");
        let mut spec_sum = 0.0f64;
        for (idx, (label, ids)) in domain_ids.iter().enumerate() {
            engine.reset_cache();
            let (first_tok, _, _) = engine.prefill_cached(ids, 0, sampling, &mut rng)?;
            let st = engine.decode_tokens(
                first_tok,
                tg_len,
                true,
                false,
                &eos_ids,
                sampling,
                &mut rng,
                |_| true,
            )?;
            let tps = st.decode_tok_per_sec();
            spec_sum += tps;
            let ref_toks = &standalone_tokens[idx];
            let cmp_len = ref_toks.len().min(st.tokens.len());
            let first_diff = (0..cmp_len).find(|&i| ref_toks[i] != st.tokens[i]);
            let parity_str = match first_diff {
                None => format!("parity={cmp_len}/{cmp_len}"),
                Some(pos) => format!("parity=DIFF@{pos}"),
            };
            println!(
                "  Decode tg{tg_len} [{label}]       : {:8.2} tok/s  (emit={:.2}/step, acc={:.1}%, e3={}, pl={}, pln={}, {parity_str})",
                tps,
                st.avg_tokens_per_step(),
                st.acceptance_pct(),
                st.eagle3_steps,
                st.prompt_lookup_hits,
                st.plain_steps,
            );
        }
        let spec_mean = spec_sum / domains.len() as f64;
        let speedup = if standalone_mean > 0.0 {
            spec_mean / standalone_mean
        } else {
            1.0
        };
        println!(
            "  Speculative 3-Domain Mean  : {:8.2} tok/s  ({speedup:.2}x vs standalone)",
            spec_mean
        );
    }

    let kv_mb = engine.kv_bytes as f64 / (1024.0 * 1024.0);
    let res_gb = engine.resident_gb();
    let phys_gb = engine.phys_footprint_gb();
    if let Some((alloc, budget)) = engine.gpu_mem_bytes() {
        println!(
            "  Memory (KV / Res / Phys / GPU) : {:.1} MB / {:.2} GB / {:.2} GB / {:.2} of {:.2} GB",
            kv_mb,
            res_gb,
            phys_gb,
            alloc as f64 / 1e9,
            budget as f64 / 1e9
        );
    } else {
        println!(
            "  Memory (KV / Res / Phys)   : {:.1} MB / {:.2} GB / {:.2} GB",
            kv_mb, res_gb, phys_gb
        );
    }
    println!("========================================================================");
    Ok(())
}

/// Interactive streaming multi-turn chat CLI for Neutrino-2.
pub fn run_chat(
    cfg: NeutrinoConfig,
    max_tokens: usize,
    thinking: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let mut engine = NeutrinoEngine::load(&cfg)?;
    let tokenizer = NeutrinoTokenizer::from_dir(&engine.assets.tokenizer_dir)?;
    let eos_ids = tokenizer.eos_token_ids().to_vec();
    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();

    println!("{NEUTRINO_ATTRIBUTION} — Interactive Chat");
    println!("Commands: /reset, /spec on|off, /stats, /quit\n");

    let mut history: Vec<JsonValue> = Vec::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("You> ");
        stdout.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/quit" | "/exit" => break,
            "/reset" => {
                history.clear();
                engine.reset_cache();
                println!("[Conversation & KV cache cleared]\n");
                continue;
            }
            "/spec on" => {
                engine.set_spec_enabled(true);
                println!("[Speculative decoding: {}]\n", engine.spec_enabled);
                continue;
            }
            "/spec off" => {
                engine.set_spec_enabled(false);
                println!("[Speculative decoding: {}]\n", engine.spec_enabled);
                continue;
            }
            "/stats" => {
                println!(
                    "[pos={}/{} | kv={} {:.1} MB | res={:.2} GB | phys={:.2} GB | spec={}]\n",
                    engine.get_pos(),
                    engine.max_seq,
                    engine.kv_mode,
                    engine.kv_bytes as f64 / (1024.0 * 1024.0),
                    engine.resident_gb(),
                    engine.phys_footprint_gb(),
                    engine.spec_enabled,
                );
                continue;
            }
            _ => {}
        }

        history.push(json!({ "role": "user", "content": input }));
        let (prompt_ids, sys_prefix_len) =
            tokenizer.encode_chat_with_prefix(&history, None, thinking)?;
        let use_spec = engine.spec_enabled || engine.prompt_lookup_enabled;
        let (first_tok, pp_sec, cached_hit) =
            engine.prefill_cached(&prompt_ids, sys_prefix_len, sampling, &mut rng)?;

        print!("Neutrino-2> ");
        stdout.flush()?;
        let mut dec = NeutrinoStreamDecoder::new(true);
        let mut assistant_reply = String::new();

        let stats = engine.decode_tokens(
            first_tok,
            max_tokens,
            use_spec,
            true,
            &eos_ids,
            sampling,
            &mut rng,
            |tid| {
                let delta = dec.push_token(&tokenizer, tid);
                if !delta.is_empty() {
                    assistant_reply.push_str(&delta);
                    let _ = stdout.write_all(delta.as_bytes());
                    let _ = stdout.flush();
                }
                true
            },
        )?;

        let eof_tail = dec.flush_eof(!stats.hit_eos);
        if !eof_tail.is_empty() {
            assistant_reply.push_str(&eof_tail);
            let _ = stdout.write_all(eof_tail.as_bytes());
            let _ = stdout.flush();
        }
        println!(
            "\n  [pp={} (cache={}, {:.0}ms) | {} tok @ {:.1} tok/s | {:.2} tok/step, acc={:.0}%, pl={}]\n",
            prompt_ids.len(),
            cached_hit,
            pp_sec * 1000.0,
            stats.tokens.len(),
            stats.decode_tok_per_sec(),
            stats.avg_tokens_per_step(),
            stats.acceptance_pct(),
            stats.prompt_lookup_hits,
        );

        // Strip <think>...</think> when appending assistant text back into chat history
        let clean_reply = if let Some(end) = assistant_reply.find("</think>") {
            assistant_reply[end + "</think>".len()..].trim().to_string()
        } else {
            assistant_reply.trim().to_string()
        };
        history.push(json!({ "role": "assistant", "content": clean_reply }));
    }

    Ok(())
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_tree_greedy_lossless_branching_and_linear() {
        // Branching tree:
        //   0 (anchor=100) -> 1 (11) -> 3 (33)
        //                  -> 2 (22) -> 4 (44)
        // Target argmax: [22, 99, 44, 88, 77]
        // Expected winning path: 0 -> 2 -> 4, emitted [22, 44, 77], 2 accepted draft tokens.
        let (emitted, win_path, n_acc) = verify_tree_greedy_lossless(
            &[100, 11, 22, 33, 44],
            &[-1, 0, 0, 1, 2],
            &[22, 99, 44, 88, 77],
        );
        assert_eq!(emitted, vec![22, 44, 77]);
        assert_eq!(win_path, vec![0, 2, 4]);
        assert_eq!(n_acc, 2);

        // Linear chain with early mismatch at depth 2:
        let (em2, wp2, na2) = verify_tree_greedy_lossless(
            &[5, 10, 20, 30],
            &[-1, 0, 1, 2],
            &[10, 20, 999, 40],
        );
        assert_eq!(em2, vec![10, 20, 999]);
        assert_eq!(wp2, vec![0, 1, 2]);
        assert_eq!(na2, 2);

        // Immediate rejection at root -> 0 accepted, emits target_argmax[0]
        let (em0, wp0, na0) = verify_tree_greedy_lossless(
            &[5, 10, 20],
            &[-1, 0, 0],
            &[777, 1, 2],
        );
        assert_eq!(em0, vec![777]);
        assert_eq!(wp0, vec![0]);
        assert_eq!(na0, 0);
    }

    #[test]
    fn verify_tree_probabilistic_lossless_two_child_without_replacement_monte_carlo() {
        // Exact mathematical distribution proof matching Fermion `scheduler.py` self-test:
        // 5-token vocab with skewed draft `q_0`, 2 sibling children sampled without replacement
        // from `q_0`, verified against target logits at T=0.8, top_p=0.95.
        let vocab = 5usize;
        let temperature = 0.8f32;
        let top_p = 0.95f32;
        let tgt_row0 = [2.0f32, 1.2, 0.5, -0.3, -1.0];
        let tgt_row_leaf = [0.0f32; 5];

        let true_sparse = sparse_target_top_p_probs(&tgt_row0, temperature, top_p);
        let mut true_full = [0.0f64; 5];
        for (tid, p) in true_sparse {
            true_full[tid as usize] = p;
        }

        let q0 = [0.15f64, 0.45, 0.25, 0.10, 0.05];
        let q0_map: HashMap<u32, f32> = q0
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, p as f32))
            .collect();

        let mut logits = Vec::with_capacity(3 * vocab);
        logits.extend_from_slice(&tgt_row0);
        logits.extend_from_slice(&tgt_row_leaf);
        logits.extend_from_slice(&tgt_row_leaf);

        let node_q_maps = vec![Some(q0_map), None, None];
        let mut rng = Rng64::new(42);
        let mut counts = [0u64; 5];
        let trials = 40_000usize;

        for _ in 0..trials {
            // Sample c0 ~ q0
            let u0 = rng.next_f32() as f64;
            let mut cum = 0.0;
            let mut c0 = 4u32;
            for (i, &p) in q0.iter().enumerate() {
                cum += p;
                if u0 < cum {
                    c0 = i as u32;
                    break;
                }
            }
            // Sample c1 ~ q0 without replacement (excluding c0)
            let rem_tot = 1.0 - q0[c0 as usize];
            let u1 = (rng.next_f32() as f64) * rem_tot;
            let mut cum1 = 0.0;
            let mut c1 = 0u32;
            for (i, &p) in q0.iter().enumerate() {
                if i as u32 == c0 {
                    continue;
                }
                c1 = i as u32;
                cum1 += p;
                if u1 < cum1 {
                    break;
                }
            }

            let (em, _wp, _na) = verify_tree_probabilistic_lossless(
                &[99, c0, c1],
                &[-1, 0, 0],
                &logits,
                vocab,
                &node_q_maps,
                temperature,
                top_p,
                &mut rng,
            );
            counts[em[0] as usize] += 1;
        }

        let tv: f64 = 0.5
            * (0..vocab)
                .map(|i| ((counts[i] as f64 / trials as f64) - true_full[i]).abs())
                .sum::<f64>();
        assert!(
            tv < 0.015,
            "2-child without-replacement probabilistic tree verifier TV too high: {tv:.4} (counts={counts:?}, true={true_full:?})"
        );
    }

    #[test]
    fn prompt_lookup_tree_construction_and_mpp_extension() {
        // Long repetitive span (16 continuation tokens after 5-gram [10,20,30,40,50]):
        let mut fed = vec![10, 20, 30, 40, 50];
        for v in 100..116 {
            fed.push(v);
        }
        fed.extend_from_slice(&[999, 888, 777, 10, 20, 30, 40]);

        // Metal 3.2 (max_draft = 7) -> linear tree of M = 8 tokens: [50, 100..106]
        let (toks8, pars8) = build_prompt_lookup_tree(&fed, 50, 7, false)
            .expect("expected prompt-lookup hit for max_draft=7");
        assert_eq!(toks8, vec![50, 100, 101, 102, 103, 104, 105, 106]);
        assert_eq!(pars8, vec![-1, 0, 1, 2, 3, 4, 5, 6]);

        // Metal 4 / MPP (max_draft = 15) -> extended linear tree of M = 16 tokens: [50, 100..114]
        let (toks16, pars16) = build_prompt_lookup_tree(&fed, 50, 15, false)
            .expect("expected extended prompt-lookup hit for max_draft=15");
        assert_eq!(toks16.len(), 16);
        assert_eq!(toks16[0], 50);
        assert_eq!(&toks16[1..], &(100..115).collect::<Vec<u32>>()[..]);
        assert_eq!(
            pars16,
            vec![-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        );

        // Short 3-gram match only triggers when `pl_clean == true`
        let fed3 = vec![1, 20, 30, 40, 50, 60, 70, 80, 99, 20, 30];
        assert!(build_prompt_lookup_tree(&fed3, 40, 7, false).is_none());
        let (toks3, pars3) = build_prompt_lookup_tree(&fed3, 40, 7, true)
            .expect("expected 3-gram match when pl_clean=true");
        assert_eq!(toks3, vec![40, 50, 60, 70, 80]);
        assert_eq!(pars3, vec![-1, 0, 1, 2, 3]);
    }

    #[test]
    fn magic_detection_distinguishes_target_draft_and_non_weights() {
        let scratch = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join("neutrino_magic_test");
        fs::create_dir_all(&scratch).unwrap();

        let target_p = scratch.join("model.bin");
        fs::write(&target_p, b"FV51MAC1\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
        assert!(is_neutrino_weights(&target_p));

        let draft_p = scratch.join("neutrino-2-draft-mac-v4.weights");
        fs::write(&draft_p, b"FEAG3M01\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
        assert!(!is_neutrino_weights(&draft_p));

        let other_p = scratch.join("other.weights");
        fs::write(&other_p, b"PUPBIN01\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
        assert!(!is_neutrino_weights(&other_p));

        // Non-existent paths fall back to extension check (excluding draft)
        assert!(is_neutrino_weights(&scratch.join("missing-mac.weights")));
        assert!(!is_neutrino_weights(&scratch.join("missing-draft-mac.weights")));
        assert!(!is_neutrino_weights(&scratch.join("pack-of-pups.pupbin")));

        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn native_chat_template_matches_neutrino_format() {
        let msgs = vec![json!({ "role": "user", "content": "Hello!" })];
        let rendered_no_think =
            render_neutrino_template_native(&msgs, None, false, true).unwrap();
        assert_eq!(
            rendered_no_think,
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hello!<|end_message|><|message_model|><|content_text|>"
        );

        let rendered_think = render_neutrino_template_native(&msgs, None, true, true).unwrap();
        assert_eq!(
            rendered_think,
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|><|message_user|><|content_text|>Hello!<|end_message|>"
        );

        // Tool call translation for server.rs integration
        assert_eq!(
            format_neutrino_tool_call_as_openai_tag(
                r#"{"name":"get_weather","args":{"city":"NYC"}}"#
            ),
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"NYC"}}</tool_call>"#
        );

        // Malformed / truncated tool JSON must stay plain text (not wrapped in <tool_call>)
        assert_eq!(
            format_neutrino_tool_call_as_openai_tag(r#"{"name":"get_weather","args":{"city":"N"#),
            r#"{"name":"get_weather","args":{"city":"N"#
        );

        // Per-request reasoning_effort mapping: none->0.0, low->0.2, medium->0.45, high->0.75, xhigh->1.0
        assert_eq!(neutrino_reasoning_effort_value(Some("none"), true), 0.0);
        assert_eq!(neutrino_reasoning_effort_value(Some("low"), false), 0.2);
        assert_eq!(neutrino_reasoning_effort_value(Some("medium"), false), 0.45);
        assert_eq!(neutrino_reasoning_effort_value(Some("high"), false), 0.75);
        assert_eq!(neutrino_reasoning_effort_value(Some("xhigh"), false), 1.0);

        let r_low = render_neutrino_template_native_with_effort(&msgs, None, false, Some("low"), true).unwrap();
        assert!(r_low.contains("Thinking effort level: 0.2"));
        assert!(!r_low.ends_with("<|content_text|>"));

        let r_high = render_neutrino_template_native_with_effort(&msgs, None, false, Some("high"), true).unwrap();
        assert!(r_high.contains("Thinking effort level: 0.75"));

        let r_xhigh = render_neutrino_template_native_with_effort(&msgs, None, false, Some("xhigh"), true).unwrap();
        assert!(r_xhigh.contains("Thinking effort level: 1.0"));

        let r_none = render_neutrino_template_native_with_effort(&msgs, None, true, Some("none"), true).unwrap();
        assert!(r_none.contains("Thinking effort level: 0"));
        assert!(r_none.ends_with("<|message_model|><|content_text|>"));

        // NeutrinoStreamDecoder::flush_eof demotes unclosed tool JSON on length/EOF cleanly
        let mut dec = NeutrinoStreamDecoder::new(true);
        dec.in_tool_json = true;
        dec.tool_buf = r#"{"name":"write_file","args":{"path":"a.rs","content":"fn main("#.to_string();
        let flushed = dec.flush_eof(true);
        assert_eq!(
            flushed,
            r#"{"name":"write_file","args":{"path":"a.rs","content":"fn main("#
        );
        assert!(!flushed.contains("<tool_call>"));
        assert!(!dec.in_tool_json);
    }

    #[test]
    fn strict_suffix_tree_requires_unanimous_long_match() {
        // 8-token suffix [10..17] followed by [100..107] repeated once -> must match
        let mut fed: Vec<u32> = (10..18).collect();
        fed.extend(100..108);
        fed.extend_from_slice(&[999, 888, 777]);
        fed.extend(10..17); // trailing 7 tokens before anchor 17

        // Match of length 8 caps continuation at 7 tokens (M=8) so short prompt echoes never
        // over-pay for M=16 verification on wrong tail tokens
        let (toks, pars) = build_strict_suffix_tree(&fed, 17, 15, 8, true)
            .expect("expected strict 8-gram suffix match");
        assert_eq!(toks, vec![17, 100, 101, 102, 103, 104, 105, 106]);
        assert_eq!(pars, vec![-1, 0, 1, 2, 3, 4, 5, 6]);

        // Match of length >= 12 unlocks full 15-token Metal 4 MPP continuation
        let mut fed12: Vec<u32> = (10..22).collect();
        fed12.extend(100..112);
        fed12.extend_from_slice(&[999, 888, 777]);
        fed12.extend(10..21); // trailing 11 tokens before anchor 21 -> 12-gram match
        let (toks15, _) = build_strict_suffix_tree(&fed12, 21, 15, 8, true)
            .expect("expected extended 12-gram strict suffix match");
        assert_eq!(
            toks15,
            vec![21, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 999, 888, 777]
        );

        // Cooldown (pl_clean = false) blocks matching
        assert!(build_strict_suffix_tree(&fed, 17, 15, 8, false).is_none());

        // Short 4-gram match must NOT trigger min_match_len = 8
        let short_fed = vec![10, 11, 12, 13, 100, 101, 102, 103, 999, 10, 11, 12];
        assert!(build_strict_suffix_tree(&short_fed, 13, 15, 8, true).is_none());

        // Non-unanimous continuation must be rejected
        let mut ambig: Vec<u32> = (10..18).collect();
        ambig.extend(100..106);
        ambig.extend(10..18);
        ambig.extend(200..206); // conflicting continuation!
        ambig.extend_from_slice(&[999, 888]);
        ambig.extend(10..17);
        assert!(build_strict_suffix_tree(&ambig, 17, 15, 8, true).is_none());
    }

    #[test]
    fn adaspark_chip_calibration_interpolates_and_guards() {
        let mut sched = AdaSparkState::new();
        // Feed M1 Pro measured wall ratios: t1=36.5ms, M=2:73.0(2.0x), M=4:100.4(2.75x), M=8:144.2(3.95x), M=12:197.1(5.40x)
        sched.apply_calibration(
            36.5,
            &[(2, 73.0), (4, 100.4), (8, 144.2), (12, 197.1)],
            Some(1.55),
        );
        assert!(sched.calibrated);
        assert!((sched.t1_ema - 36.5).abs() < 1e-6);
        // M=2 ratio should stay high (~1.96x) so k_cap=1 is skipped on M1 Pro
        let r2 = sched.predict_verify_ratio(2, 128);
        assert!(r2 > 1.85 && r2 < 2.10, "unexpected calibrated R(2)={r2}");
        // M=16 should extrapolate cleanly above M=12
        let r12 = sched.predict_verify_ratio(12, 128);
        let r16 = sched.predict_verify_ratio(16, 128);
        assert!(r16 > r12, "expected monotone R(16)={r16} > R(12)={r12}");

        // SpecGainGuard blocks after 24 losing speculative steps and resets on new request
        let mut guard = SpecGainGuard::new(Some(37.0));
        for _ in 0..24 {
            guard.note_spec(90.0, 1); // 90ms/tok vs 37ms plain -> gain = 0.41 < 0.98
        }
        assert!(guard.blocked());
        guard.reset_request();
        assert!(!guard.blocked());
    }

    #[test]
    fn hf_cache_discovers_neutrino_target_and_draft_snapshots() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("neutrino_hf_discovery_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        let target_snap = base
            .join("models--FermionResearch--Neutrino-2")
            .join("snapshots")
            .join("rev0001");
        let draft_snap = base
            .join("models--FermionResearch--Neutrino-2-Draft")
            .join("snapshots")
            .join("rev0002");
        fs::create_dir_all(&target_snap).unwrap();
        fs::create_dir_all(&draft_snap).unwrap();

        let target_file = target_snap.join(MODEL_FILENAME);
        let draft_file = draft_snap.join("neutrino-2-draft-mac-v4.weights");
        fs::write(&target_file, NEUTRINO_MODEL_MAGIC).unwrap();
        fs::write(&draft_file, NEUTRINO_DRAFT_MAGIC_V2).unwrap();

        let roots = vec![base.clone()];
        assert_eq!(find_neutrino_weights_in_hf_roots(&roots), Some(target_file));
        assert_eq!(find_neutrino_draft_in_hf_roots(&roots), Some(draft_file));

        let _ = fs::remove_dir_all(&base);
    }
}
