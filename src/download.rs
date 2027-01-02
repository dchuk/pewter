//! Shared HuggingFace Hub model discovery & downloading for `pewter`.
//!
//! **Shared Cache Policy:** Every HuggingFace download runs `hf download <repo> [files...]`
//! (or `huggingface-cli download <repo> [files...]`) **without `--local-dir`**, storing files
//! directly inside the standard shared HuggingFace Hub cache (`HF_HUB_CACHE` > `$HF_HOME/hub`
//! > `~/.cache/huggingface/hub/`). Other Apple Silicon / local inference engines (`mlx-lm`,
//! `omlx`, `llama.cpp`, `transformers`) reuse the exact same cached snapshots with zero
//! duplicate disk usage.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};

// =============================================================================
// Shared HuggingFace Hub Cache Discovery
// =============================================================================

/// Pure helper resolving HuggingFace Hub cache roots in standard priority order:
/// `HF_HUB_CACHE` > `$HF_HOME/hub` > `$HOME/.cache/huggingface/hub`.
fn hf_hub_cache_roots_from(
    hf_hub_cache: Option<&str>,
    hf_home: Option<&str>,
    home: Option<&str>,
) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !roots.contains(&p) {
            roots.push(p);
        }
    };

    if let Some(hub) = hf_hub_cache.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(hub));
    }
    if let Some(h) = hf_home.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(h).join("hub"));
    }
    if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(PathBuf::from(h).join(".cache").join("huggingface").join("hub"));
    }
    roots
}

/// Return all candidate shared HuggingFace Hub cache roots in priority order:
/// `HF_HUB_CACHE` > `$HF_HOME/hub` > `~/.cache/huggingface/hub`.
pub fn hf_hub_cache_roots() -> Vec<PathBuf> {
    let hf_hub_cache = std::env::var("HF_HUB_CACHE").ok();
    let hf_home = std::env::var("HF_HOME").ok();
    let home = std::env::var("HOME").ok();
    hf_hub_cache_roots_from(
        hf_hub_cache.as_deref(),
        hf_home.as_deref(),
        home.as_deref(),
    )
}

/// Return the primary shared HuggingFace Hub cache directory used by `hf download`.
pub fn primary_hf_hub_cache_root() -> PathBuf {
    hf_hub_cache_roots()
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from(".cache/huggingface/hub"))
}

/// Return the standard HF Hub cache folder path (`models--<org>--<repo>`) under `root`.
pub fn hf_repo_cache_dir(root: &Path, org: &str, repo: &str) -> PathBuf {
    root.join(format!("models--{org}--{repo}"))
}

/// Collect snapshot directories for `org/repo` across `roots`, prioritizing `refs/main`
/// when present and sorting remaining revisions descending.
pub fn hf_snapshot_dirs_in_roots(roots: &[PathBuf], org: &str, repo: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in roots {
        let repo_dir = hf_repo_cache_dir(root, org, repo);
        let snapshots_dir = repo_dir.join("snapshots");
        if !snapshots_dir.is_dir() {
            continue;
        }

        // Prefer the active `refs/main` commit hash if present.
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

/// Locate the most relevant cached HuggingFace snapshot directory for `org/repo`.
pub fn find_hf_snapshot_dir(org: &str, repo: &str) -> Option<PathBuf> {
    let roots = hf_hub_cache_roots();
    hf_snapshot_dirs_in_roots(&roots, org, repo).into_iter().next()
}

/// Locate a cached file inside `org/repo` snapshots across explicit `roots`.
///
/// If `preferred_names` is non-empty, filenames are searched in priority order across
/// snapshots (preferring `refs/main`). If `preferred_names` is empty, returns the first
/// regular file in the active snapshot.
pub fn find_hf_snapshot_file_in_roots(
    roots: &[PathBuf],
    org: &str,
    repo: &str,
    preferred_names: &[&str],
) -> Option<PathBuf> {
    let snap_dirs = hf_snapshot_dirs_in_roots(roots, org, repo);
    if !preferred_names.is_empty() {
        for name in preferred_names {
            for dir in &snap_dirs {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
        return None;
    }

    for dir in snap_dirs {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        if let Some(first) = files.into_iter().next() {
            return Some(first);
        }
    }
    None
}

/// Locate a cached file inside `org/repo` snapshots in the shared HuggingFace Hub cache.
pub fn find_hf_snapshot_file(
    org: &str,
    repo: &str,
    preferred_names: &[&str],
) -> Option<PathBuf> {
    let roots = hf_hub_cache_roots();
    find_hf_snapshot_file_in_roots(&roots, org, repo, preferred_names)
}

// =============================================================================
// HuggingFace CLI Discovery (`hf` > `huggingface-cli`)
// =============================================================================

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| (m.permissions().mode() & 0o111) != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Locate the HuggingFace CLI binary, preferring `hf` then `huggingface-cli`,
/// searching `$PATH`, `/opt/homebrew/bin`, `/usr/local/bin`, and `$HOME/.local/bin`.
pub fn find_hf_cli() -> Option<PathBuf> {
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if !dir.as_os_str().is_empty() && !search_dirs.contains(&dir) {
                search_dirs.push(dir);
            }
        }
    }
    for extra in ["/opt/homebrew/bin", "/usr/local/bin"] {
        let p = PathBuf::from(extra);
        if !search_dirs.contains(&p) {
            search_dirs.push(p);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let local_bin = PathBuf::from(home).join(".local").join("bin");
        if !search_dirs.contains(&local_bin) {
            search_dirs.push(local_bin);
        }
    }

    for bin_name in ["hf", "huggingface-cli"] {
        for dir in &search_dirs {
            let cand = dir.join(bin_name);
            if is_executable_file(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

// =============================================================================
// Download Target Resolution & Execution
// =============================================================================

/// A single HuggingFace Hub repository (+ optional file subset) to download into
/// the standard shared HF Hub cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfDownloadItem {
    pub repo_id: String,
    pub files: Vec<String>,
}

/// Optional post-download `.pupbin` packing step for Pack-of-Pups presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostDownloadPack {
    /// Q8 dense + Q8 lm_head/embed + Q4 DFlash2 (`pack-of-pups-q8-df4.pupbin`).
    PupsQ8,
    /// Hadamard-rotated Q4_0 dense + Q6 lm_head/embed + Q4 DFlash2 (`pack-of-pups-q4h-df4.pupbin`).
    PupsQ4H,
}

impl PostDownloadPack {
    pub fn dense_bits(self) -> u8 {
        match self {
            Self::PupsQ8 => 8,
            Self::PupsQ4H => 4,
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::PupsQ8 => "pack-of-pups-q8-df4.pupbin",
            Self::PupsQ4H => "pack-of-pups-q4h-df4.pupbin",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PupsQ8 => "Q8 dense + DFlash2 Q4",
            Self::PupsQ4H => "Q4H (Hadamard Q4) + Q6 + DFlash2 Q4",
        }
    }
}

/// Resolved download plan for a `pewter download <target>` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadPlan {
    pub target_label: String,
    pub items: Vec<HfDownloadItem>,
    pub pack: Option<PostDownloadPack>,
}

/// Resolve a preset slug, model family alias, or explicit `org/repo` string into a [`DownloadPlan`].
pub fn resolve_download_plan(target: &str) -> Result<DownloadPlan> {
    let raw = target.trim();
    if raw.is_empty() {
        bail!("Download target cannot be empty");
    }

    let normalized = raw
        .trim_start_matches("--")
        .to_ascii_lowercase()
        .replace('_', "-");

    match normalized.as_str() {
        "glimmer" | "glimmer-fast" | "glimmer-low-ram" | "glimmer-ora-2.5" => Ok(DownloadPlan {
            target_label: normalized,
            items: vec![
                HfDownloadItem {
                    repo_id: "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF".to_string(),
                    files: vec![
                        "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf".to_string(),
                        "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".to_string(),
                    ],
                },
                HfDownloadItem {
                    repo_id: "AtomicChat/Muse-Glimmer-1.5-30B-GGUF".to_string(),
                    files: vec!["muse-assets/vocab.bin".to_string()],
                },
            ],
            pack: None,
        }),
        "glimmer-3.1" | "glimmer-ora-3.1" => Ok(DownloadPlan {
            target_label: normalized,
            items: vec![
                HfDownloadItem {
                    repo_id: "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF".to_string(),
                    files: vec![
                        "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf".to_string(),
                        "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".to_string(),
                    ],
                },
                HfDownloadItem {
                    repo_id: "AtomicChat/Muse-Glimmer-1.5-30B-GGUF".to_string(),
                    files: vec!["muse-assets/vocab.bin".to_string()],
                },
            ],
            pack: None,
        }),
        "pups" | "pups-fast" => Ok(DownloadPlan {
            target_label: normalized,
            items: vec![
                HfDownloadItem {
                    repo_id: "LoyalAI/Pack-of-Pups".to_string(),
                    files: Vec::new(),
                },
                HfDownloadItem {
                    repo_id: "RadixArk/Qwen4-35B-A3B-Dflash2".to_string(),
                    files: Vec::new(),
                },
            ],
            pack: Some(PostDownloadPack::PupsQ8),
        }),
        "pups-balanced" | "pups-low-ram" | "pups-ultra-low" => Ok(DownloadPlan {
            target_label: normalized,
            items: vec![
                HfDownloadItem {
                    repo_id: "LoyalAI/Pack-of-Pups".to_string(),
                    files: Vec::new(),
                },
                HfDownloadItem {
                    repo_id: "RadixArk/Qwen4-35B-A3B-Dflash2".to_string(),
                    files: Vec::new(),
                },
            ],
            pack: Some(PostDownloadPack::PupsQ4H),
        }),
        "inkling" | "inkling-fast" | "inkling-2" | "inkling2" | "inkling-2-mini" => {
            Ok(DownloadPlan {
                target_label: normalized,
                items: vec![HfDownloadItem {
                    repo_id: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF".to_string(),
                    files: vec!["Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf".to_string()],
                }],
                pack: None,
            })
        }
        "nemochonk" | "nemochonk-fast" | "nemochonk-low-ram" | "nemochonk-nano" | "mistral-5"
        | "mistral5" => Ok(DownloadPlan {
            target_label: normalized,
            items: vec![HfDownloadItem {
                repo_id: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF".to_string(),
                files: vec!["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf".to_string()],
            }],
            pack: None,
        }),
        "neutrino" | "neutrino-fast" | "neutrino-compact" => Ok(DownloadPlan {
            target_label: normalized,
            items: vec![
                HfDownloadItem {
                    repo_id: "FermionResearch/Neutrino-2".to_string(),
                    files: Vec::new(),
                },
                HfDownloadItem {
                    repo_id: "FermionResearch/Neutrino-2-Draft".to_string(),
                    files: Vec::new(),
                },
            ],
            pack: None,
        }),
        _ => {
            // Accept explicit `org/repo` HuggingFace repository IDs (preserving original case).
            let parts: Vec<&str> = raw.split('/').collect();
            if parts.len() == 2
                && !parts[0].is_empty()
                && !parts[1].is_empty()
                && !raw.chars().any(char::is_whitespace)
                && !raw.starts_with('-')
            {
                Ok(DownloadPlan {
                    target_label: raw.to_string(),
                    items: vec![HfDownloadItem {
                        repo_id: raw.to_string(),
                        files: Vec::new(),
                    }],
                    pack: None,
                })
            } else {
                bail!(
                    "Unknown download target '{raw}'. Supported targets: \
                     glimmer, glimmer-fast, glimmer-low-ram, glimmer-ora-2.5, glimmer-3.1, \
                     pups, pups-fast, pups-balanced, pups-low-ram, pups-ultra-low, \
                     inkling, inkling-fast, nemochonk, nemochonk-fast, nemochonk-low-ram, \
                     neutrino, neutrino-fast, neutrino-compact, or an explicit <org>/<repo>."
                );
            }
        }
    }
}

/// Build the exact `hf download` argument list for a single [`HfDownloadItem`].
///
/// Guarantees `--local-dir` is never passed so files always land in the shared HF Hub cache.
pub fn build_hf_download_args(item: &HfDownloadItem) -> Vec<String> {
    let mut args = Vec::with_capacity(2 + item.files.len());
    args.push("download".to_string());
    args.push(item.repo_id.clone());
    for file in &item.files {
        args.push(file.clone());
    }
    args
}

fn default_pewter_cache_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME")
        .ok_or_else(|| anyhow!("HOME environment variable is not set"))?;
    Ok(PathBuf::from(home).join(".cache").join("pewter"))
}

/// Ensure AtomicChat's 282 KB pruned draft vocabulary (`muse-assets/vocab.bin`) is cached
/// in the shared HuggingFace Hub cache, returning its local path if available.
///
/// - Fast path: immediately returns the cached path if already present on disk (zero network).
/// - Online auto-cache: if missing and `hf`/`huggingface-cli` is installed (and neither
///   `HF_HUB_OFFLINE=1` nor `PEWTER_OFFLINE=1` is set), performs a best-effort `hf download`
///   into the shared `~/.cache/huggingface/hub/` cache without `--local-dir`.
/// - Offline / airgapped safe: silently returns `None` on failure so inference falls back
///   gracefully to the full 202,048-row draft vocabulary.
pub fn ensure_glimmer_draft_vocab_cached() -> Option<PathBuf> {
    if let Some(cached) = crate::muse_selector::resolve_default_draft_vocab_path() {
        return Some(cached);
    }
    #[cfg(test)]
    {
        return None;
    }
    #[cfg(not(test))]
    {
        let offline = std::env::var("HF_HUB_OFFLINE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
            || std::env::var("PEWTER_OFFLINE")
                .ok()
                .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        if offline {
            return None;
        }
        let hf_cli = find_hf_cli()?;
        let item = HfDownloadItem {
            repo_id: "AtomicChat/Muse-Glimmer-1.5-30B-GGUF".to_string(),
            files: vec!["muse-assets/vocab.bin".to_string()],
        };
        let args = build_hf_download_args(&item);
        let status = Command::new(&hf_cli)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .ok()?;
        if status.success() {
            crate::muse_selector::resolve_default_draft_vocab_path()
        } else {
            None
        }
    }
}

/// Download the requested model or preset into the standard shared HuggingFace Hub cache
/// (`HF_HUB_CACHE` > `$HF_HOME/hub` > `~/.cache/huggingface/hub/`), and pack `.pupbin` when
/// targeting Pack-of-Pups.
pub fn download_model_for_target(target: &str) -> Result<()> {
    let plan = resolve_download_plan(target)?;
    let hf_cli = find_hf_cli().ok_or_else(|| {
        anyhow!(
            "Could not find `hf` or `huggingface-cli` in PATH, /opt/homebrew/bin, or /usr/local/bin.\n\
             Install it with: `brew install huggingface-cli` or `uv tool install huggingface_hub`."
        )
    })?;
    let cache_root = primary_hf_hub_cache_root();

    println!("[pewter download] Target             : {}", plan.target_label);
    println!("[pewter download] HuggingFace CLI    : {}", hf_cli.display());
    println!(
        "[pewter download] Shared HF Hub Cache: {}",
        cache_root.display()
    );
    println!(
        "[pewter download] Policy             : Shared cache (no --local-dir) — reusable by mlx-lm, omlx, llama.cpp & transformers"
    );
    let _ = io::stdout().flush();

    let total_items = plan.items.len();
    for (idx, item) in plan.items.iter().enumerate() {
        let args = build_hf_download_args(item);
        if item.files.is_empty() {
            println!(
                "[pewter download] ({}/{}) Downloading {} -> {}",
                idx + 1,
                total_items,
                item.repo_id,
                cache_root.display()
            );
        } else {
            println!(
                "[pewter download] ({}/{}) Downloading {} [{}] -> {}",
                idx + 1,
                total_items,
                item.repo_id,
                item.files.join(", "),
                cache_root.display()
            );
        }
        let _ = io::stdout().flush();

        let status = Command::new(&hf_cli)
            .args(&args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| {
                format!(
                    "Failed to run `{} {}`",
                    hf_cli.display(),
                    args.join(" ")
                )
            })?;

        if !status.success() {
            bail!(
                "`{} {}` failed with exit status {}",
                hf_cli.display(),
                args.join(" "),
                status
            );
        }
    }

    if let Some(pack_mode) = plan.pack {
        let hf_snap = find_hf_snapshot_dir("LoyalAI", "Pack-of-Pups").ok_or_else(|| {
            anyhow!(
                "Downloaded LoyalAI/Pack-of-Pups, but could not locate its snapshot in {}",
                cache_root.display()
            )
        })?;
        let df_snap = find_hf_snapshot_dir("RadixArk", "Qwen4-35B-A3B-Dflash2");

        let cache_dir = default_pewter_cache_dir()?;
        fs::create_dir_all(&cache_dir).with_context(|| {
            format!("Failed to create pewter cache directory '{}'", cache_dir.display())
        })?;
        let out_pupbin = cache_dir.join(pack_mode.filename());

        let pewter_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("pewter"));
        let dense_bits = pack_mode.dense_bits().to_string();
        let mut pack_args: Vec<String> = vec![
            "pack".to_string(),
            "--hf-dir".to_string(),
            hf_snap.to_string_lossy().to_string(),
            "--dense-bits".to_string(),
            dense_bits,
            "--dflash-bits".to_string(),
            "4".to_string(),
            "--out".to_string(),
            out_pupbin.to_string_lossy().to_string(),
        ];
        if let Some(ref df_dir) = df_snap {
            pack_args.push("--dflash-dir".to_string());
            pack_args.push(df_dir.to_string_lossy().to_string());
        }

        println!(
            "[pewter download] Packing cached snapshot ({}) -> {}",
            pack_mode.label(),
            out_pupbin.display()
        );
        let _ = io::stdout().flush();

        let status = Command::new(&pewter_exe)
            .args(&pack_args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| format!("Failed to invoke `{}` pack", pewter_exe.display()))?;

        if !status.success() {
            bail!("`pewter pack` failed with exit status {status}");
        }
        println!(
            "[pewter download] Ready: packed container at {}",
            out_pupbin.display()
        );
    }

    println!(
        "[pewter download] Complete! Shared HF Hub cache: {} (reusable by mlx-lm, omlx, llama.cpp)",
        cache_root.display()
    );
    let _ = io::stdout().flush();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_hub_cache_roots_respects_priority_and_deduplicates() {
        let roots = hf_hub_cache_roots_from(
            Some("/custom/hub"),
            Some("/custom/hf_home"),
            Some("/users/tester"),
        );
        assert_eq!(
            roots,
            vec![
                PathBuf::from("/custom/hub"),
                PathBuf::from("/custom/hf_home/hub"),
                PathBuf::from("/users/tester/.cache/huggingface/hub"),
            ]
        );

        // Deduplicates identical entries and ignores blank values.
        let dedup = hf_hub_cache_roots_from(
            Some("  /shared/hub  "),
            Some("/shared"),
            Some("   "),
        );
        assert_eq!(dedup, vec![PathBuf::from("/shared/hub")]);
    }

    #[test]
    fn find_hf_snapshot_file_prefers_refs_main_and_preferred_names() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("download_unit_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        let repo = base.join("models--oracomputing--Muse-Glimmer-1.5-30B-Ora-GGUF");
        let snap_old = repo.join("snapshots").join("aaaa1111");
        let snap_main = repo.join("snapshots").join("bbbb2222");
        let refs_dir = repo.join("refs");
        fs::create_dir_all(&snap_old).unwrap();
        fs::create_dir_all(&snap_main).unwrap();
        fs::create_dir_all(&refs_dir).unwrap();

        fs::write(refs_dir.join("main"), "aaaa1111\n").unwrap();
        fs::write(snap_old.join("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"), b"GGUF").unwrap();
        fs::write(snap_main.join("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"), b"GGUF").unwrap();
        fs::write(snap_main.join("Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf"), b"GGUF").unwrap();

        let roots = vec![base.clone()];
        // Active refs/main (`aaaa1111`) is checked before lexicographically newer `bbbb2222`.
        let found_25 = find_hf_snapshot_file_in_roots(
            &roots,
            "oracomputing",
            "Muse-Glimmer-1.5-30B-Ora-GGUF",
            &["Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"],
        )
        .unwrap();
        assert_eq!(found_25, snap_old.join("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf"));

        // Falls through to `bbbb2222` when `refs/main` snapshot does not hold the preferred file.
        let found_31 = find_hf_snapshot_file_in_roots(
            &roots,
            "oracomputing",
            "Muse-Glimmer-1.5-30B-Ora-GGUF",
            &["Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf"],
        )
        .unwrap();
        assert_eq!(found_31, snap_main.join("Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf"));

        // Missing preferred file returns None instead of an unrelated file.
        assert!(
            find_hf_snapshot_file_in_roots(
                &roots,
                "oracomputing",
                "Muse-Glimmer-1.5-30B-Ora-GGUF",
                &["nonexistent.gguf"],
            )
            .is_none()
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_download_plan_maps_all_targets_without_local_dir() {
        for alias in ["glimmer", "glimmer-fast", "glimmer-low-ram", "glimmer-ora-2.5", "--glimmer_fast"] {
            let plan = resolve_download_plan(alias).unwrap();
            assert_eq!(plan.items.len(), 2);
            assert_eq!(plan.items[0].repo_id, "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF");
            assert_eq!(
                plan.items[0].files,
                vec![
                    "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf".to_string(),
                    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".to_string(),
                ]
            );
            assert_eq!(plan.items[1].repo_id, "AtomicChat/Muse-Glimmer-1.5-30B-GGUF");
            assert_eq!(plan.items[1].files, vec!["muse-assets/vocab.bin".to_string()]);
            assert_eq!(plan.pack, None);
            for item in &plan.items {
                let args = build_hf_download_args(item);
                assert!(!args.iter().any(|a| a.contains("local-dir")));
            }
        }

        let g31 = resolve_download_plan("glimmer-3.1").unwrap();
        assert_eq!(g31.items.len(), 2);
        assert_eq!(
            g31.items[0].files,
            vec![
                "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf".to_string(),
                "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".to_string(),
            ]
        );
        assert_eq!(g31.items[1].repo_id, "AtomicChat/Muse-Glimmer-1.5-30B-GGUF");
        assert_eq!(g31.items[1].files, vec!["muse-assets/vocab.bin".to_string()]);

        for fast in ["pups", "pups-fast"] {
            let plan = resolve_download_plan(fast).unwrap();
            assert_eq!(plan.items.len(), 2);
            assert_eq!(plan.items[0].repo_id, "LoyalAI/Pack-of-Pups");
            assert_eq!(plan.items[1].repo_id, "RadixArk/Qwen4-35B-A3B-Dflash2");
            assert_eq!(plan.pack, Some(PostDownloadPack::PupsQ8));
        }

        for q4 in ["pups-balanced", "pups-low-ram", "pups-ultra-low", "pups_low_ram"] {
            let plan = resolve_download_plan(q4).unwrap();
            assert_eq!(plan.pack, Some(PostDownloadPack::PupsQ4H));
        }

        for n in ["neutrino", "neutrino-fast", "neutrino-compact"] {
            let plan = resolve_download_plan(n).unwrap();
            assert_eq!(plan.items.len(), 2);
            assert_eq!(plan.items[0].repo_id, "FermionResearch/Neutrino-2");
            assert_eq!(plan.items[1].repo_id, "FermionResearch/Neutrino-2-Draft");
            assert_eq!(plan.pack, None);
        }

        for nc in ["nemochonk", "nemochonk-fast", "nemochonk-low-ram", "--nemochonk_fast"] {
            let plan = resolve_download_plan(nc).unwrap();
            assert_eq!(plan.items.len(), 1);
            assert_eq!(
                plan.items[0].repo_id,
                "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
            );
            assert_eq!(
                plan.items[0].files,
                vec!["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf".to_string()]
            );
            assert_eq!(plan.pack, None);
            let args = build_hf_download_args(&plan.items[0]);
            assert!(!args.iter().any(|a| a.contains("local-dir")));
        }

        let custom = resolve_download_plan("mlx-community/Qwen3-30B-A3B-4bit").unwrap();
        assert_eq!(custom.items.len(), 1);
        assert_eq!(custom.items[0].repo_id, "mlx-community/Qwen3-30B-A3B-4bit");
        assert!(custom.items[0].files.is_empty());
        assert_eq!(custom.pack, None);

        assert!(resolve_download_plan("not-a-valid-target").is_err());
        assert!(resolve_download_plan("").is_err());
    }
}
