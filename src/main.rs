#[allow(dead_code)]
mod ane;
#[allow(dead_code)]
mod audit;
#[allow(dead_code)]
mod checkpoint;
#[allow(dead_code)]
mod dflash;
#[allow(dead_code)]
mod dspine2;
#[allow(dead_code)]
mod download;
#[allow(dead_code)]
mod embed_stream;
#[allow(dead_code)]
mod engram;
#[allow(dead_code)]
mod expert_cache;
#[allow(dead_code)]
mod format;
#[allow(dead_code)]
mod gguf;
#[allow(dead_code)]
mod glimmer;
#[allow(dead_code)]
mod grammar;
#[allow(dead_code)]
mod hkv;
#[allow(dead_code)]
mod inkling;
#[allow(dead_code)]
mod int8_prefill;
#[allow(dead_code)]
mod memory_plan;
#[allow(dead_code)]
mod metal;
#[allow(dead_code)]
mod model;
#[allow(dead_code)]
mod muse_selector;
mod nemochonk;
#[allow(dead_code)]
mod neutrino;
#[allow(dead_code)]
mod pack;
#[allow(dead_code)]
mod picker;
#[allow(dead_code)]
mod presets;
#[allow(dead_code)]
mod prompt_lookup;
#[allow(dead_code)]
mod s3_pack;
#[allow(dead_code)]
mod sampling;
#[allow(dead_code)]
mod server;
#[allow(dead_code)]
mod state;
#[allow(dead_code)]
mod sysmon;
#[allow(dead_code)]
mod telemetry;
#[allow(dead_code)]
mod think_leash;
#[allow(dead_code)]
mod tokenizer;
#[allow(dead_code)]
mod tui;
#[allow(dead_code)]
mod tune;

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand, ValueEnum};
use objc2_metal::MTLCommandBuffer;

use crate::checkpoint::{
    DEFAULT_PREFIX_CACHE_SLOTS, DEFAULT_SESSION_DISK_MIB, PrefixCheckpointBank,
    find_system_block_byte_end,
};
use crate::dflash::{
    CopyOnlyFastPath, DFlashAdaptiveController, DFlashDrafter, DFlashRingState, DFlashShortlist,
    compute_top1_prob, verify_greedy, verify_greedy_k,
};
use crate::dspine2::{
    DSPINE2_NUM_PROPOSALS, DSpine2Drafter, DSpine2Scratch, dspine2_env_config,
    verify_dspine2_sampled,
};
use crate::embed_stream::EmbedMode;
use crate::engram::EngramMode;
use crate::grammar::{JsonGrammarState, select_constrained_token};
use crate::metal::MtlBuffer;
use crate::model::{LogitsMode, PupEngine};
use crate::pack::PackOptions;
use crate::prompt_lookup::{GlobalSamCache, GlobalSamConfig, propose_prompt_lookup};
use crate::sampling::{
    Rng64, SamplingParams, SamplingPenalties, adaptive_slru_p_min, sample_dflash_drafts,
    sample_from_logits, truncate_draft_by_confidence, verify_speculative_exact,
};
use crate::server::{
    GenChunk, GenRequest, InferenceBackend, StuckDetectorConfig, StuckDetectorMode, TokenLogprob,
    compute_token_logprob,
};
use crate::state::{DEFAULT_MAX_SEQ, ModelState};
use crate::telemetry::{EngineConfigInfo, TelemetryStore};
use crate::tokenizer::PupTokenizer;
use crate::tune::{ChipTuneProfile, default_tune_profile_path, load_tune_profile, save_tune_profile};

fn default_session_cache_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("pewter")
            .join("sessions")
    } else {
        PathBuf::from("sessions")
    }
}

fn default_pupbin_path() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        let primary = PathBuf::from(&home)
            .join(".cache")
            .join("pewter")
            .join("pack-of-pups.pupbin");
        if primary.is_file() {
            return primary;
        }
        let legacy = PathBuf::from(home)
            .join(".cache")
            .join("pups-metal")
            .join("pack-of-pups.pupbin");
        if legacy.is_file() {
            return legacy;
        }
        primary
    } else {
        PathBuf::from("pack-of-pups.pupbin")
    }
}

fn discover_hf_snapshot(repo_folder: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snapshots = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(repo_folder)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    entries.pop()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LaunchHarness {
    /// Launch Anthropic Claude Code pointed at pewter's /v1/messages endpoint
    Claude,
    /// Launch Pi coding agent pointed at pewter's /v1/chat/completions endpoint
    Pi,
    /// Launch OpenCode pointed at pewter's OpenAI + Ollama endpoints
    Opencode,
}

impl LaunchHarness {
    fn binary_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Pi => "pi",
            Self::Opencode => "opencode",
        }
    }
}

#[derive(Parser)]
#[command(
    name = "pewter",
    about = "Native Apple Silicon Rust + Metal 4.0 / 3.1 inference engine (Pack-of-Pups, Muse Glimmer 1.5-30B, Inkling-2-Mini, Mistral 5 NemoChonk 95B-A7B, Neutrino-2). Run with no arguments for the interactive TUI model & mode picker."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Pack HF LoyalAI/Pack-of-Pups (+ optional DFlash2) snapshot into a zero-copy .pupbin container
    Pack {
        /// Path to HuggingFace snapshot directory for LoyalAI/Pack-of-Pups (auto-discovered from ~/.cache/huggingface if omitted)
        #[arg(long)]
        hf_dir: Option<PathBuf>,
        #[arg(short, long, default_value_os_t = default_pupbin_path())]
        out: PathBuf,
        /// Optional path to HuggingFace snapshot directory for RadixArk/Qwen4-35B-A3B-Dflash2 (auto-discovered if omitted)
        #[arg(long)]
        dflash_dir: Option<PathBuf>,
        /// Dense projection precision in bits: 8 (lossless), 6 (Q6_0), or 4 (Hadamard-rotated Q4_0)
        #[arg(long, default_value_t = 8)]
        dense_bits: u8,
        /// LM head precision in bits: 8 or 6 (defaults to 6 when --dense-bits 4 or 6, else 8)
        #[arg(long)]
        lm_head_bits: Option<u8>,
        /// Embedding precision in bits: 8 or 6 (defaults to 6 when --dense-bits 4 or 6, else 8)
        #[arg(long)]
        embed_bits: Option<u8>,
        /// DFlash2 drafter precision in bits: 4 (default, lossless on target!) or 8
        #[arg(long, default_value_t = 4)]
        dflash_bits: u8,
        /// Disable H_128 Hadamard rotation when --dense-bits 4
        #[arg(long)]
        no_hadamard_q4: bool,
        /// Store embeddings inline inside shared_buf instead of a separate SSD-streamable section
        #[arg(long)]
        inline_embed: bool,
        #[arg(long)]
        max_layers: Option<usize>,
    },
    /// Inspect a .pupbin file and verify zero-copy Metal mmap load time
    Info {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
    },
    /// Run exact numerical & greedy token parity check against reference JSON
    Parity {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
        #[arg(long, default_value = "/tmp/pup_ref_parity.json")]
        ref_json: PathBuf,
        #[arg(long, default_value = "ssd")]
        engram: String,
        #[arg(long, default_value = "ssd")]
        embed: String,
        #[arg(long)]
        expert_cache_mib: Option<usize>,
        #[arg(long)]
        dflash: bool,
        /// Opt-in DSpine2 zero-draft-KV drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`, auto-discovered in HF Hub cache or explicit path; also via `PUPS_DSPINE2=1|<PATH>`)
        #[arg(long, num_args = 0..=1, value_name = "PATH")]
        dspine2: Option<Option<PathBuf>>,
        #[arg(long)]
        no_adaptive_draft: bool,
        /// DFlash2 per-token confidence truncation threshold p_min (omit for auto SLRU-adaptive; 0.0 disables)
        #[arg(long)]
        dflash_p_min: Option<f32>,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ, value_parser = parse_max_seq)]
        max_seq: usize,
    },
    /// Generate text from a prompt
    Generate {
        /// Model path or shortcut (`glimmer`, `neutrino`, `.pupbin`, `.gguf`). Omit with a preset flag (e.g. `--pups-low-ram`).
        pupbin: Option<PathBuf>,
        #[command(flatten)]
        presets: presets::PresetArgs,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value = "ssd")]
        engram: String,
        #[arg(long, default_value = "ssd")]
        embed: String,
        #[arg(long)]
        expert_cache_mib: Option<usize>,
        #[arg(long)]
        dflash: bool,
        /// Opt-in DSpine2 zero-draft-KV drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`, auto-discovered in HF Hub cache or explicit path; also via `PUPS_DSPINE2=1|<PATH>`)
        #[arg(long, num_args = 0..=1, value_name = "PATH")]
        dspine2: Option<Option<PathBuf>>,
        #[arg(long)]
        no_adaptive_draft: bool,
        /// DFlash2 per-token confidence truncation threshold p_min (omit for auto SLRU-adaptive; 0.0 disables)
        #[arg(long)]
        dflash_p_min: Option<f32>,
        #[arg(long, value_parser = parse_max_seq)]
        max_seq: Option<usize>,
        #[arg(long)]
        thinking: bool,
        /// Opt-in reasoning-spiral early-stop leash: cleanly closes runaway `<think>` loops and resumes the answer (also via `PEWTER_THINK_LEASH=1`)
        #[arg(long)]
        think_leash: bool,
        /// Reserve N trailing tokens out of `--max-tokens` for the visible answer by cleanly closing `<think>` when remaining tokens reach N (`0` = disabled; also via `PEWTER_THINKING_ANSWER_ROOM`)
        #[arg(long, default_value_t = 0)]
        thinking_answer_room: usize,
        #[arg(long)]
        raw: bool,
        /// Sampling temperature (0.0 = exact greedy; > 0.0 uses lossless Leviathan-Chen rejection sampling under DFlash2)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-p nucleus sampling threshold (used when --temperature > 0)
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// KV cache compression mode for Neutrino-2 (k4v2, k3v2, k2qjl, fp16, auto)
        #[arg(long)]
        kv_mode: Option<String>,
        /// Enable Fermion-KV block skipping for Neutrino-2
        #[arg(long)]
        kv_blk_skip: bool,
        /// Prefill chunk size override (e.g., 256, 512, 1024)
        #[arg(long)]
        prefill_chunk: Option<usize>,
        /// Optional DFlash-2 GGUF path for Muse Glimmer 1.5 (auto-discovered sibling if omitted)
        #[arg(long)]
        dflash_gguf: Option<PathBuf>,
        /// Optional layer cache RAM cap in MiB for Muse Glimmer 1.5 Low-RAM streaming
        #[arg(long)]
        layer_cache_mib: Option<usize>,
        /// Maximum speculative proposals per verify step for Muse Glimmer DFlash-2 (1..=15)
        #[arg(long)]
        dflash_k: Option<usize>,
        /// Zero-RAM ContextCopyOnly speculation for Muse Glimmer (skip loading DFlash-2, widen SAM 7->15; also via `GLIMMER_CONTEXT_COPY_ONLY=1`)
        #[arg(long)]
        context_copy_only: bool,
        /// Encrypt NVMe-parked session checkpoints & cold KV blocks with a per-session AES-256-GCM key (crypto-shredded on exit; also via `PEWTER_ENCRYPT_CACHE=1`)
        #[arg(long)]
        encrypt_cache: bool,
        /// Optional HorizonKV bounded O(1) active GPU KV token budget for Pack-of-Pups QSA (e.g. `4096` for 128K+ contexts; also via `PEWTER_KV_GPU_TOKENS`)
        #[arg(long, value_parser = parse_max_seq)]
        kv_gpu_tokens: Option<usize>,
        /// KV cache quantization mode for Muse Glimmer (`q8`, `k8v4`, `tq4`; also via `PEWTER_KV_QUANT`)
        #[arg(long)]
        kv_quant: Option<String>,
        /// Opt-in 64–128-row prefill bulk verification after 3 consecutive full copy blocks (also via `PEWTER_BULK_COPY=1`)
        #[arg(long)]
        bulk_copy: bool,
        /// Opt-in block-sparse KV attention pruning for Muse Glimmer (sets `GLIMMER_BLOCK_SPARSE=1`)
        #[arg(long)]
        block_sparse: bool,
        /// Prefill activation precision (`bf16`, `int8`, `auto`; INT8 activates on Apple10/M5+ and falls back to BF16 on M1–M4; also via `PEWTER_PREFILL_PRECISION`)
        #[arg(long)]
        prefill: Option<String>,
        /// Opt-in AtomicBot Muse neural tree selector (`1` for HF cache auto-discovery or path to `selector.bin`; also via `GLIMMER_NEURAL_SELECTOR`)
        #[arg(long)]
        neural_selector: Option<String>,
        /// Opt-in AtomicBot Muse pruned draft vocabulary (`1` for HF cache auto-discovery or path to `vocab.bin`; also via `GLIMMER_DRAFT_VOCAB`)
        #[arg(long)]
        draft_vocab: Option<String>,
    },
    /// Interactive streaming chat CLI
    Chat {
        /// Model path or shortcut (`glimmer`, `neutrino`, `.pupbin`, `.gguf`). Omit to pick interactively or use a preset flag.
        pupbin: Option<PathBuf>,
        #[command(flatten)]
        presets: presets::PresetArgs,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value = "ssd")]
        engram: String,
        #[arg(long, default_value = "ssd")]
        embed: String,
        #[arg(long)]
        expert_cache_mib: Option<usize>,
        #[arg(long)]
        dflash: bool,
        /// Opt-in DSpine2 zero-draft-KV drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`, auto-discovered in HF Hub cache or explicit path; also via `PUPS_DSPINE2=1|<PATH>`)
        #[arg(long, num_args = 0..=1, value_name = "PATH")]
        dspine2: Option<Option<PathBuf>>,
        #[arg(long)]
        no_adaptive_draft: bool,
        /// DFlash2 per-token confidence truncation threshold p_min (omit for auto SLRU-adaptive; 0.0 disables)
        #[arg(long)]
        dflash_p_min: Option<f32>,
        #[arg(long, value_parser = parse_max_seq)]
        max_seq: Option<usize>,
        #[arg(long)]
        thinking: bool,
        /// Opt-in reasoning-spiral early-stop leash: cleanly closes runaway `<think>` loops and resumes the answer (also via `PEWTER_THINK_LEASH=1`)
        #[arg(long)]
        think_leash: bool,
        /// Reserve N trailing tokens out of `--max-tokens` for the visible answer by cleanly closing `<think>` when remaining tokens reach N (`0` = disabled; also via `PEWTER_THINKING_ANSWER_ROOM`)
        #[arg(long, default_value_t = 0)]
        thinking_answer_room: usize,
        /// Sampling temperature (0.0 = greedy; > 0.0 uses lossless Leviathan-Chen rejection sampling under DFlash2)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-p nucleus sampling threshold (used when --temperature > 0)
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// KV cache compression mode for Neutrino-2 (k4v2, k3v2, k2qjl, fp16, auto)
        #[arg(long)]
        kv_mode: Option<String>,
        /// Enable Fermion-KV block skipping for Neutrino-2
        #[arg(long)]
        kv_blk_skip: bool,
        /// Prefill chunk size override
        #[arg(long)]
        prefill_chunk: Option<usize>,
        /// Optional DFlash-2 GGUF path for Muse Glimmer 1.5
        #[arg(long)]
        dflash_gguf: Option<PathBuf>,
        /// Optional layer cache RAM cap in MiB for Muse Glimmer 1.5 Low-RAM streaming
        #[arg(long)]
        layer_cache_mib: Option<usize>,
        /// Maximum speculative proposals per verify step for Muse Glimmer DFlash-2 (1..=15)
        #[arg(long)]
        dflash_k: Option<usize>,
        /// Zero-RAM ContextCopyOnly speculation for Muse Glimmer (skip loading DFlash-2, widen SAM 7->15; also via `GLIMMER_CONTEXT_COPY_ONLY=1`)
        #[arg(long)]
        context_copy_only: bool,
        /// Encrypt NVMe-parked session checkpoints & cold KV blocks with a per-session AES-256-GCM key (crypto-shredded on exit; also via `PEWTER_ENCRYPT_CACHE=1`)
        #[arg(long)]
        encrypt_cache: bool,
        /// Optional HorizonKV bounded O(1) active GPU KV token budget for Pack-of-Pups QSA (e.g. `4096` for 128K+ contexts; also via `PEWTER_KV_GPU_TOKENS`)
        #[arg(long, value_parser = parse_max_seq)]
        kv_gpu_tokens: Option<usize>,
        /// KV cache quantization mode for Muse Glimmer (`q8`, `k8v4`, `tq4`; also via `PEWTER_KV_QUANT`)
        #[arg(long)]
        kv_quant: Option<String>,
        /// Opt-in 64–128-row prefill bulk verification after 3 consecutive full copy blocks (also via `PEWTER_BULK_COPY=1`)
        #[arg(long)]
        bulk_copy: bool,
        /// Opt-in block-sparse KV attention pruning for Muse Glimmer (sets `GLIMMER_BLOCK_SPARSE=1`)
        #[arg(long)]
        block_sparse: bool,
        /// Prefill activation precision (`bf16`, `int8`, `auto`; INT8 activates on Apple10/M5+ and falls back to BF16 on M1–M4; also via `PEWTER_PREFILL_PRECISION`)
        #[arg(long)]
        prefill: Option<String>,
        /// Opt-in AtomicBot Muse neural tree selector (`1` for HF cache auto-discovery or path to `selector.bin`; also via `GLIMMER_NEURAL_SELECTOR`)
        #[arg(long)]
        neural_selector: Option<String>,
        /// Opt-in AtomicBot Muse pruned draft vocabulary (`1` for HF cache auto-discovery or path to `vocab.bin`; also via `GLIMMER_DRAFT_VOCAB`)
        #[arg(long)]
        draft_vocab: Option<String>,
    },
    /// Benchmark prefill (pp512) and 3-domain decode (tg128) + RAM footprint
    Bench {
        /// Model path or shortcut (`glimmer`, `neutrino`, `.pupbin`, `.gguf`). Omit to pick interactively or use a preset flag.
        pupbin: Option<PathBuf>,
        #[command(flatten)]
        presets: presets::PresetArgs,
        #[arg(long, default_value_t = 512)]
        pp_len: usize,
        #[arg(long, default_value_t = 128)]
        tg_len: usize,
        #[arg(long, default_value = "ssd")]
        engram: String,
        #[arg(long, default_value = "ssd")]
        embed: String,
        #[arg(long)]
        expert_cache_mib: Option<usize>,
        #[arg(long)]
        dflash: bool,
        /// Opt-in DSpine2 zero-draft-KV drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`, auto-discovered in HF Hub cache or explicit path; also via `PUPS_DSPINE2=1|<PATH>`)
        #[arg(long, num_args = 0..=1, value_name = "PATH")]
        dspine2: Option<Option<PathBuf>>,
        #[arg(long)]
        no_adaptive_draft: bool,
        /// DFlash2 per-token confidence truncation threshold p_min (omit for auto SLRU-adaptive; 0.0 disables)
        #[arg(long)]
        dflash_p_min: Option<f32>,
        #[arg(long, value_parser = parse_max_seq)]
        max_seq: Option<usize>,
        /// Launch the realtime Ratatui dashboard TUI during the benchmark
        #[arg(long, alias = "dashboard")]
        tui: bool,
        /// Dashboard refresh interval in milliseconds (default 250)
        #[arg(long, default_value_t = 250)]
        tui_interval_ms: u64,
        /// KV cache compression mode for Neutrino-2 (k4v2, k3v2, k2qjl, fp16, auto)
        #[arg(long)]
        kv_mode: Option<String>,
        /// Enable Fermion-KV block skipping for Neutrino-2
        #[arg(long)]
        kv_blk_skip: bool,
        /// Prefill chunk size override
        #[arg(long)]
        prefill_chunk: Option<usize>,
        /// Optional DFlash-2 GGUF path for Muse Glimmer 1.5
        #[arg(long)]
        dflash_gguf: Option<PathBuf>,
        /// Optional layer cache RAM cap in MiB for Muse Glimmer 1.5 Low-RAM streaming
        #[arg(long)]
        layer_cache_mib: Option<usize>,
        /// Maximum speculative proposals per verify step for Muse Glimmer DFlash-2 (1..=15)
        #[arg(long)]
        dflash_k: Option<usize>,
        /// Zero-RAM ContextCopyOnly speculation for Muse Glimmer (skip loading DFlash-2, widen SAM 7->15; also via `GLIMMER_CONTEXT_COPY_ONLY=1`)
        #[arg(long)]
        context_copy_only: bool,
        /// Encrypt NVMe-parked session checkpoints & cold KV blocks with a per-session AES-256-GCM key (crypto-shredded on exit; also via `PEWTER_ENCRYPT_CACHE=1`)
        #[arg(long)]
        encrypt_cache: bool,
        /// Optional HorizonKV bounded O(1) active GPU KV token budget for Pack-of-Pups QSA (e.g. `4096` for 128K+ contexts; also via `PEWTER_KV_GPU_TOKENS`)
        #[arg(long, value_parser = parse_max_seq)]
        kv_gpu_tokens: Option<usize>,
        /// KV cache quantization mode for Muse Glimmer (`q8`, `k8v4`, `tq4`; also via `PEWTER_KV_QUANT`)
        #[arg(long)]
        kv_quant: Option<String>,
        /// Opt-in 64–128-row prefill bulk verification after 3 consecutive full copy blocks (also via `PEWTER_BULK_COPY=1`)
        #[arg(long)]
        bulk_copy: bool,
        /// Opt-in block-sparse KV attention pruning for Muse Glimmer (sets `GLIMMER_BLOCK_SPARSE=1`)
        #[arg(long)]
        block_sparse: bool,
        /// Prefill activation precision (`bf16`, `int8`, `auto`; INT8 activates on Apple10/M5+ and falls back to BF16 on M1–M4; also via `PEWTER_PREFILL_PRECISION`)
        #[arg(long)]
        prefill: Option<String>,
        /// Opt-in AtomicBot Muse neural tree selector (`1` for HF cache auto-discovery or path to `selector.bin`; also via `GLIMMER_NEURAL_SELECTOR`)
        #[arg(long)]
        neural_selector: Option<String>,
        /// Opt-in AtomicBot Muse pruned draft vocabulary (`1` for HF cache auto-discovery or path to `vocab.bin`; also via `GLIMMER_DRAFT_VOCAB`)
        #[arg(long)]
        draft_vocab: Option<String>,
    },
    /// Profile cold-DRAM per-component GPU breakdown (T=1, T=8, T=512) + DFlash2 diagnostics
    Profile {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ, value_parser = parse_max_seq)]
        max_seq: usize,
        /// Optional DFlash-2 GGUF path for Muse Glimmer 1.5
        #[arg(long)]
        dflash_gguf: Option<PathBuf>,
        /// Optional layer cache RAM cap in MiB for Muse Glimmer 1.5
        #[arg(long)]
        layer_cache_mib: Option<usize>,
    },
    /// Start an OpenAI + Anthropic + Ollama compatible HTTP streaming server
    Serve {
        /// Model path or shortcut (`glimmer`, `neutrino`, `.pupbin`, `.gguf`). Omit to pick interactively or use a preset flag.
        pupbin: Option<PathBuf>,
        #[command(flatten)]
        presets: presets::PresetArgs,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        #[arg(long, default_value = "ssd")]
        engram: String,
        #[arg(long, default_value = "ssd")]
        embed: String,
        #[arg(long)]
        expert_cache_mib: Option<usize>,
        #[arg(long)]
        dflash: bool,
        /// Opt-in DSpine2 zero-draft-KV drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`, auto-discovered in HF Hub cache or explicit path; also via `PUPS_DSPINE2=1|<PATH>`)
        #[arg(long, num_args = 0..=1, value_name = "PATH")]
        dspine2: Option<Option<PathBuf>>,
        #[arg(long)]
        no_adaptive_draft: bool,
        /// DFlash2 per-token confidence truncation threshold p_min (omit for auto SLRU-adaptive; 0.0 disables)
        #[arg(long)]
        dflash_p_min: Option<f32>,
        #[arg(long, value_parser = parse_max_seq)]
        max_seq: Option<usize>,
        /// Launch the realtime Ratatui dashboard TUI alongside the HTTP server
        #[arg(long, alias = "dashboard")]
        tui: bool,
        /// Dashboard refresh interval in milliseconds (default 250)
        #[arg(long, default_value_t = 250)]
        tui_interval_ms: u64,
        /// Server-side agent stuck-loop detector: enforce (default), observe, or off
        #[arg(long, default_value = "enforce")]
        stuck_detector: String,
        /// Trip after this many argument-identical calls to the same tool (default 3)
        #[arg(long, default_value_t = 3)]
        stuck_repeat: usize,
        /// Trip after this many consecutive alternating A-B-A-B tool calls (default 6)
        #[arg(long, default_value_t = 6)]
        stuck_alt: usize,
        /// Trip after this many consecutive identical error returns from the same tool (default 2)
        #[arg(long, default_value_t = 2)]
        stuck_error: usize,
        /// Comma-separated extra tool names exempt from stuck-loop detection
        #[arg(long, default_value = "")]
        stuck_whitelist: String,
        /// Number of hybrid prefix checkpoints kept in CPU RAM (0 disables Session Bank; default 4)
        #[arg(long, default_value_t = DEFAULT_PREFIX_CACHE_SLOTS)]
        prefix_cache_slots: usize,
        /// Directory for ephemeral NVMe-parked conversation checkpoints (cleaned up on exit)
        #[arg(long, default_value_os_t = default_session_cache_dir())]
        session_cache_dir: PathBuf,
        /// Crash-safe persistent NVMe session directory for cold-restart prefix resume (4 KiB generation headers + atomic index + .corrupt quarantine)
        #[arg(long)]
        session_dir: Option<PathBuf>,
        /// Disk budget in MiB for NVMe-parked session checkpoints (0 disables disk parking; default 2048)
        #[arg(long, default_value_t = DEFAULT_SESSION_DISK_MIB)]
        session_disk_mib: usize,
        /// Enable opt-in deterministic greedy result dedup cache (SV-10; also via PUPS_RESULT_CACHE=1)
        #[arg(long)]
        result_cache: bool,
        /// Max entries for --result-cache (default 256)
        #[arg(long, default_value_t = crate::server::DEFAULT_RESULT_CACHE_MAX_ENTRIES)]
        result_cache_max_entries: usize,
        /// Max memory budget in MiB for --result-cache (default 32)
        #[arg(long, default_value_t = 32)]
        result_cache_max_mib: usize,
        /// Opt-in reasoning-spiral early-stop leash: cleanly closes runaway `<think>` loops and resumes the answer (also via `PEWTER_THINK_LEASH=1`)
        #[arg(long)]
        think_leash: bool,
        /// Reserve N trailing tokens out of `--max-tokens` for the visible answer by cleanly closing `<think>` when remaining tokens reach N (`0` = disabled; also via `PEWTER_THINKING_ANSWER_ROOM`)
        #[arg(long, default_value_t = 0)]
        thinking_answer_room: usize,
        /// KV cache compression mode for Neutrino-2 (k4v2, k3v2, k2qjl, fp16, auto)
        #[arg(long)]
        kv_mode: Option<String>,
        /// Enable Fermion-KV block skipping for Neutrino-2
        #[arg(long)]
        kv_blk_skip: bool,
        /// Prefill chunk size override
        #[arg(long)]
        prefill_chunk: Option<usize>,
        /// Optional DFlash-2 GGUF path for Muse Glimmer 1.5
        #[arg(long)]
        dflash_gguf: Option<PathBuf>,
        /// Optional layer cache RAM cap in MiB for Muse Glimmer 1.5 Low-RAM streaming
        #[arg(long)]
        layer_cache_mib: Option<usize>,
        /// Maximum speculative proposals per verify step for Muse Glimmer DFlash-2 (1..=15)
        #[arg(long)]
        dflash_k: Option<usize>,
        /// Zero-RAM ContextCopyOnly speculation for Muse Glimmer (skip loading DFlash-2, widen SAM 7->15; also via `GLIMMER_CONTEXT_COPY_ONLY=1`)
        #[arg(long)]
        context_copy_only: bool,
        /// Encrypt NVMe-parked session checkpoints & cold KV blocks with a per-session AES-256-GCM key (crypto-shredded on exit; also via `PEWTER_ENCRYPT_CACHE=1`)
        #[arg(long)]
        encrypt_cache: bool,
        /// Optional HorizonKV bounded O(1) active GPU KV token budget for Pack-of-Pups QSA (e.g. `4096` for 128K+ contexts; also via `PEWTER_KV_GPU_TOKENS`)
        #[arg(long, value_parser = parse_max_seq)]
        kv_gpu_tokens: Option<usize>,
        /// KV cache quantization mode for Muse Glimmer (`q8`, `k8v4`, `tq4`; also via `PEWTER_KV_QUANT`)
        #[arg(long)]
        kv_quant: Option<String>,
        /// Opt-in 64–128-row prefill bulk verification after 3 consecutive full copy blocks (also via `PEWTER_BULK_COPY=1`)
        #[arg(long)]
        bulk_copy: bool,
        /// Opt-in block-sparse KV attention pruning for Muse Glimmer (sets `GLIMMER_BLOCK_SPARSE=1`)
        #[arg(long)]
        block_sparse: bool,
        /// Prefill activation precision (`bf16`, `int8`, `auto`; INT8 activates on Apple10/M5+ and falls back to BF16 on M1–M4; also via `PEWTER_PREFILL_PRECISION`)
        #[arg(long)]
        prefill: Option<String>,
        /// Opt-in AtomicBot Muse neural tree selector (`1` for HF cache auto-discovery or path to `selector.bin`; also via `GLIMMER_NEURAL_SELECTOR`)
        #[arg(long)]
        neural_selector: Option<String>,
        /// Opt-in AtomicBot Muse pruned draft vocabulary (`1` for HF cache auto-discovery or path to `vocab.bin`; also via `GLIMMER_DRAFT_VOCAB`)
        #[arg(long)]
        draft_vocab: Option<String>,
    },
    /// Attach the realtime dashboard TUI to a running `pups serve` instance via /v1/metrics
    Monitor {
        /// Base URL of a running `pups serve` instance (default http://127.0.0.1:8080)
        #[arg(default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Poll / refresh interval in milliseconds (default 250)
        #[arg(long, default_value_t = 250)]
        interval_ms: u64,
    },
    /// Auto-tune chunk sizes, Engram mode, and DFlash2 settings for this Apple Silicon chip
    Tune {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ, value_parser = parse_max_seq)]
        max_seq: usize,
    },
    /// List all named model + RAM presets (`--pups-low-ram`, `--glimmer-low-ram`, etc.) and local install status
    Presets {
        /// Output machine-readable JSON (used by scripts and `pewter-gui`)
        #[arg(long)]
        json: bool,
    },
    /// Run built-in Metal 4.0 / 3.1 kernel parity and macOS runtime self-audit on this Mac
    Audit {
        /// Output machine-readable JSON report
        #[arg(long)]
        json: bool,
    },
    /// Benchmark HorizonKV (HKV): bounded O(1) GPU KV, Zero-Drop Moment Residuals, WHT-4/3 cold codecs, and AES-256-GCM NVMe L4
    BenchHkv {
        /// Enable per-session AES-256-GCM AEAD encryption + crypto-shredding during the NVMe L4 benchmark
        #[arg(long)]
        encrypt_cache: bool,
    },
    /// Launch the native GPUI desktop app (`pewter-gui`) with model cards, chat, and live dashboard
    Gui,
    /// Download a model or preset into the shared HuggingFace Hub cache (`~/.cache/huggingface/hub/`)
    Download {
        /// Preset slug, model alias (`glimmer`, `glimmer-3.1`, `pups-low-ram`, `inkling`, `nemochonk-fast`, `neutrino`), or explicit `org/repo`
        target: String,
    },
    /// Start an in-process pewter server and launch a coding agent harness (claude, pi, or opencode)
    Launch {
        /// Coding agent harness to launch
        #[arg(value_enum)]
        harness: LaunchHarness,
        /// Model path or shortcut (`glimmer`, `neutrino`, or path to `.pupbin`/`.gguf`). Omit to pick interactively or use a preset flag.
        pupbin: Option<PathBuf>,
        #[command(flatten)]
        presets: presets::PresetArgs,
        /// Bind address (default 127.0.0.1:0 picks an ephemeral free port automatically)
        #[arg(long, default_value = "127.0.0.1:0")]
        addr: String,
        /// Print environment variables and launch command without loading the model or starting the harness
        #[arg(long)]
        args: bool,
        #[arg(long, default_value = "ssd")]
        engram: String,
        #[arg(long, default_value = "ssd")]
        embed: String,
        #[arg(long)]
        expert_cache_mib: Option<usize>,
        /// Disable speculative decoding (enabled by default in `pewter launch`)
        #[arg(long)]
        no_dflash: bool,
        #[arg(long)]
        no_adaptive_draft: bool,
        #[arg(long)]
        dflash_p_min: Option<f32>,
        #[arg(long, value_parser = parse_max_seq)]
        max_seq: Option<usize>,
        #[arg(long)]
        kv_mode: Option<String>,
        #[arg(long)]
        kv_blk_skip: bool,
        #[arg(long)]
        prefill_chunk: Option<usize>,
        #[arg(long)]
        dflash_gguf: Option<PathBuf>,
        #[arg(long)]
        layer_cache_mib: Option<usize>,
        #[arg(long)]
        dflash_k: Option<usize>,
        /// Zero-RAM ContextCopyOnly speculation for Muse Glimmer (skip loading DFlash-2, widen SAM 7->15; also via `GLIMMER_CONTEXT_COPY_ONLY=1`)
        #[arg(long)]
        context_copy_only: bool,
        /// Extra arguments forwarded verbatim to the harness after `--`
        #[arg(last = true)]
        extra_args: Vec<String>,
    },
}

fn apply_runtime_feature_flags(
    kv_quant: Option<&str>,
    bulk_copy: bool,
    block_sparse: bool,
    prefill: Option<&str>,
    neural_selector: Option<&str>,
    draft_vocab: Option<&str>,
) -> Result<()> {
    if let Some(kvq) = kv_quant {
        let parsed = glimmer::GlimmerKvQuant::from_str(kvq).ok_or_else(|| {
            anyhow!("Invalid --kv-quant '{kvq}'; expected 'q8', 'k8v4', or 'tq4'")
        })?;
        let tag = match parsed {
            glimmer::GlimmerKvQuant::Q8 => "q8",
            glimmer::GlimmerKvQuant::K8V4 => "k8v4",
            glimmer::GlimmerKvQuant::Tq4 => "tq4",
        };
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            std::env::set_var("PEWTER_KV_QUANT", tag);
            std::env::set_var("GLIMMER_KV_QUANT", tag);
        }
    }
    if bulk_copy {
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            std::env::set_var("PEWTER_BULK_COPY", "1");
            std::env::set_var("GLIMMER_BULK_COPY", "1");
        }
    }
    if block_sparse {
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            std::env::set_var("GLIMMER_BLOCK_SPARSE", "1");
        }
    }
    if let Some(pf) = prefill {
        let parsed = int8_prefill::PrefillPrecision::from_str(pf)?;
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            std::env::set_var("PEWTER_PREFILL_PRECISION", parsed.as_str());
        }
    }
    if let Some(sel) = neural_selector {
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            std::env::set_var("GLIMMER_NEURAL_SELECTOR", sel);
        }
    }
    if let Some(dv) = draft_vocab {
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            std::env::set_var("GLIMMER_DRAFT_VOCAB", dv);
        }
    }
    Ok(())
}

fn apply_dspine2_flag(dspine2: Option<Option<PathBuf>>) {
    if let Some(opt_path) = dspine2 {
        // SAFETY: invoked at CLI entry before spawning worker threads.
        unsafe {
            match opt_path {
                Some(p) => std::env::set_var("PUPS_DSPINE2", p),
                None => std::env::set_var("PUPS_DSPINE2", "1"),
            }
        }
    }
}

fn is_nemochonk_shortcut(path: &Path) -> bool {
    let s = path.to_string_lossy();
    s.eq_ignore_ascii_case("nemochonk")
        || s.eq_ignore_ascii_case("nemochonk-fast")
        || s.eq_ignore_ascii_case("nemochonk_fast")
        || s.eq_ignore_ascii_case("nemochonk-low-ram")
        || s.eq_ignore_ascii_case("nemochonk_low_ram")
        || s.eq_ignore_ascii_case("nemochonk-nano")
        || s.eq_ignore_ascii_case("mistral-5")
        || s.eq_ignore_ascii_case("mistral5")
}

fn resolve_nemochonk_model_path(path: &Path) -> Result<Option<PathBuf>> {
    if is_nemochonk_shortcut(path) {
        let found = nemochonk::discover_nemochonk_gguf().ok_or_else(|| {
            anyhow!(
                "Mistral 5 NemoChonk 95B-A7B GGUF not found in shared HF Hub cache. \
                 Download it with: `pewter download nemochonk-fast` (or set NEMOCHONK_GGUF=/path/to/model.gguf)"
            )
        })?;
        return Ok(Some(found));
    }
    if nemochonk::is_nemochonk_gguf(path) {
        return Ok(Some(path.to_path_buf()));
    }
    Ok(None)
}

fn build_nemochonk_options(
    max_seq: usize,
    prefill_chunk: Option<usize>,
    expert_cache_mib: Option<usize>,
    context_copy_only: bool,
    quiet: bool,
) -> nemochonk::NemoChonkLoadOptions {
    let mut opts = nemochonk::NemoChonkLoadOptions::default();
    opts.max_seq = max_seq;
    if let Some(pc) = prefill_chunk {
        opts.prefill_chunk = pc.max(1);
    }
    opts.expert_cache_mib = expert_cache_mib;
    opts.context_copy_only = context_copy_only || opts.context_copy_only;
    opts.quiet = quiet;
    opts
}

fn resolve_inkling_model_path(path: &Path) -> Option<PathBuf> {
    let s = path.to_string_lossy();
    if s.eq_ignore_ascii_case("inkling")
        || s.eq_ignore_ascii_case("inkling-2")
        || s.eq_ignore_ascii_case("inkling2")
        || s.eq_ignore_ascii_case("inkling-2-mini")
    {
        return inkling::default_inkling_gguf_path();
    }
    if inkling::is_inkling_gguf(path) {
        return Some(path.to_path_buf());
    }
    None
}

fn build_inkling_config(
    model_path: PathBuf,
    max_seq: usize,
    context_copy_only: bool,
    quiet: bool,
) -> inkling::InklingConfig {
    let mut cfg = inkling::InklingConfig::for_model(model_path);
    cfg.max_seq = max_seq;
    cfg.context_copy_only = context_copy_only || cfg.context_copy_only;
    cfg.quiet = quiet;
    cfg
}

fn resolve_glimmer_model_path(path: &Path) -> Option<PathBuf> {
    let s = path.to_string_lossy();
    if s.eq_ignore_ascii_case("glimmer") || s.eq_ignore_ascii_case("muse-glimmer") {
        return glimmer::default_glimmer_gguf_path();
    }
    if glimmer::is_gguf_model(path) {
        return Some(path.to_path_buf());
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn build_glimmer_config(
    model_path: PathBuf,
    dflash_path: Option<PathBuf>,
    max_seq: usize,
    enable_dflash: bool,
    context_copy_only: bool,
    dflash_k: Option<usize>,
    dflash_p_min: Option<f32>,
    layer_cache_mib: Option<usize>,
    prefill_chunk: Option<usize>,
    quiet: bool,
) -> glimmer::GlimmerConfig {
    let mut cfg = glimmer::GlimmerConfig::for_model(model_path);
    let force_copy_only = context_copy_only || glimmer::glimmer_context_copy_only_enabled();
    cfg.context_copy_only = force_copy_only;
    cfg.dflash_path = if force_copy_only { None } else { dflash_path };
    cfg.max_seq = max_seq;
    cfg.enable_dflash = enable_dflash && !force_copy_only;
    if let Some(k) = dflash_k {
        cfg.dflash_k = k.clamp(1, 15);
    }
    cfg.dflash_p_min = dflash_p_min;
    cfg.layer_cache_mib = layer_cache_mib;
    if let Some(pc) = prefill_chunk {
        cfg.prefill_chunk = Some(pc);
    }
    cfg.quiet = quiet;
    cfg
}

fn resolve_neutrino_model_path(path: &Path) -> Option<PathBuf> {
    let s = path.to_string_lossy();
    if s.eq_ignore_ascii_case("neutrino") || s.eq_ignore_ascii_case("neutrino-2") {
        return neutrino::default_neutrino_weights_path();
    }
    if neutrino::is_neutrino_weights(path) {
        return Some(path.to_path_buf());
    }
    None
}

fn build_neutrino_config(
    model_path: PathBuf,
    max_seq: usize,
    spec_enabled: bool,
    kv_mode: Option<&str>,
    kv_blk_skip: bool,
    prefill_chunk: Option<usize>,
    quiet: bool,
) -> neutrino::NeutrinoConfig {
    let mut cfg = neutrino::NeutrinoConfig::for_model(model_path);
    cfg.max_seq = max_seq;
    cfg.spec_enabled = spec_enabled;
    if let Some(m) = kv_mode {
        cfg.kv_mode = m.to_string();
    }
    cfg.kv_blk_skip = kv_blk_skip;
    if let Some(pc) = prefill_chunk {
        cfg.prefill_chunk = Some(pc);
    }
    cfg.quiet = quiet;
    cfg
}

fn parse_max_seq(s: &str) -> std::result::Result<usize, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("max_seq cannot be empty".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    let (num_str, mult) = if let Some(n) = lower.strip_suffix('k') {
        (n, 1024usize)
    } else if let Some(n) = lower.strip_suffix('m') {
        (n, 1024usize * 1024usize)
    } else {
        (lower.as_str(), 1usize)
    };
    let base: usize = num_str
        .parse()
        .map_err(|_| format!("Invalid --max-seq '{s}' (expected integer or suffix like 4k, 8k, 32k, 128k, 1m)"))?;
    let val = base
        .checked_mul(mult)
        .ok_or_else(|| format!("--max-seq '{s}' overflows usize"))?;
    if val == 0 {
        return Err("--max-seq must be > 0".to_string());
    }
    Ok(val)
}

fn parse_engram_mode(s: &str) -> Result<EngramMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "metal" | "metal_nocopy" => Ok(EngramMode::MetalNocopy),
        "mmap" | "cpu_mmap" => Ok(EngramMode::CpuMmap),
        "ssd" | "ssd_stream" => Ok(EngramMode::SsdStream),
        "auto" => EngramMode::resolve("auto"),
        other => Err(anyhow!(
            "Unsupported --engram mode '{other}' (expected: metal, mmap, ssd, auto)"
        )),
    }
}

/// Read current macOS physical memory footprint (`phys_footprint`) + resident size via `task_info`.
fn macos_memory_gb() -> (f64, f64) {
    sysmon::process_memory_gb()
}

struct DecodeStats {
    tokens: Vec<u32>,
    elapsed_sec: f64,
    cycles: usize,
    total_accepted: usize,
    total_drafted: usize,
}

struct RuntimeBundle {
    engine: PupEngine,
    state: ModelState,
    tokenizer: Arc<PupTokenizer>,
    drafter: Option<DFlashDrafter>,
    df_ring: Option<DFlashRingState>,
    df_shortlist: Option<DFlashShortlist>,
    dspine2: Option<DSpine2Drafter>,
    dspine2_scratch: Option<DSpine2Scratch>,
    adaptive_draft: bool,
    /// Optional `--dflash-p-min` override (`None` = auto via `adaptive_slru_p_min`, `Some(0.0)` = disabled, `Some(p > 0.0)` = fixed threshold).
    dflash_p_min: Option<f32>,
    /// Reserved trailing answer-room token budget when inside `<think>` (`0` = disabled).
    thinking_answer_room: usize,
    /// Estimated chip prefill throughput (tok/s) used for time-thresholded short-chat parking skip.
    estimated_prefill_tps: f64,
    lm_head_bits: u8,
    lm_q_or_ql_off: usize,
    lm_qh_off: usize,
    lm_s_off: usize,
    /// Exact sequence of token IDs currently committed in `self.state` (and `self.df_ring`)
    /// for zero-copy multi-turn prefix reuse in `pups serve`.
    fed_tokens: Vec<u32>,
    global_sam: Option<Arc<GlobalSamCache>>,
    checkpoint_bank: PrefixCheckpointBank,
    prefill_chunk_size: usize,
    engram_mode: EngramMode,
    expert_cache_mib: Option<usize>,
    load_ms: f64,
    telemetry: Option<TelemetryStore>,
    quiet_stderr: bool,
}

impl RuntimeBundle {
    fn load(
        pupbin: &Path,
        engram_mode: EngramMode,
        embed_mode: EmbedMode,
        expert_cache_mib: Option<usize>,
        enable_dflash: bool,
        adaptive_draft: bool,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_with_quiet(
            pupbin,
            engram_mode,
            embed_mode,
            expert_cache_mib,
            enable_dflash,
            adaptive_draft,
            max_seq,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_quiet(
        pupbin: &Path,
        engram_mode: EngramMode,
        embed_mode: EmbedMode,
        expert_cache_mib: Option<usize>,
        enable_dflash: bool,
        adaptive_draft: bool,
        max_seq: usize,
        quiet_stderr: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let ds2_cfg = dspine2_env_config();
        let use_dspine2 = ds2_cfg.is_some();
        let engine_dflash = enable_dflash && !use_dspine2;
        let state_spec = enable_dflash || use_dspine2;
        let engine = PupEngine::new_full(
            pupbin,
            engram_mode,
            embed_mode,
            expert_cache_mib,
            max_seq,
            engine_dflash,
        )?;
        let kv_gpu_tokens = std::env::var("PEWTER_KV_GPU_TOKENS")
            .ok()
            .and_then(|v| parse_max_seq(v.trim()).ok());
        let mut state = ModelState::new_with_hkv(
            &engine.ctx.device,
            engine.manifest.num_layers,
            max_seq,
            kv_gpu_tokens,
            engine.manifest.vocab_size,
            state_spec,
        )?;
        if use_dspine2 {
            state.enable_dspine2(&engine.ctx.device)?;
        }
        // Start in decode-only scratch capacity (`two_scratch_` reclamation: saves ~72.7 MB idle/decode!).
        let _ = state.reclaim_prefill_scratch(&engine.ctx.device)?;
        let _ = sysmon::release_free_host_memory();
        let tok_dir = PathBuf::from(&engine.manifest.engram_dir);
        let tokenizer = Arc::new(
            PupTokenizer::from_dir(&tok_dir)
                .with_context(|| format!("Failed to load tokenizer from {}", tok_dir.display()))?,
        );

        let (lm_head_bits, lm_q_or_ql_off, lm_qh_off, lm_s_off) = engine.lm_head_offsets();

        let (drafter, df_ring, df_shortlist, dspine2, dspine2_scratch) = if let Some(ds2_path) = ds2_cfg {
            let t_ds2 = Instant::now();
            let ds2 = DSpine2Drafter::load_for_engine(&engine, ds2_path.as_deref())?;
            let ds2_scratch = DSpine2Scratch::new(&engine.ctx.device)?;
            let sl = DFlashShortlist::new(&engine.ctx.device, engine.manifest.valid_vocab)?;
            if !quiet_stderr {
                let mb = (ds2.weights_buf.len()
                    + ds2.tok_to_core_buf.len()
                    + ds2_scratch.resident_bytes()) as f64
                    / (1024.0 * 1024.0);
                eprintln!(
                    "[dspine2] Loaded {} in {:.1} ms (q{}, {} tensors, {:.1} MB, lm={})",
                    ds2.checkpoint_path.display(),
                    t_ds2.elapsed().as_secs_f64() * 1000.0,
                    ds2.quant_bits,
                    ds2.tensor_count,
                    mb,
                    if ds2.use_full_lm { "full-248k" } else { "shortlist-49k" },
                );
            }
            (None, None, Some(sl), Some(ds2), Some(ds2_scratch))
        } else if enable_dflash {
            let dr = if let Some(split) = engine.dflash_split.clone() {
                DFlashDrafter::from_split_ssd(&engine.manifest, split)?
            } else if let Some(df_buf) = engine.dflash_buf.clone() {
                DFlashDrafter::from_manifest(&engine.manifest, df_buf)?
            } else {
                return Err(anyhow!("--dflash requested but .pupbin has no DFlash2 section"));
            };
            let ring = DFlashRingState::with_max_chunk(&engine.ctx.device, 512)?;
            let sl = DFlashShortlist::new(&engine.ctx.device, engine.manifest.valid_vocab)?;
            (Some(dr), Some(ring), Some(sl), None, None)
        } else {
            (None, None, None, None, None)
        };

        // Pin immutable long-lived weight buffers in the Metal 4 Residency Set.
        // Skip mutable `BoundedSlru::slab_buf` so macOS does not eagerly wire GPU page tables
        // for a CPU-streamed NVMe cache (measured +1.7% decode & -90 MB load Phys on 1024 MiB).
        {
            let mut res_bufs: Vec<&MtlBuffer> = vec![&engine.shared_buf];
            if let crate::expert_cache::ExpertStore::Resident { ref layer_bufs } =
                engine.expert_store
            {
                for b in layer_bufs {
                    res_bufs.push(b);
                }
            }
            if let Some(ref df_b) = engine.dflash_buf {
                res_bufs.push(df_b);
            }
            if let Some(ref ds2) = dspine2 {
                res_bufs.push(&ds2.weights_buf);
                res_bufs.push(&ds2.tok_to_core_buf);
            }
            engine.ctx.register_resident(&res_bufs);
        }

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ds2_bytes = dspine2
            .as_ref()
            .map(|d| d.weights_buf.len() + d.tok_to_core_buf.len())
            .unwrap_or(0)
            + dspine2_scratch
                .as_ref()
                .map(|s| s.resident_bytes())
                .unwrap_or(0);
        let active_gb = (engine.active_ram_bytes(&state) + ds2_bytes) as f64 / 1e9;
        let (phys_gb, rss_gb) = macos_memory_gb();
        if !quiet_stderr {
            eprintln!(
                "[pewter] Loaded in {:.1} ms | metal={} | quant=d{}/lm{}/df{}{} | embed={:?} | engram={:?} | experts={} | dflash={} | max_seq={} | metal_active={:.2} GB | phys={:.2} GB | rss={:.2} GB",
                load_ms,
                engine.ctx.metal_target_tag(),
                engine.manifest.dense_bits,
                engine.manifest.lm_head_bits,
                engine.manifest.dflash_bits,
                if engine.manifest.dense_bits == 4 && engine.manifest.hadamard_q4 {
                    "+H128"
                } else {
                    ""
                },
                engine.embed.mode,
                engram_mode,
                if let Some(mib) = expert_cache_mib {
                    format!("slru({mib}MiB)")
                } else {
                    "resident".to_string()
                },
                if let Some(ref ds2) = dspine2 {
                    format!("dspine2(B=7,q{})", ds2.quant_bits)
                } else if drafter.is_some() {
                    if adaptive_draft {
                        "on(L=4..8)".to_string()
                    } else {
                        "on(L=8)".to_string()
                    }
                } else {
                    "off".to_string()
                },
                max_seq,
                active_gb,
                phys_gb,
                rss_gb,
            );
        }

        let tune_profile = load_tune_profile(&engine.ctx.device_name());
        let prefill_chunk_size = if expert_cache_mib.is_some() {
            1024
        } else {
            tune_profile
                .as_ref()
                .map(|p| p.prefill_chunk_size.clamp(128, 512))
                .unwrap_or(512)
        };
        let estimated_prefill_tps = tune_profile
            .as_ref()
            .map(|p| p.pp512_chunk512_tps.max(p.pp512_chunk256_tps))
            .filter(|&tps| tps.is_finite() && tps > 0.0)
            .unwrap_or(0.0);

        Ok(Self {
            engine,
            state,
            tokenizer,
            drafter,
            df_ring,
            df_shortlist,
            dspine2,
            dspine2_scratch,
            adaptive_draft,
            dflash_p_min: None,
            thinking_answer_room: crate::think_leash::thinking_answer_room_from_env(),
            estimated_prefill_tps,
            lm_head_bits,
            lm_q_or_ql_off,
            lm_qh_off,
            lm_s_off,
            fed_tokens: Vec::new(),
            global_sam: None,
            checkpoint_bank: PrefixCheckpointBank::new(0),
            prefill_chunk_size,
            engram_mode,
            expert_cache_mib,
            load_ms,
            telemetry: None,
            quiet_stderr,
        })
    }

    fn sync_checkpoint_telemetry(&self) {
        if let Some(ref store) = self.telemetry {
            store.update_checkpoint_bank(
                self.checkpoint_bank.len(),
                self.checkpoint_bank.max_slots(),
                self.checkpoint_bank.total_restores(),
                self.checkpoint_bank.total_bytes() as f64 / (1024.0 * 1024.0),
            );
            let ds2_bytes = self
                .dspine2
                .as_ref()
                .map(|d| d.weights_buf.len() + d.tok_to_core_buf.len())
                .unwrap_or(0);
            let weights_gb = (self.engine.shared_buf.len()
                + self.engine.expert_store.resident_bytes()
                + self.engine.dflash_buf.as_ref().map(|b| b.len()).unwrap_or(0)
                + ds2_bytes)
                as f64
                / 1e9;
            let kv_gb = (self.state.scratch.max_seq as f64) * 6.08 / (1024.0 * 1024.0);
            store.update_memory_breakdown(weights_gb, kv_gb);
        }
    }

    fn build_config_info(&self, bind_addr: &str, stuck_mode: &str) -> EngineConfigInfo {
        let quant_label = format!(
            "d{}/lm{}/df{}{}",
            self.engine.manifest.dense_bits,
            self.engine.manifest.lm_head_bits,
            self.engine.manifest.dflash_bits,
            if self.engine.manifest.dense_bits == 4 && self.engine.manifest.hadamard_q4 {
                "+H128"
            } else {
                ""
            }
        );
        let experts_mode = match self.expert_cache_mib {
            Some(mib) => format!("slru({mib}MiB)"),
            None => "resident".to_string(),
        };
        // TQ4 Hadamard KV: ~6.08 KB/tok across all 10 QSA layers (26.2 MB at 4096)
        let kv_cache_mb = (self.state.scratch.max_seq as f64) * 6.08 / 1024.0;
        EngineConfigInfo {
            model_id: "LoyalAI/Pack-of-Pups".to_string(),
            quant_label,
            embed_mode: format!("{:?}", self.engine.embed.mode),
            engram_mode: format!("{:?}", self.engram_mode),
            experts_mode,
            dflash_enabled: self.drafter.is_some() || self.dspine2.is_some(),
            adaptive_draft: self.adaptive_draft,
            max_seq: self.state.scratch.max_seq,
            kv_cache_mb,
            load_ms: self.load_ms,
            metal_active_gb: (self.engine.active_ram_bytes(&self.state)
                + self
                    .dspine2
                    .as_ref()
                    .map(|d| d.weights_buf.len() + d.tok_to_core_buf.len())
                    .unwrap_or(0)
                + self
                    .dspine2_scratch
                    .as_ref()
                    .map(|s| s.resident_bytes())
                    .unwrap_or(0)) as f64
                / 1e9,
            metal_max_working_set_gb: self.engine.ctx.max_working_set_bytes() as f64 / 1e9,
            bind_addr: bind_addr.to_string(),
            stuck_mode: stuck_mode.to_string(),
        }
    }

    fn sync_slru_telemetry(&self) {
        if let Some(ref store) = self.telemetry
            && let crate::expert_cache::ExpertStore::BoundedSlru(ref c) = self.engine.expert_store
        {
            let (h, m, pf) = c.stats();
            store.update_slru(true, h, m, pf);
        }
    }

    fn reset(&mut self) {
        self.state.reset();
        self.fed_tokens.clear();
        if let Some(ref mut r) = self.df_ring {
            r.reset();
        }
        if let Some(ref mut sl) = self.df_shortlist {
            sl.reset();
        }
    }

    /// Run prefill over `slice` in tuned chunks, checking `is_cancelled()` at every chunk boundary
    /// so disconnected HTTP clients abort immediately with KV/GDN/`fed_tokens` cleanly synced to
    /// the last committed chunk.
    #[allow(clippy::too_many_arguments)]
    fn prefill_slice_cancellable(
        &mut self,
        slice: &[u32],
        use_dflash: bool,
        emit_last: bool,
        sampling: SamplingParams,
        penalties: Option<&SamplingPenalties>,
        rng: &mut Rng64,
        mut grammar: Option<&mut JsonGrammarState>,
        is_cancelled: &dyn Fn() -> bool,
        progress_base: usize,
        progress_total: usize,
        mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<u32> {
        if is_cancelled() {
            let _ = self.engine.flush_pending_gdn(&mut self.state);
            anyhow::bail!(server::CLIENT_DISCONNECTED_ERR);
        }
        if (use_dflash || self.dspine2.is_some())
            && let Some(ref mut sl) = self.df_shortlist
        {
            sl.observe_tokens(slice);
        }
        let max_chunk_cap = if self.expert_cache_mib.is_some() {
            1024
        } else {
            512
        };
        let chunk_sz = self.prefill_chunk_size.clamp(128, max_chunk_cap);
        let n = slice.len();
        // Long-context DFlash-2 prefill elision (inspired by nanoattention): tokens strictly
        // before the final `DFLASH_RING_CAP` (2040) tokens of `slice` are completely overwritten
        // in the circular draft ring, so skip tap capture & draft `fc`/KV projection on eclipsed chunks!
        let dflash_tail_start = n.saturating_sub(crate::dflash::DFLASH_RING_CAP);
        // Ephemeral DFlash2 prefill taps buffer (allocated only for the duration of prefill,
        // freeing 10.5–21.0 MB immediately upon returning to decode!). Not needed for DSpine2!
        let use_dflash_ring = use_dflash && self.drafter.is_some();
        let ephemeral_taps = if use_dflash_ring && n > 0 {
            let cap_toks = n.min(chunk_sz);
            Some(MtlBuffer::alloc(&self.engine.ctx.device, cap_toks * 10240 * 2)?)
        } else {
            None
        };
        let mut pos = 0usize;
        let mut first_tok = 0u32;
        while pos < n {
            // Chunk-boundary client-disconnect check: abort immediately while preserving
            // `self.state` + `self.fed_tokens` cleanly at the last committed chunk boundary!
            if is_cancelled() {
                let _ = self.engine.flush_pending_gdn(&mut self.state);
                anyhow::bail!(server::CLIENT_DISCONNECTED_ERR);
            }
            // Chunk-boundary macOS memory-pressure guard: trim idle checkpoints and release
            // allocator arenas under Warn/Critical pressure, and abort long prefill cleanly
            // before macOS OOM-kills the process under Critical pressure.
            if pos > 0 {
                let pressure_lvl = sysmon::macos_memory_pressure_level();
                if pressure_lvl >= 1 {
                    if self.checkpoint_bank.is_enabled() {
                        let (evicted, freed) = self
                            .checkpoint_bank
                            .trim_for_memory_pressure(pressure_lvl >= 2);
                        if evicted > 0 {
                            self.sync_checkpoint_telemetry();
                            if let Some(ref store) = self.telemetry {
                                store.log_event(
                                    "MEM",
                                    format!(
                                        "Chunk-boundary pressure={} — trimmed {evicted} RAM checkpoint(s) ({:.1} MB)",
                                        sysmon::memory_pressure_label(pressure_lvl),
                                        freed as f64 / (1024.0 * 1024.0)
                                    ),
                                    "warn",
                                );
                            }
                        }
                    }
                    let _ = sysmon::release_free_host_memory();
                    if server::should_reject_for_memory_pressure(
                        pressure_lvl,
                        server::is_pressure_guard_disabled(),
                    ) {
                        anyhow::bail!(
                            "memory_pressure_critical: aborting prefill at chunk boundary ({pos}/{n} tokens) due to Critical macOS memory pressure"
                        );
                    }
                }
            }
            let end = (pos + chunk_sz).min(n);
            let is_last = end == n;
            let chunk = &slice[pos..end];
            let lmode = if is_last && emit_last {
                LogitsMode::LastTokenOnly
            } else {
                LogitsMode::None
            };
            let need_taps_this_chunk = use_dflash_ring && end > dflash_tail_start;
            let tap_arg = if need_taps_this_chunk {
                ephemeral_taps.as_ref().map(|b| (b, 0usize))
            } else {
                None
            };
            let out = self
                .engine
                .forward_step(&mut self.state, chunk, lmode, tap_arg, false)?;
            self.fed_tokens.extend_from_slice(chunk);
            if use_dflash
                && let (Some(dr), Some(ring)) = (self.drafter.as_ref(), self.df_ring.as_mut())
            {
                if !need_taps_this_chunk {
                    ring.advance_skipped_prefix(chunk.len());
                } else if let Some(taps) = ephemeral_taps.as_ref() {
                    let skip_in_chunk = dflash_tail_start.saturating_sub(pos);
                    if skip_in_chunk > 0 {
                        ring.advance_skipped_prefix(skip_in_chunk);
                    }
                    let keep_in_chunk = chunk.len() - skip_in_chunk;
                    let taps_byte_off = skip_in_chunk * 10240 * 2;
                    dr.append_context_hidden_at(
                        &self.engine.ctx,
                        ring,
                        taps,
                        taps_byte_off,
                        keep_in_chunk,
                    )?;
                }
            }
            if is_last && emit_last {
                let vocab = self.engine.manifest.vocab_size;
                let valid_v = self.engine.manifest.valid_vocab;
                let active_penalties = penalties.filter(|p| p.is_active());
                if let Some(ref mut gst) = grammar {
                    let logits = out.logits_slice(&self.state, vocab);
                    let eos_ids = self.tokenizer.eos_token_ids();
                    let tok_ref = &self.tokenizer;
                    if let Some((tok, next_st)) =
                        select_constrained_token(gst, &logits[..valid_v], eos_ids, |id| {
                            tok_ref.decode_token_piece(id)
                        })
                    {
                        if let Some(ns) = next_st {
                            **gst = ns;
                        }
                        first_tok = tok;
                    } else {
                        first_tok = *out.argmax_ids.last().unwrap_or(&eos_ids[0]);
                    }
                } else if let Some(pen) = active_penalties {
                    let mut adj = out.logits_slice(&self.state, vocab)[..valid_v].to_vec();
                    let empty_counts = HashMap::new();
                    pen.apply_to_logits(&mut adj, &empty_counts);
                    first_tok = sample_from_logits(&adj, sampling, rng);
                } else if sampling.is_greedy() {
                    first_tok = *out
                        .argmax_ids
                        .last()
                        .ok_or_else(|| anyhow!("Empty argmax from prefill"))?;
                } else {
                    let logits = out.logits_slice(&self.state, vocab);
                    first_tok = sample_from_logits(&logits[..valid_v], sampling, rng);
                }
            }
            pos = end;
            if !is_last
                && progress_total > 0
                && let Some(ref mut cb) = on_progress
            {
                cb(progress_base + pos, progress_total);
            }
        }
        Ok(first_tok)
    }

    /// Run prefill with exact-prefix state reuse + hybrid Session Bank (RAM + SSD parking):
    #[allow(clippy::too_many_arguments)]
    fn prefill_impl(
        &mut self,
        prompt_ids: &[u32],
        use_dflash: bool,
        reuse_prefix: bool,
        sys_prefix_len: Option<usize>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
    ) -> Result<(u32, f64, usize)> {
        self.prefill_impl_cancellable(
            prompt_ids,
            use_dflash,
            reuse_prefix,
            sys_prefix_len,
            sampling,
            None,
            rng,
            grammar,
            &|| false,
            None,
        )
    }

    /// Run prefill with exact-prefix state reuse + chunk-boundary client-disconnect cancellation.
    #[allow(clippy::too_many_arguments)]
    fn prefill_impl_cancellable(
        &mut self,
        prompt_ids: &[u32],
        use_dflash: bool,
        reuse_prefix: bool,
        sys_prefix_len: Option<usize>,
        sampling: SamplingParams,
        penalties: Option<&SamplingPenalties>,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
        is_cancelled: &dyn Fn() -> bool,
        mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<(u32, f64, usize)> {
        if is_cancelled() {
            anyhow::bail!(server::CLIENT_DISCONNECTED_ERR);
        }
        let t0 = Instant::now();
        // Live macOS memory-pressure defense (inspired by `haseebeqx/mist`): proactively park/trim
        // idle RAM Session Bank checkpoints and release malloc arenas under OS Warn/Critical pressure.
        let pressure_lvl = sysmon::macos_memory_pressure_level();
        if pressure_lvl >= 1 && self.checkpoint_bank.is_enabled() {
            let (evicted, freed) = self
                .checkpoint_bank
                .trim_for_memory_pressure(pressure_lvl >= 2);
            if evicted > 0
                && let Some(ref store) = self.telemetry
            {
                store.log_event(
                    "MEM",
                    format!(
                        "macOS pressure={} — trimmed {evicted} RAM checkpoint(s) ({:.1} MB)",
                        sysmon::memory_pressure_label(pressure_lvl),
                        freed as f64 / (1024.0 * 1024.0)
                    ),
                    "warn",
                );
            }
        }
        let mut restored_from_bank = false;
        let mut restored_from_disk = false;
        let reused = if reuse_prefix
            && !self.fed_tokens.is_empty()
            && prompt_ids.len() > self.fed_tokens.len()
            && prompt_ids.starts_with(&self.fed_tokens)
        {
            self.fed_tokens.len()
        } else if reuse_prefix && self.checkpoint_bank.is_enabled() {
            // Save the outgoing live session before switching contexts so returning to it is instant,
            // skipping short-chat tails whose estimated re-prefill time is `< PEWTER_PARK_MIN_PREFILL_MS`.
            if self.fed_tokens.len() >= 128
                && !self.checkpoint_bank.has_exact(&self.fed_tokens)
                && !self
                    .checkpoint_bank
                    .should_skip_park_for_short_tail(&self.fed_tokens, self.estimated_prefill_tps)
            {
                self.engine.flush_pending_gdn(&mut self.state)?;
                self.checkpoint_bank.capture_and_store(
                    &self.fed_tokens,
                    false,
                    &self.state,
                    self.df_ring.as_ref(),
                    self.df_shortlist.as_ref(),
                );
            }
            if let Some((restored, from_disk)) = self.checkpoint_bank.restore_longest_prefix(
                prompt_ids,
                &mut self.state,
                self.df_ring.as_mut(),
                self.df_shortlist.as_mut(),
            ) {
                let n_restored = restored.len();
                self.fed_tokens = restored;
                restored_from_bank = true;
                restored_from_disk = from_disk;
                n_restored
            } else {
                self.reset();
                0
            }
        } else {
            self.reset();
            0
        };

        if let Some(ref store) = self.telemetry {
            store.begin_prefill(prompt_ids.len(), reused);
            if restored_from_bank {
                store.log_event(
                    if restored_from_disk { "DISK" } else { "BANK" },
                    format!(
                        "Restored {reused}-tok hybrid checkpoint from {} in {:.1}ms",
                        if restored_from_disk { "NVMe" } else { "RAM" },
                        t0.elapsed().as_secs_f64() * 1000.0
                    ),
                    "ok",
                );
            }
        }
        self.sync_checkpoint_telemetry();

        let split_sys = if reuse_prefix
            && self.checkpoint_bank.is_enabled()
            && let Some(sys_n) = sys_prefix_len
            && sys_n > reused
            && sys_n >= 64
            && sys_n < prompt_ids.len()
            && !self.checkpoint_bank.has_exact(&prompt_ids[..sys_n])
        {
            Some(sys_n)
        } else {
            None
        };
        let split_shallow = if reuse_prefix && self.checkpoint_bank.is_enabled() {
            self.checkpoint_bank
                .plan_two_point_prefill(prompt_ids, reused)
                .shallow_boundary
                .filter(|&sh_n| Some(sh_n) != split_sys)
        } else {
            None
        };
        // Pre-Think-Tail End-of-Prompt Prefix Snapshot (`spark.cu` `a5e7c5576d`/`97fb7d39e4`):
        // when `prompt_len >= 64` and a trailing `<think>` / `<think></think>` / `[THINK][/THINK]`
        // tail is detected, snapshot right BEFORE the tail so both thinking and non-thinking
        // follow-ups hit the exact pre-think-tail prefix checkpoint!
        let split_pre_think = if reuse_prefix
            && self.checkpoint_bank.is_enabled()
            && prompt_ids.len() >= 64
        {
            let tail_len = tokenizer::detect_trailing_think_tail(prompt_ids, &self.tokenizer);
            if tail_len > 0 && tail_len < prompt_ids.len() {
                let pre_tail_pos = prompt_ids.len() - tail_len;
                if pre_tail_pos > reused
                    && pre_tail_pos >= 64
                    && Some(pre_tail_pos) != split_sys
                    && Some(pre_tail_pos) != split_shallow
                    && !self.checkpoint_bank.has_exact(&prompt_ids[..pre_tail_pos])
                {
                    Some(pre_tail_pos)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        #[derive(Clone, Copy)]
        enum PrefillSplitKind {
            PinnedSys,
            Shallow,
            PreThinkTail,
        }
        let mut split_points: Vec<(usize, PrefillSplitKind)> = Vec::with_capacity(3);
        if let Some(sys_n) = split_sys {
            split_points.push((sys_n, PrefillSplitKind::PinnedSys));
        }
        if let Some(sh_n) = split_shallow {
            split_points.push((sh_n, PrefillSplitKind::Shallow));
        }
        if let Some(pt_n) = split_pre_think {
            split_points.push((pt_n, PrefillSplitKind::PreThinkTail));
        }
        split_points.sort_by_key(|&(pos, _)| pos);

        let total_prompt = prompt_ids.len();
        let mut cur_start = reused;
        for (split_pos, split_kind) in split_points {
            let _ = self.prefill_slice_cancellable(
                &prompt_ids[cur_start..split_pos],
                use_dflash,
                false,
                sampling,
                None,
                rng,
                None,
                is_cancelled,
                cur_start,
                total_prompt,
                match on_progress {
                    Some(ref mut f) => Some(&mut **f),
                    None => None,
                },
            )?;
            self.engine.flush_pending_gdn(&mut self.state)?;
            match split_kind {
                PrefillSplitKind::PinnedSys => {
                    self.checkpoint_bank.capture_and_store(
                        &self.fed_tokens,
                        true,
                        &self.state,
                        self.df_ring.as_ref(),
                        self.df_shortlist.as_ref(),
                    );
                }
                PrefillSplitKind::Shallow => {
                    self.checkpoint_bank.capture_shallow_checkpoint(
                        &self.fed_tokens,
                        &self.state,
                        self.df_ring.as_ref(),
                        self.df_shortlist.as_ref(),
                    );
                }
                PrefillSplitKind::PreThinkTail => {
                    self.checkpoint_bank.capture_and_store(
                        &self.fed_tokens,
                        false,
                        &self.state,
                        self.df_ring.as_ref(),
                        self.df_shortlist.as_ref(),
                    );
                }
            }
            self.sync_checkpoint_telemetry();
            cur_start = split_pos;
        }
        let first_tok = self.prefill_slice_cancellable(
            &prompt_ids[cur_start..],
            use_dflash,
            true,
            sampling,
            penalties,
            rng,
            grammar,
            is_cancelled,
            cur_start,
            total_prompt,
            on_progress,
        )?;

        let pp_sec = t0.elapsed().as_secs_f64();
        let newly_prefilled = total_prompt.saturating_sub(reused);
        if newly_prefilled >= 64 && pp_sec > 1e-4 {
            let measured_tps = newly_prefilled as f64 / pp_sec;
            if self.estimated_prefill_tps <= 0.0 {
                self.estimated_prefill_tps = measured_tps;
            } else {
                self.estimated_prefill_tps =
                    0.7 * self.estimated_prefill_tps + 0.3 * measured_tps;
            }
        }
        if let Some(ref store) = self.telemetry {
            store.finish_prefill(prompt_ids.len(), reused, pp_sec);
        }
        self.sync_slru_telemetry();
        Ok((first_tok, pp_sec, reused))
    }

    /// Run fresh prefill (auto-chunked) and return `(first_token_id, prefill_sec)`.
    fn prefill(&mut self, prompt_ids: &[u32], use_dflash: bool) -> Result<(u32, f64)> {
        let mut rng = Rng64::from_entropy();
        let (tok, sec, _) = self.prefill_impl(
            prompt_ids,
            use_dflash,
            false,
            None,
            SamplingParams::default(),
            &mut rng,
            None,
        )?;
        Ok((tok, sec))
    }

    /// Run multi-turn prefix-cached prefill (with Session Bank + sampling + optional JSON grammar).
    #[allow(clippy::too_many_arguments)]
    fn prefill_cached_with_sampling(
        &mut self,
        prompt_ids: &[u32],
        use_dflash: bool,
        sys_prefix_len: Option<usize>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
    ) -> Result<(u32, f64, usize)> {
        self.prefill_impl(
            prompt_ids,
            use_dflash,
            true,
            sys_prefix_len,
            sampling,
            rng,
            grammar,
        )
    }

    /// Run greedy decode (`max_tokens`, optionally streaming via callback `on_token`).
    fn decode_greedy<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32),
    {
        let mut rng = Rng64::from_entropy();
        self.decode_with_sampling(
            first_tok,
            max_tokens,
            use_dflash,
            stop_on_eos,
            SamplingParams::default(),
            &mut rng,
            None,
            on_token,
        )
    }

    /// Run decode supporting zero-overhead greedy, lossless Leviathan-Chen rejection sampling
    /// (`temperature > 0`) under DFlash2, and incremental JSON/JSON-Schema grammar masking!
    #[allow(clippy::too_many_arguments)]
    fn decode_with_sampling<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        sampling: SamplingParams,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32),
    {
        self.decode_with_sampling_stoppable(
            first_tok,
            max_tokens,
            use_dflash,
            stop_on_eos,
            sampling,
            rng,
            grammar,
            |tid| {
                on_token(tid);
                true
            },
        )
    }

    /// Run decode with an optional `--think-leash` reasoning-spiral early-stop guard:
    /// when `think_leash` trips inside `<think>`, cleanly injects `\n</think>\n` into the KV/GDN
    /// state (prepending any unfed triggering token without re-emitting it) and resumes generating
    /// the final answer within the remaining token budget.
    #[allow(clippy::too_many_arguments)]
    fn decode_with_sampling_leashed<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        sampling: SamplingParams,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
        think_leash: bool,
        prompt_starts_in_think: bool,
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32),
    {
        self.decode_with_sampling_leashed_stoppable(
            first_tok,
            max_tokens,
            use_dflash,
            stop_on_eos,
            sampling,
            None,
            rng,
            grammar,
            think_leash,
            None,
            prompt_starts_in_think,
            &|| false,
            |tid| {
                on_token(tid);
                true
            },
        )
    }

    /// Stoppable variant of [`Self::decode_with_sampling_leashed`] supporting immediate
    /// client-disconnect cancellation across both Phase 1 (before leash) and Phase 2 (after leash),
    /// `--thinking-answer-room` budget reservation, and optional [`SamplingPenalties`].
    #[allow(clippy::too_many_arguments)]
    fn decode_with_sampling_leashed_stoppable<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        sampling: SamplingParams,
        penalties: Option<&SamplingPenalties>,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
        think_leash: bool,
        answer_room_override: Option<usize>,
        prompt_starts_in_think: bool,
        is_cancelled: &dyn Fn() -> bool,
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32) -> bool,
    {
        let leash_cfg = crate::think_leash::ThinkLeashConfig::from_env().with_enabled(think_leash);
        let eff_answer_room = answer_room_override.unwrap_or(self.thinking_answer_room);
        if (!leash_cfg.enabled && eff_answer_room == 0) || grammar.is_some() {
            return self.decode_with_sampling_ex(
                first_tok,
                max_tokens,
                use_dflash,
                stop_on_eos,
                sampling,
                penalties,
                rng,
                grammar,
                None,
                |tid, _| on_token(tid),
            );
        }

        let tok_ref = self.tokenizer.clone();
        let mut leash = crate::think_leash::ThinkLeashDetector::new(leash_cfg, prompt_starts_in_think)
            .with_answer_room(eff_answer_room);
        let mut seen_ids = Vec::with_capacity(max_tokens.min(1024));
        let mut seen_text = String::new();
        let mut tripped: Option<crate::think_leash::ThinkLeashTrip> = None;
        let mut cancelled = false;
        let fed_before_phase1 = self.fed_tokens.len();

        let mut phase1 = self.decode_with_sampling_ex(
            first_tok,
            max_tokens,
            use_dflash,
            stop_on_eos,
            sampling,
            penalties,
            rng,
            None,
            None,
            |tid, _| {
                if !on_token(tid) {
                    cancelled = true;
                    return false;
                }
                if !tok_ref.is_eos(tid) {
                    seen_ids.push(tid);
                    if leash.is_active() {
                        if let Ok(full) = tok_ref.decode(&seen_ids, false)
                            && full.len() > seen_text.len()
                            && full.starts_with(&seen_text)
                        {
                            let delta = &full[seen_text.len()..];
                            let trip = leash.feed_delta(delta);
                            seen_text = full;
                            if let Some(t) = trip {
                                tripped = Some(t);
                                return false;
                            }
                        }
                        let remaining = max_tokens.saturating_sub(seen_ids.len());
                        if let Some(t) = leash.check_answer_room(remaining) {
                            tripped = Some(t);
                            return false;
                        }
                    }
                }
                true
            },
        )?;

        if cancelled || is_cancelled() {
            return Ok(phase1);
        }

        let Some(trip) = tripped else {
            return Ok(phase1);
        };

        if let Some(ref store) = self.telemetry {
            store.log_event(
                "LEASH",
                format!("Closed runaway <think> ({}) — resuming answer", trip.reason),
                "warn",
            );
        }
        if !self.quiet_stderr {
            eprintln!(
                "[pewter] think-leash closed runaway <think> ({}) — resuming final answer",
                trip.reason
            );
        }

        let remaining = max_tokens.saturating_sub(phase1.tokens.len());
        if remaining == 0 {
            return Ok(phase1);
        }

        // Capture `fed_tokens.len()` right after Phase 1 before pushing `\n</think>\n` so any
        // emitted trigger token left unfed in KV/GDN/DFlash ring is prepended to `prefill_slice`
        // WITHOUT re-emitting it to `on_token` or duplicating it in `phase1.tokens`!
        let fed_after_phase1 = self.fed_tokens.len();

        // Inject `\n</think>\n` into model state and continue generating the visible answer.
        let close_ids = tok_ref.encode("\n</think>\n", false)?;
        if close_ids.is_empty() {
            return Ok(phase1);
        }
        let mut inject_slice = Vec::with_capacity(close_ids.len());
        for &cid in &close_ids {
            if phase1.tokens.len() >= max_tokens {
                break;
            }
            phase1.tokens.push(cid);
            if !on_token(cid) {
                return Ok(phase1);
            }
            inject_slice.push(cid);
        }
        let rem_after_close = max_tokens.saturating_sub(phase1.tokens.len());
        if rem_after_close == 0 || inject_slice.is_empty() || is_cancelled() {
            return Ok(phase1);
        }

        let phase1_emitted_before_close = phase1.tokens.len().saturating_sub(inject_slice.len());
        let prefill_tokens = build_think_leash_prefill_tokens(
            &phase1.tokens[..phase1_emitted_before_close],
            fed_before_phase1,
            fed_after_phase1,
            &inject_slice,
        );

        let t_resume = Instant::now();
        let resume_tok = match self.prefill_slice_cancellable(
            &prefill_tokens,
            use_dflash && (self.drafter.is_some() || self.dspine2.is_some()),
            true,
            sampling,
            penalties,
            rng,
            None,
            is_cancelled,
            0,
            0,
            None,
        ) {
            Ok(tok) => tok,
            Err(err) if server::is_client_disconnected_error(&err) => return Ok(phase1),
            Err(err) => return Err(err),
        };
        let phase2 = self.decode_with_sampling_ex(
            resume_tok,
            rem_after_close,
            use_dflash,
            stop_on_eos,
            sampling,
            penalties,
            rng,
            None,
            None,
            |tid, _| on_token(tid),
        )?;
        phase1.tokens.extend_from_slice(&phase2.tokens);
        phase1.elapsed_sec += t_resume.elapsed().as_secs_f64();
        phase1.cycles += phase2.cycles;
        phase1.total_accepted += phase2.total_accepted;
        phase1.total_drafted += phase2.total_drafted;
        Ok(phase1)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_sampling_stoppable<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        sampling: SamplingParams,
        rng: &mut Rng64,
        grammar: Option<&mut JsonGrammarState>,
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32) -> bool,
    {
        self.decode_with_sampling_ex(
            first_tok,
            max_tokens,
            use_dflash,
            stop_on_eos,
            sampling,
            None,
            rng,
            grammar,
            None,
            |tid, _| on_token(tid),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_sampling_ex<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        sampling: SamplingParams,
        penalties: Option<&SamplingPenalties>,
        rng: &mut Rng64,
        mut grammar: Option<&mut JsonGrammarState>,
        logprobs_top_k: Option<usize>,
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32, Option<TokenLogprob>) -> bool,
    {
        let mut generated = Vec::with_capacity(max_tokens);
        if max_tokens == 0 {
            return Ok(DecodeStats {
                tokens: generated,
                elapsed_sec: 0.0,
                cycles: 0,
                total_accepted: 0,
                total_drafted: 0,
            });
        }

        let vocab_stride = self.engine.manifest.vocab_size;
        let valid_vocab = self.engine.manifest.valid_vocab;
        let first_lp = logprobs_top_k.map(|k| {
            let logits = self.state.scratch.logits_f32.as_slice::<f32>(vocab_stride);
            let tok_ref = &self.tokenizer;
            compute_token_logprob(&logits[..valid_vocab], first_tok, k, |id| {
                tok_ref.decode_token_piece(id).unwrap_or_default()
            })
        });

        generated.push(first_tok);
        let keep_going = on_token(first_tok, first_lp);
        if !keep_going
            || (stop_on_eos && self.tokenizer.is_eos(first_tok))
            || generated.len() >= max_tokens
        {
            return Ok(DecodeStats {
                tokens: generated,
                elapsed_sec: 0.0,
                cycles: 0,
                total_accepted: 0,
                total_drafted: 0,
            });
        }

        let t0 = Instant::now();
        let mut cur_tok = first_tok;
        let mut cycles = 0usize;
        let mut total_accepted = 0usize;
        let mut total_drafted = 0usize;
        let is_greedy = sampling.is_greedy();
        let active_penalties = penalties.filter(|p| p.is_active());

        if use_dflash
            && self.drafter.is_some()
            && grammar.is_none()
            && logprobs_top_k.is_none()
            && active_penalties.is_none()
        {
            if let Some(ref mut sl) = self.df_shortlist {
                sl.observe_tokens(&[cur_tok]);
            }

            let is_bounded_slru = !self.engine.expert_store.is_resident();
            let mut prev_slru_stats: (u64, u64, u64) = match self.engine.expert_store {
                crate::expert_cache::ExpertStore::BoundedSlru(ref c) => c.stats(),
                _ => (0, 0, 0),
            };
            let mut ema_acc: f64 = 4.5;
            let mut ema_alpha: f64 = 0.72;
            let mut ema_miss: f64 = if is_bounded_slru { 0.45 } else { 0.0 };
            let mut ema_pf_hit: f64 = 0.25;
            let mut copy_fp = CopyOnlyFastPath::new();
            let mut adaptive_ctrl = DFlashAdaptiveController::new();
            adaptive_ctrl.set_moe_slru_cost_mode(is_bounded_slru);
            let enable_p_top1_wakeup = std::env::var("PEWTER_P_TOP1_WAKEUP")
                .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on"))
                .unwrap_or(false);
            let use_moe_cost_model = std::env::var("PEWTER_MOE_COST_MODEL")
                .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on"))
                .unwrap_or(false);

            let choose_k_draft = |adaptive: bool,
                                  bounded: bool,
                                  ema_acc: f64,
                                  alpha: f64,
                                  miss_rate: f64,
                                  pf_hit: f64,
                                  is_pl: bool|
             -> usize {
                if !adaptive {
                    return 7;
                }
                if !bounded || miss_rate < 0.30 {
                    if ema_acc < 1.8 {
                        3
                    } else if ema_acc < 3.2 {
                        5
                    } else {
                        7
                    }
                } else {
                    // SSD-aware closed-form throughput maximizer over truncated-geometric acceptance:
                    //   E[keep(k)] = 1 + sum_{i=1..k} alpha^i
                    //   T(k)       = t_gpu(k) + draft_ms + U(1+k) * miss_rate * (1 - 0.5*pf_hit) * c_io
                    let draft_ms = if is_pl { 0.0 } else { 3.0 };
                    let io_eff = miss_rate * (1.0 - 0.5 * pf_hit).clamp(0.35, 1.0) * 0.18;
                    let candidates: &[usize] = if alpha < 0.28 && miss_rate > 0.50 {
                        &[1, 2, 3, 4, 5, 7]
                    } else {
                        &[2, 3, 4, 5, 7]
                    };
                    let mut best_k = 3usize;
                    let mut best_tps = -1.0f64;
                    for &k in candidates {
                        let mut expected_keep = 1.0f64;
                        let mut pow_a = alpha;
                        for _ in 0..k {
                            expected_keep += pow_a;
                            pow_a *= alpha;
                        }
                        let t_gpu = 24.0 + 3.2 * (k as f64) + draft_ms;
                        let unique_experts = 40.0 * (8.0 + 4.8 * (k as f64));
                        let t_cyc = t_gpu + unique_experts * io_eff;
                        let tps = expected_keep / t_cyc;
                        if tps > best_tps {
                            best_tps = tps;
                            best_k = k;
                        }
                    }
                    best_k
                }
            };

            // Initial proposal before the loop: try `< 0.01 ms` CPU prompt-lookup first on greedy
            // decoding, falling back to GPU DFlash2 `propose_block` when no suffix match exists.
            let init_k = choose_k_draft(
                self.adaptive_draft,
                is_bounded_slru,
                ema_acc,
                ema_alpha,
                ema_miss,
                ema_pf_hit,
                true,
            );
            let global_sam_ref = self.global_sam.clone();
            let try_copy_draft = |fed: &[u32], cur: u32, max_k: usize, cf: &CopyOnlyFastPath| -> Option<([u32; 7], usize)> {
                if cf.is_in_backoff() || max_k == 0 {
                    return None;
                }
                let mut ctx = Vec::with_capacity(fed.len() + 1);
                ctx.extend_from_slice(fed);
                ctx.push(cur);
                if let Some(win) = cf.propose_copy_only_window(&ctx, max_k.min(7)) {
                    let mut arr = [0u32; 7];
                    let n = win.len().min(7);
                    arr[..n].copy_from_slice(&win[..n]);
                    return Some((arr, n));
                }
                if let Some((pl_drafts, pl_len)) = propose_prompt_lookup(fed, cur, max_k)
                    && pl_len >= 3.min(max_k)
                {
                    return Some((pl_drafts, pl_len));
                }
                if let Some(ref gsam) = global_sam_ref
                    && gsam.is_enabled()
                    && let Some(g_win) = gsam.propose_suffix(&ctx, max_k.min(7))
                    && g_win.len() >= 3.min(max_k)
                {
                    let mut arr = [0u32; 7];
                    let n = g_win.len().min(7);
                    arr[..n].copy_from_slice(&g_win[..n]);
                    return Some((arr, n));
                }
                None
            };

            let (mut greedy_drafts, mut pending_pl_len): ([u32; 7], Option<usize>) = if is_greedy
                && let Some((pl_drafts, pl_len)) =
                    try_copy_draft(&self.fed_tokens, cur_tok, init_k, &copy_fp)
            {
                (pl_drafts, Some(pl_len))
            } else {
                let dr = self.drafter.as_ref().unwrap();
                let ring = self.df_ring.as_mut().unwrap();
                let sl = self.df_shortlist.as_mut().unwrap();
                let d = self
                    .engine
                    .dflash_propose_block(&self.state, dr, ring, sl, cur_tok)?;
                (d, None)
            };

            let mut bulk_tracker = crate::prompt_lookup::BulkCopyTracker::new(self.engine.bulk_copy);
            let mut bulk_taps_buf: Option<MtlBuffer> = None;
            let mut next_round_bypassed = false;
            let use_tree_gdn = is_greedy && dflash::pups_tree_gdn_enabled();
            let tree_gdn_nodes = dflash::pups_tree_gdn_nodes();
            while generated.len() < max_tokens {
                cycles += 1;
                copy_fp.tick_round();
                let round_t0 = Instant::now();

                // Opt-in `--bulk-copy` (quench): after 3 consecutive full 7-token copy blocks,
                // escalate long verbatim spans to 64–128-row prefill verification with batched
                // 8-row LM-head checks and exact GDN/QSA rollback on first mismatch.
                if is_greedy
                    && !next_round_bypassed
                    && bulk_tracker.should_escalate(
                        self.state.seq_pos,
                        max_tokens.saturating_sub(generated.len()),
                    )
                {
                    let taps_ref = if bulk_taps_buf.is_none() {
                        bulk_taps_buf = Some(MtlBuffer::alloc(
                            &self.engine.ctx.device,
                            129 * (5 * 2048) * 2,
                        )?);
                        bulk_taps_buf.as_ref().unwrap()
                    } else {
                        bulk_taps_buf.as_ref().unwrap()
                    };
                    let remaining_budget = max_tokens.saturating_sub(generated.len());
                    let stop_tok_fn = |tok: u32| stop_on_eos && self.tokenizer.is_eos(tok);
                    if let Some((bulk_drafts, res)) = self.engine.try_bulk_copy_step(
                        &mut self.state,
                        &mut bulk_tracker,
                        &self.fed_tokens,
                        cur_tok,
                        remaining_budget,
                        &copy_fp,
                        global_sam_ref.as_deref(),
                        stop_tok_fn,
                        Some((taps_ref, 0)),
                    )? {
                        let k_bulk = bulk_drafts.len();
                        total_drafted += k_bulk;
                        total_accepted += res.n_accepted;
                        copy_fp.record_copy_outcome(k_bulk, res.n_accepted);
                        if res.stopped_early {
                            bulk_tracker.reset();
                        }

                        let mut emitted = Vec::with_capacity(res.keep);
                        emitted.extend_from_slice(&bulk_drafts[..res.n_accepted]);
                        emitted.push(res.next_token);
                        if let Some(ref mut sl) = self.df_shortlist {
                            sl.observe_tokens(&emitted);
                        }

                        let mut hit_eos = false;
                        for tok in emitted {
                            if generated.len() >= max_tokens {
                                break;
                            }
                            generated.push(tok);
                            let keep_going = on_token(tok, None);
                            if !keep_going || (stop_on_eos && self.tokenizer.is_eos(tok)) {
                                hit_eos = true;
                                break;
                            }
                        }
                        self.fed_tokens.push(cur_tok);
                        self.fed_tokens
                            .extend_from_slice(&bulk_drafts[..res.keep.saturating_sub(1)]);
                        cur_tok = res.next_token;

                        let dr = self.drafter.as_ref().unwrap();
                        let ring = self.df_ring.as_mut().unwrap();
                        if hit_eos || generated.len() >= max_tokens {
                            dr.append_context_hidden(&self.engine.ctx, ring, taps_ref, res.keep)?;
                            break;
                        }
                        let next_k_pl = choose_k_draft(
                            self.adaptive_draft,
                            is_bounded_slru,
                            ema_acc,
                            ema_alpha,
                            ema_miss,
                            ema_pf_hit,
                            true,
                        );
                        if let Some((pl_drafts, pl_len)) =
                            try_copy_draft(&self.fed_tokens, cur_tok, next_k_pl, &copy_fp)
                        {
                            dr.append_context_hidden(&self.engine.ctx, ring, taps_ref, res.keep)?;
                            greedy_drafts = pl_drafts;
                            pending_pl_len = Some(pl_len);
                        } else {
                            let sl = self.df_shortlist.as_mut().unwrap();
                            greedy_drafts = self.engine.dflash_append_and_propose(
                                &self.state,
                                dr,
                                ring,
                                sl,
                                taps_ref,
                                res.keep,
                                cur_tok,
                            )?;
                            pending_pl_len = None;
                        }
                        continue;
                    }
                }

                // Zero-probe `p_top1` adaptive speculative bypass (ninfer): after consecutive
                // 0-accept cycles on noisy prose in Low-RAM SLRU mode, execute a cheap `T=1` step
                // (capturing the target tap for `df_ring`) and inspect `p_top1` from target logits
                // to immediately wake speculation back up as soon as confidence recovers.
                if next_round_bypassed && enable_p_top1_wakeup && self.adaptive_draft {
                    let taps_buf = self.state.scratch.taps_buf.clone();
                    let out = self.engine.forward_step(
                        &mut self.state,
                        &[cur_tok],
                        LogitsMode::LastTokenOnly,
                        Some((&taps_buf, 0)),
                        false,
                    )?;
                    let logits = out.logits_slice(&self.state, vocab_stride);
                    let valid_slice = &logits[..valid_vocab];
                    let p_top1 = compute_top1_prob(valid_slice);
                    let next_tok = if is_greedy {
                        out.argmax_ids[0]
                    } else {
                        sample_from_logits(valid_slice, sampling, rng)
                    };
                    self.fed_tokens.push(cur_tok);
                    if let Some(ref mut sl) = self.df_shortlist {
                        sl.observe_tokens(&[next_tok]);
                    }
                    generated.push(next_tok);
                    let keep_going = on_token(next_tok, None);
                    let hit_eos = !keep_going || (stop_on_eos && self.tokenizer.is_eos(next_tok));
                    cur_tok = next_tok;

                    let step_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                    adaptive_ctrl.observe_t1_p_top1(p_top1);
                    adaptive_ctrl.update_step_timing(0, step_ms, 1.0 - ema_miss);
                    next_round_bypassed = adaptive_ctrl.is_bypassed();

                    if let Some(ref store) = self.telemetry {
                        let dt = t0.elapsed().as_secs_f64().max(1e-6);
                        let live_tps = generated.len().saturating_sub(1) as f64 / dt;
                        store.record_decode_tick(
                            live_tps,
                            self.fed_tokens.len(),
                            Some((0, 0, 1, ema_acc)),
                        );
                    }
                    self.sync_slru_telemetry();

                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    if hit_eos || generated.len() >= max_tokens {
                        dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, 1)?;
                        break;
                    }
                    if next_round_bypassed {
                        dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, 1)?;
                    } else if is_greedy
                        && let Some((pl_drafts, pl_len)) =
                            try_copy_draft(&self.fed_tokens, cur_tok, 7, &copy_fp)
                    {
                        dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, 1)?;
                        greedy_drafts = pl_drafts;
                        pending_pl_len = Some(pl_len);
                    } else {
                        let sl = self.df_shortlist.as_mut().unwrap();
                        greedy_drafts = self.engine.dflash_append_and_propose(
                            &self.state,
                            dr,
                            ring,
                            sl,
                            &taps_buf,
                            1,
                            cur_tok,
                        )?;
                        pending_pl_len = None;
                    }
                    continue;
                }

                // Opt-in Zero-Rollback Tree-GDN Delta Fold + Branching DFlash-2 Tree Verify
                // (`PUPS_TREE_GDN=1`, default OFF for 0 RAM overhead and 0 behavior change).
                if use_tree_gdn && self.engine.can_tree_verify_state(&self.state, tree_gdn_nodes) {
                    let tree = if let Some(pl_len) = pending_pl_len {
                        let k = pl_len.min(tree_gdn_nodes - 1).max(1);
                        dflash::PupDraftTree::build_linear_chain(cur_tok, &greedy_drafts[..k])
                    } else {
                        self.df_ring.as_ref().unwrap().build_draft_tree(
                            cur_tok,
                            &greedy_drafts,
                            tree_gdn_nodes,
                            valid_vocab,
                        )
                    };
                    let k_draft = tree.len - 1;
                    total_drafted += k_draft;

                    let target_argmax = self.engine.forward_tree_verify(&mut self.state, &tree)?;
                    let outcome = dflash::verify_tree_greedy(&tree, &target_argmax);
                    let n_acc = outcome.n_accepted;
                    let keep = outcome.accepted_path.len();
                    total_accepted += n_acc;

                    if pending_pl_len.is_some() {
                        copy_fp.record_copy_outcome(k_draft, n_acc);
                        bulk_tracker.record_copy_block(k_draft, n_acc);
                    } else {
                        bulk_tracker.record_non_copy_block();
                    }
                    let step_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                    adaptive_ctrl.observe_spec_outcome(k_draft, n_acc);
                    adaptive_ctrl.update_step_timing(k_draft, step_ms, 1.0 - ema_miss);

                    let trials = (n_acc + 1).min(k_draft).max(1);
                    let alpha_cyc = (n_acc as f64) / (trials as f64);
                    ema_alpha = (0.75 * ema_alpha + 0.25 * alpha_cyc).clamp(0.05, 0.96);
                    ema_acc = 0.7 * ema_acc + 0.3 * (n_acc as f64);

                    if let Some(ref mut sl) = self.df_shortlist {
                        sl.observe_tokens(&outcome.emitted_tokens);
                    }

                    let mut hit_eos = false;
                    let mut emitted_kept = 0usize;
                    for &tok in &outcome.emitted_tokens {
                        if generated.len() >= max_tokens {
                            break;
                        }
                        generated.push(tok);
                        emitted_kept += 1;
                        let keep_going = on_token(tok, None);
                        if !keep_going || (stop_on_eos && self.tokenizer.is_eos(tok)) {
                            hit_eos = true;
                            break;
                        }
                    }
                    let final_keep = compute_spec_final_keep(
                        keep,
                        emitted_kept,
                        hit_eos || generated.len() >= max_tokens,
                    );

                    let taps_buf = self.state.scratch.taps_buf.clone();
                    let commit_cb = self.engine.commit_tree_path_async(
                        &mut self.state,
                        &tree,
                        &outcome.accepted_path[..final_keep],
                        Some(&taps_buf),
                    )?;
                    self.fed_tokens
                        .extend_from_slice(&tree.path_tokens(&outcome.accepted_path[..final_keep]));
                    cur_tok = outcome.bonus_token;

                    if let Some(ref store) = self.telemetry {
                        let dt = t0.elapsed().as_secs_f64().max(1e-6);
                        let live_tps = generated.len().saturating_sub(1) as f64 / dt;
                        store.record_decode_tick(
                            live_tps,
                            self.fed_tokens.len(),
                            Some((n_acc, k_draft, tree.len, ema_acc)),
                        );
                    }
                    self.sync_slru_telemetry();

                    if hit_eos || generated.len() >= max_tokens {
                        let dr = self.drafter.as_ref().unwrap();
                        let ring = self.df_ring.as_mut().unwrap();
                        dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, final_keep)?;
                        commit_cb.waitUntilCompleted();
                        break;
                    }

                    let next_k_pl = choose_k_draft(
                        self.adaptive_draft,
                        is_bounded_slru,
                        ema_acc,
                        ema_alpha,
                        ema_miss,
                        ema_pf_hit,
                        true,
                    );
                    if let Some((pl_drafts, pl_len)) =
                        try_copy_draft(&self.fed_tokens, cur_tok, next_k_pl, &copy_fp)
                    {
                        let dr = self.drafter.as_ref().unwrap();
                        let ring = self.df_ring.as_mut().unwrap();
                        dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, keep)?;
                        greedy_drafts = pl_drafts;
                        pending_pl_len = Some(pl_len);
                    } else {
                        let dr = self.drafter.as_ref().unwrap();
                        let ring = self.df_ring.as_mut().unwrap();
                        let sl = self.df_shortlist.as_mut().unwrap();
                        greedy_drafts = self.engine.dflash_append_and_propose(
                            &self.state,
                            dr,
                            ring,
                            sl,
                            &taps_buf,
                            keep,
                            cur_tok,
                        )?;
                        pending_pl_len = None;
                    }
                    commit_cb.waitUntilCompleted();
                    continue;
                }

                let target_k = if use_moe_cost_model && self.adaptive_draft && is_bounded_slru {
                    adaptive_ctrl.choose_k_draft(7).max(1)
                } else {
                    choose_k_draft(
                        self.adaptive_draft,
                        is_bounded_slru,
                        ema_acc,
                        ema_alpha,
                        ema_miss,
                        ema_pf_hit,
                        pending_pl_len.is_some(),
                    )
                };
                let eff_p_min = match self.dflash_p_min {
                    Some(p) if p <= 0.0 => 0.0,
                    Some(p) => adaptive_slru_p_min(p, is_bounded_slru, ema_miss),
                    None if self.adaptive_draft => {
                        adaptive_slru_p_min(0.0, is_bounded_slru, ema_miss)
                    }
                    None => 0.0,
                };

                let (k_draft, drafts, cand_ids, q_probs) = if let Some(pl_len) = pending_pl_len {
                    // CPU prompt-lookup hit: `df_ring` holds stale candidates; do not apply DFlash2 p_min.
                    (
                        pl_len.min(target_k).max(1),
                        greedy_drafts,
                        [[0u32; 16]; 7],
                        [[0.0f32; 16]; 7],
                    )
                } else if is_greedy {
                    let use_bg_prune = self.adaptive_draft && crate::dflash::block_gain_prune_enabled();
                    let k = if eff_p_min > 0.0 || use_bg_prune {
                        let (c_ids, c_logits) =
                            self.df_ring.as_ref().unwrap().read_top16_candidates();
                        let mut k = if eff_p_min > 0.0 {
                            truncate_draft_by_confidence(
                                &greedy_drafts,
                                &c_ids,
                                &c_logits,
                                target_k,
                                1,
                                eff_p_min,
                            )
                        } else {
                            target_k
                        };
                        if use_bg_prune && k > 1 {
                            let slot_probs = crate::dflash::extract_draft_slot_probs(
                                &greedy_drafts,
                                &c_ids,
                                &c_logits,
                                k,
                            );
                            k = adaptive_ctrl
                                .prune_draft_len_with_block_gain(&slot_probs, k)
                                .max(1);
                        }
                        k
                    } else {
                        target_k
                    };
                    (k, greedy_drafts, [[0u32; 16]; 7], [[0.0f32; 16]; 7])
                } else {
                    let (c_ids, c_logits) = self.df_ring.as_ref().unwrap().read_top16_candidates();
                    // Truncate deterministically from drafter logits BEFORE sampling so k_draft
                    // is independent of the RNG draw (keeps Leviathan-Chen rejection sampling lossless).
                    let mut k = truncate_draft_by_confidence(
                        &greedy_drafts,
                        &c_ids,
                        &c_logits,
                        target_k,
                        1,
                        eff_p_min,
                    );
                    if self.adaptive_draft && crate::dflash::block_gain_prune_enabled() && k > 1 {
                        let slot_probs = crate::dflash::extract_draft_slot_probs(
                            &greedy_drafts,
                            &c_ids,
                            &c_logits,
                            k,
                        );
                        k = adaptive_ctrl
                            .prune_draft_len_with_block_gain(&slot_probs, k)
                            .max(1);
                    }
                    let (sd, qp) = sample_dflash_drafts(&c_ids, &c_logits, k, sampling, rng);
                    (k, sd, c_ids, qp)
                };
                let verify_len = 1 + k_draft;
                total_drafted += k_draft;

                let mut verify_toks = [0u32; 8];
                verify_toks[0] = cur_tok;
                verify_toks[1..verify_len].copy_from_slice(&drafts[..k_draft]);

                let taps_buf = self.state.scratch.taps_buf.clone();
                let out = self.engine.forward_step(
                    &mut self.state,
                    &verify_toks[..verify_len],
                    LogitsMode::AllTokens,
                    Some((&taps_buf, 0)),
                    true,
                )?;
                let (n_acc, next_tok) = if is_greedy {
                    verify_greedy_k(&drafts[..k_draft], &out.argmax_ids)
                } else {
                    let target_logits = out.logits_slice(&self.state, vocab_stride);
                    verify_speculative_exact(
                        &drafts[..k_draft],
                        &cand_ids,
                        &q_probs,
                        target_logits,
                        vocab_stride,
                        valid_vocab,
                        sampling,
                        rng,
                    )
                };
                let keep = n_acc + 1;
                total_accepted += n_acc;
                if pending_pl_len.is_some() {
                    copy_fp.record_copy_outcome(k_draft, n_acc);
                    bulk_tracker.record_copy_block(k_draft, n_acc);
                } else {
                    bulk_tracker.record_non_copy_block();
                }
                let step_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                adaptive_ctrl.observe_spec_outcome(k_draft, n_acc);
                adaptive_ctrl.update_step_timing(k_draft, step_ms, 1.0 - ema_miss);
                next_round_bypassed =
                    enable_p_top1_wakeup && is_bounded_slru && adaptive_ctrl.is_bypassed();

                // Update per-token truncated-geometric acceptance probability and SLRU cycle miss rate.
                let trials = (n_acc + 1).min(k_draft).max(1);
                let alpha_cyc = (n_acc as f64) / (trials as f64);
                ema_alpha = (0.75 * ema_alpha + 0.25 * alpha_cyc).clamp(0.05, 0.96);
                ema_acc = 0.7 * ema_acc + 0.3 * (n_acc as f64);
                if !is_bounded_slru && n_acc == k_draft {
                    ema_acc = ema_acc.max(3.5);
                }
                if let crate::expert_cache::ExpertStore::BoundedSlru(ref c) =
                    self.engine.expert_store
                {
                    let cur = c.stats();
                    let dh = cur.0.saturating_sub(prev_slru_stats.0);
                    let dm = cur.1.saturating_sub(prev_slru_stats.1);
                    let dp = cur.2.saturating_sub(prev_slru_stats.2);
                    prev_slru_stats = cur;
                    let tot = dh + dm;
                    if tot > 0 {
                        let m_cyc = (dm as f64) / (tot as f64);
                        ema_miss = 0.70 * ema_miss + 0.30 * m_cyc;
                    }
                    if dm > 0 {
                        let pf_cyc = (dp as f64) / (dm as f64);
                        ema_pf_hit = 0.70 * ema_pf_hit + 0.30 * pf_cyc;
                    }
                }

                let mut emitted = Vec::with_capacity(keep);
                for &d in &drafts[..n_acc] {
                    emitted.push(d);
                }
                emitted.push(next_tok);

                if let Some(ref mut sl) = self.df_shortlist {
                    sl.observe_tokens(&emitted);
                }

                let mut hit_eos = false;
                let mut emitted_kept = 0usize;
                for tok in emitted {
                    if generated.len() >= max_tokens {
                        break;
                    }
                    generated.push(tok);
                    emitted_kept += 1;
                    let keep_going = on_token(tok, None);
                    if !keep_going || (stop_on_eos && self.tokenizer.is_eos(tok)) {
                        hit_eos = true;
                        break;
                    }
                }
                let final_keep =
                    compute_spec_final_keep(keep, emitted_kept, hit_eos || generated.len() >= max_tokens);

                // Enqueue GPU rollback asynchronously on primary `queue` so it overlaps concurrently
                // with disjoint DFlash2 `append_context_hidden` / `append_and_propose` on `aux_queue`.
                let rb_cb = self.engine.rollback_async(&mut self.state, verify_len, final_keep)?;
                self.fed_tokens.extend_from_slice(&verify_toks[..final_keep]);
                cur_tok = next_tok;

                if let Some(ref store) = self.telemetry {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let live_tps = generated.len().saturating_sub(1) as f64 / dt;
                    store.record_decode_tick(
                        live_tps,
                        self.fed_tokens.len(),
                        Some((n_acc, k_draft, verify_len, ema_acc)),
                    );
                }
                self.sync_slru_telemetry();

                if hit_eos || generated.len() >= max_tokens {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, final_keep)?;
                    rb_cb.waitUntilCompleted();
                    break;
                }

                // Hybrid drafter: on greedy decoding, try `< 0.01 ms` CPU suffix prompt-lookup first.
                // On hit, only append the accepted hidden states to keep `df_ring` synchronized and
                // skip the GPU DFlash2 `propose_block` pass completely!
                let next_k_pl = choose_k_draft(
                    self.adaptive_draft,
                    is_bounded_slru,
                    ema_acc,
                    ema_alpha,
                    ema_miss,
                    ema_pf_hit,
                    true,
                );
                if next_round_bypassed {
                    // Bypass next cycle to T=1 + p_top1 wakeup: keep `df_ring` synchronized without
                    // spending GPU work on `propose_block`.
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, keep)?;
                    pending_pl_len = None;
                } else if is_greedy
                    && let Some((pl_drafts, pl_len)) =
                        try_copy_draft(&self.fed_tokens, cur_tok, next_k_pl, &copy_fp)
                {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, keep)?;
                    greedy_drafts = pl_drafts;
                    pending_pl_len = Some(pl_len);
                } else {
                    // Single-CB chained append_context_hidden(keep) + next cycle's propose_block(cur_tok)
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    greedy_drafts = self.engine.dflash_append_and_propose(
                        &self.state,
                        dr,
                        ring,
                        sl,
                        &taps_buf,
                        keep,
                        cur_tok,
                    )?;
                    pending_pl_len = None;
                }
                rb_cb.waitUntilCompleted();
            }
        } else if (use_dflash || self.dspine2.is_some())
            && self.dspine2.is_some()
            && grammar.is_none()
            && logprobs_top_k.is_none()
            && active_penalties.is_none()
        {
            // DSpine2 Zero-Draft-KV Speculative Decoding Loop (`B = 7` proposals per cycle)
            if let Some(ref mut sl) = self.df_shortlist {
                sl.observe_tokens(&[cur_tok]);
            }
            let is_bounded_slru = !self.engine.expert_store.is_resident();
            let mut prev_slru_stats: (u64, u64, u64) = match self.engine.expert_store {
                crate::expert_cache::ExpertStore::BoundedSlru(ref c) => c.stats(),
                _ => (0, 0, 0),
            };
            let mut ema_acc: f64 = 5.0;
            let mut ema_alpha: f64 = 0.78;
            let mut ema_miss: f64 = if is_bounded_slru { 0.45 } else { 0.0 };
            let mut ema_pf_hit: f64 = 0.25;
            let disable_copy_fp = std::env::var("PUPS_DSPINE2_NO_COPY")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
                .unwrap_or(false);
            let mut copy_fp = CopyOnlyFastPath::new();
            let global_sam_ref = self.global_sam.clone();
            let try_copy_draft = |fed: &[u32], cur: u32, max_k: usize, cf: &CopyOnlyFastPath| -> Option<([u32; 7], usize)> {
                if disable_copy_fp || cf.is_in_backoff() || max_k == 0 {
                    return None;
                }
                let mut ctx = Vec::with_capacity(fed.len() + 1);
                ctx.extend_from_slice(fed);
                ctx.push(cur);
                if let Some(win) = cf.propose_copy_only_window(&ctx, max_k.min(7)) {
                    let mut arr = [0u32; 7];
                    let n = win.len().min(7);
                    arr[..n].copy_from_slice(&win[..n]);
                    return Some((arr, n));
                }
                if let Some((pl_drafts, pl_len)) = propose_prompt_lookup(fed, cur, max_k)
                    && pl_len >= 3.min(max_k)
                {
                    return Some((pl_drafts, pl_len));
                }
                if let Some(ref gsam) = global_sam_ref
                    && gsam.is_enabled()
                    && let Some(g_win) = gsam.propose_suffix(&ctx, max_k.min(7))
                    && g_win.len() >= 3.min(max_k)
                {
                    let mut arr = [0u32; 7];
                    let n = g_win.len().min(7);
                    arr[..n].copy_from_slice(&g_win[..n]);
                    return Some((arr, n));
                }
                None
            };
            let choose_ds2_k = |adaptive: bool,
                                bounded: bool,
                                alpha: f64,
                                miss_rate: f64,
                                pf_hit: f64,
                                is_pl: bool|
             -> usize {
                if !adaptive || !bounded || miss_rate < 0.30 {
                    return DSPINE2_NUM_PROPOSALS;
                }
                let draft_ms = if is_pl { 0.0 } else { 4.5 };
                let io_eff = miss_rate * (1.0 - 0.5 * pf_hit).clamp(0.35, 1.0) * 0.18;
                let candidates: &[usize] = if alpha < 0.28 && miss_rate > 0.50 {
                    &[1, 2, 3, 4, 5, 7]
                } else {
                    &[2, 3, 4, 5, 7]
                };
                let mut best_k = 4usize;
                let mut best_tps = -1.0f64;
                for &k in candidates {
                    let mut expected_keep = 1.0f64;
                    let mut pow_a = alpha;
                    for _ in 0..k {
                        expected_keep += pow_a;
                        pow_a *= alpha;
                    }
                    let t_gpu = 24.0 + 3.2 * (k as f64) + draft_ms;
                    let unique_experts = 40.0 * (8.0 + 4.8 * (k as f64));
                    let t_cyc = t_gpu + unique_experts * io_eff;
                    let tps = expected_keep / t_cyc;
                    if tps > best_tps {
                        best_tps = tps;
                        best_k = k;
                    }
                }
                best_k
            };

            while generated.len() < max_tokens {
                cycles += 1;
                copy_fp.tick_round();

                let (k_draft, drafts, sampled_draft, used_copy) = if is_greedy {
                    let max_k_pl = choose_ds2_k(
                        self.adaptive_draft,
                        is_bounded_slru,
                        ema_alpha,
                        ema_miss,
                        ema_pf_hit,
                        true,
                    );
                    if let Some((pl_drafts, pl_len)) =
                        try_copy_draft(&self.fed_tokens, cur_tok, max_k_pl, &copy_fp)
                    {
                        (pl_len.min(max_k_pl).max(1), pl_drafts, None, true)
                    } else {
                        let k = choose_ds2_k(
                            self.adaptive_draft,
                            is_bounded_slru,
                            ema_alpha,
                            ema_miss,
                            ema_pf_hit,
                            false,
                        );
                        let ds2 = self.dspine2.as_ref().unwrap();
                        let ds2_scratch = self.dspine2_scratch.as_mut().unwrap();
                        let sl = self.df_shortlist.as_mut().unwrap();
                        let d = ds2.propose_block(
                            &self.engine,
                            &self.state,
                            ds2_scratch,
                            sl,
                            cur_tok,
                        )?;
                        (k, d, None, false)
                    }
                } else {
                    let k = choose_ds2_k(
                        self.adaptive_draft,
                        is_bounded_slru,
                        ema_alpha,
                        ema_miss,
                        ema_pf_hit,
                        false,
                    );
                    let ds2 = self.dspine2.as_ref().unwrap();
                    let ds2_scratch = self.dspine2_scratch.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    let sd = ds2.propose_block_sampled(
                        &self.engine,
                        &self.state,
                        ds2_scratch,
                        sl,
                        cur_tok,
                        sampling,
                        rng,
                    )?;
                    let toks = sd.tokens;
                    (k, toks, Some(sd), false)
                };

                let verify_len = 1 + k_draft;
                total_drafted += k_draft;

                let mut verify_toks = [0u32; 8];
                verify_toks[0] = cur_tok;
                verify_toks[1..verify_len].copy_from_slice(&drafts[..k_draft]);

                let taps_buf = self.state.scratch.taps_buf.clone();
                let out = self.engine.forward_step(
                    &mut self.state,
                    &verify_toks[..verify_len],
                    LogitsMode::AllTokens,
                    Some((&taps_buf, 0)),
                    true,
                )?;
                let (n_acc, next_tok) = if is_greedy {
                    verify_greedy_k(&drafts[..k_draft], &out.argmax_ids)
                } else {
                    let sd = sampled_draft.as_ref().unwrap();
                    let target_logits = out.logits_slice(&self.state, vocab_stride);
                    verify_dspine2_sampled(
                        &drafts[..k_draft],
                        &sd.cand_ids,
                        &sd.cand_probs,
                        target_logits,
                        vocab_stride,
                        valid_vocab,
                        sampling,
                        rng,
                    )
                };
                let keep = n_acc + 1;
                total_accepted += n_acc;
                if used_copy {
                    copy_fp.record_copy_outcome(k_draft, n_acc);
                }

                let trials = (n_acc + 1).min(k_draft).max(1);
                let alpha_cyc = (n_acc as f64) / (trials as f64);
                ema_alpha = (0.75 * ema_alpha + 0.25 * alpha_cyc).clamp(0.05, 0.96);
                ema_acc = 0.7 * ema_acc + 0.3 * (n_acc as f64);
                if let crate::expert_cache::ExpertStore::BoundedSlru(ref c) =
                    self.engine.expert_store
                {
                    let cur = c.stats();
                    let dh = cur.0.saturating_sub(prev_slru_stats.0);
                    let dm = cur.1.saturating_sub(prev_slru_stats.1);
                    let dp = cur.2.saturating_sub(prev_slru_stats.2);
                    prev_slru_stats = cur;
                    let tot = dh + dm;
                    if tot > 0 {
                        let m_cyc = (dm as f64) / (tot as f64);
                        ema_miss = 0.70 * ema_miss + 0.30 * m_cyc;
                    }
                    if dm > 0 {
                        let pf_cyc = (dp as f64) / (dm as f64);
                        ema_pf_hit = 0.70 * ema_pf_hit + 0.30 * pf_cyc;
                    }
                }

                let mut emitted = Vec::with_capacity(keep);
                for &d in &drafts[..n_acc] {
                    emitted.push(d);
                }
                emitted.push(next_tok);
                if let Some(ref mut sl) = self.df_shortlist {
                    sl.observe_tokens(&emitted);
                }

                let mut hit_eos = false;
                let mut emitted_kept = 0usize;
                for tok in emitted {
                    if generated.len() >= max_tokens {
                        break;
                    }
                    generated.push(tok);
                    emitted_kept += 1;
                    let keep_going = on_token(tok, None);
                    if !keep_going || (stop_on_eos && self.tokenizer.is_eos(tok)) {
                        hit_eos = true;
                        break;
                    }
                }
                let final_keep = compute_spec_final_keep(
                    keep,
                    emitted_kept,
                    hit_eos || generated.len() >= max_tokens,
                );

                // Roll back QSA/GDN/PLE + update DSpine2 target hooks + eagerly replay gdn[26,29].
                // Must wait before next `propose_block` so `gdn[26,29].ssm_state` are committed!
                let rb_cb = self
                    .engine
                    .rollback_async(&mut self.state, verify_len, final_keep)?;
                self.fed_tokens.extend_from_slice(&verify_toks[..final_keep]);
                cur_tok = next_tok;

                if let Some(ref store) = self.telemetry {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let live_tps = generated.len().saturating_sub(1) as f64 / dt;
                    store.record_decode_tick(
                        live_tps,
                        self.fed_tokens.len(),
                        Some((n_acc, k_draft, verify_len, ema_acc)),
                    );
                }
                self.sync_slru_telemetry();
                rb_cb.waitUntilCompleted();

                if hit_eos || generated.len() >= max_tokens {
                    break;
                }
            }
        } else {
            let mut pen_counts: HashMap<u32, u32> = if active_penalties.is_some() {
                let mut m = HashMap::with_capacity(max_tokens.min(512));
                *m.entry(first_tok).or_insert(0) += 1;
                m
            } else {
                HashMap::new()
            };
            let mut pen_logits: Vec<f32> = if active_penalties.is_some() {
                Vec::with_capacity(valid_vocab)
            } else {
                Vec::new()
            };
            while generated.len() < max_tokens {
                cycles += 1;
                let out = self.engine.forward_step(
                    &mut self.state,
                    &[cur_tok],
                    LogitsMode::LastTokenOnly,
                    None,
                    false,
                )?;
                self.fed_tokens.push(cur_tok);
                let nxt = if let Some(ref mut gst) = grammar {
                    let logits = out.logits_slice(&self.state, vocab_stride);
                    let eos_ids = self.tokenizer.eos_token_ids();
                    let tok_ref = &self.tokenizer;
                    if let Some((tok, next_st)) =
                        select_constrained_token(gst, &logits[..valid_vocab], eos_ids, |id| {
                            tok_ref.decode_token_piece(id)
                        })
                    {
                        if let Some(ns) = next_st {
                            **gst = ns;
                        }
                        tok
                    } else {
                        eos_ids[0]
                    }
                } else if let Some(pen) = active_penalties {
                    let logits = out.logits_slice(&self.state, vocab_stride);
                    pen_logits.clear();
                    pen_logits.extend_from_slice(&logits[..valid_vocab]);
                    pen.apply_to_logits(&mut pen_logits, &pen_counts);
                    sample_from_logits(&pen_logits, sampling, rng)
                } else if is_greedy {
                    out.argmax_ids[0]
                } else {
                    let logits = out.logits_slice(&self.state, vocab_stride);
                    sample_from_logits(&logits[..valid_vocab], sampling, rng)
                };
                if active_penalties.is_some() {
                    *pen_counts.entry(nxt).or_insert(0) += 1;
                }
                let tok_lp = logprobs_top_k.map(|k| {
                    let logits = out.logits_slice(&self.state, vocab_stride);
                    let tok_ref = &self.tokenizer;
                    compute_token_logprob(&logits[..valid_vocab], nxt, k, |id| {
                        tok_ref.decode_token_piece(id).unwrap_or_default()
                    })
                });
                generated.push(nxt);
                let keep_going = on_token(nxt, tok_lp);
                if let Some(ref store) = self.telemetry
                    && cycles % 4 == 0
                {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let live_tps = generated.len().saturating_sub(1) as f64 / dt;
                    store.record_decode_tick(live_tps, self.fed_tokens.len(), None);
                }
                if !keep_going || (stop_on_eos && self.tokenizer.is_eos(nxt)) {
                    break;
                }
                cur_tok = nxt;
            }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        Ok(DecodeStats {
            tokens: generated,
            elapsed_sec: elapsed,
            cycles,
            total_accepted,
            total_drafted,
        })
    }
}

/// Compute exact committed speculative `final_keep` so KV/GDN rollback and `fed_tokens`
/// remain 100% synchronized (`fed_tokens.len() == state.seq_pos`) on EOS or `max_tokens` stops.
#[inline]
fn compute_spec_final_keep(keep: usize, emitted_kept: usize, stopped_early: bool) -> usize {
    if stopped_early {
        emitted_kept.min(keep)
    } else {
        keep
    }
}

/// Build the exact token slice to feed into `prefill_slice` after `--think-leash` trips in Phase 1:
/// prepends any unfed emitted tail token(s) from `phase1_tokens` (such as the triggering emitted
/// token left unfed in KV/GDN/DFlash ring after a mid-burst or T=1 stop) ahead of `close_ids`
/// (`\n</think>\n`) so KV/GDN, DFlash ring, and `fed_tokens` stay 100% synchronized without
/// re-emitting the trigger token to the caller.
fn build_think_leash_prefill_tokens(
    phase1_tokens: &[u32],
    fed_before_phase1: usize,
    fed_after_phase1: usize,
    close_ids: &[u32],
) -> Vec<u32> {
    let fed_during_phase1 = fed_after_phase1.saturating_sub(fed_before_phase1);
    let unfed_tail = if fed_during_phase1 < phase1_tokens.len() {
        &phase1_tokens[fed_during_phase1..]
    } else {
        &[]
    };
    let mut out = Vec::with_capacity(unfed_tail.len() + close_ids.len());
    out.extend_from_slice(unfed_tail);
    out.extend_from_slice(close_ids);
    out
}

struct PupsServerBackend {
    model_id: String,
    model_fingerprint: String,
    /// Lock-free clone of the tokenizer so `POST /v1/messages/count_tokens` computes exact
    /// prompt token counts without acquiring `bundle` or touching GPU state.
    tokenizer: Arc<PupTokenizer>,
    prefill_precision: String,
    bundle: Mutex<RuntimeBundle>,
}

impl InferenceBackend for PupsServerBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn prefill_precision(&self) -> &str {
        &self.prefill_precision
    }

    fn count_tokens(&self, req: &server::CountTokensInput) -> Result<usize> {
        let effective_thinking = match req
            .reasoning_effort
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
        {
            Some(ref e) if matches!(e.as_str(), "none" | "off" | "0" | "false") => false,
            Some(ref e) if matches!(e.as_str(), "low" | "medium" | "high" | "xhigh" | "max") => {
                true
            }
            _ => req.enable_thinking,
        };
        let prompt_str = if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                req.tools.as_deref(),
                effective_thinking,
            )?
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effective_thinking)?
        };
        let ids = self.tokenizer.encode(&prompt_str, false)?;
        Ok(ids.len())
    }

    fn attach_session_dir(
        &self,
        dir: PathBuf,
    ) -> Result<Option<crate::checkpoint::SessionRestoreReport>> {
        let mut guard = self
            .bundle
            .lock()
            .map_err(|_| anyhow!("Runtime mutex poisoned"))?;
        let report = guard
            .checkpoint_bank
            .set_session_dir(dir, self.model_fingerprint.clone())?;
        guard.sync_checkpoint_telemetry();
        Ok(Some(report))
    }

    fn persist_sessions(&self) -> Result<usize> {
        let mut guard = self
            .bundle
            .lock()
            .map_err(|_| anyhow!("Runtime mutex poisoned"))?;
        let n = guard.checkpoint_bank.persist_all_ram_slots_to_session_dir()?;
        guard.sync_checkpoint_telemetry();
        Ok(n)
    }

    fn trim_idle_checkpoints(&self, critical: bool) -> (usize, usize) {
        if let Ok(mut guard) = self.bundle.try_lock()
            && guard.checkpoint_bank.is_enabled()
        {
            let (evicted, freed) = guard.checkpoint_bank.trim_for_memory_pressure(critical);
            guard.sync_checkpoint_telemetry();
            return (evicted, freed);
        }
        (0, 0)
    }

    fn attach_global_sam(&self, sam: Arc<GlobalSamCache>) {
        if let Ok(mut guard) = self.bundle.lock() {
            guard.global_sam = Some(sam);
        }
    }

    fn fork_session(
        &self,
        src_id: &str,
        dst_id: &str,
    ) -> Result<crate::checkpoint::SessionForkResult> {
        let mut guard = self
            .bundle
            .lock()
            .map_err(|_| anyhow!("Runtime mutex poisoned"))?;
        let res = guard.checkpoint_bank.fork_session_cow(src_id, dst_id)?;
        guard.sync_checkpoint_telemetry();
        Ok(res)
    }

    fn generate_stream(
        &self,
        req: GenRequest,
        tx: tokio::sync::mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()> {
        if tx.is_closed() {
            return Ok(());
        }
        let mut guard = self
            .bundle
            .lock()
            .map_err(|_| anyhow!("Runtime mutex poisoned"))?;
        if tx.is_closed() {
            return Ok(());
        }
        let effective_thinking = match req.reasoning_effort.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            Some(ref e) if matches!(e.as_str(), "none" | "off" | "0" | "false") => false,
            Some(ref e) if matches!(e.as_str(), "low" | "medium" | "high" | "xhigh" | "max") => true,
            _ => req.enable_thinking,
        };
        let prompt_str = if let Some(ref raw) = req.raw_prompt {
            raw.clone()
        } else if !req.raw_messages.is_empty() {
            guard.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                req.tools.as_deref(),
                effective_thinking,
            )?
        } else {
            guard
                .tokenizer
                .apply_chat_template(&req.messages, effective_thinking)?
        };
        let prompt_ids = guard.tokenizer.encode(&prompt_str, false)?;
        let prompt_len = prompt_ids.len();
        let sys_prefix_len = if req.is_aux_request {
            None
        } else {
            find_system_block_byte_end(&prompt_str).and_then(|byte_end| {
                let sys_ids = guard.tokenizer.encode(&prompt_str[..byte_end], false).ok()?;
                if prompt_ids.starts_with(&sys_ids) {
                    Some(sys_ids.len())
                } else {
                    None
                }
            })
        };
        // Allow `<think>...</think>` reasoning before JSON when thinking is enabled (oMLX #7043),
        // capping thinking budget to half of `max_tokens` (up to 4,096 tok / 16,384 chars).
        let json_think_budget = if effective_thinking {
            ((req.max_tokens / 2).clamp(64, 4096)) * 4
        } else {
            0
        };
        let mut grammar_st = req.response_format.as_ref().map(|spec| {
            JsonGrammarState::new_with_thinking(spec, effective_thinking, json_think_budget)
        });
        // Skip DFlash-2 prompt-row absorption & propose_block when `max_tokens <= 1`
        // (only the prefill's first token is emitted; TensorFold #7057) or when penalties are active.
        let penalties_opt = req.penalties.is_active().then_some(&req.penalties);
        let use_df = req.use_dflash
            && (guard.drafter.is_some() || guard.dspine2.is_some())
            && grammar_st.is_none()
            && !req.logprobs
            && penalties_opt.is_none()
            && req.max_tokens > 1;
        let sampling = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
        };
        let mut rng = Rng64::from_entropy();
        let tx_progress = tx.clone();
        let mut progress_cb = |done: usize, total: usize| {
            let _ = tx_progress.send(Ok(server::prefill_progress_chunk(done, total)));
        };

        let (first_tok, pp_sec, reused_toks) = match guard.prefill_impl_cancellable(
            &prompt_ids,
            use_df,
            !req.is_aux_request,
            sys_prefix_len,
            sampling,
            penalties_opt,
            &mut rng,
            grammar_st.as_mut(),
            &|| tx.is_closed(),
            Some(&mut progress_cb),
        ) {
            Ok(v) => v,
            Err(err) if server::is_client_disconnected_error(&err) => {
                if !guard.quiet_stderr {
                    eprintln!(
                        "[pups-serve] client disconnected during prefill (committed_prefix={} tok) — cancelled cleanly",
                        guard.fed_tokens.len()
                    );
                }
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        if tx.is_closed() {
            let b = &mut *guard;
            let _ = b.engine.flush_pending_gdn(&mut b.state);
            return Ok(());
        }
        let preserve_special =
            req.tools.as_ref().is_some_and(|t| !t.is_empty()) || effective_thinking;
        let mut all_ids = Vec::with_capacity(req.max_tokens);
        let mut prev_text = String::new();
        let t_dec = Instant::now();
        let tok_ref = guard.tokenizer.clone();
        let mut client_cancelled = false;

        let stats = if req.logprobs {
            let mut pending_lps: Vec<TokenLogprob> = Vec::new();
            guard.decode_with_sampling_ex(
                first_tok,
                req.max_tokens,
                false,
                true,
                sampling,
                penalties_opt,
                &mut rng,
                grammar_st.as_mut(),
                Some(req.top_logprobs),
                |tid, lp| {
                    if tx.is_closed() {
                        client_cancelled = true;
                        return false;
                    }
                    if !tok_ref.is_eos(tid) {
                        all_ids.push(tid);
                        if let Some(entry) = lp {
                            pending_lps.push(entry);
                        }
                        if let Ok(full) = tok_ref.decode(&all_ids, !preserve_special) {
                            if full.len() > prev_text.len() && full.starts_with(&prev_text) {
                                let delta = full[prev_text.len()..].to_string();
                                prev_text = full;
                                let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                                let emit_lps = if pending_lps.is_empty() {
                                    None
                                } else {
                                    Some(std::mem::take(&mut pending_lps))
                                };
                                if tx
                                    .send(Ok(GenChunk {
                                        text: delta,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: all_ids.len(),
                                        tok_per_sec: all_ids.len() as f64 / elapsed,
                                        token_logprobs: emit_lps,
                                    }))
                                    .is_err()
                                {
                                    client_cancelled = true;
                                    return false;
                                }
                            }
                        }
                    }
                    !tx.is_closed()
                },
            )?
        } else {
            guard.decode_with_sampling_leashed_stoppable(
                first_tok,
                req.max_tokens,
                use_df,
                true,
                sampling,
                penalties_opt,
                &mut rng,
                grammar_st.as_mut(),
                req.think_leash,
                req.thinking_answer_room,
                effective_thinking,
                &|| tx.is_closed(),
                |tid| {
                    if tx.is_closed() {
                        client_cancelled = true;
                        return false;
                    }
                    if !tok_ref.is_eos(tid) {
                        all_ids.push(tid);
                        if let Ok(full) = tok_ref.decode(&all_ids, !preserve_special) {
                            if full.len() > prev_text.len() && full.starts_with(&prev_text) {
                                let delta = full[prev_text.len()..].to_string();
                                prev_text = full;
                                let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                                if tx
                                    .send(Ok(GenChunk {
                                        text: delta,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: all_ids.len(),
                                        tok_per_sec: all_ids.len() as f64 / elapsed,
                                        token_logprobs: None,
                                    }))
                                    .is_err()
                                {
                                    client_cancelled = true;
                                    return false;
                                }
                            }
                        }
                    }
                    !tx.is_closed()
                },
            )?
        };
        if client_cancelled || tx.is_closed() {
            let b = &mut *guard;
            let _ = b.engine.flush_pending_gdn(&mut b.state);
            if !b.quiet_stderr {
                eprintln!(
                    "[pups-serve] client disconnected during decode after {} tokens (prefix={} tok valid)",
                    stats.tokens.len(),
                    b.fed_tokens.len()
                );
            }
            return Ok(());
        }
        let gen_ids = stats.tokens;
        let dec_sec = stats.elapsed_sec;

        if let Some(ref gsam) = guard.global_sam
            && gsam.is_enabled()
        {
            let mut req_tokens = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
            req_tokens.extend_from_slice(&prompt_ids);
            req_tokens.extend_from_slice(&gen_ids);
            gsam.ingest_request(&req_tokens);
        }

        let finish = if gen_ids.last().is_some_and(|&t| tok_ref.is_eos(t)) {
            "stop"
        } else {
            "length"
        };
        let tps = if dec_sec > 0.0 && gen_ids.len() > 1 {
            (gen_ids.len() - 1) as f64 / dec_sec
        } else {
            0.0
        };
        if let Some(ref store) = guard.telemetry {
            let df_summary = if use_df {
                Some((stats.cycles, stats.total_accepted, stats.total_drafted))
            } else {
                None
            };
            store.finish_request(
                prompt_len,
                reused_toks,
                pp_sec * 1000.0,
                gen_ids.len(),
                dec_sec,
                tps,
                guard.fed_tokens.len(),
                finish,
                df_summary,
            );
        }
        if !guard.quiet_stderr {
            eprintln!(
                "[pups-serve] prompt={prompt_len} (cached={reused_toks}, new={} in {:.0}ms) | gen={} ({:.1} tok/s) | finish={finish}",
                prompt_len - reused_toks,
                pp_sec * 1000.0,
                gen_ids.len(),
                tps,
            );
        }
        let _ = tx.send(Ok(GenChunk {
            text: String::new(),
            finish_reason: Some(finish.to_string()),
            prompt_tokens: prompt_len,
            completion_tokens: gen_ids.len(),
            tok_per_sec: tps,
            token_logprobs: None,
        }));
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct RefParity {
    prompt: String,
    prompt_ids: Vec<u32>,
    prefill_top5_idx: Vec<u32>,
    prefill_top5_val: Vec<f32>,
    gen_ids: Vec<u32>,
    text: String,
}

#[allow(clippy::too_many_arguments)]
fn run_parity(
    pupbin: &Path,
    ref_json: &Path,
    engram: EngramMode,
    embed: EmbedMode,
    expert_cache_mib: Option<usize>,
    use_dflash: bool,
    adaptive_draft: bool,
    dflash_p_min: Option<f32>,
    max_seq: usize,
) -> Result<()> {
    let raw = std::fs::read_to_string(ref_json)
        .with_context(|| format!("Failed to read {}", ref_json.display()))?;
    let ref_data: RefParity = serde_json::from_str(&raw)?;

    let mut bundle = RuntimeBundle::load(
        pupbin,
        engram,
        embed,
        expert_cache_mib,
        use_dflash,
        adaptive_draft,
        max_seq,
    )?;
    bundle.dflash_p_min = dflash_p_min;
    let use_spec = use_dflash || bundle.dspine2.is_some();
    let (first_tok, pp_sec) = bundle.prefill(&ref_data.prompt_ids, use_spec)?;

    // Inspect prefill top-5 logits from scratch.logits_f32
    let vocab = bundle.engine.manifest.vocab_size;
    let valid_v = bundle.engine.manifest.valid_vocab;
    let logits = bundle.state.scratch.logits_f32.as_slice::<f32>(vocab);
    let mut pairs: Vec<(u32, f32)> = logits[..valid_v]
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let got_top5: Vec<(u32, f32)> = pairs[..5].to_vec();

    println!("Prompt: {:?} ({} tokens, prefill {:.1} ms)", ref_data.prompt, ref_data.prompt_ids.len(), pp_sec * 1000.0);
    println!("  REF prefill top-5: {:?}", ref_data.prefill_top5_idx.iter().zip(&ref_data.prefill_top5_val).map(|(i, v)| (*i, (v * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
    println!("  GOT prefill top-5: {:?}", got_top5.iter().map(|(i, v)| (*i, (v * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
    let ref_top1_logit = logits[ref_data.prefill_top5_idx[0] as usize];
    println!(
        "  Top-1 logit diff (tok {}): ref={:.4} vs got={:.4} (|diff|={:.4})",
        ref_data.prefill_top5_idx[0],
        ref_data.prefill_top5_val[0],
        ref_top1_logit,
        (ref_data.prefill_top5_val[0] - ref_top1_logit).abs()
    );

    let stats =
        bundle.decode_greedy(first_tok, ref_data.gen_ids.len(), use_spec, false, |_| {})?;
    let got_ids = stats.tokens;
    let dec_sec = stats.elapsed_sec;
    let cycles = stats.cycles;
    let acc = stats.total_accepted;
    let got_text = bundle.tokenizer.decode(&got_ids, false)?;
    let matches = got_ids
        .iter()
        .zip(&ref_data.gen_ids)
        .filter(|(a, b)| a == b)
        .count();

    println!("  REF gen_ids: {:?}", ref_data.gen_ids);
    println!("  GOT gen_ids: {:?}", got_ids);
    println!("  REF text   : {:?}", ref_data.text);
    println!("  GOT text   : {:?}", got_text);
    println!(
        "  Exact token match: {}/{} | decode {:.2} tok/s (cycles={}, acc={}/{})",
        matches,
        ref_data.gen_ids.len(),
        (got_ids.len().saturating_sub(1) as f64) / dec_sec.max(1e-6),
        cycles,
        acc,
        stats.total_drafted,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_inner(
    bundle: &mut RuntimeBundle,
    pp_len: usize,
    tg_len: usize,
    engram: EngramMode,
    expert_cache_mib: Option<usize>,
    use_dflash: bool,
    adaptive_draft: bool,
    max_seq: usize,
    quiet: bool,
) -> Result<()> {
    // Warmup GPU pipelines
    if !quiet {
        eprintln!("[Bench] Warming up Apple Silicon Metal pipelines...");
    }
    if let Some(ref store) = bundle.telemetry {
        store.log_event("BENCH", "Warming up Apple Silicon Metal pipelines...".into(), "info");
    }
    let use_spec = use_dflash || bundle.dspine2.is_some();
    let (w_tok, _) = bundle.prefill(&[785, 6722, 315, 9625, 374], use_spec)?;
    let _ = bundle.decode_greedy(w_tok, 8, use_spec, false, |_| {})?;
    if let Some(ref store) = bundle.telemetry {
        store.reset_session_stats();
    }

    // 1. Prompt processing benchmark (pp_len tokens)
    let base_prompt = "Explain the architecture of modern Mixture-of-Experts transformers, including rotary positional embeddings, linear gated delta recurrence, hyper-connections, sparse attention indexers, and ternary weight quantization on Apple Silicon unified memory. ";
    let mut pp_ids = Vec::with_capacity(pp_len + 64);
    let base_ids = bundle.tokenizer.encode(base_prompt, false)?;
    while pp_ids.len() < pp_len {
        pp_ids.extend_from_slice(&base_ids);
    }
    pp_ids.truncate(pp_len);
    let (_, pp_sec) = bundle.prefill(&pp_ids, use_spec)?;
    let pp_tps = pp_len as f64 / pp_sec;
    if let Some(ref store) = bundle.telemetry {
        store.set_idle();
        store.log_event(
            "PP512",
            format!("pp{pp_len}: {pp_tps:.1} tok/s ({:.0}ms)", pp_sec * 1000.0),
            "ok",
        );
    }

    // 2. 3-Domain decode benchmark (exact same prompts as `coastline bench`: code, math, prose)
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

    if !quiet {
        println!("========================================================================");
        println!(
            "pewter Pack-of-Pups Benchmark — {} (engram={:?}, experts={}, max_seq={})",
            if let Some(ref ds2) = bundle.dspine2 {
                format!("DSpine2(B=7, q{}, kv=tq4)", ds2.quant_bits)
            } else if use_dflash {
                if adaptive_draft {
                    "DFlash2(L=4..8 adaptive, kv=tq4)".to_string()
                } else {
                    "DFlash2(L=8 fixed, kv=tq4)".to_string()
                }
            } else {
                "Standalone (kv=tq4)".to_string()
            },
            engram,
            if let Some(mib) = expert_cache_mib {
                format!("slru({mib}MiB)")
            } else {
                "resident".to_string()
            },
            max_seq,
        );
        println!("  Prompt Processing (pp{pp_len}): {:8.2} tok/s  ({pp_sec:.3}s)", pp_tps);
    }

    let mut tps_sum = 0.0f64;
    let mut ds2_tot_cycles = 0usize;
    let mut ds2_tot_acc = 0usize;
    let mut ds2_tot_drafted = 0usize;
    let mut ds2_tot_dec = 0usize;
    for (label, prompt) in domains {
        let chat = bundle
            .tokenizer
            .apply_chat_template(&[("user".to_string(), prompt.to_string())], true)?;
        let ids = bundle.tokenizer.encode(&chat, false)?;
        let (first_tok, d_pp_sec) = bundle.prefill(&ids, use_spec)?;
        let stats = bundle.decode_greedy(first_tok, tg_len, use_spec, false, |_| {})?;
        let n_dec = stats.tokens.len().saturating_sub(1);
        let tps = n_dec as f64 / stats.elapsed_sec.max(1e-9);
        tps_sum += tps;
        ds2_tot_cycles += stats.cycles;
        ds2_tot_acc += stats.total_accepted;
        ds2_tot_drafted += stats.total_drafted;
        ds2_tot_dec += n_dec;
        if let Some(ref store) = bundle.telemetry {
            let df_summary = if use_spec {
                Some((stats.cycles, stats.total_accepted, stats.total_drafted))
            } else {
                None
            };
            store.finish_request(
                ids.len(),
                0,
                d_pp_sec * 1000.0,
                stats.tokens.len(),
                stats.elapsed_sec,
                tps,
                bundle.fed_tokens.len(),
                label.trim(),
                df_summary,
            );
        }
        if !quiet {
            if use_spec {
                let emit = (n_dec as f64) / (stats.cycles.max(1) as f64);
                let acc_pct =
                    100.0 * (stats.total_accepted as f64) / (stats.total_drafted.max(1) as f64);
                let avg_k = (stats.total_drafted as f64) / (stats.cycles.max(1) as f64);
                println!(
                    "  Decode tg{tg_len} [{label}]       : {:8.2} tok/s  (emit={emit:.2}/cyc, acc={acc_pct:.1}%, k={avg_k:.1})",
                    tps
                );
            } else {
                println!("  Decode tg{tg_len} [{label}]       : {:8.2} tok/s", tps);
            }
        }
    }
    let ds2_bytes = bundle
        .dspine2
        .as_ref()
        .map(|d| d.weights_buf.len() + d.tok_to_core_buf.len())
        .unwrap_or(0)
        + bundle
            .dspine2_scratch
            .as_ref()
            .map(|s| s.resident_bytes())
            .unwrap_or(0);
    let active_gb = (bundle.engine.active_ram_bytes(&bundle.state) + ds2_bytes) as f64 / 1e9;
    let (phys_gb, rss_gb) = macos_memory_gb();
    if let Some(ref store) = bundle.telemetry {
        store.set_idle();
        store.log_event(
            "DONE",
            format!(
                "3-Domain Mean: {:.2} tok/s | pp{pp_len}: {:.1} tok/s | Metal {:.2} GB (press q to exit)",
                tps_sum / 3.0,
                pp_tps,
                active_gb
            ),
            "ok",
        );
    }
    if !quiet {
        println!("  3-Domain Mean (tg{tg_len})     : {:8.2} tok/s", tps_sum / 3.0);
        if bundle.dspine2.is_some() && ds2_tot_cycles > 0 {
            let mal = (ds2_tot_dec as f64) / (ds2_tot_cycles as f64);
            let acc_pct = 100.0 * (ds2_tot_acc as f64) / (ds2_tot_drafted.max(1) as f64);
            println!(
                "  [dspine2] Mean MAL        : {:8.2} tok/cyc  (acc={acc_pct:.1}%, accepted={ds2_tot_acc}/{ds2_tot_drafted})",
                mal
            );
        }
        if let crate::expert_cache::ExpertStore::BoundedSlru(ref c) = bundle.engine.expert_store {
            println!(
                "  SLRU Expert Cache Hit Rate: {:7.1}%  (prefetch_hits={}, {:.1}% of misses)",
                c.hit_rate() * 100.0,
                c.prefetch_hits(),
                c.prefetch_hit_rate() * 100.0,
            );
        }
        println!(
            "  RAM (Metal / Phys / RSS)  : {:.2} / {:.2} / {:.2} GB",
            active_gb, phys_gb, rss_gb
        );
        println!("========================================================================");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench(
    pupbin: &Path,
    pp_len: usize,
    tg_len: usize,
    engram: EngramMode,
    embed: EmbedMode,
    expert_cache_mib: Option<usize>,
    use_dflash: bool,
    adaptive_draft: bool,
    dflash_p_min: Option<f32>,
    max_seq: usize,
    enable_tui: bool,
    tui_interval_ms: u64,
) -> Result<()> {
    let mut bundle = RuntimeBundle::load_with_quiet(
        pupbin,
        engram,
        embed,
        expert_cache_mib,
        use_dflash,
        adaptive_draft,
        max_seq,
        enable_tui,
    )?;
    bundle.dflash_p_min = dflash_p_min;

    if enable_tui {
        let store = TelemetryStore::new(bundle.build_config_info("benchmark", "off"));
        bundle.telemetry = Some(store.clone());
        let bench_store = store.clone();
        let handle = std::thread::spawn(move || {
            if let Err(e) = run_bench_inner(
                &mut bundle,
                pp_len,
                tg_len,
                engram,
                expert_cache_mib,
                use_dflash,
                adaptive_draft,
                max_seq,
                true,
            ) {
                bench_store.log_event("ERR", format!("Bench failed: {e:#}"), "warn");
            }
        });
        let tui_res = tui::run_local_tui(store, None, tui_interval_ms, Some("Benchmark Mode"));
        let _ = handle.join();
        tui_res
    } else {
        run_bench_inner(
            &mut bundle,
            pp_len,
            tg_len,
            engram,
            expert_cache_mib,
            use_dflash,
            adaptive_draft,
            max_seq,
            false,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_command_config(
    explicit_model: Option<PathBuf>,
    preset_args: &presets::PresetArgs,
    locked_action: Option<picker::PickerAction>,
    cli_dflash: bool,
    cli_engram: &str,
    cli_embed: &str,
    cli_expert_cache_mib: Option<usize>,
    cli_layer_cache_mib: Option<usize>,
    cli_kv_mode: Option<String>,
    cli_kv_blk_skip: bool,
    cli_max_seq: Option<usize>,
) -> Result<Option<presets::ResolvedRunConfig>> {
    let mut preset = preset_args.resolve()?;
    let mut model = explicit_model;

    if preset.is_none()
        && let Some(ref m) = model
    {
        let s = m.to_string_lossy();
        if s.eq_ignore_ascii_case("nemochonk-fast") || s.eq_ignore_ascii_case("nemochonk_fast") {
            preset = Some(presets::PresetId::NemoChonkFast);
            model = None;
        } else if s.eq_ignore_ascii_case("nemochonk-low-ram")
            || s.eq_ignore_ascii_case("nemochonk_low_ram")
        {
            preset = Some(presets::PresetId::NemoChonkLowRam);
            model = None;
        }
    }

    if model.is_none()
        && preset.is_none()
        && let Some(act) = locked_action
        && picker::is_interactive_tty()
    {
        let Some(sel) = picker::run_model_picker(Some(act))? else {
            return Ok(None);
        };
        preset = Some(sel.preset);
        model = Some(sel.model_path);
    }

    let default_path = default_pupbin_path();
    let resolved = presets::apply_preset_overrides(
        model,
        preset,
        &default_path,
        cli_dflash,
        cli_engram,
        cli_embed,
        cli_expert_cache_mib,
        cli_layer_cache_mib,
        cli_kv_mode,
        cli_kv_blk_skip,
        cli_max_seq,
        DEFAULT_MAX_SEQ,
    );
    if let Some(pid) = resolved.preset {
        let spec = pid.spec();
        eprintln!(
            "[pewter] Preset `{}`: {} — {} ({})",
            spec.slug, spec.title, spec.mode_tag, spec.ram_summary
        );
    }
    Ok(Some(resolved))
}

fn command_from_picker(sel: picker::PickerSelection) -> Command {
    let preset_args = presets::PresetArgs {
        preset: Some(sel.preset),
        ..Default::default()
    };
    let model = Some(sel.model_path);
    match sel.action {
        picker::PickerAction::Chat => Command::Chat {
            pupbin: model,
            presets: preset_args,
            max_tokens: 512,
            engram: "ssd".to_string(),
            embed: "ssd".to_string(),
            expert_cache_mib: None,
            dflash: false,
            dspine2: None,
            no_adaptive_draft: false,
            dflash_p_min: None,
            max_seq: None,
            thinking: false,
            think_leash: false,
            thinking_answer_room: 0,
            temperature: 0.0,
            top_p: 0.95,
            kv_mode: None,
            kv_blk_skip: false,
            prefill_chunk: None,
            dflash_gguf: None,
            layer_cache_mib: None,
            dflash_k: None,
            context_copy_only: false,
            encrypt_cache: false,
            kv_gpu_tokens: None,
            kv_quant: None,
            bulk_copy: false,
            block_sparse: false,
            prefill: None,
            neural_selector: None,
            draft_vocab: None,
        },
        picker::PickerAction::ServeTui | picker::PickerAction::ServeHeadless => Command::Serve {
            pupbin: model,
            presets: preset_args,
            addr: "127.0.0.1:8080".to_string(),
            engram: "ssd".to_string(),
            embed: "ssd".to_string(),
            expert_cache_mib: None,
            dflash: false,
            dspine2: None,
            no_adaptive_draft: false,
            dflash_p_min: None,
            max_seq: None,
            tui: sel.action == picker::PickerAction::ServeTui,
            tui_interval_ms: 250,
            stuck_detector: "enforce".to_string(),
            stuck_repeat: 3,
            stuck_alt: 6,
            stuck_error: 2,
            stuck_whitelist: String::new(),
            prefix_cache_slots: DEFAULT_PREFIX_CACHE_SLOTS,
            session_cache_dir: default_session_cache_dir(),
            session_dir: None,
            session_disk_mib: DEFAULT_SESSION_DISK_MIB,
            result_cache: false,
            result_cache_max_entries: crate::server::DEFAULT_RESULT_CACHE_MAX_ENTRIES,
            result_cache_max_mib: 32,
            think_leash: false,
            thinking_answer_room: 0,
            kv_mode: None,
            kv_blk_skip: false,
            prefill_chunk: None,
            dflash_gguf: None,
            layer_cache_mib: None,
            dflash_k: None,
            context_copy_only: false,
            encrypt_cache: false,
            kv_gpu_tokens: None,
            kv_quant: None,
            bulk_copy: false,
            block_sparse: false,
            prefill: None,
            neural_selector: None,
            draft_vocab: None,
        },
        picker::PickerAction::LaunchClaude
        | picker::PickerAction::LaunchPi
        | picker::PickerAction::LaunchOpencode => Command::Launch {
            harness: match sel.action {
                picker::PickerAction::LaunchClaude => LaunchHarness::Claude,
                picker::PickerAction::LaunchPi => LaunchHarness::Pi,
                _ => LaunchHarness::Opencode,
            },
            pupbin: model,
            presets: preset_args,
            addr: "127.0.0.1:0".to_string(),
            args: false,
            engram: "ssd".to_string(),
            embed: "ssd".to_string(),
            expert_cache_mib: None,
            no_dflash: false,
            no_adaptive_draft: false,
            dflash_p_min: None,
            max_seq: None,
            kv_mode: None,
            kv_blk_skip: false,
            prefill_chunk: None,
            dflash_gguf: None,
            layer_cache_mib: None,
            dflash_k: None,
            context_copy_only: false,
            extra_args: Vec::new(),
        },
        picker::PickerAction::BenchTui => Command::Bench {
            pupbin: model,
            presets: preset_args,
            pp_len: 512,
            tg_len: 128,
            engram: "ssd".to_string(),
            embed: "ssd".to_string(),
            expert_cache_mib: None,
            dflash: false,
            dspine2: None,
            no_adaptive_draft: false,
            dflash_p_min: None,
            max_seq: None,
            tui: true,
            tui_interval_ms: 250,
            kv_mode: None,
            kv_blk_skip: false,
            prefill_chunk: None,
            dflash_gguf: None,
            layer_cache_mib: None,
            dflash_k: None,
            context_copy_only: false,
            encrypt_cache: false,
            kv_gpu_tokens: None,
            kv_quant: None,
            bulk_copy: false,
            block_sparse: false,
            prefill: None,
            neural_selector: None,
            draft_vocab: None,
        },
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cmd = match cli.cmd {
        Some(c) => c,
        None => {
            if picker::is_interactive_tty() {
                match picker::run_model_picker(None)? {
                    Some(sel) => command_from_picker(sel),
                    None => return Ok(()),
                }
            } else {
                presets::print_presets_table();
                return Ok(());
            }
        }
    };
    dispatch_command(cmd)
}

fn dispatch_command(cmd: Command) -> Result<()> {
    let _ = sysmon::elevate_inference_qos();
    match cmd {
        Command::Pack {
            hf_dir,
            out,
            dflash_dir,
            dense_bits,
            lm_head_bits,
            embed_bits,
            dflash_bits,
            no_hadamard_q4,
            inline_embed,
            max_layers,
        } => {
            let resolved_hf = hf_dir
                .or_else(|| discover_hf_snapshot("models--LoyalAI--Pack-of-Pups"))
                .ok_or_else(|| {
                    anyhow!(
                        "Could not locate LoyalAI/Pack-of-Pups in ~/.cache/huggingface/hub; pass --hf-dir <PATH>"
                    )
                })?;
            let resolved_df = dflash_dir
                .or_else(|| discover_hf_snapshot("models--RadixArk--Qwen4-35B-A3B-Dflash2"));
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let default_lm_embed = if dense_bits == 8 { 8 } else { 6 };
            let opts = PackOptions {
                dense_bits,
                lm_head_bits: lm_head_bits.unwrap_or(default_lm_embed),
                embed_bits: embed_bits.unwrap_or(default_lm_embed),
                dflash_bits,
                hadamard_q4: dense_bits == 4 && !no_hadamard_q4,
                separate_embed: !inline_embed,
                max_layers,
            };
            pack::pack_pupbin_with_options(&resolved_hf, &out, resolved_df.as_deref(), opts)?;
        }
        Command::Info { pupbin } => {
            let t0 = Instant::now();
            let ctx = metal::MetalContext::new()?;
            let file = format::PupBinFile::open(&pupbin)?;
            let shared = file.shared_metal_buf(&ctx.device)?;
            let mut exp_bytes = 0usize;
            for l in 0..file.manifest.num_layers {
                exp_bytes += file.layer_experts_metal_buf(&ctx.device, l)?.len();
            }
            let df = file.dflash_metal_buf(&ctx.device)?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Loaded {} in {:.2} ms | device={} | v{} quant=d{}/lm{}/emb{}/df{}{} | layers={} | shared={:.2} GB | embed={:.2} GB | experts={:.2} GB | dflash={:.2} GB | tensors={}",
                pupbin.display(),
                dt,
                ctx.device_name(),
                file.manifest.version,
                file.manifest.dense_bits,
                file.manifest.lm_head_bits,
                file.manifest.embed_bits,
                file.manifest.dflash_bits,
                if file.manifest.dense_bits == 4 && file.manifest.hadamard_q4 {
                    "+H128"
                } else {
                    ""
                },
                file.manifest.num_layers,
                shared.len() as f64 / 1e9,
                file.manifest.embed_size as f64 / 1e9,
                exp_bytes as f64 / 1e9,
                df.as_ref().map(|b| b.len()).unwrap_or(0) as f64 / 1e9,
                file.manifest.tensors.len(),
            );
        }
        Command::Parity {
            pupbin,
            ref_json,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            dspine2,
            no_adaptive_draft,
            dflash_p_min,
            max_seq,
        } => {
            apply_dspine2_flag(dspine2);
            run_parity(
                &pupbin,
                &ref_json,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                dflash_p_min,
                max_seq,
            )?;
        }
        Command::Generate {
            pupbin,
            presets,
            prompt,
            max_tokens,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            dspine2,
            no_adaptive_draft,
            dflash_p_min,
            max_seq,
            thinking,
            think_leash,
            thinking_answer_room,
            raw,
            temperature,
            top_p,
            kv_mode,
            kv_blk_skip,
            prefill_chunk,
            dflash_gguf,
            layer_cache_mib,
            dflash_k,
            context_copy_only,
            encrypt_cache,
            kv_gpu_tokens,
            kv_quant,
            bulk_copy,
            block_sparse,
            prefill,
            neural_selector,
            draft_vocab,
        } => {
            apply_runtime_feature_flags(
                kv_quant.as_deref(),
                bulk_copy,
                block_sparse,
                prefill.as_deref(),
                neural_selector.as_deref(),
                draft_vocab.as_deref(),
            )?;
            apply_dspine2_flag(dspine2);
            if encrypt_cache {
                // SAFETY: set before spawning worker threads.
                unsafe {
                    std::env::set_var("PEWTER_ENCRYPT_CACHE", "1");
                }
            }
            if let Some(toks) = kv_gpu_tokens {
                // SAFETY: set before spawning worker threads for RuntimeBundle::load_with_quiet.
                unsafe {
                    std::env::set_var("PEWTER_KV_GPU_TOKENS", toks.to_string());
                }
            }
            let Some(rcfg) = resolve_command_config(
                pupbin,
                &presets,
                None,
                dflash,
                &engram,
                &embed,
                expert_cache_mib,
                layer_cache_mib,
                kv_mode,
                kv_blk_skip,
                max_seq,
            )?
            else {
                return Ok(());
            };
            let pupbin = rcfg.model_path;
            let dflash = rcfg.dflash;
            let context_copy_only = context_copy_only || rcfg.context_copy_only;
            let engram = rcfg.engram;
            let embed = rcfg.embed;
            let expert_cache_mib = rcfg.expert_cache_mib;
            let layer_cache_mib = rcfg.layer_cache_mib;
            let kv_mode = rcfg.kv_mode;
            let kv_blk_skip = rcfg.kv_blk_skip;
            let max_seq = rcfg.max_seq;
            if let Some(nc_path) = resolve_nemochonk_model_path(&pupbin)? {
                let opts = build_nemochonk_options(
                    max_seq,
                    prefill_chunk,
                    expert_cache_mib,
                    context_copy_only,
                    false,
                );
                nemochonk::run_generate(
                    &nc_path,
                    opts,
                    &prompt,
                    max_tokens,
                    thinking,
                    raw,
                    temperature,
                    top_p,
                )?;
                return Ok(());
            }
            if let Some(i_path) = resolve_inkling_model_path(&pupbin) {
                let cfg = build_inkling_config(i_path, max_seq, context_copy_only, false);
                inkling::run_generate(cfg, &prompt, max_tokens, thinking, raw, temperature, top_p)?;
                return Ok(());
            }
            if let Some(g_path) = resolve_glimmer_model_path(&pupbin) {
                let cfg = build_glimmer_config(
                    g_path,
                    dflash_gguf,
                    max_seq,
                    dflash,
                    context_copy_only,
                    dflash_k,
                    dflash_p_min,
                    layer_cache_mib,
                    prefill_chunk,
                    false,
                );
                glimmer::run_generate(cfg, &prompt, max_tokens, thinking, raw, temperature, top_p)?;
                return Ok(());
            }
            if let Some(n_path) = resolve_neutrino_model_path(&pupbin) {
                let cfg = build_neutrino_config(
                    n_path,
                    max_seq,
                    dflash || !no_adaptive_draft,
                    kv_mode.as_deref(),
                    kv_blk_skip,
                    prefill_chunk,
                    false,
                );
                neutrino::run_generate(cfg, &prompt, max_tokens, thinking, raw, temperature, top_p)?;
                return Ok(());
            }
            let mut bundle = RuntimeBundle::load(
                &pupbin,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
            bundle.dflash_p_min = dflash_p_min;
            if thinking_answer_room > 0 {
                bundle.thinking_answer_room = thinking_answer_room;
            }
            let text_in = if raw {
                prompt
            } else {
                bundle
                    .tokenizer
                    .apply_chat_template(&[("user".to_string(), prompt)], thinking)?
            };
            let ids = bundle.tokenizer.encode(&text_in, false)?;
            let sampling = SamplingParams { temperature, top_p };
            let mut rng = Rng64::from_entropy();
            let use_df = (dflash || bundle.dspine2.is_some()) && max_tokens > 1;
            let (first_tok, pp_sec, _) =
                bundle.prefill_impl(&ids, use_df, false, None, sampling, &mut rng, None)?;
            let mut printed = String::new();
            let mut acc_ids = Vec::new();
            let tok = bundle.tokenizer.clone();
            let effective_leash =
                think_leash || crate::think_leash::ThinkLeashConfig::from_env().enabled;
            let stats = bundle.decode_with_sampling_leashed(
                first_tok,
                max_tokens,
                use_df,
                true,
                sampling,
                &mut rng,
                None,
                effective_leash,
                thinking && !raw,
                |tid| {
                    if !tok.is_eos(tid) {
                        acc_ids.push(tid);
                        if let Ok(full) = tok.decode(&acc_ids, true) {
                            if full.len() > printed.len() && full.starts_with(&printed) {
                                print!("{}", &full[printed.len()..]);
                                let _ = io::stdout().flush();
                                printed = full;
                            }
                        }
                    }
                },
            )?;
            println!();
            let n_dec = stats.tokens.len().saturating_sub(1);
            eprintln!(
                "[pewter] pp={} ({:.1} tok/s) | tg={} ({:.2} tok/s)",
                ids.len(),
                ids.len() as f64 / pp_sec.max(1e-6),
                stats.tokens.len(),
                n_dec as f64 / stats.elapsed_sec.max(1e-6),
            );
            if bundle.dspine2.is_some() && stats.cycles > 0 {
                let mal = (n_dec as f64) / (stats.cycles as f64);
                let acc_pct =
                    100.0 * (stats.total_accepted as f64) / (stats.total_drafted.max(1) as f64);
                eprintln!(
                    "[dspine2] MAL={mal:.2} tok/cyc | acc={acc_pct:.1}% ({}/{}) | cycles={}",
                    stats.total_accepted, stats.total_drafted, stats.cycles
                );
            }
        }
        Command::Chat {
            pupbin,
            presets,
            max_tokens,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            dspine2,
            no_adaptive_draft,
            dflash_p_min,
            max_seq,
            thinking,
            think_leash,
            thinking_answer_room,
            temperature,
            top_p,
            kv_mode,
            kv_blk_skip,
            prefill_chunk,
            dflash_gguf,
            layer_cache_mib,
            dflash_k,
            context_copy_only,
            encrypt_cache,
            kv_gpu_tokens,
            kv_quant,
            bulk_copy,
            block_sparse,
            prefill,
            neural_selector,
            draft_vocab,
        } => {
            apply_runtime_feature_flags(
                kv_quant.as_deref(),
                bulk_copy,
                block_sparse,
                prefill.as_deref(),
                neural_selector.as_deref(),
                draft_vocab.as_deref(),
            )?;
            apply_dspine2_flag(dspine2);
            if encrypt_cache {
                // SAFETY: set before spawning worker threads.
                unsafe {
                    std::env::set_var("PEWTER_ENCRYPT_CACHE", "1");
                }
            }
            if let Some(toks) = kv_gpu_tokens {
                // SAFETY: set before spawning worker threads for RuntimeBundle::load_with_quiet.
                unsafe {
                    std::env::set_var("PEWTER_KV_GPU_TOKENS", toks.to_string());
                }
            }
            let Some(rcfg) = resolve_command_config(
                pupbin,
                &presets,
                Some(picker::PickerAction::Chat),
                dflash,
                &engram,
                &embed,
                expert_cache_mib,
                layer_cache_mib,
                kv_mode,
                kv_blk_skip,
                max_seq,
            )?
            else {
                return Ok(());
            };
            let pupbin = rcfg.model_path;
            let dflash = rcfg.dflash;
            let context_copy_only = context_copy_only || rcfg.context_copy_only;
            let engram = rcfg.engram;
            let embed = rcfg.embed;
            let expert_cache_mib = rcfg.expert_cache_mib;
            let layer_cache_mib = rcfg.layer_cache_mib;
            let kv_mode = rcfg.kv_mode;
            let kv_blk_skip = rcfg.kv_blk_skip;
            let max_seq = rcfg.max_seq;
            if let Some(nc_path) = resolve_nemochonk_model_path(&pupbin)? {
                let opts = build_nemochonk_options(
                    max_seq,
                    prefill_chunk,
                    expert_cache_mib,
                    context_copy_only,
                    false,
                );
                nemochonk::run_chat(&nc_path, opts, max_tokens, thinking, temperature, top_p)?;
                return Ok(());
            }
            if let Some(i_path) = resolve_inkling_model_path(&pupbin) {
                let cfg = build_inkling_config(i_path, max_seq, context_copy_only, false);
                inkling::run_chat(cfg, max_tokens, thinking, temperature, top_p)?;
                return Ok(());
            }
            if let Some(g_path) = resolve_glimmer_model_path(&pupbin) {
                let cfg = build_glimmer_config(
                    g_path,
                    dflash_gguf,
                    max_seq,
                    dflash,
                    context_copy_only,
                    dflash_k,
                    dflash_p_min,
                    layer_cache_mib,
                    prefill_chunk,
                    false,
                );
                glimmer::run_chat(cfg, max_tokens, thinking, temperature, top_p)?;
                return Ok(());
            }
            if let Some(n_path) = resolve_neutrino_model_path(&pupbin) {
                let cfg = build_neutrino_config(
                    n_path,
                    max_seq,
                    dflash || !no_adaptive_draft,
                    kv_mode.as_deref(),
                    kv_blk_skip,
                    prefill_chunk,
                    false,
                );
                neutrino::run_chat(cfg, max_tokens, thinking, temperature, top_p)?;
                return Ok(());
            }
            let mut bundle = RuntimeBundle::load(
                &pupbin,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
            bundle.dflash_p_min = dflash_p_min;
            if thinking_answer_room > 0 {
                bundle.thinking_answer_room = thinking_answer_room;
            }
            let sampling = SamplingParams { temperature, top_p };
            let mut rng = Rng64::from_entropy();
            let mut history: Vec<(String, String)> = Vec::new();
            let stdin = io::stdin();
            loop {
                print!("\nYou> ");
                io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let line = line.trim().to_string();
                if line.is_empty() {
                    continue;
                }
                if line == "/quit" || line == "/exit" {
                    break;
                }
                if line == "/clear" {
                    history.clear();
                    bundle.reset();
                    println!("[cleared]");
                    continue;
                }
                history.push(("user".to_string(), line));
                let prompt = bundle.tokenizer.apply_chat_template(&history, thinking)?;
                let ids = bundle.tokenizer.encode(&prompt, false)?;
                let use_df = (dflash || bundle.dspine2.is_some()) && max_tokens > 1;
                let (first_tok, _, _) = bundle.prefill_cached_with_sampling(
                    &ids,
                    use_df,
                    None,
                    sampling,
                    &mut rng,
                    None,
                )?;
                print!("Pup> ");
                io::stdout().flush()?;
                let mut printed = String::new();
                let mut acc_ids = Vec::new();
                let tok = bundle.tokenizer.clone();
                let effective_leash =
                    think_leash || crate::think_leash::ThinkLeashConfig::from_env().enabled;
                let stats = bundle.decode_with_sampling_leashed(
                    first_tok,
                    max_tokens,
                    use_df,
                    true,
                    sampling,
                    &mut rng,
                    None,
                    effective_leash,
                    thinking,
                    |tid| {
                        if !tok.is_eos(tid) {
                            acc_ids.push(tid);
                            if let Ok(full) = tok.decode(&acc_ids, true) {
                                if full.len() > printed.len() && full.starts_with(&printed) {
                                    print!("{}", &full[printed.len()..]);
                                    let _ = io::stdout().flush();
                                    printed = full;
                                }
                            }
                        }
                    },
                )?;
                println!(
                    "\n  [{:.1} tok/s, {} tokens]",
                    stats.tokens.len().saturating_sub(1) as f64 / stats.elapsed_sec.max(1e-6),
                    stats.tokens.len()
                );
                history.push(("assistant".to_string(), printed));
            }
        }
        Command::Bench {
            pupbin,
            presets,
            pp_len,
            tg_len,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            dspine2,
            no_adaptive_draft,
            dflash_p_min,
            max_seq,
            tui,
            tui_interval_ms,
            kv_mode,
            kv_blk_skip,
            prefill_chunk,
            dflash_gguf,
            layer_cache_mib,
            dflash_k,
            context_copy_only,
            encrypt_cache,
            kv_gpu_tokens,
            kv_quant,
            bulk_copy,
            block_sparse,
            prefill,
            neural_selector,
            draft_vocab,
        } => {
            apply_runtime_feature_flags(
                kv_quant.as_deref(),
                bulk_copy,
                block_sparse,
                prefill.as_deref(),
                neural_selector.as_deref(),
                draft_vocab.as_deref(),
            )?;
            apply_dspine2_flag(dspine2);
            if encrypt_cache {
                // SAFETY: set before spawning worker threads.
                unsafe {
                    std::env::set_var("PEWTER_ENCRYPT_CACHE", "1");
                }
            }
            if let Some(toks) = kv_gpu_tokens {
                // SAFETY: set before spawning worker threads for RuntimeBundle::load_with_quiet.
                unsafe {
                    std::env::set_var("PEWTER_KV_GPU_TOKENS", toks.to_string());
                }
            }
            let Some(rcfg) = resolve_command_config(
                pupbin,
                &presets,
                Some(picker::PickerAction::BenchTui),
                dflash,
                &engram,
                &embed,
                expert_cache_mib,
                layer_cache_mib,
                kv_mode,
                kv_blk_skip,
                max_seq,
            )?
            else {
                return Ok(());
            };
            let pupbin = rcfg.model_path;
            let dflash = rcfg.dflash;
            let context_copy_only = context_copy_only || rcfg.context_copy_only;
            let engram = rcfg.engram;
            let embed = rcfg.embed;
            let expert_cache_mib = rcfg.expert_cache_mib;
            let layer_cache_mib = rcfg.layer_cache_mib;
            let kv_mode = rcfg.kv_mode;
            let kv_blk_skip = rcfg.kv_blk_skip;
            let max_seq = rcfg.max_seq;
            if let Some(nc_path) = resolve_nemochonk_model_path(&pupbin)? {
                let opts = build_nemochonk_options(
                    max_seq,
                    prefill_chunk,
                    expert_cache_mib,
                    context_copy_only,
                    false,
                );
                nemochonk::run_bench(&nc_path, opts, pp_len, tg_len)?;
                return Ok(());
            }
            if let Some(i_path) = resolve_inkling_model_path(&pupbin) {
                let cfg = build_inkling_config(i_path, max_seq, context_copy_only, false);
                inkling::run_bench(cfg, pp_len, tg_len)?;
                return Ok(());
            }
            if let Some(g_path) = resolve_glimmer_model_path(&pupbin) {
                let cfg = build_glimmer_config(
                    g_path,
                    dflash_gguf,
                    max_seq,
                    dflash,
                    context_copy_only,
                    dflash_k,
                    dflash_p_min,
                    layer_cache_mib,
                    prefill_chunk,
                    false,
                );
                glimmer::run_bench(cfg, pp_len, tg_len)?;
                return Ok(());
            }
            if let Some(n_path) = resolve_neutrino_model_path(&pupbin) {
                let cfg = build_neutrino_config(
                    n_path,
                    max_seq,
                    dflash || !no_adaptive_draft,
                    kv_mode.as_deref(),
                    kv_blk_skip,
                    prefill_chunk,
                    false,
                );
                neutrino::run_bench(cfg, pp_len, tg_len)?;
                return Ok(());
            }
            run_bench(
                &pupbin,
                pp_len,
                tg_len,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                dflash_p_min,
                max_seq,
                tui,
                tui_interval_ms,
            )?;
        }
        Command::Profile {
            pupbin,
            max_seq,
            dflash_gguf,
            layer_cache_mib,
        } => {
            if let Some(g_path) = resolve_glimmer_model_path(&pupbin) {
                let cfg = build_glimmer_config(
                    g_path,
                    dflash_gguf,
                    max_seq,
                    true,
                    false,
                    None,
                    None,
                    layer_cache_mib,
                    None,
                    false,
                );
                glimmer::run_profile(cfg)?;
                return Ok(());
            }
            let mut bundle = RuntimeBundle::load(
                &pupbin,
                EngramMode::SsdStream,
                EmbedMode::SsdStream,
                None,
                true,
                true,
                max_seq,
            )?;
            let _ = bundle.prefill(&[760, 6511, 314, 9338, 369], true)?;
            for &t in &[1usize, 8, 512] {
                bundle.engine.profile_breakdown(&mut bundle.state, t)?;
            }
            // Also profile DFlash2 propose_block, append_context, rollback, and check 6 cycles on LRU prompt!
            let prompt = "Write a clean, well-documented Python implementation of an LRU cache using a doubly-linked list and hash map, with O(1) get and put methods.";
            let chat = bundle
                .tokenizer
                .apply_chat_template(&[("user".to_string(), prompt.to_string())], false)?;
            let ids = bundle.tokenizer.encode(&chat, false)?;
            println!("LRU prompt len={} chat_tail={:?}", ids.len(), &chat[chat.len().saturating_sub(50)..]);
            let (first_tok, _) = bundle.prefill(&ids, true)?;
            let mut cur = first_tok;
            for cyc in 0..6 {
                let tp0 = Instant::now();
                let drafts = {
                    let dr = bundle.drafter.as_ref().unwrap();
                    let ring = bundle.df_ring.as_mut().unwrap();
                    let sl = bundle.df_shortlist.as_mut().unwrap();
                    dr.propose_block(
                        &bundle.engine.ctx,
                        &bundle.engine.shared_buf,
                        &bundle.engine.embed,
                        bundle.lm_head_bits,
                        bundle.lm_q_or_ql_off,
                        bundle.lm_qh_off,
                        bundle.lm_s_off,
                        ring,
                        sl,
                        cur,
                    )?
                };
                let prop_ms = tp0.elapsed().as_secs_f64() * 1000.0;
                let mut vtoks = [0u32; 8];
                vtoks[0] = cur;
                vtoks[1..8].copy_from_slice(&drafts);
                let tv0 = Instant::now();
                let taps_buf = bundle.state.scratch.taps_buf.clone();
                let out = bundle.engine.forward_step(
                    &mut bundle.state,
                    &vtoks,
                    LogitsMode::AllTokens,
                    Some((&taps_buf, 0)),
                    true,
                )?;
                let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                let (n_acc, nxt) = verify_greedy(&drafts, &out.argmax_ids);
                let keep = n_acc + 1;
                let tr0 = Instant::now();
                bundle.engine.rollback(&mut bundle.state, 8, keep)?;
                let rb_ms = tr0.elapsed().as_secs_f64() * 1000.0;
                let ta0 = Instant::now();
                {
                    let dr = bundle.drafter.as_ref().unwrap();
                    let ring = bundle.df_ring.as_mut().unwrap();
                    dr.append_context_hidden(&bundle.engine.ctx, ring, &taps_buf, keep)?;
                }
                let app_ms = ta0.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "  cyc {cyc}: acc={n_acc}/7 | prop={prop_ms:.2}ms ver={ver_ms:.2}ms rb={rb_ms:.2}ms app={app_ms:.2}ms | drafts={:?} | target={:?}",
                    drafts, &out.argmax_ids[..7]
                );
                cur = nxt;
            }
        }
        Command::Serve {
            pupbin,
            presets,
            addr,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            dspine2,
            no_adaptive_draft,
            dflash_p_min,
            max_seq,
            tui,
            tui_interval_ms,
            stuck_detector,
            stuck_repeat,
            stuck_alt,
            stuck_error,
            stuck_whitelist,
            prefix_cache_slots,
            session_cache_dir,
            session_dir,
            session_disk_mib,
            result_cache,
            result_cache_max_entries,
            result_cache_max_mib,
            think_leash,
            thinking_answer_room,
            kv_mode,
            kv_blk_skip,
            prefill_chunk,
            dflash_gguf,
            layer_cache_mib,
            dflash_k,
            context_copy_only,
            encrypt_cache,
            kv_gpu_tokens,
            kv_quant,
            bulk_copy,
            block_sparse,
            prefill,
            neural_selector,
            draft_vocab,
        } => {
            apply_runtime_feature_flags(
                kv_quant.as_deref(),
                bulk_copy,
                block_sparse,
                prefill.as_deref(),
                neural_selector.as_deref(),
                draft_vocab.as_deref(),
            )?;
            apply_dspine2_flag(dspine2);
            if encrypt_cache {
                // SAFETY: set before spawning worker threads.
                unsafe {
                    std::env::set_var("PEWTER_ENCRYPT_CACHE", "1");
                }
            }
            if let Some(toks) = kv_gpu_tokens {
                // SAFETY: set before spawning worker threads for RuntimeBundle::load_with_quiet.
                unsafe {
                    std::env::set_var("PEWTER_KV_GPU_TOKENS", toks.to_string());
                }
            }
            let locked_act = if tui {
                picker::PickerAction::ServeTui
            } else {
                picker::PickerAction::ServeHeadless
            };
            let Some(rcfg) = resolve_command_config(
                pupbin,
                &presets,
                Some(locked_act),
                dflash,
                &engram,
                &embed,
                expert_cache_mib,
                layer_cache_mib,
                kv_mode,
                kv_blk_skip,
                max_seq,
            )?
            else {
                return Ok(());
            };
            let pupbin = rcfg.model_path;
            let dflash = rcfg.dflash;
            let context_copy_only = context_copy_only || rcfg.context_copy_only;
            let engram = rcfg.engram;
            let embed = rcfg.embed;
            let expert_cache_mib = rcfg.expert_cache_mib;
            let layer_cache_mib = rcfg.layer_cache_mib;
            let kv_mode = rcfg.kv_mode;
            let kv_blk_skip = rcfg.kv_blk_skip;
            let max_seq = rcfg.max_seq;
            let stuck_cfg = StuckDetectorConfig {
                mode: StuckDetectorMode::parse(&stuck_detector)?,
                repeat_limit: stuck_repeat,
                alt_window: stuck_alt,
                error_limit: stuck_error,
                whitelist: stuck_whitelist
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect(),
            };
            let mut result_cache_cfg = crate::server::ResultCacheConfig::from_env();
            if result_cache {
                result_cache_cfg.enabled = true;
            }
            result_cache_cfg.max_entries = result_cache_max_entries;
            result_cache_cfg.max_bytes = result_cache_max_mib.saturating_mul(1024 * 1024);
            let think_leash_default =
                think_leash || crate::think_leash::ThinkLeashConfig::from_env().enabled;

            let (backend, store): (Arc<dyn InferenceBackend>, TelemetryStore) =
                if let Some(nc_path) = resolve_nemochonk_model_path(&pupbin)? {
                    let opts = build_nemochonk_options(
                        max_seq,
                        prefill_chunk,
                        expert_cache_mib,
                        context_copy_only,
                        tui,
                    );
                    let nb = nemochonk::NemoChonkBundle::load(&nc_path, opts)?;
                    let store = TelemetryStore::new(
                        nb.build_config_info(&addr, stuck_cfg.mode.as_str()),
                    );
                    let nb = nb.with_telemetry(store.clone());
                    (Arc::new(nb), store)
                } else if let Some(i_path) = resolve_inkling_model_path(&pupbin) {
                    let cfg = build_inkling_config(i_path, max_seq, context_copy_only, tui);
                    let ib = inkling::InklingBundle::load(cfg)?;
                    let store = TelemetryStore::new(
                        ib.build_config_info(&addr, stuck_cfg.mode.as_str()),
                    );
                    let ib = ib.with_telemetry(store.clone());
                    (Arc::new(ib), store)
                } else if let Some(g_path) = resolve_glimmer_model_path(&pupbin) {
                    let cfg = build_glimmer_config(
                        g_path,
                        dflash_gguf,
                        max_seq,
                        dflash,
                        context_copy_only,
                        dflash_k,
                        dflash_p_min,
                        layer_cache_mib,
                        prefill_chunk,
                        tui,
                    );
                    let gb = glimmer::GlimmerBundle::load(cfg)?;
                    let store = TelemetryStore::new(
                        gb.build_config_info(&addr, stuck_cfg.mode.as_str()),
                    );
                    let gb = gb.with_telemetry(store.clone());
                    (Arc::new(gb), store)
                } else if let Some(n_path) = resolve_neutrino_model_path(&pupbin) {
                    let cfg = build_neutrino_config(
                        n_path,
                        max_seq,
                        dflash || !no_adaptive_draft,
                        kv_mode.as_deref(),
                        kv_blk_skip,
                        prefill_chunk,
                        tui,
                    );
                    let nb = neutrino::NeutrinoBundle::load(cfg)?;
                    let store = TelemetryStore::new(
                        nb.build_config_info(&addr, stuck_cfg.mode.as_str()),
                    );
                    let nb = nb.with_telemetry(Arc::new(store.clone()));
                    (Arc::new(nb), store)
                } else {
                    let mut bundle = RuntimeBundle::load_with_quiet(
                        &pupbin,
                        parse_engram_mode(&engram)?,
                        EmbedMode::resolve(&embed)?,
                        expert_cache_mib,
                        dflash,
                        !no_adaptive_draft,
                        max_seq,
                        tui,
                    )?;
                    bundle.dflash_p_min = dflash_p_min;
                    if thinking_answer_room > 0 {
                        bundle.thinking_answer_room = thinking_answer_room;
                    }
                    let disk_dir = if session_disk_mib > 0 {
                        Some(session_cache_dir)
                    } else {
                        None
                    };
                    let use_enc = encrypt_cache || checkpoint::encrypt_cache_from_env();
                    bundle.checkpoint_bank = PrefixCheckpointBank::with_encryption(
                        prefix_cache_slots,
                        disk_dir,
                        session_disk_mib,
                        use_enc,
                    );
                    let store = TelemetryStore::new(
                        bundle.build_config_info(&addr, stuck_cfg.mode.as_str()),
                    );
                    bundle.telemetry = Some(store.clone());
                    bundle.sync_checkpoint_telemetry();

                    let model_fingerprint = checkpoint::compute_model_fingerprint_from_path(
                        &pupbin,
                        "qwen4_moe",
                        &bundle.build_config_info(&addr, stuck_cfg.mode.as_str()).quant_label,
                        max_seq,
                    );
                    let prefill_res = int8_prefill::resolve_prefill_precision_for_context(
                        int8_prefill::PrefillPrecision::from_env(),
                        &bundle.engine.ctx,
                    );
                    if !tui && int8_prefill::PrefillPrecision::from_env() != int8_prefill::PrefillPrecision::Bf16 {
                        eprintln!("[prefill] {}", prefill_res.reason);
                    }
                    let tokenizer = bundle.tokenizer.clone();
                    let backend = Arc::new(PupsServerBackend {
                        model_id: "LoyalAI/Pack-of-Pups".to_string(),
                        model_fingerprint,
                        tokenizer,
                        prefill_precision: prefill_res.effective.as_str().to_string(),
                        bundle: Mutex::new(bundle),
                    });
                    (backend, store)
                };

            let server_cfg = server::ServerConfig {
                stuck_cfg,
                result_cache_cfg,
                global_sam_cfg: GlobalSamConfig::from_env(),
                think_leash_default,
                quiet_stderr: tui,
                session_dir,
            };

            if tui {
                let (tx_stop, rx_stop) = tokio::sync::oneshot::channel::<()>();
                let srv_store = store.clone();
                let srv_addr = addr.clone();
                let srv_handle = std::thread::spawn(move || {
                    let Ok(rt) = tokio::runtime::Runtime::new() else {
                        return;
                    };
                    if let Err(e) = rt.block_on(server::serve_openai_with_server_config(
                        &srv_addr,
                        backend,
                        server_cfg,
                        Some(srv_store.clone()),
                        Some(rx_stop),
                    )) {
                        srv_store.log_event("ERR", format!("HTTP server error: {e:#}"), "warn");
                    }
                });
                let tui_res = tui::run_local_tui(store, None, tui_interval_ms, None);
                let _ = tx_stop.send(());
                let _ = srv_handle.join();
                tui_res?;
            } else {
                let rt = tokio::runtime::Runtime::new()?;
                rt.block_on(server::serve_openai_with_server_config(
                    &addr,
                    backend,
                    server_cfg,
                    Some(store),
                    None,
                ))?;
            }
        }
        Command::Monitor { url, interval_ms } => {
            tui::run_remote_monitor(&url, interval_ms)?;
        }
        Command::Tune { pupbin, max_seq } => {
            let mut hw_mon = sysmon::SysMonitor::new();
            let hw = hw_mon.sample();
            let mut bundle = RuntimeBundle::load(
                &pupbin,
                EngramMode::SsdStream,
                EmbedMode::SsdStream,
                None,
                true,
                true,
                max_seq,
            )?;
            let chip_name = bundle.engine.ctx.device_name();
            println!("========================================================================");
            println!(
                "pewter Auto-Tuner — {} ({} GPU cores)",
                chip_name, hw.gpu_cores
            );
            // Warmup
            let (w_tok, _) = bundle.prefill(&[785, 6722, 315, 9625, 374], true)?;
            let _ = bundle.decode_greedy(w_tok, 8, true, false, |_| {})?;

            // 1. Tune prefill chunk size (256 vs 512 on pp512)
            let base = "Explain Mixture-of-Experts, Gated DeltaNet, HyperConnections, and Apple Silicon unified memory bandwidth. ";
            let base_ids = bundle.tokenizer.encode(base, false)?;
            let mut pp_ids = Vec::with_capacity(576);
            while pp_ids.len() < 512 {
                pp_ids.extend_from_slice(&base_ids);
            }
            pp_ids.truncate(512);

            bundle.prefill_chunk_size = 256;
            let (_, t256) = bundle.prefill(&pp_ids, true)?;
            let tps256 = 512.0 / t256;

            bundle.prefill_chunk_size = 512;
            let (_, t512) = bundle.prefill(&pp_ids, true)?;
            let tps512 = 512.0 / t512;

            let best_chunk = if tps256 > tps512 * 1.01 { 256 } else { 512 };
            println!(
                "  Prefill chunk=256: {:6.1} tok/s | chunk=512: {:6.1} tok/s  -> winner: {}",
                tps256, tps512, best_chunk
            );

            // 2. Tune DFlash2 adaptive (L=4..8) vs fixed (L=8) on code + math
            let prompts = [
                "Write a Python LRU cache with doubly linked list and hash map.",
                "Solve step by step: 14 trays of 24 croissants, sell 5/8 at $3.50 each. What is revenue?",
            ];
            let mut run_df = |adaptive: bool| -> Result<f64> {
                bundle.adaptive_draft = adaptive;
                let mut sum = 0.0;
                for p in prompts {
                    let chat = bundle
                        .tokenizer
                        .apply_chat_template(&[("user".to_string(), p.to_string())], false)?;
                    let ids = bundle.tokenizer.encode(&chat, false)?;
                    let (ft, _) = bundle.prefill(&ids, true)?;
                    let st = bundle.decode_greedy(ft, 96, true, false, |_| {})?;
                    sum += st.tokens.len().saturating_sub(1) as f64 / st.elapsed_sec.max(1e-6);
                }
                Ok(sum / prompts.len() as f64)
            };
            let tps_adapt = run_df(true)?;
            let tps_fixed = run_df(false)?;
            let best_adaptive = tps_adapt >= tps_fixed;
            println!(
                "  DFlash2 adaptive(L=4..8): {:6.1} tok/s | fixed(L=8): {:6.1} tok/s  -> winner: {}",
                tps_adapt,
                tps_fixed,
                if best_adaptive { "adaptive" } else { "fixed-8" }
            );

            let profile = ChipTuneProfile {
                chip_name: chip_name.clone(),
                gpu_cores: hw.gpu_cores,
                prefill_chunk_size: best_chunk,
                adaptive_draft: best_adaptive,
                recommended_engram: "ssd".to_string(),
                recommended_embed: "ssd".to_string(),
                pp512_chunk256_tps: tps256,
                pp512_chunk512_tps: tps512,
                dflash_adaptive_tps: tps_adapt,
                dflash_fixed8_tps: tps_fixed,
                ane_split_pct: None,
                ane_gpu_probe_ms: None,
            };
            let out_path = default_tune_profile_path(&chip_name);
            save_tune_profile(&out_path, &profile)?;
            println!("  Saved chip profile -> {}", out_path.display());
            println!("========================================================================");
        }
        Command::Presets { json } => {
            presets::print_presets_output(json);
        }
        Command::Audit { json } => {
            let report = audit::run_audit()?;
            audit::print_audit_report(&report, json)?;
            if !report.all_passed {
                std::process::exit(1);
            }
        }
        Command::BenchHkv { encrypt_cache } => {
            hkv::run_hkv_bench(encrypt_cache)?;
        }
        Command::Download { target } => {
            download::download_model_for_target(&target)?;
        }
        Command::Gui => {
            let gui_bin = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join("pewter-gui")))
                .filter(|p| p.is_file())
                .unwrap_or_else(|| PathBuf::from("pewter-gui"));
            let status = std::process::Command::new(&gui_bin).status();
            match status {
                Ok(s) if s.success() => {}
                Ok(s) => std::process::exit(s.code().unwrap_or(1)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    return Err(anyhow!(
                        "Could not find `pewter-gui` binary ({}). Build it with: cargo build --release -p pewter-gui",
                        gui_bin.display()
                    ));
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("Failed to launch `pewter-gui` ({})", gui_bin.display())
                    });
                }
            }
        }
        Command::Launch {
            harness,
            pupbin,
            presets,
            addr,
            args: print_args_only,
            engram,
            embed,
            expert_cache_mib,
            no_dflash,
            no_adaptive_draft,
            dflash_p_min,
            max_seq,
            kv_mode,
            kv_blk_skip,
            prefill_chunk,
            dflash_gguf,
            layer_cache_mib,
            dflash_k,
            context_copy_only,
            extra_args,
        } => {
            let locked_act = if print_args_only {
                None
            } else {
                Some(match harness {
                    LaunchHarness::Claude => picker::PickerAction::LaunchClaude,
                    LaunchHarness::Pi => picker::PickerAction::LaunchPi,
                    LaunchHarness::Opencode => picker::PickerAction::LaunchOpencode,
                })
            };
            let Some(rcfg) = resolve_command_config(
                pupbin,
                &presets,
                locked_act,
                !no_dflash,
                &engram,
                &embed,
                expert_cache_mib,
                layer_cache_mib,
                kv_mode,
                kv_blk_skip,
                max_seq,
            )?
            else {
                return Ok(());
            };
            let pupbin = rcfg.model_path;
            let dflash = !no_dflash && rcfg.dflash;
            let context_copy_only = context_copy_only || rcfg.context_copy_only;
            let engram = rcfg.engram;
            let embed = rcfg.embed;
            let expert_cache_mib = rcfg.expert_cache_mib;
            let layer_cache_mib = rcfg.layer_cache_mib;
            let kv_mode = rcfg.kv_mode;
            let kv_blk_skip = rcfg.kv_blk_skip;
            let max_seq = rcfg.max_seq;
            if print_args_only {
                let display_addr = if addr.ends_with(":0") {
                    addr.trim_end_matches(":0").to_string() + ":8080"
                } else {
                    addr.clone()
                };
                let model_id = resolve_launch_model_id(&pupbin);
                let pi_dir = default_launch_pi_dir();
                let spec = build_launch_spec(
                    harness,
                    &format!("http://{display_addr}"),
                    &model_id,
                    max_seq,
                    Some(&pi_dir),
                    &extra_args,
                );
                print_launch_spec(&spec);
                return Ok(());
            }

            let stuck_cfg = StuckDetectorConfig::default();
            let result_cache_cfg = crate::server::ResultCacheConfig::from_env();

            let rt = tokio::runtime::Runtime::new()?;
            let listener = rt.block_on(tokio::net::TcpListener::bind(&addr)).with_context(|| {
                format!("Failed to bind local server socket on '{addr}' for `pewter launch`")
            })?;
            let bound_addr = listener.local_addr()?.to_string();
            let base_url = format!("http://{bound_addr}");

            let (backend, store): (Arc<dyn InferenceBackend>, TelemetryStore) =
                if let Some(nc_path) = resolve_nemochonk_model_path(&pupbin)? {
                    let opts = build_nemochonk_options(
                        max_seq,
                        prefill_chunk,
                        expert_cache_mib,
                        context_copy_only,
                        false,
                    );
                    let nb = nemochonk::NemoChonkBundle::load(&nc_path, opts)?;
                    let store = TelemetryStore::new(
                        nb.build_config_info(&bound_addr, stuck_cfg.mode.as_str()),
                    );
                    let nb = nb.with_telemetry(store.clone());
                    (Arc::new(nb), store)
                } else if let Some(i_path) = resolve_inkling_model_path(&pupbin) {
                    let cfg = build_inkling_config(i_path, max_seq, context_copy_only, false);
                    let ib = inkling::InklingBundle::load(cfg)?;
                    let store = TelemetryStore::new(
                        ib.build_config_info(&bound_addr, stuck_cfg.mode.as_str()),
                    );
                    let ib = ib.with_telemetry(store.clone());
                    (Arc::new(ib), store)
                } else if let Some(g_path) = resolve_glimmer_model_path(&pupbin) {
                    let cfg = build_glimmer_config(
                        g_path,
                        dflash_gguf,
                        max_seq,
                        dflash,
                        context_copy_only,
                        dflash_k,
                        dflash_p_min,
                        layer_cache_mib,
                        prefill_chunk,
                        false,
                    );
                    let gb = glimmer::GlimmerBundle::load(cfg)?;
                    let store = TelemetryStore::new(
                        gb.build_config_info(&bound_addr, stuck_cfg.mode.as_str()),
                    );
                    let gb = gb.with_telemetry(store.clone());
                    (Arc::new(gb), store)
                } else if let Some(n_path) = resolve_neutrino_model_path(&pupbin) {
                    let cfg = build_neutrino_config(
                        n_path,
                        max_seq,
                        dflash || !no_adaptive_draft,
                        kv_mode.as_deref(),
                        kv_blk_skip,
                        prefill_chunk,
                        false,
                    );
                    let nb = neutrino::NeutrinoBundle::load(cfg)?;
                    let store = TelemetryStore::new(
                        nb.build_config_info(&bound_addr, stuck_cfg.mode.as_str()),
                    );
                    let nb = nb.with_telemetry(Arc::new(store.clone()));
                    (Arc::new(nb), store)
                } else {
                    let mut bundle = RuntimeBundle::load_with_quiet(
                        &pupbin,
                        parse_engram_mode(&engram)?,
                        EmbedMode::resolve(&embed)?,
                        expert_cache_mib,
                        dflash,
                        !no_adaptive_draft,
                        max_seq,
                        false,
                    )?;
                    bundle.dflash_p_min = dflash_p_min;
                    bundle.checkpoint_bank = PrefixCheckpointBank::with_disk_parking(
                        DEFAULT_PREFIX_CACHE_SLOTS,
                        Some(default_session_cache_dir()),
                        DEFAULT_SESSION_DISK_MIB,
                    );
                    let store = TelemetryStore::new(
                        bundle.build_config_info(&bound_addr, stuck_cfg.mode.as_str()),
                    );
                    bundle.telemetry = Some(store.clone());
                    bundle.sync_checkpoint_telemetry();

                    let model_fingerprint = checkpoint::compute_model_fingerprint_from_path(
                        &pupbin,
                        "qwen4_moe",
                        &bundle.build_config_info(&bound_addr, stuck_cfg.mode.as_str()).quant_label,
                        max_seq,
                    );
                    let prefill_res = int8_prefill::resolve_prefill_precision_for_context(
                        int8_prefill::PrefillPrecision::from_env(),
                        &bundle.engine.ctx,
                    );
                    if int8_prefill::PrefillPrecision::from_env() != int8_prefill::PrefillPrecision::Bf16 {
                        eprintln!("[prefill] {}", prefill_res.reason);
                    }
                    let tokenizer = bundle.tokenizer.clone();
                    let backend = Arc::new(PupsServerBackend {
                        model_id: "LoyalAI/Pack-of-Pups".to_string(),
                        model_fingerprint,
                        tokenizer,
                        prefill_precision: prefill_res.effective.as_str().to_string(),
                        bundle: Mutex::new(bundle),
                    });
                    (backend, store)
                };

            let model_id = backend.model_id().to_string();
            let pi_dir = if harness == LaunchHarness::Pi {
                let dir = default_launch_pi_dir();
                write_pi_provider_config(&dir, &base_url, &model_id, max_seq)?;
                Some(dir)
            } else {
                None
            };
            let spec = build_launch_spec(
                harness,
                &base_url,
                &model_id,
                max_seq,
                pi_dir.as_deref(),
                &extra_args,
            );

            let (tx_stop, rx_stop) = tokio::sync::oneshot::channel::<()>();
            let think_leash_default = crate::think_leash::ThinkLeashConfig::from_env().enabled;
            let srv_handle = std::thread::spawn(move || {
                let _ = rt.block_on(server::serve_on_listener(
                    listener,
                    backend,
                    stuck_cfg,
                    Some(store),
                    true,
                    Some(rx_stop),
                    result_cache_cfg,
                    think_leash_default,
                ));
            });

            eprintln!(
                "[pewter] Serving {model_id} on {base_url} — launching `{}`...",
                spec.program
            );

            let mut cmd = std::process::Command::new(&spec.program);
            cmd.args(&spec.args);
            for (k, v) in &spec.env {
                cmd.env(k, v);
            }

            let run_res = cmd.status();
            let _ = tx_stop.send(());
            let _ = srv_handle.join();

            match run_res {
                Ok(status) => {
                    if !status.success() {
                        std::process::exit(status.code().unwrap_or(1));
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    eprintln!(
                        "[pewter] Could not find `{}` on PATH. Install it or run with `--args` to print the env/command.",
                        spec.program
                    );
                    print_launch_spec(&spec);
                    return Err(anyhow!("Harness binary `{}` not found on PATH", spec.program));
                }
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("Failed to launch `{}`", spec.program));
                }
            }
        }
    }
    Ok(())
}

struct LaunchSpec {
    program: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

fn default_launch_pi_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("pewter")
            .join("launch")
            .join("pi-agent")
    } else {
        PathBuf::from(".pewter-launch-pi")
    }
}

fn resolve_launch_model_id(pupbin: &Path) -> String {
    let lower = pupbin.to_string_lossy().to_ascii_lowercase();
    if is_nemochonk_shortcut(pupbin)
        || nemochonk::is_nemochonk_gguf(pupbin)
        || lower.contains("nemochonk")
    {
        return nemochonk::NEMOCHONK_MODEL_ID.to_string();
    }
    if resolve_inkling_model_path(pupbin).is_some() || lower.contains("inkling") {
        return inkling::INKLING_MODEL_ID.to_string();
    }
    if resolve_glimmer_model_path(pupbin).is_some() || lower.contains("glimmer") {
        return "Muse-Glimmer-1.5-30B".to_string();
    }
    if resolve_neutrino_model_path(pupbin).is_some() || lower.contains("neutrino") {
        return "Fermion/Neutrino-2".to_string();
    }
    "LoyalAI/Pack-of-Pups".to_string()
}

fn write_pi_provider_config(
    dir: &Path,
    base_url: &str,
    model_id: &str,
    max_seq: usize,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let cfg = serde_json::json!({
        "providers": {
            "pewter": {
                "baseUrl": format!("{base_url}/v1"),
                "api": "openai-completions",
                "apiKey": "pewter-local",
                "models": [
                    {
                        "id": model_id,
                        "name": format!("{model_id} (pewter local)"),
                        "reasoning": true,
                        "input": ["text"],
                        "contextWindow": max_seq,
                        "maxTokens": 4096
                    }
                ]
            }
        }
    });
    let path = dir.join("models.json");
    std::fs::write(&path, serde_json::to_string_pretty(&cfg)?)?;
    Ok(())
}

fn build_launch_spec(
    harness: LaunchHarness,
    base_url: &str,
    model_id: &str,
    max_seq: usize,
    pi_dir: Option<&Path>,
    extra_args: &[String],
) -> LaunchSpec {
    let existing_claude_ctx = std::env::var("CLAUDE_CODE_MAX_CONTEXT_TOKENS")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    build_launch_spec_with_claude_ctx(
        harness,
        base_url,
        model_id,
        max_seq,
        existing_claude_ctx.as_deref(),
        pi_dir,
        extra_args,
    )
}

fn build_launch_spec_with_claude_ctx(
    harness: LaunchHarness,
    base_url: &str,
    model_id: &str,
    max_seq: usize,
    existing_claude_max_ctx: Option<&str>,
    pi_dir: Option<&Path>,
    extra_args: &[String],
) -> LaunchSpec {
    let mut env = Vec::new();
    let mut args = Vec::new();
    match harness {
        LaunchHarness::Claude => {
            env.push(("ANTHROPIC_BASE_URL".to_string(), base_url.to_string()));
            env.push(("ANTHROPIC_AUTH_TOKEN".to_string(), "pewter-local".to_string()));
            env.push(("ANTHROPIC_API_KEY".to_string(), "pewter-local".to_string()));
            env.push(("ANTHROPIC_MODEL".to_string(), model_id.to_string()));
            env.push((
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_string(),
                "1".to_string(),
            ));
            let ctx_val = existing_claude_max_ctx
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| max_seq.to_string());
            env.push(("CLAUDE_CODE_MAX_CONTEXT_TOKENS".to_string(), ctx_val));
            args.push("--model".to_string());
            args.push(model_id.to_string());
        }
        LaunchHarness::Pi => {
            env.push(("OPENAI_BASE_URL".to_string(), format!("{base_url}/v1")));
            env.push(("OPENAI_API_KEY".to_string(), "pewter-local".to_string()));
            if let Some(dir) = pi_dir {
                env.push((
                    "PI_CODING_AGENT_DIR".to_string(),
                    dir.to_string_lossy().to_string(),
                ));
            }
            args.push("--provider".to_string());
            args.push("pewter".to_string());
            args.push("--model".to_string());
            args.push(model_id.to_string());
        }
        LaunchHarness::Opencode => {
            env.push(("OPENAI_BASE_URL".to_string(), format!("{base_url}/v1")));
            env.push(("OPENAI_API_KEY".to_string(), "pewter-local".to_string()));
            env.push(("OLLAMA_HOST".to_string(), base_url.to_string()));
        }
    }
    args.extend(extra_args.iter().cloned());
    LaunchSpec {
        program: harness.binary_name().to_string(),
        args,
        env,
    }
}

fn print_launch_spec(spec: &LaunchSpec) {
    for (k, v) in &spec.env {
        println!("export {k}={v}");
    }
    if spec.args.is_empty() {
        println!("{}", spec.program);
    } else {
        println!("{} {}", spec.program, spec.args.join(" "));
    }
}

#[cfg(test)]
mod launch_tests {
    use super::*;

    #[test]
    fn launch_spec_generates_expected_env_and_args_for_all_harnesses() {
        let claude = build_launch_spec_with_claude_ctx(
            LaunchHarness::Claude,
            "http://127.0.0.1:8080",
            "LoyalAI/Pack-of-Pups",
            8192,
            None,
            None,
            &["--print".to_string()],
        );
        assert_eq!(claude.program, "claude");
        assert!(claude.env.iter().any(|(k, v)| k == "ANTHROPIC_BASE_URL" && v == "http://127.0.0.1:8080"));
        assert!(claude.env.iter().any(|(k, v)| k == "ANTHROPIC_AUTH_TOKEN" && v == "pewter-local"));
        assert!(
            claude
                .env
                .iter()
                .any(|(k, v)| k == "CLAUDE_CODE_MAX_CONTEXT_TOKENS" && v == "8192")
        );
        assert_eq!(claude.args, vec!["--model", "LoyalAI/Pack-of-Pups", "--print"]);

        // Preserves user-set CLAUDE_CODE_MAX_CONTEXT_TOKENS when already present in env.
        let claude_override = build_launch_spec_with_claude_ctx(
            LaunchHarness::Claude,
            "http://127.0.0.1:8080",
            "LoyalAI/Pack-of-Pups",
            4096,
            Some("65536"),
            None,
            &[],
        );
        assert!(
            claude_override
                .env
                .iter()
                .any(|(k, v)| k == "CLAUDE_CODE_MAX_CONTEXT_TOKENS" && v == "65536")
        );
        assert!(
            !claude_override
                .env
                .iter()
                .any(|(k, v)| k == "CLAUDE_CODE_MAX_CONTEXT_TOKENS" && v == "4096")
        );

        let pi_dir = Path::new("pi-agent-dir");
        let pi = build_launch_spec_with_claude_ctx(
            LaunchHarness::Pi,
            "http://127.0.0.1:9090",
            "Muse-Glimmer-1.5-30B",
            4096,
            None,
            Some(pi_dir),
            &[],
        );
        assert_eq!(pi.program, "pi");
        assert!(pi.env.iter().any(|(k, v)| k == "OPENAI_BASE_URL" && v == "http://127.0.0.1:9090/v1"));
        assert!(pi.env.iter().any(|(k, v)| k == "PI_CODING_AGENT_DIR" && v == "pi-agent-dir"));
        assert_eq!(pi.args, vec!["--provider", "pewter", "--model", "Muse-Glimmer-1.5-30B"]);

        let oc = build_launch_spec_with_claude_ctx(
            LaunchHarness::Opencode,
            "http://127.0.0.1:8080",
            "Fermion/Neutrino-2",
            32768,
            None,
            None,
            &["--version".to_string()],
        );
        assert_eq!(oc.program, "opencode");
        assert!(oc.env.iter().any(|(k, v)| k == "OPENAI_BASE_URL" && v == "http://127.0.0.1:8080/v1"));
        assert!(oc.env.iter().any(|(k, v)| k == "OLLAMA_HOST" && v == "http://127.0.0.1:8080"));
        assert_eq!(oc.args, vec!["--version"]);
    }
}

#[cfg(test)]
mod pups_think_leash {
    use super::*;

    #[test]
    fn unfed_trigger_token_prepended_without_reemit_keeps_kv_gdn_synced() {
        let close_ids = [198u32, 151668, 198]; // `\n</think>\n`

        // 1. DFlash mid-burst trip:
        // Prompt fed = [10, 11, 12] (len 3).
        // first_tok = 20; verify_toks = [20, 21, 22, 23]; emitted = [21, 22, 23, 24].
        // ThinkLeashDetector trips on emitted[1] == 22 (emitted_kept = 2, final_keep = 2).
        // Engine rolls back to verify_toks[..2] = [20, 21] -> fed_tokens becomes [10, 11, 12, 20, 21] (len 5).
        // phase1_tokens emitted to caller = [20, 21, 22] -> token 22 is UNFED!
        let mut fed_tokens = vec![10u32, 11, 12];
        let fed_before = fed_tokens.len();
        let phase1_emitted = vec![20u32, 21, 22];
        fed_tokens.extend_from_slice(&[20, 21]); // rollback_async(final_keep=2)
        let fed_after = fed_tokens.len();

        let prefill_tokens =
            build_think_leash_prefill_tokens(&phase1_emitted, fed_before, fed_after, &close_ids);
        // Must prepend trigger token 22 before `\n</think>\n`!
        assert_eq!(prefill_tokens, vec![22, 198, 151668, 198]);

        // Caller stream receives `phase1_emitted` + `close_ids` (trigger token 22 is NOT duplicated!).
        let mut caller_tokens = phase1_emitted.clone();
        caller_tokens.extend_from_slice(&close_ids);
        assert_eq!(caller_tokens, vec![20, 21, 22, 198, 151668, 198]);

        // Feeding `prefill_tokens` into KV/GDN/df_ring appends [22, 198, 151668, 198] to fed_tokens.
        fed_tokens.extend_from_slice(&prefill_tokens);
        assert_eq!(
            fed_tokens,
            vec![10, 11, 12, 20, 21, 22, 198, 151668, 198],
            "KV/GDN fed_tokens must match prompt ++ caller_tokens 100%"
        );

        // 2. First-token trip (T=0 fed during phase 1): first_tok=99 unfed.
        let pf_first = build_think_leash_prefill_tokens(&[99], 5, 5, &close_ids);
        assert_eq!(pf_first, vec![99, 198, 151668, 198]);

        // 3. Non-DFlash T=1 trip (3 tokens emitted, 2 fed): last emitted token 303 unfed.
        let pf_t1 = build_think_leash_prefill_tokens(&[301, 302, 303], 10, 12, &close_ids);
        assert_eq!(pf_t1, vec![303, 198, 151668, 198]);

        // 4. Already-synced edge case: no duplicate prepended.
        let pf_synced = build_think_leash_prefill_tokens(&[401, 402], 10, 12, &close_ids);
        assert_eq!(pf_synced, close_ids.to_vec());
    }

    #[test]
    fn speculative_eos_acceptance_leaves_fed_tokens_synced_with_seq_pos() {
        // Regression test (`annul` #267): verify speculative EOS acceptance across every slot
        // position (draft[0] = EOS, mid-burst draft[j] = EOS, bonus = EOS, and mid-burst max_tokens)
        // leaves `fed_tokens.len() == seq_pos` with zero off-by-1 prefix-cache drift!
        const EOS: u32 = 151645;
        let run_case = |prompt_len: usize,
                        cur_tok: u32,
                        drafts: &[u32],
                        n_acc: usize,
                        next_tok: u32,
                        max_tokens: usize|
         -> (usize, usize, Vec<u32>, Vec<u32>) {
            let mut fed_tokens: Vec<u32> = (1..=prompt_len as u32).collect();
            let mut seq_pos = prompt_len;
            let snap_seq_pos = seq_pos;

            let k_draft = drafts.len();
            let verify_len = 1 + k_draft;
            let mut verify_toks = vec![cur_tok];
            verify_toks.extend_from_slice(drafts);

            // Simulated forward_step advances seq_pos by `verify_len`.
            seq_pos += verify_len;
            assert_eq!(seq_pos, snap_seq_pos + verify_len);

            let keep = n_acc + 1;
            let mut emitted = Vec::with_capacity(keep);
            emitted.extend_from_slice(&drafts[..n_acc]);
            emitted.push(next_tok);

            let mut generated = vec![cur_tok];
            let mut hit_eos = false;
            let mut emitted_kept = 0usize;
            for tok in emitted {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(tok);
                emitted_kept += 1;
                if tok == EOS {
                    hit_eos = true;
                    break;
                }
            }

            let final_keep =
                compute_spec_final_keep(keep, emitted_kept, hit_eos || generated.len() >= max_tokens);
            // Simulated rollback_async restores `seq_pos = snap_seq_pos + final_keep`.
            seq_pos = snap_seq_pos + final_keep;
            fed_tokens.extend_from_slice(&verify_toks[..final_keep]);

            (fed_tokens.len(), seq_pos, fed_tokens, generated)
        };

        // Case 1: Early speculative draft[0] is accepted and is EOS (draft[1] after EOS must be rolled back).
        let (fed_len, seq_pos, fed, emitted_toks) = run_case(10, 50, &[EOS, 52, 53], 2, 54, 32);
        assert_eq!(fed_len, seq_pos, "draft[0]=EOS must keep fed_tokens.len() == seq_pos");
        assert_eq!(seq_pos, 11); // 10 prompt + cur_tok(50); EOS itself is NOT fed into prefix cache
        assert_eq!(fed.last().copied(), Some(50));
        assert_eq!(emitted_toks, vec![50, EOS]);

        // Case 2: Mid-burst draft[1] is accepted and is EOS (n_acc=3, drafts=[51, EOS, 53]).
        let (fed_len, seq_pos, fed, emitted_toks) = run_case(10, 50, &[51, EOS, 53], 3, 54, 32);
        assert_eq!(fed_len, seq_pos, "mid-burst draft=EOS must keep fed_tokens.len() == seq_pos");
        assert_eq!(seq_pos, 12); // 10 prompt + [50, 51]
        assert_eq!(&fed[10..], &[50, 51]);
        assert_eq!(emitted_toks, vec![50, 51, EOS]);

        // Case 3: Bonus token (`next_tok`) is EOS after 2 accepted non-EOS drafts.
        let (fed_len, seq_pos, fed, emitted_toks) = run_case(10, 50, &[51, 52, 53], 2, EOS, 32);
        assert_eq!(fed_len, seq_pos, "bonus=EOS must keep fed_tokens.len() == seq_pos");
        assert_eq!(seq_pos, 13); // 10 prompt + [50, 51, 52]
        assert_eq!(&fed[10..], &[50, 51, 52]);
        assert_eq!(emitted_toks, vec![50, 51, 52, EOS]);

        // Case 4: Mid-burst `max_tokens` truncation (max_tokens=2, keep=4) rolls back un-emitted tokens cleanly.
        let (fed_len, seq_pos, fed, emitted_toks) = run_case(10, 50, &[51, 52, 53], 3, 54, 2);
        assert_eq!(fed_len, seq_pos, "mid-burst max_tokens must keep fed_tokens.len() == seq_pos");
        assert_eq!(seq_pos, 11); // 10 prompt + [50]; un-emitted [51, 52, 53] rolled back
        assert_eq!(&fed[10..], &[50]);
        assert_eq!(emitted_toks, vec![50, 51]);
    }
}
