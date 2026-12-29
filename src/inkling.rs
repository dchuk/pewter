//! Native Apple Silicon Rust + Metal 4.0 / 3.1 + Hybrid `GPU || ANE` inference engine
//! for **Inkling-2-Mini** (`general.architecture == "inkling2_loop"`), targeting
//! `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf` (8.98 GB).
//!
//! Architecture highlights (exact parity with `llama.cpp` `inkling2.cpp` + `inkling2-loop.cpp`):
//! - **Looped 24-physical / 48-logical-slot MoE Transformer (`H=2304`, `24Q/8KV`, `D=128`, `128E/top-8`, `I=1152`)**:
//!   - `6` prelude layers (`blk.0..6`) + `3 × 12` core looped passes (`blk.6..18`) + `6` tail layers (`blk.18..24`).
//!   - Every 6th physical layer (`phys % 6 == 5`) is full global attention with log-scale `tau(pos)` and
//!     input-dependent dynamic per-head short-conv taps; all other layers are SWA `1024`.
//!   - Block Attention Residuals (`attn_res`, `block_size=6`) mixing weightlessly RMS-normalized block states.
//!   - Cross-pass rank-64 loop controller (`loop_msg_query` + `ctrl_down`/`ctrl_gain`/`ctrl_forget`) on passes `1..3`.
//!   - Causal short convolutions (`l_cache=4`) on `K`, `V`, `attn_post`, and `ffn_post`.
//!   - NoPE GQA with L2-norm `qk_clip`/`rel_clip`, learned relative-position bias (`rel_len=16`, `extent=1024`),
//!     per-query learned attention sink, and sigmoid-gated output (`attn_gate`).
//!   - MoE (`128` experts, `top-8`, sigmoid router + `exp_probs_b` + `scale=8.0`) with SiTU activation
//!     (`beta=4.0, linear_beta=25.0`) and mixed-quant `Q2_0`/`IQ4_NL`/`IQ1_S`/`IQ1_M`/`IQ2_*`.
//!   - Softcapped LM head (`softcap=30.0`, `vocab_unpadded=200058`).
//! - **Zero-RAM SSD-Streamed BF16 `token_embd` (`0.93 GB` -> `0 B` GPU RAM)** via `F_NOCACHE` `pread` + 2-way cache.
//! - **Hybrid `GPU || ANE` Prefill (`PEWTER_ANE_PREFILL=1`) with 3× Middle-Loop Weight Reuse**:
//!   - Offloads single-tile `attn_gate [3072, 2304]` (`14.15 MB` FP16, fits M1 Pro's 32 MB ANE SRAM with 0 K-split)
//!     to ANE concurrently while GPU computes `Q/K/V/R/Sink/Convs/Clips`.
//!   - On middle layers `phys ∈ 6..18`, `pass == 0` dequantizes `attn_gate` once into persistent per-layer
//!     `IOSurface`s (`12 × 14.15 MB = 170 MB` ephemeral scratch, freed after prefill); passes `1` and `2`
//!     reuse the dequantized FP16 weights with **zero GPU dequantization overhead**.
//! - **Zero-RAM `ContextCopyOnly` Speculation** (`ContextCopyWindow` `7->15` + `SuffixAutomatonDrafter`) with
//!   exact KV + 48-slot conv-history verification commit.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
};
use serde_json::{Value as JsonValue, json};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizerSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};
use tokio::sync::mpsc;

use crate::ane::{
    AneBridgePipelines, AneMatmulProgram, AneRequest, AneRuntime, AneSurface,
    ane_prefill_enabled_from_env,
};
use crate::gguf::{
    GgmlType, GgufFile, GgufSsdReader, GgufTensorInfo, MappedMetalSlice,
    build_iq_tables_gpu_bytes,
};
use crate::grammar::{JsonGrammarState, ResponseFormatSpec, select_constrained_token};
use crate::metal::{MetalContext, MtlBuffer};
use crate::prompt_lookup::{
    ContextCopyWindow, GlobalSamCache, MAX_PROMPT_LOOKUP_DRAFT, SuffixAutomatonDrafter,
};
use crate::sampling::{
    Rng64, SamplingParams, compute_probs_top_p, sample_categorical, sample_from_logits,
};
use crate::server::{GenChunk, GenRequest, InferenceBackend, TokenLogprob, compute_token_logprob};
use crate::sysmon::{self, SysMonitor};
use crate::telemetry::{EngineConfigInfo, TelemetryStore};

// =============================================================================
// Public Constants & Model Discovery
// =============================================================================

/// Default model identifier reported by `/v1/models` and telemetry.
pub const INKLING_MODEL_ID: &str = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO";

/// Default maximum context length for global KV layers.
pub const INKLING_DEFAULT_MAX_SEQ: usize = 8192;

/// Default prefill chunk size.
pub const INKLING_DEFAULT_PREFILL_CHUNK: usize = 512;

/// Maximum speculative verify block size (`1` anchor + `15` draft proposals).
const INKLING_MAX_VERIFY_T: usize = 16;

/// Maximum Split-K partitions for long-context decode attention.
const INKLING_MAX_ATTN_SPLITS: usize = 16;

/// Token tile widths for grouped MoE Apple7 MMA prefill GEMM (`32x32` fallback + `64x32` for `cnt >= 48`).
const INKLING_MOE_GROUP_BT: usize = 32;
const INKLING_MOE_GROUP_BT_64: usize = 64;

/// Token batch threshold for `BM=64, BN=32` prefill MMA tiling (falls back to `32x32` when `< 48`).
const INKLING_MMA_64X32_THRESHOLD: usize = 48;

/// Returns `true` when BF16 prefill activation storage is enabled (`t_len > 8`).
/// Set `INKLING_PREFILL_FP32=1` to opt out for instant FP32 A/B verification.
fn inkling_prefill_bf16_enabled() -> bool {
    match std::env::var("INKLING_PREFILL_FP32") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => true,
    }
}

/// Default shortlist vocabulary size for self-speculative `lm_head` amortization (`koshibatRL/dram-per-token`).
const INKLING_DEFAULT_SHORTLIST_K: usize = 4096;

/// Default mini-burst length (`K`) for short-vocab self-speculative `lm_head` amortization.
const INKLING_DEFAULT_SHORT_SPEC_K: usize = 4;

/// Maximum mini-burst length supported by `short_spec_h` and batched full-vocab `lm_head` verification.
const INKLING_MAX_SHORT_SPEC_K: usize = 8;

/// Returns `true` when short-vocab self-speculative `lm_head` amortization is enabled
/// (default `false` / opt-in via `INKLING_SHORT_SPEC=1`: on 48-layer looped Inkling-2-Mini,
/// `output.weight` is ~2% of step time while a 4K shortlist misses ~30–40% of tokens and
/// discards full trunk passes; keep opt-in for narrow-vocab workloads).
fn inkling_short_spec_enabled() -> bool {
    match std::env::var("INKLING_SHORT_SPEC") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Number of draft steps per short-vocab self-speculative mini-burst (`INKLING_SHORT_SPEC_K`, default `4`, max `8`).
fn inkling_short_spec_k() -> usize {
    std::env::var("INKLING_SHORT_SPEC_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(INKLING_DEFAULT_SHORT_SPEC_K)
        .clamp(1, INKLING_MAX_SHORT_SPEC_K)
}

/// Effective shortlist row count (`INKLING_LM_SHORTLIST_K`, default `4096`).
fn inkling_shortlist_k(vocab_unpadded: usize) -> usize {
    let raw = std::env::var("INKLING_LM_SHORTLIST_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(INKLING_DEFAULT_SHORTLIST_K);
    let min_k = 64.min(vocab_unpadded);
    raw.clamp(min_k, vocab_unpadded)
}

/// Build a deduplicated, sorted compact shortlist of `k_short` high-frequency token IDs:
/// leading `o200k_base` BPE merge order IDs (`0..~4080`) + mandatory special/control IDs
/// (`eos_id`, `eot_id`, think/text/tool/end_message tags), all `< vocab_unpadded`.
fn build_shortlist_ids(vocab_unpadded: usize, k_short: usize, special_ids: &[u32]) -> Vec<u32> {
    let target = k_short.min(vocab_unpadded);
    if target == 0 {
        return Vec::new();
    }
    let mut specials: Vec<u32> = special_ids
        .iter()
        .copied()
        .filter(|&id| (id as usize) < vocab_unpadded)
        .collect();
    specials.sort_unstable();
    specials.dedup();
    if specials.len() > target {
        specials.truncate(target);
    }

    let n_base = target.saturating_sub(specials.len());
    let mut out = Vec::with_capacity(target);
    for id in 0..vocab_unpadded as u32 {
        if out.len() >= n_base {
            break;
        }
        if specials.binary_search(&id).is_err() {
            out.push(id);
        }
    }
    out.extend_from_slice(&specials);
    out.sort_unstable();
    out.dedup();
    out
}

/// Embedded 2-way hot-token cache geometry for SSD-streamed BF16 `token_embd.weight`.
const EMBED_CACHE_SETS: usize = 256; // 512 rows (~2.3 MiB for H=2304 BF16)
const EMBED_CACHE_WAYS: usize = 2;
const EMPTY_CACHE_TAG: u32 = u32::MAX;

/// Exact GPT-4o / o200k_base pre-tokenization regex (`llama-vocab.cpp::LLAMA_VOCAB_PRE_TYPE_GPT4O`).
const INKLING_O200K_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Embedded Metal shaders compiled into the Inkling-2 library.
const INKLING_SHADER_SOURCES: &[(&str, &str)] = &[
    ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
    ("iq_gemv", include_str!("../shaders/iq_gemv.metal")),
    ("ane_bridge", crate::ane::ANE_BRIDGE_SHADER_SOURCE),
    ("inkling", include_str!("../shaders/inkling.metal")),
];

/// Returns `true` if `path` is a GGUF file whose `general.architecture` is `"inkling2_loop"` or `"inkling2"`.
pub fn is_inkling_gguf(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return false;
    }
    let Ok(gguf) = GgufFile::open(path) else {
        return false;
    };
    matches!(
        gguf.get_str("general.architecture"),
        Some("inkling2_loop" | "inkling2")
    )
}

fn hf_hub_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(hub) = std::env::var_os("HF_HUB_CACHE") {
        let p = PathBuf::from(hub);
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME") {
        let p = PathBuf::from(hf_home).join("hub");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home).join(".cache/huggingface/hub");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    roots
}

/// Auto-discover `Inkling-2-Mini*.gguf` in the shared HuggingFace Hub cache.
pub fn default_inkling_gguf_path() -> Option<PathBuf> {
    const REPO_DIRS: &[&str] = &[
        "models--ISTA-DASLab--Inkling-2-Mini-GSQ-RCO-GGUF",
        "models--ISTA-DASLab--Inkling-2-Mini-GGUF",
    ];
    for root in hf_hub_roots() {
        for repo in REPO_DIRS {
            let snaps = root.join(repo).join("snapshots");
            let Ok(entries) = fs::read_dir(&snaps) else {
                continue;
            };
            let mut snap_dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            snap_dirs.sort();
            for snap in snap_dirs.into_iter().rev() {
                let preferred = snap.join("Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf");
                if preferred.is_file() {
                    return Some(preferred);
                }
                if let Ok(files) = fs::read_dir(&snap) {
                    for f in files.flatten() {
                        let p = f.path();
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if name.ends_with(".gguf")
                            && !name.starts_with("dspark")
                            && !name.starts_with("dflash")
                            && is_inkling_gguf(&p)
                        {
                            return Some(p);
                        }
                    }
                }
            }
        }
    }
    None
}

fn default_inkling_shader_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/pewter/shaders-inkling"))
}

/// Configuration for loading and running `Inkling-2-Mini`.
#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub model_path: PathBuf,
    pub max_seq: usize,
    pub context_copy_only: bool,
    pub reasoning_effort: String,
    pub quiet: bool,
}

impl InklingConfig {
    pub fn for_model(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            max_seq: INKLING_DEFAULT_MAX_SEQ,
            context_copy_only: true,
            reasoning_effort: String::new(),
            quiet: false,
        }
    }
}

// =============================================================================
// Embedded GGUF BPE Tokenizer & Inkling-2 Chat Template
// =============================================================================

/// Self-contained GPT-2/o200k byte-level BPE tokenizer loaded directly from GGUF KV metadata
/// (zero external `tokenizer.json` file required!).
pub struct InklingTokenizer {
    tokenizer: Tokenizer,
    pub eos_id: u32,
    pub eot_id: u32,
    pub pad_id: u32,
    pub thinking_start_id: Option<u32>,
    pub text_start_id: Option<u32>,
    pub end_msg_id: Option<u32>,
    pub model_msg_id: Option<u32>,
    pub invoke_tool_json_id: Option<u32>,
    pub invoke_tool_text_id: Option<u32>,
    pub xml_start_id: Option<u32>,
}

impl InklingTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .read_string_array("tokenizer.ggml.tokens")
            .context("Failed reading tokenizer.ggml.tokens from Inkling GGUF")?;
        let merges_raw = gguf
            .read_string_array("tokenizer.ggml.merges")
            .context("Failed reading tokenizer.ggml.merges from Inkling GGUF")?;
        let token_types = gguf
            .read_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|_| vec![1i32; tokens.len()]);

        let mut vocab: Vocab = Vocab::with_capacity(tokens.len());
        let mut special_tokens: Vec<(u32, String)> = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            let ttype = token_types.get(i).copied().unwrap_or(1);
            vocab.insert(tok.clone(), id);
            if ttype == 3 {
                special_tokens.push((id, tok.clone()));
            }
        }

        let mut merges: Vec<(String, String)> = Vec::with_capacity(merges_raw.len());
        for m in &merges_raw {
            if let Some((a, b)) = m.split_once(' ') {
                merges.push((a.to_string(), b.to_string()));
            }
        }

        // Exact `inkling2` setting from llama.cpp (`llama-vocab.cpp:3016-3020`):
        // `pre_type = GPT4O`, `clean_spaces = false`, `ignore_merges = true`.
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(true)
            .build()
            .map_err(|e| anyhow!("Failed to construct Inkling BPE model: {e}"))?;

        let mut tokenizer = Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(INKLING_O200K_REGEX.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow!("Failed to compile Inkling o200k pre-tokenizer regex: {e}"))?;
        let byte_level_pre = ByteLevelPreTokenizer::new(false, false, false);
        tokenizer.with_pre_tokenizer(Some(PreTokenizerSequence::new(vec![
            split.into(),
            byte_level_pre.into(),
        ])));
        tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));

        // Register all control/special tokens so inline tags like `<|message_user|>` encode as single IDs.
        let added: Vec<AddedToken> = special_tokens
            .iter()
            .map(|(_, s)| AddedToken::from(s.clone(), true))
            .collect();
        if !added.is_empty() {
            tokenizer.add_special_tokens(&added);
        }

        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .or_else(|| tokenizer.token_to_id("<|content_model_end_sampling|>"))
            .unwrap_or(200_006);
        let eot_id = gguf
            .get_u32("tokenizer.ggml.eot_token_id")
            .unwrap_or(eos_id);
        let pad_id = gguf
            .get_u32("tokenizer.ggml.padding_token_id")
            .unwrap_or(199_999);

        let thinking_start_id = tokenizer.token_to_id("<|content_thinking|>");
        let text_start_id = tokenizer.token_to_id("<|content_text|>");
        let end_msg_id = tokenizer.token_to_id("<|end_message|>");
        let model_msg_id = tokenizer.token_to_id("<|message_model|>");
        let invoke_tool_json_id = tokenizer.token_to_id("<|content_invoke_tool_json|>");
        let invoke_tool_text_id = tokenizer.token_to_id("<|content_invoke_tool_text|>");
        let xml_start_id = tokenizer.token_to_id("<|content_xml|>");

        Ok(Self {
            tokenizer,
            eos_id,
            eot_id,
            pad_id,
            thinking_start_id,
            text_start_id,
            end_msg_id,
            model_msg_id,
            invoke_tool_json_id,
            invoke_tool_text_id,
            xml_start_id,
        })
    }

    /// Collect mandatory special/control token IDs for the self-speculative `lm_head` shortlist.
    pub fn special_shortlist_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.eos_id, self.eot_id, self.pad_id];
        for opt in [
            self.thinking_start_id,
            self.text_start_id,
            self.end_msg_id,
            self.model_msg_id,
            self.invoke_tool_json_id,
            self.invoke_tool_text_id,
            self.xml_start_id,
        ] {
            if let Some(id) = opt {
                ids.push(id);
            }
        }
        ids
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("InklingTokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special)
            .map_err(|e| anyhow!("InklingTokenizer decode failed: {e}"))
    }

    pub fn decode_token_piece(&self, id: u32) -> Option<String> {
        self.tokenizer.decode(&[id], false).ok()
    }

    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_id || id == self.eot_id
    }

    /// Map an optional reasoning effort label (`"none"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`)
    /// + `enable_thinking` flag to the canonical Inkling-2 effort number string (`"0"`, `"0.2"`, `"0.7"`, `"0.9"`, `"0.99"`).
    pub fn resolve_effort_str(effort: Option<&str>, enable_thinking: bool) -> &'static str {
        if let Some(raw) = effort {
            match raw.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "disabled" | "0" | "0.0" => return "0",
                "minimal" | "min" | "0.1" => return "0.1",
                "low" | "0.2" => return "0.2",
                "medium" | "med" | "moderate" | "0.7" => return "0.7",
                "high" | "0.9" => return "0.9",
                "xhigh" | "max" | "0.99" => return "0.99",
                _ => {}
            }
        }
        if enable_thinking { "0.7" } else { "0" }
    }

    /// Format `(role, content)` chat messages matching Inkling-2's official GGUF `tokenizer.chat_template`.
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        effort: &str,
        tools: Option<&[JsonValue]>,
    ) -> String {
        let mut out = String::new();
        if let Some(ts) = tools
            && !ts.is_empty()
        {
            let specs: Vec<JsonValue> = ts
                .iter()
                .map(|t| {
                    let fn_obj = t.get("function").unwrap_or(t);
                    json!({
                        "description": fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                        "name": fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                        "parameters": fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({})),
                        "type": t.get("type").and_then(|v| v.as_str()).unwrap_or("function"),
                    })
                })
                .collect();
            out.push_str("<|message_system|>tool_declare<|content_xml|>");
            out.push_str(&serde_json::to_string(&specs).unwrap_or_else(|_| "[]".to_string()));
            out.push_str("<|end_message|>");
        }

        let mut effort_emitted = false;
        let emit_effort = |dst: &mut String| {
            dst.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            dst.push_str(effort);
            dst.push_str("<|end_message|>");
        };

        for (role, content) in messages {
            if !effort_emitted && role != "system" {
                emit_effort(&mut out);
                effort_emitted = true;
            }
            let rtok = match role.as_str() {
                "user" => "<|message_user|>",
                "assistant" => "<|message_model|>",
                "system" | "developer" => "<|message_system|>",
                "tool" => "<|message_tool|>",
                _ => "<|message_user|>",
            };
            out.push_str(rtok);
            out.push_str("<|content_text|>");
            out.push_str(content);
            out.push_str("<|end_message|>");
            if role == "assistant" {
                out.push_str("<|content_model_end_sampling|>");
            }
        }
        if !effort_emitted {
            emit_effort(&mut out);
        }
        out
    }

    /// Format OpenAI JSON messages using Inkling-2's official template structure.
    pub fn apply_chat_template_json(
        &self,
        messages: &[JsonValue],
        effort: &str,
        tools: Option<&[JsonValue]>,
    ) -> String {
        let pairs: Vec<(String, String)> = messages
            .iter()
            .map(|m| {
                let role = m
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = match m.get("content") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(JsonValue::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => String::new(),
                };
                (role, content)
            })
            .collect();
        self.apply_chat_template(&pairs, effort, tools)
    }
}

/// Incremental UTF-8 + Inkling-2 channel decoder (`<|content_thinking|>` -> `<think>...</think>`,
/// `<|content_invoke_tool_json|>` -> `<tool_call>...</tool_call>`).
pub struct InklingStreamDecoder {
    show_thinking: bool,
    in_thinking: bool,
    in_tool_json: bool,
    pending_ids: Vec<u32>,
    emitted_utf8_len: usize,
}

impl InklingStreamDecoder {
    pub fn new(show_thinking: bool) -> Self {
        Self {
            show_thinking,
            in_thinking: false,
            in_tool_json: false,
            pending_ids: Vec::new(),
            emitted_utf8_len: 0,
        }
    }

    pub fn push_token(&mut self, tok: &InklingTokenizer, tid: u32) -> String {
        if tok.is_eos(tid) || Some(tid) == tok.model_msg_id {
            return String::new();
        }
        if Some(tid) == tok.thinking_start_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            self.in_thinking = true;
            return if self.show_thinking {
                "<think>\n".to_string()
            } else {
                String::new()
            };
        }
        if Some(tid) == tok.text_start_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            let prefix = if self.in_thinking && self.show_thinking {
                "\n</think>\n"
            } else {
                ""
            };
            self.in_thinking = false;
            return prefix.to_string();
        }
        if Some(tid) == tok.invoke_tool_json_id || Some(tid) == tok.invoke_tool_text_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            let mut out = String::new();
            if self.in_thinking {
                self.in_thinking = false;
                if self.show_thinking {
                    out.push_str("\n</think>\n");
                }
            }
            self.in_tool_json = true;
            out.push_str("<tool_call>");
            return out;
        }
        if Some(tid) == tok.end_msg_id {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
            if self.in_thinking {
                self.in_thinking = false;
                return if self.show_thinking {
                    "\n</think>\n".to_string()
                } else {
                    String::new()
                };
            }
            if self.in_tool_json {
                self.in_tool_json = false;
                return "</tool_call>\n".to_string();
            }
            return String::new();
        }

        if self.in_thinking && !self.show_thinking {
            return String::new();
        }

        self.pending_ids.push(tid);
        let decoded = tok.decode(&self.pending_ids, true).unwrap_or_default();
        if decoded.ends_with('\u{FFFD}') {
            return String::new();
        }
        let delta = if decoded.len() >= self.emitted_utf8_len {
            decoded[self.emitted_utf8_len..].to_string()
        } else {
            decoded.clone()
        };
        self.emitted_utf8_len = decoded.len();
        if self.pending_ids.len() > 64 {
            self.pending_ids.clear();
            self.emitted_utf8_len = 0;
        }
        delta
    }
}

// =============================================================================
// Inkling Grammar + Tools Interop (`jundot/omlx` PR #6996)
// =============================================================================

/// Control token IDs used by [`InklingGrammarGuard`] to navigate Inkling-2 channels and tool escapes.
#[derive(Debug, Clone, Copy)]
pub struct InklingGrammarControlIds {
    pub eos_id: u32,
    pub eot_id: u32,
    pub model_msg_id: Option<u32>,
    pub thinking_start_id: Option<u32>,
    pub text_start_id: Option<u32>,
    pub end_msg_id: Option<u32>,
    pub invoke_tool_json_id: Option<u32>,
    pub invoke_tool_text_id: Option<u32>,
}

impl InklingGrammarControlIds {
    pub fn from_tokenizer(tok: &InklingTokenizer) -> Self {
        Self {
            eos_id: tok.eos_id,
            eot_id: tok.eot_id,
            model_msg_id: tok.model_msg_id,
            thinking_start_id: tok.thinking_start_id,
            text_start_id: tok.text_start_id,
            end_msg_id: tok.end_msg_id,
            invoke_tool_json_id: tok.invoke_tool_json_id,
            invoke_tool_text_id: tok.invoke_tool_text_id,
        }
    }

    #[inline]
    fn is_tool_invoke_token(&self, id: u32) -> bool {
        Some(id) == self.invoke_tool_json_id || Some(id) == self.invoke_tool_text_id
    }

    #[inline]
    fn eos_slice(&self) -> [u32; 2] {
        [self.eos_id, self.eot_id]
    }
}

/// Phase of [`InklingGrammarGuard`] coordinating Inkling-2 channels, JSON grammar, and tool escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InklingGrammarPhase {
    /// Awaiting `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, or a tool opener.
    PendingChannel,
    /// Inside `<|content_thinking|>...<|end_message|>` (unconstrained until budget or channel close).
    InThinkingChannel,
    /// Matched a non-empty strict prefix of `<tool>` / `<tool_call>` before `{` when `has_tools == true`.
    MatchingToolPrefix,
    /// Actively constraining output tokens via [`JsonGrammarState`].
    ConstrainingJson,
    /// Grammar masking automatically bypassed because `has_tools == true` and the model opened a tool block.
    BypassedForTools,
}

/// Inkling-2 structured JSON grammar guard with automatic tool-call escape (`jundot/omlx` PR #6996).
///
/// Wraps [`JsonGrammarState`] so Inkling's native channel tokens (`<|message_model|>`,
/// `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`) pass cleanly, and automatically
/// bypasses JSON grammar masking whenever `has_tools == true` and the model opens a `<tool>`,
/// `<tool_call>`, `<|content_invoke_tool_json|>`, or `<|content_invoke_tool_text|>` block.
#[derive(Debug, Clone)]
pub struct InklingGrammarGuard {
    json: JsonGrammarState,
    ctrl: InklingGrammarControlIds,
    phase: InklingGrammarPhase,
    has_tools: bool,
    allow_thinking: bool,
    max_think_chars: usize,
    think_chars: usize,
    json_started: bool,
    tool_prefix_buf: String,
}

impl InklingGrammarGuard {
    pub fn new(
        spec: &ResponseFormatSpec,
        ctrl: InklingGrammarControlIds,
        has_tools: bool,
        allow_thinking: bool,
        max_think_chars: usize,
    ) -> Self {
        Self {
            json: JsonGrammarState::new_with_thinking(spec, allow_thinking, max_think_chars),
            ctrl,
            phase: InklingGrammarPhase::PendingChannel,
            has_tools,
            allow_thinking,
            max_think_chars,
            think_chars: 0,
            json_started: false,
            tool_prefix_buf: String::new(),
        }
    }

    #[inline]
    pub fn phase(&self) -> InklingGrammarPhase {
        self.phase
    }

    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.phase == InklingGrammarPhase::BypassedForTools
    }

    #[inline]
    pub fn is_json_complete(&self) -> bool {
        self.phase == InklingGrammarPhase::ConstrainingJson && self.json.is_complete()
    }

    #[inline]
    fn argmax_id(logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    #[inline]
    fn text_opens_tool_block(trimmed: &str) -> bool {
        trimmed.starts_with("<tool>")
            || trimmed.starts_with("<tool ")
            || trimmed.starts_with("<tool_call>")
            || trimmed.starts_with("<tool_call ")
            || trimmed.contains("<tool>")
            || trimmed.contains("<tool_call>")
            || trimmed.contains("<|content_invoke_tool_json|>")
            || trimmed.contains("<|content_invoke_tool_text|>")
    }

    #[inline]
    fn text_is_tool_open_prefix(trimmed: &str) -> bool {
        !trimmed.is_empty()
            && ("<tool>".starts_with(trimmed) || "<tool_call>".starts_with(trimmed))
    }

    /// Select the next token ID from full-vocab `logits`, advancing the grammar + tool-escape state.
    pub fn select_token<F>(
        &mut self,
        logits: &[f32],
        sampling: SamplingParams,
        rng: &mut Rng64,
        mut decode_piece: F,
    ) -> u32
    where
        F: FnMut(u32) -> Option<String>,
    {
        if self.phase == InklingGrammarPhase::BypassedForTools {
            return sample_from_logits(logits, sampling, rng) as u32;
        }

        let top_id = if sampling.temperature <= 0.0 {
            Self::argmax_id(logits)
        } else {
            sample_from_logits(logits, sampling, rng) as u32
        };

        // Handle Inkling channel headers & tool-call escapes before JSON starts.
        match self.phase {
            InklingGrammarPhase::PendingChannel => {
                if Some(top_id) == self.ctrl.model_msg_id {
                    return top_id;
                }
                if self.allow_thinking && Some(top_id) == self.ctrl.thinking_start_id {
                    self.phase = InklingGrammarPhase::InThinkingChannel;
                    self.think_chars = 0;
                    return top_id;
                }
                if Some(top_id) == self.ctrl.text_start_id {
                    self.phase = InklingGrammarPhase::ConstrainingJson;
                    // Inside `<|content_text|>`, switch JsonGrammarState to strict root JSON
                    // (thinking already closed in Inkling's dedicated channel).
                    if self.json.is_in_thinking() {
                        if let Some(after_think) = self.json.try_advance_str("</think>") {
                            self.json = after_think;
                        }
                    }
                    return top_id;
                }
                if self.has_tools && self.ctrl.is_tool_invoke_token(top_id) {
                    self.phase = InklingGrammarPhase::BypassedForTools;
                    return top_id;
                }
                if self.has_tools
                    && let Some(piece) = decode_piece(top_id)
                {
                    let trimmed = piece.trim_start();
                    if Self::text_opens_tool_block(trimmed) {
                        self.phase = InklingGrammarPhase::BypassedForTools;
                        return top_id;
                    }
                    if Self::text_is_tool_open_prefix(trimmed) {
                        self.tool_prefix_buf = trimmed.to_string();
                        self.phase = InklingGrammarPhase::MatchingToolPrefix;
                        return top_id;
                    }
                }
                // Model skipped explicit `<|content_text|>` (e.g., raw prompt or direct JSON):
                // transition into `ConstrainingJson` and constrain this token!
                self.phase = InklingGrammarPhase::ConstrainingJson;
            }
            InklingGrammarPhase::InThinkingChannel => {
                if self.has_tools && self.ctrl.is_tool_invoke_token(top_id) {
                    self.phase = InklingGrammarPhase::BypassedForTools;
                    return top_id;
                }
                if Some(top_id) == self.ctrl.end_msg_id {
                    self.phase = InklingGrammarPhase::PendingChannel;
                    return top_id;
                }
                if Some(top_id) == self.ctrl.text_start_id {
                    self.phase = InklingGrammarPhase::ConstrainingJson;
                    if self.json.is_in_thinking() {
                        if let Some(after_think) = self.json.try_advance_str("</think>") {
                            self.json = after_think;
                        }
                    }
                    return top_id;
                }
                if self.max_think_chars > 0 && self.think_chars >= self.max_think_chars {
                    if let Some(end_id) = self.ctrl.end_msg_id {
                        self.phase = InklingGrammarPhase::PendingChannel;
                        return end_id;
                    }
                    if let Some(txt_id) = self.ctrl.text_start_id {
                        self.phase = InklingGrammarPhase::ConstrainingJson;
                        if self.json.is_in_thinking() {
                            if let Some(after_think) = self.json.try_advance_str("</think>") {
                                self.json = after_think;
                            }
                        }
                        return txt_id;
                    }
                }
                if let Some(piece) = decode_piece(top_id) {
                    self.think_chars = self.think_chars.saturating_add(piece.chars().count());
                }
                return top_id;
            }
            InklingGrammarPhase::MatchingToolPrefix => {
                if self.ctrl.is_tool_invoke_token(top_id) {
                    self.tool_prefix_buf.clear();
                    self.phase = InklingGrammarPhase::BypassedForTools;
                    return top_id;
                }
                if let Some(piece) = decode_piece(top_id) {
                    let combined = format!("{}{}", self.tool_prefix_buf, piece);
                    let trimmed = combined.trim_start();
                    if Self::text_opens_tool_block(trimmed) {
                        self.tool_prefix_buf.clear();
                        self.phase = InklingGrammarPhase::BypassedForTools;
                        return top_id;
                    }
                    if Self::text_is_tool_open_prefix(trimmed) {
                        self.tool_prefix_buf = trimmed.to_string();
                        return top_id;
                    }
                }
                // Prefix diverged from `<tool>` / `<tool_call>`: fall back to strict JSON grammar.
                self.tool_prefix_buf.clear();
                self.phase = InklingGrammarPhase::ConstrainingJson;
            }
            InklingGrammarPhase::ConstrainingJson => {
                if !self.json_started {
                    if Some(top_id) == self.ctrl.model_msg_id || Some(top_id) == self.ctrl.text_start_id {
                        return top_id;
                    }
                    if self.has_tools && self.ctrl.is_tool_invoke_token(top_id) {
                        self.phase = InklingGrammarPhase::BypassedForTools;
                        return top_id;
                    }
                    if self.has_tools
                        && let Some(piece) = decode_piece(top_id)
                    {
                        let trimmed = piece.trim_start();
                        if Self::text_opens_tool_block(trimmed) {
                            self.phase = InklingGrammarPhase::BypassedForTools;
                            return top_id;
                        }
                        if Self::text_is_tool_open_prefix(trimmed) {
                            self.tool_prefix_buf = trimmed.to_string();
                            self.phase = InklingGrammarPhase::MatchingToolPrefix;
                            return top_id;
                        }
                    }
                }
            }
            InklingGrammarPhase::BypassedForTools => unreachable!(),
        }

        // Now in `ConstrainingJson`: enforce strict JSON / JSON-Schema via `select_constrained_token`.
        let eos_ids = self.ctrl.eos_slice();
        if self.json.is_complete() {
            if Some(top_id) == self.ctrl.end_msg_id {
                return top_id;
            }
            return self.ctrl.eos_id;
        }

        let ctrl = self.ctrl;
        if let Some((tok, next_st)) = select_constrained_token(&self.json, logits, &eos_ids, |id| {
            // Never feed Inkling special control tags as raw JSON bytes.
            if Some(id) == ctrl.model_msg_id
                || Some(id) == ctrl.thinking_start_id
                || Some(id) == ctrl.text_start_id
                || Some(id) == ctrl.end_msg_id
                || ctrl.is_tool_invoke_token(id)
            {
                return None;
            }
            decode_piece(id)
        }) {
            if let Some(ns) = next_st {
                if let Some(piece) = decode_piece(tok)
                    && piece.contains('{')
                {
                    self.json_started = true;
                }
                self.json = ns;
            }
            tok
        } else {
            self.ctrl.eos_id
        }
    }
}

// =============================================================================
// Zero-RAM SSD-Streamed BF16 `token_embd.weight` Cache
// =============================================================================

struct InklingEmbedCache {
    tensor: GgufTensorInfo,
    hidden: usize,
    vocab_size: usize,
    tags: Vec<u32>,
    victim: Vec<u8>,
    data: Vec<u16>,
    hits: u64,
    misses: u64,
}

impl InklingEmbedCache {
    fn new(tensor: GgufTensorInfo) -> Result<Self> {
        if !tensor.dtype.supports_row_dequant() {
            bail!("Unsupported dtype {:?} for token_embd.weight", tensor.dtype);
        }
        let hidden = tensor.n_cols();
        let vocab_size = tensor.n_rows();
        let slots = EMBED_CACHE_SETS * EMBED_CACHE_WAYS;
        Ok(Self {
            tensor,
            hidden,
            vocab_size,
            tags: vec![EMPTY_CACHE_TAG; slots],
            victim: vec![0u8; EMBED_CACHE_SETS],
            data: vec![0u16; slots * hidden],
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    fn clamp_tok(&self, tok: u32) -> u32 {
        if (tok as usize) < self.vocab_size {
            tok
        } else {
            0
        }
    }

    #[inline]
    fn get(&mut self, tok: u32) -> Option<&[u16]> {
        let set = (tok as usize) & (EMBED_CACHE_SETS - 1);
        let base = set * EMBED_CACHE_WAYS;
        if self.tags[base] == tok {
            self.victim[set] = 1;
            self.hits += 1;
            let off = base * self.hidden;
            return Some(&self.data[off..off + self.hidden]);
        }
        if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            self.hits += 1;
            let off = (base + 1) * self.hidden;
            return Some(&self.data[off..off + self.hidden]);
        }
        self.misses += 1;
        None
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        let set = (tok as usize) & (EMBED_CACHE_SETS - 1);
        let base = set * EMBED_CACHE_WAYS;
        self.tags[base] == tok || self.tags[base + 1] == tok
    }

    #[inline]
    fn insert(&mut self, tok: u32, row: &[u16]) {
        let set = (tok as usize) & (EMBED_CACHE_SETS - 1);
        let base = set * EMBED_CACHE_WAYS;
        let slot = if self.tags[base] == tok {
            self.victim[set] = 1;
            base
        } else if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            base + 1
        } else if self.tags[base] == EMPTY_CACHE_TAG {
            self.victim[set] = 1;
            base
        } else if self.tags[base + 1] == EMPTY_CACHE_TAG {
            self.victim[set] = 0;
            base + 1
        } else {
            let w = self.victim[set] as usize;
            self.victim[set] = (w ^ 1) as u8;
            base + w
        };
        self.tags[slot] = tok;
        let off = slot * self.hidden;
        self.data[off..off + self.hidden].copy_from_slice(&row[..self.hidden]);
    }

    fn gather_bf16(&mut self, ssd: &GgufSsdReader, tokens: &[u32], dst: &mut [u16]) -> Result<()> {
        let h = self.hidden;
        if dst.len() < tokens.len() * h {
            bail!(
                "InklingEmbedCache::gather_bf16 dst len {} < {}",
                dst.len(),
                tokens.len() * h
            );
        }
        if tokens.len() < 16 {
            for (i, &raw_tok) in tokens.iter().enumerate() {
                let tok = self.clamp_tok(raw_tok);
                let out_row = &mut dst[i * h..(i + 1) * h];
                if let Some(hit) = self.get(tok) {
                    out_row.copy_from_slice(hit);
                } else {
                    ssd.read_rows_bf16(&self.tensor, &[tok], out_row)?;
                    self.insert(tok, out_row);
                }
            }
            return Ok(());
        }

        let mut misses: Vec<u32> = Vec::new();
        for &raw_tok in tokens {
            let tok = self.clamp_tok(raw_tok);
            if !self.contains(tok) {
                misses.push(tok);
            }
        }
        misses.sort_unstable();
        misses.dedup();
        self.misses += misses.len() as u64;

        let mut fetched = vec![0u16; misses.len() * h];
        if !misses.is_empty() {
            ssd.read_rows_bf16(&self.tensor, &misses, &mut fetched)?;
        }

        for (i, &raw_tok) in tokens.iter().enumerate() {
            let tok = self.clamp_tok(raw_tok);
            let out_row = &mut dst[i * h..(i + 1) * h];
            if let Ok(m_idx) = misses.binary_search(&tok) {
                out_row.copy_from_slice(&fetched[m_idx * h..(m_idx + 1) * h]);
            } else if let Some(hit) = self.get(tok) {
                out_row.copy_from_slice(hit);
            } else {
                ssd.read_rows_bf16(&self.tensor, &[tok], out_row)?;
                self.insert(tok, out_row);
            }
        }

        let keep_start = misses.len().saturating_sub(256);
        for m_idx in keep_start..misses.len() {
            self.insert(misses[m_idx], &fetched[m_idx * h..(m_idx + 1) * h]);
        }
        Ok(())
    }

    fn cache_bytes(&self) -> usize {
        self.tags.len() * 4 + self.victim.len() + self.data.len() * 2
    }
}

// =============================================================================
// Hyperparameters & Shader Parameter Structs
// =============================================================================

#[derive(Debug, Clone)]
pub struct InklingHyperParams {
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub n_slots: usize,
    pub gate_rank: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub swa_window: usize,
    pub is_swa_phys: Vec<bool>,
    pub l_cache: usize,
    pub attn_res_block_size: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm_eps: f32,
    pub final_logit_softcapping: f32,
}

impl InklingHyperParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("inkling2_loop");
        let k = |suf: &str| format!("{arch}.{suf}");

        let n_phys = gguf.get_u32(&k("block_count")).unwrap_or(24) as usize;
        let core_start = gguf.get_u32(&k("loop.start")).unwrap_or(6) as usize;
        let core_end = gguf.get_u32(&k("loop.end")).unwrap_or(18) as usize;
        let n_passes = gguf.get_u32(&k("loop.count")).unwrap_or(3) as usize;
        let gate_rank = gguf.get_u32(&k("loop.gate_rank")).unwrap_or(64) as usize;
        let n_slots = if arch == "inkling2_loop" {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };

        let hidden = gguf.get_u32(&k("embedding_length")).unwrap_or(2304) as usize;
        let n_head = gguf
            .get_u32_array(&k("attention.head_count"))
            .and_then(|v| v.first().copied())
            .or_else(|| gguf.get_u32(&k("attention.head_count")))
            .unwrap_or(24) as usize;
        let n_head_kv = gguf
            .get_u32_array(&k("attention.head_count_kv"))
            .and_then(|v| v.first().copied())
            .or_else(|| gguf.get_u32(&k("attention.head_count_kv")))
            .unwrap_or(8) as usize;
        let head_dim = gguf.get_u32(&k("attention.key_length")).unwrap_or(128) as usize;
        let n_expert = gguf.get_u32(&k("expert_count")).unwrap_or(128) as usize;
        let n_expert_used = gguf.get_u32(&k("expert_used_count")).unwrap_or(8) as usize;
        let n_ff_exp = gguf
            .get_u32(&k("expert_feed_forward_length"))
            .or_else(|| gguf.get_u32(&k("feed_forward_length")))
            .unwrap_or(1152) as usize;

        let vocab_padded = gguf.get_u32(&k("vocab_size")).unwrap_or(201_024) as usize;
        let vocab_unpadded = gguf
            .get_u32(&k("vocab_size_unpadded"))
            .unwrap_or(200_058) as usize;

        let rms_eps = gguf
            .get_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let qk_clip = gguf.get_f32(&k("attention.qk_clip")).unwrap_or(22.627_417);
        let rel_len = gguf.get_u32(&k("attention.relative_length")).unwrap_or(16) as usize;
        let rel_extent = gguf
            .get_u32(&k("attention.relative_extent"))
            .unwrap_or(1024) as usize;
        let rel_clip = gguf.get_f32(&k("attention.relative_clip")).unwrap_or(8.0);
        let log_scale_floor = gguf
            .get_u32(&k("attention.log_scale_floor"))
            .unwrap_or(8192) as usize;
        let log_scale_alpha = gguf
            .get_f32(&k("attention.log_scale_alpha"))
            .unwrap_or(0.1);
        let swa_window = gguf
            .get_u32(&k("attention.sliding_window"))
            .unwrap_or(1024) as usize;
        let is_swa_phys = gguf
            .get_bool_array(&k("attention.sliding_window_pattern"))
            .unwrap_or_else(|| (0..n_phys).map(|i| i % 6 != 5).collect());
        let l_cache = gguf.get_u32(&k("shortconv.l_cache")).unwrap_or(4) as usize;
        let attn_res_block_size = gguf.get_u32(&k("attn_res.block_size")).unwrap_or(6) as usize;
        let situ_beta = gguf.get_f32(&k("activation.situ_beta")).unwrap_or(4.0);
        let situ_linear_beta = gguf
            .get_f32(&k("activation.situ_linear_beta"))
            .unwrap_or(25.0);
        let expert_weights_scale = gguf.get_f32(&k("expert_weights_scale")).unwrap_or(8.0);
        let final_logit_softcapping = gguf.get_f32(&k("final_logit_softcapping")).unwrap_or(30.0);

        if is_swa_phys.len() != n_phys {
            bail!(
                "inkling2: sliding_window_pattern len {} != block_count {n_phys}",
                is_swa_phys.len()
            );
        }

        Ok(Self {
            n_phys,
            core_start,
            core_end,
            n_passes,
            n_slots,
            gate_rank,
            hidden,
            n_head,
            n_head_kv,
            head_dim,
            q_dim: n_head * head_dim,
            kv_dim: n_head_kv * head_dim,
            n_expert,
            n_expert_used,
            n_ff_exp,
            vocab_padded,
            vocab_unpadded,
            rms_eps,
            qk_clip,
            rel_len,
            rel_extent,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            swa_window,
            is_swa_phys,
            l_cache,
            attn_res_block_size,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            expert_weights_norm_eps: 1e-20,
            final_logit_softcapping,
        })
    }

    /// Execution schedule of `(visit_slot, phys_layer, pass_idx)`.
    pub fn execution_schedule(&self) -> Vec<(usize, usize, usize)> {
        let mut sched = Vec::with_capacity(self.n_slots);
        let mut slot = 0usize;
        for ip in 0..self.core_start {
            sched.push((slot, ip, 0));
            slot += 1;
        }
        for pass in 0..self.n_passes {
            for ip in self.core_start..self.core_end {
                sched.push((slot, ip, pass));
                slot += 1;
            }
        }
        for ip in self.core_end..self.n_phys {
            sched.push((slot, ip, 0));
            slot += 1;
        }
        debug_assert_eq!(slot, self.n_slots);
        sched
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q4kGemvParams {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
    logit_scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkNormParams {
    t: u32,
    h: u32,
    eps: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMixParams {
    t: u32,
    h: u32,
    n_blocks: u32,
    n_queries: u32,
    inv_sqrt_h: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkLoopCtrlParams {
    t: u32,
    h: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkShortConvParams {
    t: u32,
    c: u32,
    head_dim: u32,
    has_dynamic: u32,
    inv_sqrt_n: f32,
    add_res: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkQkClipParams {
    t: u32,
    n_heads: u32,
    head_dim: u32,
    has_scale: u32,
    threshold: f32,
    apply_tau: u32,
    pos_start: u32,
    k_cap: u32,
    is_swa: u32,
    write_kv: u32,
    log_floor_inv: f32,
    log_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkVNormParams {
    t: u32,
    n_head_kv: u32,
    head_dim: u32,
    eps: f32,
    pos_start: u32,
    k_cap: u32,
    is_swa: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkAttnParams {
    t: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    pos_start: u32,
    k_cap: u32,
    is_swa: u32,
    swa_window: u32,
    rel_len: u32,
    rel_extent: u32,
    n_splits: u32,
    scale: f32,
    gate_is_fp16: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMatParams {
    m: u32,
    k: u32,
    t: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkRouterParams {
    t: u32,
    n_expert: u32,
    k_used: u32,
    weight_scale: f32,
    norm_eps: f32,
    has_bias: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkMoeParams {
    t: u32,
    k: u32,
    n_out: u32,
    k_used: u32,
    n_expert: u32,
    situ_beta: f32,
    situ_lb: f32,
    act_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkGroupBuildParams {
    total_slots: u32,
    n_expert: u32,
    tile_bt: u32,
    k_used: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkArgmaxParams {
    vocab_unpadded: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkShortlistLmParams {
    k_short: u32,
    h: u32,
    softcap: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkLmBatchParams {
    m: u32,
    k: u32,
    b: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InkArgmaxBatchParams {
    vocab_unpadded: u32,
    n_rows: u32,
    row_stride: u32,
    pad0: u32,
}

// =============================================================================
// Physical Layer Weight Layout (Zero-Copy Mapped per Physical Layer)
// =============================================================================

#[derive(Clone, Copy)]
struct InklingTensorLoc {
    off: usize,
    dtype: GgmlType,
}

struct InklingLoopWeights {
    msg_query: InklingTensorLoc,
    ctrl_down: [InklingTensorLoc; 4],
    ctrl_gain: [InklingTensorLoc; 4],
    ctrl_forget: [InklingTensorLoc; 4],
}

struct InklingPhysLayer {
    slice: MappedMetalSlice,
    is_swa: bool,
    attn_q: InklingTensorLoc,
    attn_k: InklingTensorLoc,
    attn_v: InklingTensorLoc,
    attn_output: InklingTensorLoc,
    attn_gate: InklingTensorLoc,
    attn_q_clip: InklingTensorLoc,
    attn_sink_proj: InklingTensorLoc,
    attn_rel: InklingTensorLoc,
    attn_rel_bias: InklingTensorLoc,
    attn_rel_clip: InklingTensorLoc,
    attn_k_conv: InklingTensorLoc,
    attn_v_conv: InklingTensorLoc,
    attn_post_conv: InklingTensorLoc,
    ffn_post_conv: InklingTensorLoc,
    // SWA vs Full-attention input norms & dynamic conv projections
    attn_norm: Option<InklingTensorLoc>,
    attn_q_inp_norm: Option<InklingTensorLoc>,
    attn_k_inp_norm: Option<InklingTensorLoc>,
    attn_v_inp_norm: Option<InklingTensorLoc>,
    attn_k_conv_proj: Option<InklingTensorLoc>,
    attn_v_conv_proj: Option<InklingTensorLoc>,
    // Attention residual queries
    attn_res_query: Option<InklingTensorLoc>,
    ffn_res_query: InklingTensorLoc,
    // MoE
    ffn_norm: InklingTensorLoc,
    ffn_gate_inp: InklingTensorLoc,
    exp_probs_b: Option<InklingTensorLoc>,
    ffn_gate_up_exps: InklingTensorLoc,
    ffn_down_exps: InklingTensorLoc,
    // Cross-pass loop controls (only for core_start..core_end)
    loop_w: Option<InklingLoopWeights>,
}

// =============================================================================
// Hybrid `GPU || ANE` Prefill Engine with 3x Middle-Loop Weight Reuse
// =============================================================================

fn is_ane_prefill_bucket(t_len: usize) -> bool {
    matches!(t_len, 128 | 256 | 512)
}

struct InklingAneScratch {
    b: usize,
    x_gate: AneSurface,
    y_gate: AneSurface,
    w_scratch: AneSurface,
    loop_w_gate: Vec<AneSurface>, // 12 persistent middle-layer IOSurfaces for 3x reuse!
    req_scratch: AneRequest,
    req_loop: Vec<AneRequest>,
    loop_populated: Vec<bool>,
}

struct InklingAnePrefill {
    rt: AneRuntime,
    bridge: AneBridgePipelines,
    n_middle: usize,
    k_dim: usize, // 2304
    n_dim: usize, // 3072
    programs: HashMap<usize, AneMatmulProgram>,
    scratch: Option<InklingAneScratch>,
}

impl InklingAnePrefill {
    fn try_new(ctx: &MetalContext, hp: &InklingHyperParams) -> Option<Self> {
        if !ane_prefill_enabled_from_env() {
            return None;
        }
        let rt = AneRuntime::new().ok()?;
        let bridge = AneBridgePipelines::from_context(ctx).ok()?;
        Some(Self {
            rt,
            bridge,
            n_middle: hp.core_end - hp.core_start,
            k_dim: hp.hidden,
            n_dim: hp.q_dim,
            programs: HashMap::new(),
            scratch: None,
        })
    }

    fn ensure_bucket(&mut self, device: &ProtocolObject<dyn MTLDevice>, b: usize) -> Result<()> {
        if !self.programs.contains_key(&b) {
            let prog = AneMatmulProgram::compile(&self.rt, b, self.k_dim, self.n_dim)?;
            self.programs.insert(b, prog);
        }
        let need_alloc = self.scratch.as_ref().is_none_or(|s| s.b != b);
        if need_alloc {
            self.scratch = None;
            let x_bytes = b * self.k_dim * 2;
            let w_bytes = self.n_dim * self.k_dim * 2;
            let y_bytes = b * self.n_dim * 2;

            let x_gate = AneSurface::new(device, x_bytes)?;
            let y_gate = AneSurface::new(device, y_bytes)?;
            let w_scratch = AneSurface::new(device, w_bytes)?;
            let req_scratch = AneRequest::new(&self.rt, &x_gate, &w_scratch, &y_gate)?;

            let mut loop_w_gate = Vec::with_capacity(self.n_middle);
            let mut req_loop = Vec::with_capacity(self.n_middle);
            for _ in 0..self.n_middle {
                let ws = AneSurface::new(device, w_bytes)?;
                let req = AneRequest::new(&self.rt, &x_gate, &ws, &y_gate)?;
                loop_w_gate.push(ws);
                req_loop.push(req);
            }

            self.scratch = Some(InklingAneScratch {
                b,
                x_gate,
                y_gate,
                w_scratch,
                loop_w_gate,
                req_scratch,
                req_loop,
                loop_populated: vec![false; self.n_middle],
            });
        } else if let Some(sc) = self.scratch.as_mut() {
            sc.loop_populated.fill(false);
        }
        Ok(())
    }

    fn release_scratch(&mut self) {
        self.scratch = None;
    }

    #[allow(dead_code)]
    fn scratch_bytes(&self) -> usize {
        let Some(sc) = &self.scratch else {
            return 0;
        };
        let mut total = sc.x_gate.aligned_bytes()
            + sc.y_gate.aligned_bytes()
            + sc.w_scratch.aligned_bytes();
        for w in &sc.loop_w_gate {
            total += w.aligned_bytes();
        }
        total
    }
}

// =============================================================================
// Per-Slot KV Cache + Short-Conv State + Scratch Buffers
// =============================================================================

struct InklingSlotState {
    is_swa: bool,
    k_cap: usize,
    k_cache: MtlBuffer, // FP16 [k_cap, n_head_kv, head_dim]
    v_cache: MtlBuffer, // FP16 [k_cap, n_head_kv, head_dim]
    // Persistent 3-slot F32 short-conv histories (chronological: [0]=t-3, [1]=t-2, [2]=t-1)
    k_hist: MtlBuffer,         // [3, kv_dim]
    v_hist: MtlBuffer,         // [3, kv_dim]
    attn_post_hist: MtlBuffer, // [3, hidden]
    ffn_post_hist: MtlBuffer,  // [3, hidden]
}

impl InklingSlotState {
    fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        is_swa: bool,
        max_seq: usize,
    ) -> Result<Self> {
        let k_cap = if is_swa {
            hp.swa_window + INKLING_DEFAULT_PREFILL_CHUNK
        } else {
            max_seq
        };
        let kv_bytes = k_cap * hp.kv_dim * 2;
        let hist_kv_bytes = (hp.l_cache - 1) * hp.kv_dim * 4;
        let hist_h_bytes = (hp.l_cache - 1) * hp.hidden * 4;

        let s = Self {
            is_swa,
            k_cap,
            k_cache: MtlBuffer::alloc(device, kv_bytes)?,
            v_cache: MtlBuffer::alloc(device, kv_bytes)?,
            k_hist: MtlBuffer::alloc(device, hist_kv_bytes)?,
            v_hist: MtlBuffer::alloc(device, hist_kv_bytes)?,
            attn_post_hist: MtlBuffer::alloc(device, hist_h_bytes)?,
            ffn_post_hist: MtlBuffer::alloc(device, hist_h_bytes)?,
        };
        s.zero_hists(hp);
        Ok(s)
    }

    fn zero_hists(&self, hp: &InklingHyperParams) {
        let kv_n = (hp.l_cache - 1) * hp.kv_dim;
        let h_n = (hp.l_cache - 1) * hp.hidden;
        self.k_hist.as_mut_slice::<f32>(kv_n).fill(0.0);
        self.v_hist.as_mut_slice::<f32>(kv_n).fill(0.0);
        self.attn_post_hist.as_mut_slice::<f32>(h_n).fill(0.0);
        self.ffn_post_hist.as_mut_slice::<f32>(h_n).fill(0.0);
    }

    fn kv_bytes(&self) -> usize {
        self.k_cache.len() + self.v_cache.len()
    }

    fn hist_bytes(&self) -> usize {
        self.k_hist.len() + self.v_hist.len() + self.attn_post_hist.len() + self.ffn_post_hist.len()
    }
}

struct InklingScratch {
    max_t: usize,
    act_elem_bytes: usize,       // 2 (BF16 prefill activations) or 4 (FP32 decode / opt-out)
    emb_bf16: MtlBuffer,         // [T, H] BF16
    cur: MtlBuffer,              // [T, H] F32 or BF16
    prelude: MtlBuffer,          // [T, H] F32 or BF16
    norm_blocks: MtlBuffer,      // [6, T, H] F32 or BF16 (completed block states, normalized)
    bank_norm_blocks: MtlBuffer, // [4, T, H] F32 or BF16 (previous pass bank normalized blocks)
    bank_out: MtlBuffer,         // [T, H] F32 or BF16 (previous pass output)
    messages: MtlBuffer,         // [4, T, H] F32 or BF16 (Q, K, V, FFN cross-pass messages)
    mixed: MtlBuffer,            // [3, T, H] F32 or BF16 (attn_res outputs)
    ctrl_cat: MtlBuffer,         // [3, T, 2*H] F32 or BF16
    ctrl_mid: MtlBuffer,         // [3, T, gate_rank] F32 or BF16
    ctrl_gain: MtlBuffer,        // [3, T, H] F32 or BF16
    ctrl_forget: MtlBuffer,      // [3, T, H] F32 or BF16
    inp_q_f32: MtlBuffer,        // [T, H] F32 or BF16
    inp_k_f32: MtlBuffer,        // [T, H] F32 or BF16
    inp_v_f32: MtlBuffer,        // [T, H] F32 or BF16
    inp_q_bf16: MtlBuffer,       // [T, H] BF16
    inp_k_bf16: MtlBuffer,       // [T, H] BF16
    inp_v_bf16: MtlBuffer,       // [T, H] BF16
    q_bf16: MtlBuffer,           // [T, q_dim] BF16
    q_f32: MtlBuffer,            // [T, q_dim] F32
    k_bf16: MtlBuffer,           // [T, kv_dim] BF16
    k_conv_f32: MtlBuffer,       // [T, kv_dim] F32
    v_bf16: MtlBuffer,           // [T, kv_dim] BF16
    v_conv_f32: MtlBuffer,       // [T, kv_dim] F32
    k_dyn_f32: MtlBuffer,        // [T, l_cache * n_head_kv] F32
    v_dyn_f32: MtlBuffer,        // [T, l_cache * n_head_kv] F32
    r_f32: MtlBuffer,            // [T, n_head * rel_len] F32
    sinks_f32: MtlBuffer,        // [T, n_head] F32
    gate_bf16: MtlBuffer,        // [T, q_dim] BF16
    attn_gated_bf16: MtlBuffer,  // [T, q_dim] BF16
    attn_o_bf16: MtlBuffer,      // [T, H] BF16
    ffn_inp: MtlBuffer,          // [T, H] F32 or BF16
    ffn_norm_bf16: MtlBuffer,    // [T, H] BF16
    router_logits: MtlBuffer,    // [T, n_expert] F32
    topk_ids: MtlBuffer,         // [T, k_used] u32
    topk_w: MtlBuffer,           // [T, k_used] F32
    moe_h: MtlBuffer,            // [T, k_used, n_ff_exp] F32 or BF16
    moe_out: MtlBuffer,          // [T, H] F32 or BF16
    // Grouped prefill MoE buffers (allocated when max_t >= 16)
    grp_sorted_slots: MtlBuffer, // [T * k_used] u32
    grp_sorted_toks: MtlBuffer,  // [T * k_used] u32
    grp_tile_expert: MtlBuffer,  // [max_tiles] u32
    grp_tile_start: MtlBuffer,   // [max_tiles] u32
    grp_tile_count: MtlBuffer,   // [max_tiles] u32
    grp_meta: MtlBuffer,         // [4] u32
    moe_y_slot: MtlBuffer,       // [T * k_used, H] F32 or BF16
    // Split-K attention buffers (for decode/verify T <= 16)
    part_o: MtlBuffer,  // [16, n_head, MAX_SPLITS, 128] F32
    part_ml: MtlBuffer, // [16, n_head, MAX_SPLITS, 2] F32
    // Transposed X buffer for iq_*_gemv_t2..4_xt
    xt_buf: MtlBuffer, // [4 * max(H, q_dim)] FP16
    // Short-vocab self-speculative lm_head batch hidden states `[MAX_SHORT_SPEC_K, H]` BF16 (36 KB)
    short_spec_h: MtlBuffer,
    // LM head logits & argmax
    logits: MtlBuffer,    // [MAX_VERIFY_T, vocab_padded] F32
    argmax_id: MtlBuffer, // [MAX_VERIFY_T] u32
}

impl InklingScratch {
    fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        max_t: usize,
        bf16_act: bool,
    ) -> Result<Self> {
        let h = hp.hidden;
        let qd = hp.q_dim;
        let kvd = hp.kv_dim;
        let total_slots = max_t * hp.n_expert_used;
        let max_tiles = hp.n_expert + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let logit_rows = INKLING_MAX_VERIFY_T;
        let eb = if bf16_act && max_t > INKLING_MAX_VERIFY_T {
            2usize
        } else {
            4usize
        };

        Ok(Self {
            max_t,
            act_elem_bytes: eb,
            emb_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            cur: MtlBuffer::alloc(device, max_t * h * eb)?,
            prelude: MtlBuffer::alloc(device, max_t * h * eb)?,
            norm_blocks: MtlBuffer::alloc(device, 6 * max_t * h * eb)?,
            bank_norm_blocks: MtlBuffer::alloc(device, 4 * max_t * h * eb)?,
            bank_out: MtlBuffer::alloc(device, max_t * h * eb)?,
            messages: MtlBuffer::alloc(device, 4 * max_t * h * eb)?,
            mixed: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            ctrl_cat: MtlBuffer::alloc(device, 3 * max_t * 2 * h * eb)?,
            ctrl_mid: MtlBuffer::alloc(device, 3 * max_t * hp.gate_rank * eb)?,
            ctrl_gain: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            ctrl_forget: MtlBuffer::alloc(device, 3 * max_t * h * eb)?,
            inp_q_f32: MtlBuffer::alloc(device, max_t * h * eb)?,
            inp_k_f32: MtlBuffer::alloc(device, max_t * h * eb)?,
            inp_v_f32: MtlBuffer::alloc(device, max_t * h * eb)?,
            inp_q_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            inp_k_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            inp_v_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            q_bf16: MtlBuffer::alloc(device, max_t * qd * 2)?,
            q_f32: MtlBuffer::alloc(device, max_t * qd * 4)?,
            k_bf16: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            k_conv_f32: MtlBuffer::alloc(device, max_t * kvd * 4)?,
            v_bf16: MtlBuffer::alloc(device, max_t * kvd * 2)?,
            v_conv_f32: MtlBuffer::alloc(device, max_t * kvd * 4)?,
            k_dyn_f32: MtlBuffer::alloc(device, max_t * hp.l_cache * hp.n_head_kv * 4)?,
            v_dyn_f32: MtlBuffer::alloc(device, max_t * hp.l_cache * hp.n_head_kv * 4)?,
            r_f32: MtlBuffer::alloc(device, max_t * hp.n_head * hp.rel_len * 4)?,
            sinks_f32: MtlBuffer::alloc(device, max_t * hp.n_head * 4)?,
            gate_bf16: MtlBuffer::alloc(device, max_t * qd * 2)?,
            attn_gated_bf16: MtlBuffer::alloc(device, max_t * qd * 2)?,
            attn_o_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            ffn_inp: MtlBuffer::alloc(device, max_t * h * eb)?,
            ffn_norm_bf16: MtlBuffer::alloc(device, max_t * h * 2)?,
            router_logits: MtlBuffer::alloc(device, max_t * hp.n_expert * 4)?,
            topk_ids: MtlBuffer::alloc(device, total_slots * 4)?,
            topk_w: MtlBuffer::alloc(device, total_slots * 4)?,
            moe_h: MtlBuffer::alloc(device, total_slots * hp.n_ff_exp * eb)?,
            moe_out: MtlBuffer::alloc(device, max_t * h * eb)?,
            grp_sorted_slots: MtlBuffer::alloc(device, total_slots.max(1) * 4)?,
            grp_sorted_toks: MtlBuffer::alloc(device, total_slots.max(1) * 4)?,
            grp_tile_expert: MtlBuffer::alloc(device, max_tiles.max(1) * 4)?,
            grp_tile_start: MtlBuffer::alloc(device, max_tiles.max(1) * 4)?,
            grp_tile_count: MtlBuffer::alloc(device, max_tiles.max(1) * 4)?,
            grp_meta: MtlBuffer::alloc(device, 16)?,
            moe_y_slot: MtlBuffer::alloc(device, (if max_t >= 16 { total_slots * h } else { 64 }) * eb)?,
            part_o: MtlBuffer::alloc(
                device,
                INKLING_MAX_VERIFY_T * hp.n_head * INKLING_MAX_ATTN_SPLITS * hp.head_dim * 4,
            )?,
            part_ml: MtlBuffer::alloc(
                device,
                INKLING_MAX_VERIFY_T * hp.n_head * INKLING_MAX_ATTN_SPLITS * 8,
            )?,
            xt_buf: MtlBuffer::alloc(device, 4 * qd.max(h) * 2)?,
            short_spec_h: MtlBuffer::alloc(device, INKLING_MAX_SHORT_SPEC_K * h * 2)?,
            logits: MtlBuffer::alloc(device, logit_rows * hp.vocab_padded * 4)?,
            argmax_id: MtlBuffer::alloc(device, INKLING_MAX_VERIFY_T * 4)?,
        })
    }

    fn total_bytes(&self) -> usize {
        self.emb_bf16.len()
            + self.cur.len()
            + self.prelude.len()
            + self.norm_blocks.len()
            + self.bank_norm_blocks.len()
            + self.bank_out.len()
            + self.messages.len()
            + self.mixed.len()
            + self.ctrl_cat.len()
            + self.ctrl_mid.len()
            + self.ctrl_gain.len()
            + self.ctrl_forget.len()
            + self.inp_q_f32.len()
            + self.inp_k_f32.len()
            + self.inp_v_f32.len()
            + self.inp_q_bf16.len()
            + self.inp_k_bf16.len()
            + self.inp_v_bf16.len()
            + self.q_bf16.len()
            + self.q_f32.len()
            + self.k_bf16.len()
            + self.k_conv_f32.len()
            + self.v_bf16.len()
            + self.v_conv_f32.len()
            + self.k_dyn_f32.len()
            + self.v_dyn_f32.len()
            + self.r_f32.len()
            + self.sinks_f32.len()
            + self.gate_bf16.len()
            + self.attn_gated_bf16.len()
            + self.attn_o_bf16.len()
            + self.ffn_inp.len()
            + self.ffn_norm_bf16.len()
            + self.router_logits.len()
            + self.topk_ids.len()
            + self.topk_w.len()
            + self.moe_h.len()
            + self.moe_out.len()
            + self.grp_sorted_slots.len()
            + self.grp_sorted_toks.len()
            + self.grp_tile_expert.len()
            + self.grp_tile_start.len()
            + self.grp_tile_count.len()
            + self.grp_meta.len()
            + self.moe_y_slot.len()
            + self.part_o.len()
            + self.part_ml.len()
            + self.xt_buf.len()
            + self.short_spec_h.len()
            + self.logits.len()
            + self.argmax_id.len()
    }
}

/// Optional verify-mode raw conv-input capture for 100% bit-exact rollback of all 48 short-conv slots.
struct InklingVerifyConvBuf {
    k_raw: Vec<MtlBuffer>,         // [n_slots] each [MAX_VERIFY_T, kv_dim] F32
    v_raw: Vec<MtlBuffer>,         // [n_slots] each [MAX_VERIFY_T, kv_dim] F32
    attn_post_raw: Vec<MtlBuffer>, // [n_slots] each [MAX_VERIFY_T, hidden] F32
    ffn_post_raw: Vec<MtlBuffer>,  // [n_slots] each [MAX_VERIFY_T, hidden] F32
}

impl InklingVerifyConvBuf {
    fn alloc(device: &ProtocolObject<dyn MTLDevice>, hp: &InklingHyperParams) -> Result<Self> {
        let kv_b = INKLING_MAX_VERIFY_T * hp.kv_dim * 4;
        let h_b = INKLING_MAX_VERIFY_T * hp.hidden * 4;
        let mut k_raw = Vec::with_capacity(hp.n_slots);
        let mut v_raw = Vec::with_capacity(hp.n_slots);
        let mut attn_post_raw = Vec::with_capacity(hp.n_slots);
        let mut ffn_post_raw = Vec::with_capacity(hp.n_slots);
        for _ in 0..hp.n_slots {
            k_raw.push(MtlBuffer::alloc(device, kv_b)?);
            v_raw.push(MtlBuffer::alloc(device, kv_b)?);
            attn_post_raw.push(MtlBuffer::alloc(device, h_b)?);
            ffn_post_raw.push(MtlBuffer::alloc(device, h_b)?);
        }
        Ok(Self {
            k_raw,
            v_raw,
            attn_post_raw,
            ffn_post_raw,
        })
    }
}

/// Mutable inference state for `Inkling-2-Mini` (48 logical KV + short-conv slots).
pub struct InklingState {
    pub max_seq: usize,
    pub seq_pos: usize,
    slots: Vec<InklingSlotState>,
    scratch: InklingScratch,
    verify_conv: Option<InklingVerifyConvBuf>,
}

impl InklingState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        max_seq: usize,
    ) -> Result<Self> {
        let sched = hp.execution_schedule();
        let mut slots = Vec::with_capacity(hp.n_slots);
        for &(_, phys, _) in &sched {
            slots.push(InklingSlotState::alloc(
                device,
                hp,
                hp.is_swa_phys[phys],
                max_seq,
            )?);
        }
        let scratch = InklingScratch::alloc(device, hp, INKLING_MAX_VERIFY_T, false)?;
        Ok(Self {
            max_seq,
            seq_pos: 0,
            slots,
            scratch,
            verify_conv: None,
        })
    }

    pub fn reset(&mut self, hp: &InklingHyperParams) {
        self.seq_pos = 0;
        for s in &self.slots {
            s.zero_hists(hp);
        }
    }

    fn ensure_scratch(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
        need_t: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let want_bf16_alloc = use_bf16_act && need_t > INKLING_MAX_VERIFY_T;
        if self.scratch.max_t < need_t || (!use_bf16_act && self.scratch.act_elem_bytes < 4) {
            let alloc_t = if !use_bf16_act && need_t <= INKLING_MAX_VERIFY_T {
                INKLING_MAX_VERIFY_T
            } else {
                need_t
            };
            self.scratch = InklingScratch::alloc(device, hp, alloc_t, want_bf16_alloc)?;
        }
        Ok(())
    }

    fn shrink_scratch_after_prefill(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
    ) -> Result<()> {
        if self.scratch.max_t > INKLING_MAX_VERIFY_T || self.scratch.act_elem_bytes < 4 {
            self.scratch = InklingScratch::alloc(device, hp, INKLING_MAX_VERIFY_T, false)?;
        }
        Ok(())
    }

    fn ensure_verify_conv(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &InklingHyperParams,
    ) -> Result<()> {
        if self.verify_conv.is_none() {
            self.verify_conv = Some(InklingVerifyConvBuf::alloc(device, hp)?);
        }
        Ok(())
    }

    pub fn kv_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.kv_bytes()).sum()
    }

    pub fn state_bytes(&self) -> usize {
        let kv: usize = self
            .slots
            .iter()
            .map(|s| s.kv_bytes() + s.hist_bytes())
            .sum();
        kv + self.scratch.total_bytes()
    }
}

// =============================================================================
// Quant Kernel Dispatch Helpers
// =============================================================================

fn iq_kernel_prefix(dtype: GgmlType) -> Result<&'static str> {
    match dtype {
        GgmlType::Q5_K => Ok("q5k"),
        GgmlType::Q6_K => Ok("q6k"),
        GgmlType::IQ4_XS => Ok("iq4xs"),
        GgmlType::IQ3_S => Ok("iq3s"),
        GgmlType::IQ3_XXS => Ok("iq3xxs"),
        GgmlType::IQ2_S => Ok("iq2s"),
        GgmlType::IQ2_XS => Ok("iq2xs"),
        GgmlType::IQ2_XXS => Ok("iq2xxs"),
        GgmlType::IQ1_M => Ok("iq1m"),
        other => bail!("No iq_gemv.metal kernel for GGML type {other:?}"),
    }
}

#[inline]
fn iq_t1_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::IQ2_XXS | GgmlType::Q6_K => (16, 64),
        GgmlType::IQ1_M => (32, 128),
        GgmlType::IQ2_S => (32, 256),
        _ => (16, 128),
    }
}

#[inline]
fn iq_t24_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::Q6_K => (8, 64),
        GgmlType::IQ2_S => (32, 256),
        _ => (16, 128),
    }
}

#[inline]
fn iq_smallb_rows_tgs(dtype: GgmlType) -> (usize, usize) {
    match dtype {
        GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ1_M => (32, 32),
        _ => (64, 128),
    }
}

fn moe_gu_prefix(dtype: GgmlType) -> Result<&'static str> {
    match dtype {
        GgmlType::IQ2_XXS => Ok("iq2xxs"),
        GgmlType::IQ2_XS => Ok("iq2xs"),
        GgmlType::IQ2_S => Ok("iq2s"),
        GgmlType::IQ1_S => Ok("iq1s"),
        GgmlType::IQ1_M => Ok("iq1m"),
        GgmlType::Q4_K => Ok("q4k"),
        GgmlType::Q5_K => Ok("q5k"),
        GgmlType::IQ4_XS => Ok("iq4xs"),
        GgmlType::Q6_K => Ok("q6k"),
        other => bail!("Unsupported MoE gate_up dtype {other:?}"),
    }
}

fn shortlist_lm_kernel_name(dtype: GgmlType) -> Option<&'static str> {
    match dtype {
        GgmlType::IQ4_XS => Some("ink_lm_head_shortlist_iq4xs"),
        GgmlType::Q4_K => Some("ink_lm_head_shortlist_q4k"),
        GgmlType::Q5_K => Some("ink_lm_head_shortlist_q5k"),
        GgmlType::Q6_K => Some("ink_lm_head_shortlist_q6k"),
        GgmlType::Q8_0 => Some("ink_lm_head_shortlist_q8_0"),
        GgmlType::IQ2_S => Some("ink_lm_head_shortlist_iq2s"),
        GgmlType::IQ2_XS => Some("ink_lm_head_shortlist_iq2xs"),
        GgmlType::IQ2_XXS => Some("ink_lm_head_shortlist_iq2xxs"),
        GgmlType::IQ1_M => Some("ink_lm_head_shortlist_iq1m"),
        GgmlType::IQ1_S => Some("ink_lm_head_shortlist_iq1s"),
        _ => None,
    }
}

/// Optional short-vocab self-speculative `lm_head` amortization step configuration.
#[derive(Clone, Copy)]
enum ShortSpecStep {
    None,
    Draft {
        step_idx: usize,
        snapshot_conv: bool,
        run_shortlist: bool,
        verify_batch_m: usize,
    },
}

// =============================================================================
// InklingEngine: Zero-Copy Weight Mapping + Forward Execution
// =============================================================================

pub struct InklingEngine {
    pub ctx: MetalContext,
    pub hp: InklingHyperParams,
    ssd: GgufSsdReader,
    embed_cache: Mutex<InklingEmbedCache>,
    tok_norm: MappedMetalSlice,
    output_weight: MappedMetalSlice,
    output_weight_dtype: GgmlType,
    output_norm: MappedMetalSlice,
    output_res_query: MappedMetalSlice,
    phys_layers: Vec<InklingPhysLayer>,
    iq_tables: MtlBuffer,
    shortlist_ids: MtlBuffer,
    shortlist_k: usize,
    ane: Mutex<Option<InklingAnePrefill>>,
    mapped_bytes: usize,
}

impl InklingEngine {
    pub fn load(gguf_path: &Path) -> Result<(Self, GgufFile)> {
        let gguf = GgufFile::open(gguf_path)?;
        let hp = InklingHyperParams::from_gguf(&gguf)?;

        let mut ctx = MetalContext::new()?;
        let cache_dir = default_inkling_shader_cache_dir();
        ctx.compile_library(INKLING_SHADER_SOURCES, cache_dir.as_deref())?;

        let iq_bytes = build_iq_tables_gpu_bytes();
        let iq_tables = MtlBuffer::from_slice(&ctx.device, &iq_bytes)?;

        let ssd = GgufSsdReader::open_path(gguf_path, gguf.data_start)?;
        let emb_info = gguf.tensor("token_embd.weight")?.clone();
        let embed_cache = Mutex::new(InklingEmbedCache::new(emb_info)?);

        let map_single = |name: &str| -> Result<(MappedMetalSlice, GgmlType)> {
            let t = gguf.tensor(name)?;
            let slice = gguf.map_range_metal(
                gguf.data_start + t.offset,
                t.n_bytes as usize,
                &ctx.device,
            )?;
            Ok((slice, t.dtype))
        };

        let (tok_norm, _) = map_single("token_embd_norm.weight")?;
        let (output_weight, output_weight_dtype) = map_single("output.weight")?;
        let (output_norm, _) = map_single("output_norm.weight")?;
        let (output_res_query, _) = map_single("output_res_query.weight")?;

        let mut mapped_bytes = tok_norm.byte_len
            + output_weight.byte_len
            + output_norm.byte_len
            + output_res_query.byte_len;

        // Zero-copy map each of the 24 physical layers as ONE contiguous Metal slice!
        let mut phys_layers = Vec::with_capacity(hp.n_phys);
        for i in 0..hp.n_phys {
            let prefix = format!("blk.{i}.");
            let mut min_off = u64::MAX;
            let mut max_end = 0u64;
            for name in &gguf.tensor_order {
                if name.starts_with(&prefix) {
                    let t = gguf.tensor(name)?;
                    min_off = min_off.min(t.offset);
                    max_end = max_end.max(t.offset + t.n_bytes);
                }
            }
            if min_off >= max_end {
                bail!("No tensors found for physical layer blk.{i}");
            }
            let span_bytes = (max_end - min_off) as usize;
            let slice = gguf.map_range_metal(gguf.data_start + min_off, span_bytes, &ctx.device)?;
            mapped_bytes += slice.byte_len;
            let slice_inner_off = slice.inner_offset;

            let loc = |suf: &str| -> Result<InklingTensorLoc> {
                let name = format!("blk.{i}.{suf}");
                let t = gguf.tensor(&name)?;
                Ok(InklingTensorLoc {
                    off: slice_inner_off + (t.offset - min_off) as usize,
                    dtype: t.dtype,
                })
            };
            let opt_loc = |suf: &str| -> Option<InklingTensorLoc> {
                let name = format!("blk.{i}.{suf}");
                let t = gguf.tensor(&name).ok()?;
                Some(InklingTensorLoc {
                    off: slice_inner_off + (t.offset - min_off) as usize,
                    dtype: t.dtype,
                })
            };

            let is_swa = hp.is_swa_phys[i];
            let loop_w = if i >= hp.core_start && i < hp.core_end {
                Some(InklingLoopWeights {
                    msg_query: loc("loop_msg_query.weight")?,
                    ctrl_down: [
                        loc("loop_q_ctrl_down.weight")?,
                        loc("loop_k_ctrl_down.weight")?,
                        loc("loop_v_ctrl_down.weight")?,
                        loc("loop_ffn_ctrl_down.weight")?,
                    ],
                    ctrl_gain: [
                        loc("loop_q_ctrl_gain.weight")?,
                        loc("loop_k_ctrl_gain.weight")?,
                        loc("loop_v_ctrl_gain.weight")?,
                        loc("loop_ffn_ctrl_gain.weight")?,
                    ],
                    ctrl_forget: [
                        loc("loop_q_ctrl_forget.weight")?,
                        loc("loop_k_ctrl_forget.weight")?,
                        loc("loop_v_ctrl_forget.weight")?,
                        loc("loop_ffn_ctrl_forget.weight")?,
                    ],
                })
            } else {
                None
            };

            phys_layers.push(InklingPhysLayer {
                slice,
                is_swa,
                attn_q: loc("attn_q.weight")?,
                attn_k: loc("attn_k.weight")?,
                attn_v: loc("attn_v.weight")?,
                attn_output: loc("attn_output.weight")?,
                attn_gate: loc("attn_gate.weight")?,
                attn_q_clip: loc("attn_q_clip.weight")?,
                attn_sink_proj: loc("attn_sink_proj.weight")?,
                attn_rel: loc("attn_rel.weight")?,
                attn_rel_bias: loc("attn_rel_bias.weight")?,
                attn_rel_clip: loc("attn_rel_clip.weight")?,
                attn_k_conv: loc("attn_k_conv.weight")?,
                attn_v_conv: loc("attn_v_conv.weight")?,
                attn_post_conv: loc("attn_post_conv.weight")?,
                ffn_post_conv: loc("ffn_post_conv.weight")?,
                attn_norm: if is_swa { Some(loc("attn_norm.weight")?) } else { None },
                attn_q_inp_norm: if !is_swa { Some(loc("attn_q_inp_norm.weight")?) } else { None },
                attn_k_inp_norm: if !is_swa { Some(loc("attn_k_inp_norm.weight")?) } else { None },
                attn_v_inp_norm: if !is_swa { Some(loc("attn_v_inp_norm.weight")?) } else { None },
                attn_k_conv_proj: if !is_swa { Some(loc("attn_k_conv_proj.weight")?) } else { None },
                attn_v_conv_proj: if !is_swa { Some(loc("attn_v_conv_proj.weight")?) } else { None },
                attn_res_query: opt_loc("attn_res_query.weight"),
                ffn_res_query: loc("ffn_res_query.weight")?,
                ffn_norm: loc("ffn_norm.weight")?,
                ffn_gate_inp: loc("ffn_gate_inp.weight")?,
                exp_probs_b: opt_loc("exp_probs_b.bias"),
                ffn_gate_up_exps: loc("ffn_gate_up_exps.weight")?,
                ffn_down_exps: loc("ffn_down_exps.weight")?,
                loop_w,
            });
        }

        // Build compact high-frequency shortlist (`0..~4080` + special IDs, sorted & deduped; 16 KB!)
        let mut init_specials: Vec<u32> = Vec::new();
        for key in [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.padding_token_id",
        ] {
            if let Some(id) = gguf.get_u32(key) {
                init_specials.push(id);
            }
        }
        let shortlist_vec = build_shortlist_ids(
            hp.vocab_unpadded,
            inkling_shortlist_k(hp.vocab_unpadded),
            &init_specials,
        );
        let shortlist_k = shortlist_vec.len();
        let shortlist_ids = MtlBuffer::from_slice(
            &ctx.device,
            if shortlist_vec.is_empty() {
                &[0u32]
            } else {
                shortlist_vec.as_slice()
            },
        )?;

        // Register mapped weights in MTLResidencySet for low-jitter Metal 3.1/4.0 decode!
        let mut res_bufs: Vec<&MtlBuffer> = Vec::with_capacity(phys_layers.len() + 6);
        res_bufs.push(&iq_tables);
        res_bufs.push(&shortlist_ids);
        res_bufs.push(&tok_norm.buf);
        res_bufs.push(&output_weight.buf);
        res_bufs.push(&output_norm.buf);
        res_bufs.push(&output_res_query.buf);
        for l in &phys_layers {
            res_bufs.push(&l.slice.buf);
        }
        ctx.register_resident(&res_bufs);

        let ane = Mutex::new(InklingAnePrefill::try_new(&ctx, &hp));

        Ok((
            Self {
                ctx,
                hp,
                ssd,
                embed_cache,
                tok_norm,
                output_weight,
                output_weight_dtype,
                output_norm,
                output_res_query,
                phys_layers,
                iq_tables,
                shortlist_ids,
                shortlist_k,
                ane,
                mapped_bytes,
            },
            gguf,
        ))
    }

    /// Refresh the GPU shortlist IDs buffer (e.g. once [`InklingTokenizer`] special IDs are resolved).
    pub fn set_shortlist_ids(&mut self, ids: &[u32]) -> Result<()> {
        if ids.is_empty() {
            self.shortlist_k = 0;
            return Ok(());
        }
        let buf = MtlBuffer::from_slice(&self.ctx.device, ids)?;
        self.ctx.register_resident(&[&buf]);
        self.shortlist_ids = buf;
        self.shortlist_k = ids.len();
        Ok(())
    }

    #[inline]
    pub fn supports_short_spec(&self) -> bool {
        self.shortlist_k > 0
            && self.hp.hidden.is_multiple_of(256)
            && shortlist_lm_kernel_name(self.output_weight_dtype).is_some()
    }

    #[inline]
    pub fn shortlist_k(&self) -> usize {
        self.shortlist_k
    }

    pub fn ane_prefill_active(&self) -> bool {
        self.ane.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    pub fn active_ram_bytes(&self, state: &InklingState) -> usize {
        let emb_c = self
            .embed_cache
            .lock()
            .map(|c| c.cache_bytes())
            .unwrap_or(0);
        self.mapped_bytes + self.iq_tables.len() + self.shortlist_ids.len() + emb_c + state.state_bytes()
    }

    // -------------------------------------------------------------------------
    // Kernel Dispatch Helpers
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_proj(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        if w_loc.dtype == GgmlType::Q8_0 {
            let p = InkMatParams {
                m: m as u32,
                k: k as u32,
                t: t_len as u32,
                pad0: 0,
            };
            if t_len >= INKLING_MMA_64X32_THRESHOLD {
                let pso = self.ctx.pipeline("ink_q8_0_gemm_bf16_64x32")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else if t_len >= 8 {
                let pso = self.ctx.pipeline("ink_q8_0_gemm_bf16")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline("ink_q8_0_gemv_bf16")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(8), t_len, 1),
                    (128, 1, 1),
                );
            }
            return Ok(());
        }

        let p = Q4kGemvParams {
            m: m as u32,
            n: k as u32,
            b: t_len as u32,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
        };
        if w_loc.dtype == GgmlType::Q4_K {
            let bufs = [(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)];
            if t_len == 1 {
                let pso = self.ctx.pipeline("q4k_gemv_t1")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            } else if t_len <= 4 {
                let pso = self.ctx.pipeline("q4k_gemv_t24")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (64, 1, 1),
                );
            } else if t_len <= 8 {
                let pso = self.ctx.pipeline("q4k_gemv_smallb_b8")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(16), 1, 1),
                    (32, 1, 1),
                );
            } else if t_len <= 16 {
                let pso = self.ctx.pipeline("q4k_gemv_smallb")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), 1, 1),
                    (32, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline("q4k_gemm_prefill")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &bufs,
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(64), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            }
            return Ok(());
        }

        let prefix = iq_kernel_prefix(w_loc.dtype)?;
        let bufs = [
            (x_buf, x_off),
            (w_buf, w_loc.off),
            (y_buf, y_off),
            (self.iq_tables.raw(), 0),
        ];
        if t_len == 1 {
            let (rows_tg, tgs) = iq_t1_rows_tgs(w_loc.dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemv_t1"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if (2..=4).contains(&t_len) {
            let (rows_tg, tgs) = iq_t24_rows_tgs(w_loc.dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemv_t{t_len}"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if t_len <= 16 {
            let (sb_rows, sb_tgs) = iq_smallb_rows_tgs(w_loc.dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemv_smallb"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(sb_rows), 1, 1),
                (sb_tgs, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_gemm_prefill"))?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(64), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bf16_mat_f32(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        t_len: usize,
    ) -> Result<()> {
        let p = InkMatParams {
            m: m as u32,
            k: k as u32,
            t: t_len as u32,
            pad0: 0,
        };
        if t_len >= INKLING_MMA_64X32_THRESHOLD {
            let pso = self.ctx.pipeline("ink_bf16_gemm_f32_64x32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(64), 1),
                (128, 1, 1),
            );
        } else if t_len >= 8 {
            let pso = self.ctx.pipeline("ink_bf16_gemm_f32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("ink_bf16_gemv_f32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, 0), (w_buf, w_loc.off), (y_buf, 0)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(4), t_len, 1),
                (64, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_f32_mat_act_off(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        k: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let p = InkMatParams {
            m: m as u32,
            k: k as u32,
            t: t_len as u32,
            pad0: 0,
        };
        if use_bf16_act {
            if t_len >= INKLING_MMA_64X32_THRESHOLD {
                let pso = self.ctx.pipeline("ink_f32_gemm_bf16_to_bf16_64x32")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else {
                let pso = self.ctx.pipeline("ink_f32_gemm_bf16_to_bf16")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                    &[(3, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            }
        } else if t_len >= INKLING_MMA_64X32_THRESHOLD {
            let pso = self.ctx.pipeline("ink_f32_gemm_f32_in_64x32")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(64), 1),
                (128, 1, 1),
            );
        } else if t_len >= 8 {
            let pso = self.ctx.pipeline("ink_f32_gemm_f32_in")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), t_len.div_ceil(32), 1),
                (128, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("ink_f32_gemv_f32_in")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[(x_buf, x_off), (w_buf, w_loc.off), (y_buf, y_off)],
                &[(3, bytemuck::bytes_of(&p))],
                (m, t_len, 1),
                (32, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_f32_mat_act(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_loc: InklingTensorLoc,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
        k: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        self.encode_f32_mat_act_off(
            enc,
            x_buf,
            0,
            w_buf,
            w_loc,
            y_buf,
            0,
            m,
            k,
            t_len,
            use_bf16_act,
        )
    }

    /// Run Q, K, V cross-pass loop controllers concurrently in 4 barriered stages instead of 12!
    #[allow(clippy::too_many_arguments)]
    fn encode_loop_control_qkv_parallel(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        loop_w: &InklingLoopWeights,
        cur_srcs: [(&ProtocolObject<dyn MTLBuffer>, usize); 3],
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let hp = &self.hp;
        let eb = if use_bf16_act { 2usize } else { 4usize };
        let tok_act_bytes = t_len * hp.hidden * eb;
        let cat_stride = 2 * tok_act_bytes;
        let mid_stride = t_len * hp.gate_rank * eb;
        let cp = InkLoopCtrlParams {
            t: t_len as u32,
            h: hp.hidden as u32,
            pad0: 0,
            pad1: 0,
        };
        let pso_cat = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_concat_norm_bf16"
        } else {
            "ink_loop_ctrl_concat_norm"
        })?;
        for j in 0..3 {
            MetalContext::dispatch_1d(
                enc,
                pso_cat,
                &[
                    cur_srcs[j],
                    (sc.messages.raw(), j * tok_act_bytes),
                    (sc.ctrl_cat.raw(), j * cat_stride),
                ],
                &[(3, bytemuck::bytes_of(&cp))],
                (t_len, 1, 1),
                (256, 1, 1),
            );
        }
        MetalContext::barrier_all(enc);

        for j in 0..3 {
            self.encode_f32_mat_act_off(
                enc,
                sc.ctrl_cat.raw(),
                j * cat_stride,
                w_buf,
                loop_w.ctrl_down[j],
                sc.ctrl_mid.raw(),
                j * mid_stride,
                hp.gate_rank,
                2 * hp.hidden,
                t_len,
                use_bf16_act,
            )?;
        }
        MetalContext::barrier_all(enc);

        for j in 0..3 {
            self.encode_f32_mat_act_off(
                enc,
                sc.ctrl_mid.raw(),
                j * mid_stride,
                w_buf,
                loop_w.ctrl_gain[j],
                sc.ctrl_gain.raw(),
                j * tok_act_bytes,
                hp.hidden,
                hp.gate_rank,
                t_len,
                use_bf16_act,
            )?;
            self.encode_f32_mat_act_off(
                enc,
                sc.ctrl_mid.raw(),
                j * mid_stride,
                w_buf,
                loop_w.ctrl_forget[j],
                sc.ctrl_forget.raw(),
                j * tok_act_bytes,
                hp.hidden,
                hp.gate_rank,
                t_len,
                use_bf16_act,
            )?;
        }
        MetalContext::barrier_all(enc);

        let pso_app = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_apply_bf16"
        } else {
            "ink_loop_ctrl_apply"
        })?;
        let total = t_len * hp.hidden;
        let outs = [sc.inp_q_f32.raw(), sc.inp_k_f32.raw(), sc.inp_v_f32.raw()];
        for j in 0..3 {
            MetalContext::dispatch_1d(
                enc,
                pso_app,
                &[
                    cur_srcs[j],
                    (sc.messages.raw(), j * tok_act_bytes),
                    (sc.ctrl_gain.raw(), j * tok_act_bytes),
                    (sc.ctrl_forget.raw(), j * tok_act_bytes),
                    (outs[j], 0),
                ],
                &[(5, bytemuck::bytes_of(&cp))],
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        }
        MetalContext::barrier_all(enc);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_loop_control(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        loop_w: &InklingLoopWeights,
        ctrl_idx: usize,
        cur_buf: &ProtocolObject<dyn MTLBuffer>,
        cur_off: usize,
        msg_off: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let hp = &self.hp;
        let cp = InkLoopCtrlParams {
            t: t_len as u32,
            h: hp.hidden as u32,
            pad0: 0,
            pad1: 0,
        };
        let pso_cat = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_concat_norm_bf16"
        } else {
            "ink_loop_ctrl_concat_norm"
        })?;
        MetalContext::dispatch_1d(
            enc,
            pso_cat,
            &[
                (cur_buf, cur_off),
                (sc.messages.raw(), msg_off),
                (sc.ctrl_cat.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&cp))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        self.encode_f32_mat_act(
            enc,
            sc.ctrl_cat.raw(),
            w_buf,
            loop_w.ctrl_down[ctrl_idx],
            sc.ctrl_mid.raw(),
            hp.gate_rank,
            2 * hp.hidden,
            t_len,
            use_bf16_act,
        )?;
        MetalContext::barrier_all(enc);

        self.encode_f32_mat_act(
            enc,
            sc.ctrl_mid.raw(),
            w_buf,
            loop_w.ctrl_gain[ctrl_idx],
            sc.ctrl_gain.raw(),
            hp.hidden,
            hp.gate_rank,
            t_len,
            use_bf16_act,
        )?;
        self.encode_f32_mat_act(
            enc,
            sc.ctrl_mid.raw(),
            w_buf,
            loop_w.ctrl_forget[ctrl_idx],
            sc.ctrl_forget.raw(),
            hp.hidden,
            hp.gate_rank,
            t_len,
            use_bf16_act,
        )?;
        MetalContext::barrier_all(enc);

        let pso_app = self.ctx.pipeline(if use_bf16_act {
            "ink_loop_ctrl_apply_bf16"
        } else {
            "ink_loop_ctrl_apply"
        })?;
        let total = t_len * hp.hidden;
        MetalContext::dispatch_1d(
            enc,
            pso_app,
            &[
                (cur_buf, cur_off),
                (sc.messages.raw(), msg_off),
                (sc.ctrl_gain.raw(), 0),
                (sc.ctrl_forget.raw(), 0),
                (out_buf, 0),
            ],
            &[(5, bytemuck::bytes_of(&cp))],
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_act_to_bf16_off(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let p = InkNormParams {
            t: t_len as u32,
            h: self.hp.hidden as u32,
            eps: self.hp.rms_eps,
            pad0: 0,
        };
        let pso = self.ctx.pipeline(if use_bf16_act {
            "ink_rms_norm_bf16_to_bf16"
        } else {
            "ink_rms_norm_f32_to_bf16"
        })?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(x_buf, x_off), (w_buf, w_off), (y_buf, y_off)],
            &[(3, bytemuck::bytes_of(&p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rms_norm_act_to_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        self.encode_rms_norm_act_to_bf16_off(
            enc,
            x_buf,
            x_off,
            w_buf,
            w_off,
            y_buf,
            0,
            t_len,
            use_bf16_act,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        norm_blocks: &ProtocolObject<dyn MTLBuffer>,
        cur_buf: &ProtocolObject<dyn MTLBuffer>,
        query_buf: &ProtocolObject<dyn MTLBuffer>,
        query_off: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        n_blocks: usize,
        n_queries: usize,
        t_len: usize,
        use_bf16_act: bool,
    ) -> Result<()> {
        let p = InkMixParams {
            t: t_len as u32,
            h: self.hp.hidden as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            inv_sqrt_h: 1.0f32 / (self.hp.hidden as f32).sqrt(),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let pso = self.ctx.pipeline(if use_bf16_act {
            "ink_attn_res_mix_bf16"
        } else {
            "ink_attn_res_mix"
        })?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[
                (norm_blocks, 0),
                (cur_buf, 0),
                (query_buf, query_off),
                (out_buf, 0),
            ],
            &[(4, bytemuck::bytes_of(&p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_copy_f32(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        bytes: usize,
    ) {
        let blit = cb
            .blitCommandEncoder()
            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                src, src_off, dst, dst_off, bytes,
            );
        }
        blit.endEncoding();
    }

    // -------------------------------------------------------------------------
    // Core Forward Pass (Prefill, Decode T=1, and Speculative Verify T=2..16)
    // -------------------------------------------------------------------------

    /// Run a forward pass over `tokens` starting at `state.seq_pos`.
    /// - `compute_logits`:
    ///   - `0`: skip LM head (non-final prefill chunk)
    ///   - `1`: compute logits for the LAST token only (standard decode / final prefill chunk)
    ///   - `t_len`: compute logits for ALL `t_len` tokens (speculative verification)
    /// - `verify_mode`: when `true`, short-conv histories are NOT overwritten in-place;
    ///   instead raw pre-conv inputs are saved so `commit_verify_conv(state, n_keep)` advances
    ///   every slot's conv history by the exact accepted prefix `n_keep`!
    /// - `greedy_argmax`: when `true` and `compute_logits == 1`, computes GPU argmax and returns
    ///   `Some(best_tok)` with zero 800 KB logits transfer!
    pub fn forward_tokens(
        &self,
        state: &mut InklingState,
        tokens: &[u32],
        compute_logits: usize,
        verify_mode: bool,
        greedy_argmax: bool,
    ) -> Result<Option<u32>> {
        self.forward_tokens_ex(
            state,
            tokens,
            compute_logits,
            verify_mode,
            greedy_argmax,
            ShortSpecStep::None,
        )
    }

    /// Execute one sequential trunk step inside a short-vocab self-speculative mini-burst (`T=1`).
    ///
    /// - When `snapshot_conv` is true (`step_idx == 0`), snapshots all 48 short-conv histories into
    ///   rows `0..3` of `state.verify_conv` via a single GPU blit encoder before the trunk runs.
    /// - Updates all 48 short-conv histories in-place for the next sequential step AND captures each
    ///   slot's raw pre-conv inputs into row `3 + step_idx` of `state.verify_conv` for 0-ULP rollback.
    /// - Stores the final normalized hidden state into `sc.short_spec_h[step_idx, H]`.
    /// - If `verify_batch_m > 0`, fuses the batched `M = verify_batch_m` full-vocab `lm_head` +
    ///   per-row GPU argmax directly into this command buffer!
    /// - Otherwise, if `run_shortlist` is true, runs ONLY the `K_short` row-indexed shortlist
    ///   `lm_head` + shortlist GPU argmax (`~50x` less DRAM bandwidth than full vocab!).
    #[allow(clippy::too_many_arguments)]
    fn forward_short_spec_step(
        &self,
        state: &mut InklingState,
        token: u32,
        step_idx: usize,
        snapshot_conv: bool,
        run_shortlist: bool,
        verify_batch_m: usize,
    ) -> Result<()> {
        self.forward_tokens_ex(
            state,
            &[token],
            1,
            false,
            false,
            ShortSpecStep::Draft {
                step_idx,
                snapshot_conv,
                run_shortlist,
                verify_batch_m,
            },
        )?;
        Ok(())
    }

    fn forward_tokens_ex(
        &self,
        state: &mut InklingState,
        tokens: &[u32],
        compute_logits: usize,
        verify_mode: bool,
        greedy_argmax: bool,
        short_spec: ShortSpecStep,
    ) -> Result<Option<u32>> {
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(None);
        }
        if state.seq_pos + t_len > state.max_seq {
            bail!(
                "Inkling sequence length {} exceeds max_seq {}",
                state.seq_pos + t_len,
                state.max_seq
            );
        }
        if verify_mode && t_len > INKLING_MAX_VERIFY_T {
            bail!("verify_mode supports at most {INKLING_MAX_VERIFY_T} tokens (got {t_len})");
        }
        let short_spec_step_idx = match short_spec {
            ShortSpecStep::None => None,
            ShortSpecStep::Draft { step_idx, .. } => {
                if t_len != 1 || verify_mode {
                    bail!("ShortSpecStep::Draft requires t_len == 1 and verify_mode == false");
                }
                if step_idx >= INKLING_MAX_SHORT_SPEC_K {
                    bail!(
                        "ShortSpecStep step_idx {step_idx} >= max {INKLING_MAX_SHORT_SPEC_K}"
                    );
                }
                Some(step_idx)
            }
        };

        let use_bf16_act = t_len > 8 && inkling_prefill_bf16_enabled();
        state.ensure_scratch(&self.ctx.device, &self.hp, t_len, use_bf16_act)?;
        if verify_mode || short_spec_step_idx.is_some() {
            state.ensure_verify_conv(&self.ctx.device, &self.hp)?;
        }

        // 1. Gather BF16 token embeddings via zero-RAM SSD reader + hot cache
        {
            let mut emb_cache = self
                .embed_cache
                .lock()
                .map_err(|_| anyhow!("InklingEmbedCache mutex poisoned"))?;
            let emb_dst = state.scratch.emb_bf16.as_mut_slice::<u16>(t_len * self.hp.hidden);
            emb_cache.gather_bf16(&self.ssd, tokens, emb_dst)?;
        }

        let pos_start = state.seq_pos;
        let hp = &self.hp;
        let h = hp.hidden;
        let act_elem_bytes = if use_bf16_act { 2usize } else { 4usize };
        let tok_act_bytes = t_len * h * act_elem_bytes;
        let sched = hp.execution_schedule();

        // Check if Hybrid GPU || ANE Prefill is eligible for this chunk
        let mut ane_guard = self
            .ane
            .lock()
            .map_err(|_| anyhow!("InklingAnePrefill mutex poisoned"))?;
        let use_ane = !verify_mode
            && short_spec_step_idx.is_none()
            && is_ane_prefill_bucket(t_len)
            && ane_guard.is_some();
        if use_ane {
            if let Some(ane) = ane_guard.as_mut() {
                ane.ensure_bucket(&self.ctx.device, t_len)?;
            }
        }

        // Track block residual stack depth (`n_blocks` in `sc.norm_blocks` and `bank_n_blocks` in `sc.bank_norm_blocks`).
        let mut n_blocks = 0usize;
        let mut prelude_n_blocks = 0usize;
        let mut bank_n_blocks = 0usize;

        let sc = &state.scratch;
        let verify_conv = state.verify_conv.as_ref();

        // Open initial CB (optionally snapshotting all 48 short-conv histories on short_spec step 0!)
        let mut cb = self.ctx.new_command_buffer();
        if matches!(
            short_spec,
            ShortSpecStep::Draft {
                snapshot_conv: true,
                ..
            }
        ) {
            let vc = verify_conv.expect("verify_conv allocated for short_spec");
            let kv_hist_bytes = (hp.l_cache - 1) * hp.kv_dim * 4;
            let h_hist_bytes = (hp.l_cache - 1) * hp.hidden * 4;
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for (slot_idx, slot) in state.slots.iter().enumerate() {
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.k_hist.raw(),
                        0,
                        vc.k_raw[slot_idx].raw(),
                        0,
                        kv_hist_bytes,
                    );
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.v_hist.raw(),
                        0,
                        vc.v_raw[slot_idx].raw(),
                        0,
                        kv_hist_bytes,
                    );
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.attn_post_hist.raw(),
                        0,
                        vc.attn_post_raw[slot_idx].raw(),
                        0,
                        h_hist_bytes,
                    );
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        slot.ffn_post_hist.raw(),
                        0,
                        vc.ffn_post_raw[slot_idx].raw(),
                        0,
                        h_hist_bytes,
                    );
                }
            }
            blit.endEncoding();
        }
        let mut enc = MetalContext::new_concurrent_encoder(&cb);
        {
            let norm_p = InkNormParams {
                t: t_len as u32,
                h: h as u32,
                eps: hp.rms_eps,
                pad0: 0,
            };
            let pso = self.ctx.pipeline(if use_bf16_act {
                "ink_rms_norm_bf16_to_bf16"
            } else {
                "ink_rms_norm_bf16_to_f32"
            })?;
            MetalContext::dispatch_1d(
                &enc,
                pso,
                &[
                    (sc.emb_bf16.raw(), 0),
                    (self.tok_norm.buf.raw(), self.tok_norm.inner_offset),
                    (sc.cur.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_p))],
                (t_len, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
        }

        let pso_unit_norm = self.ctx.pipeline(if use_bf16_act {
            "ink_rms_norm_unit_bf16"
        } else {
            "ink_rms_norm_unit_f32"
        })?;
        let pso_conv_bf16 = self.ctx.pipeline("ink_short_conv_bf16")?;
        let pso_conv_bf16_to_bf16 = self.ctx.pipeline("ink_short_conv_bf16_to_bf16")?;
        let pso_conv_f32 = self.ctx.pipeline("ink_short_conv_f32")?;
        let pso_hist_bf16 = self.ctx.pipeline("ink_short_conv_update_hist_bf16")?;
        let pso_hist_f32 = self.ctx.pipeline("ink_short_conv_update_hist_f32")?;
        let pso_bf16_to_f32 = self.ctx.pipeline("ink_bf16_to_f32_vec")?;
        let pso_copy_f32 = self.ctx.pipeline("ink_copy_f32_vec")?;
        let pso_q_clip = self.ctx.pipeline("ink_q_clip_bf16_to_f32")?;
        let pso_k_clip = self.ctx.pipeline("ink_k_clip_and_cache")?;
        let pso_v_norm = self.ctx.pipeline("ink_v_norm_and_cache")?;
        let pso_r_clip = self.ctx.pipeline("ink_rel_clip_f32")?;
        let pso_attn_1pass = self.ctx.pipeline("ink_attn_single_pass")?;
        let pso_attn_part = self.ctx.pipeline("ink_attn_splitk_part")?;
        let pso_attn_red = self.ctx.pipeline("ink_attn_splitk_reduce")?;
        let pso_router_mat = self.ctx.pipeline("ink_f32_gemv_bf16_in")?;
        let pso_router_gemm = self.ctx.pipeline("ink_f32_gemm_bf16_in")?;
        let pso_router_gemm_64 = self.ctx.pipeline("ink_f32_gemm_bf16_in_64x32")?;
        let pso_router_topk = self.ctx.pipeline("ink_moe_router_topk8")?;
        let pso_grp_build = self.ctx.pipeline("ink_moe_build_groups")?;
        let pso_moe_wsum = self.ctx.pipeline("ink_moe_weighted_sum")?;

        let mut prev_pass = 0usize;
        let mut entered_core = false;

        for (visit_idx, &(slot_idx, phys, pass)) in sched.iter().enumerate() {
            // Handle prelude snapshot & pass transitions (`inkling2-loop.cpp:92-105`)
            if !entered_core && phys == hp.core_start && pass == 0 {
                entered_core = true;
                prelude_n_blocks = n_blocks;
                enc.endEncoding();
                Self::encode_copy_f32(&cb, sc.cur.raw(), 0, sc.prelude.raw(), 0, tok_act_bytes);
                enc = MetalContext::new_concurrent_encoder(&cb);
            } else if pass > prev_pass {
                // Previous pass just finished:
                // `bank = blocks[prelude_n_blocks + 1 .. n_blocks]`
                // `bank_out = cur`
                // `cur = prelude`
                // `blocks = prelude_blocks`
                bank_n_blocks = n_blocks.saturating_sub(prelude_n_blocks + 1);
                enc.endEncoding();
                if bank_n_blocks > 0 {
                    Self::encode_copy_f32(
                        &cb,
                        sc.norm_blocks.raw(),
                        (prelude_n_blocks + 1) * tok_act_bytes,
                        sc.bank_norm_blocks.raw(),
                        0,
                        bank_n_blocks * tok_act_bytes,
                    );
                }
                Self::encode_copy_f32(&cb, sc.cur.raw(), 0, sc.bank_out.raw(), 0, tok_act_bytes);
                Self::encode_copy_f32(&cb, sc.prelude.raw(), 0, sc.cur.raw(), 0, tok_act_bytes);
                enc = MetalContext::new_concurrent_encoder(&cb);
                n_blocks = prelude_n_blocks;
                prev_pass = pass;
            }

            let layer = &self.phys_layers[phys];
            let slot = &state.slots[slot_idx];
            let w_raw = layer.slice.buf.raw();
            let is_swa = layer.is_swa;
            let has_loop = pass > 0;
            let loop_w = if has_loop {
                layer.loop_w.as_ref()
            } else {
                None
            };

            // 1. If pass > 0, compute 4 cross-pass messages `[Q, K, V, FFN]` from previous pass bank!
            if let Some(lw) = loop_w {
                self.encode_mix(
                    &enc,
                    sc.bank_norm_blocks.raw(),
                    sc.bank_out.raw(),
                    w_raw,
                    lw.msg_query.off,
                    sc.messages.raw(),
                    bank_n_blocks,
                    4,
                    t_len,
                    use_bf16_act,
                )?;
                MetalContext::barrier_all(&enc);
            }

            // 2. Attention inputs (`inkling2.cpp:369-395`)
            let mut q_src_raw = sc.cur.raw();
            let mut q_src_off = 0usize;
            let mut k_src_raw = sc.cur.raw();
            let mut k_src_off = 0usize;
            let mut v_src_raw = sc.cur.raw();
            let mut v_src_off = 0usize;

            if let Some(res_q) = layer.attn_res_query {
                let n_q = if is_swa { 1 } else { 3 };
                self.encode_mix(
                    &enc,
                    sc.norm_blocks.raw(),
                    sc.cur.raw(),
                    w_raw,
                    res_q.off,
                    sc.mixed.raw(),
                    n_blocks,
                    n_q,
                    t_len,
                    use_bf16_act,
                )?;
                MetalContext::barrier_all(&enc);
                q_src_raw = sc.mixed.raw();
                q_src_off = 0;
                if is_swa {
                    k_src_raw = sc.mixed.raw();
                    k_src_off = 0;
                    v_src_raw = sc.mixed.raw();
                    v_src_off = 0;
                } else {
                    k_src_raw = sc.mixed.raw();
                    k_src_off = tok_act_bytes;
                    v_src_raw = sc.mixed.raw();
                    v_src_off = 2 * tok_act_bytes;
                }
            }

            if let Some(lw) = loop_w {
                self.encode_loop_control_qkv_parallel(
                    &enc,
                    sc,
                    w_raw,
                    lw,
                    [
                        (q_src_raw, q_src_off),
                        (k_src_raw, k_src_off),
                        (v_src_raw, v_src_off),
                    ],
                    t_len,
                    use_bf16_act,
                )?;
                q_src_raw = sc.inp_q_f32.raw();
                q_src_off = 0;
                k_src_raw = sc.inp_k_f32.raw();
                k_src_off = 0;
                v_src_raw = sc.inp_v_f32.raw();
                v_src_off = 0;
            }

            // RMSNorm -> BF16 inputs for Q/K/V projections
            let (q_bf_raw, k_bf_raw, v_bf_raw) = if is_swa && has_loop {
                let nw = layer.attn_norm.expect("SWA attn_norm");
                self.encode_rms_norm_act_to_bf16(&enc, q_src_raw, q_src_off, w_raw, nw.off, sc.inp_q_bf16.raw(), t_len, use_bf16_act)?;
                self.encode_rms_norm_act_to_bf16(&enc, k_src_raw, k_src_off, w_raw, nw.off, sc.inp_k_bf16.raw(), t_len, use_bf16_act)?;
                self.encode_rms_norm_act_to_bf16(&enc, v_src_raw, v_src_off, w_raw, nw.off, sc.inp_v_bf16.raw(), t_len, use_bf16_act)?;
                (sc.inp_q_bf16.raw(), sc.inp_k_bf16.raw(), sc.inp_v_bf16.raw())
            } else if is_swa {
                let nw = layer.attn_norm.expect("SWA attn_norm");
                self.encode_rms_norm_act_to_bf16(&enc, q_src_raw, q_src_off, w_raw, nw.off, sc.inp_q_bf16.raw(), t_len, use_bf16_act)?;
                (sc.inp_q_bf16.raw(), sc.inp_q_bf16.raw(), sc.inp_q_bf16.raw())
            } else {
                let nq = layer.attn_q_inp_norm.expect("full attn_q_inp_norm");
                let nk = layer.attn_k_inp_norm.expect("full attn_k_inp_norm");
                let nv = layer.attn_v_inp_norm.expect("full attn_v_inp_norm");
                self.encode_rms_norm_act_to_bf16(&enc, q_src_raw, q_src_off, w_raw, nq.off, sc.inp_q_bf16.raw(), t_len, use_bf16_act)?;
                self.encode_rms_norm_act_to_bf16(&enc, k_src_raw, k_src_off, w_raw, nk.off, sc.inp_k_bf16.raw(), t_len, use_bf16_act)?;
                self.encode_rms_norm_act_to_bf16(&enc, v_src_raw, v_src_off, w_raw, nv.off, sc.inp_v_bf16.raw(), t_len, use_bf16_act)?;
                (sc.inp_q_bf16.raw(), sc.inp_k_bf16.raw(), sc.inp_v_bf16.raw())
            };
            MetalContext::barrier_all(&enc);

            // 3. Q, K, V, R, Sink, Dynamic Conv Taps + Attn Gate (with Hybrid GPU || ANE 3x-reuse option!)
            let can_ane_gate = use_ane
                && AneBridgePipelines::supports_ggml_type(layer.attn_gate.dtype);

            let (gate_raw_buf, gate_is_fp16): (&ProtocolObject<dyn MTLBuffer>, u32) = if can_ane_gate {
                let ane = ane_guard.as_mut().expect("ANE prefill active");
                let is_mid = phys >= hp.core_start && phys < hp.core_end;
                let mid_idx = phys.saturating_sub(hp.core_start);
                let ane_sc = ane.scratch.as_mut().expect("ANE scratch allocated");

                // Stage A (in current CB): slice X_q BF16 -> FP16, and dequantize `attn_gate`
                // ONLY if prelude/tail OR first pass (pass == 0) of middle layer!
                // On passes 1 & 2 of middle layers: ZERO GPU DEQUANT (3x weight reuse)!
                ane.bridge.encode_bf16_to_fp16_tile(
                    &enc,
                    &sc.inp_q_bf16,
                    0,
                    ane_sc.x_gate.mtl_buf(),
                    t_len,
                    h,
                    0,
                    h,
                );
                let need_dequant = !is_mid || !ane_sc.loop_populated[mid_idx];
                if need_dequant {
                    let dst_w = if is_mid {
                        ane_sc.loop_w_gate[mid_idx].mtl_buf()
                    } else {
                        ane_sc.w_scratch.mtl_buf()
                    };
                    ane.bridge.encode_dequant_ggml_tile(
                        &enc,
                        layer.attn_gate.dtype,
                        &layer.slice.buf,
                        layer.attn_gate.off,
                        Some(&self.iq_tables),
                        dst_w,
                        hp.q_dim,
                        h,
                        0,
                        0,
                        hp.q_dim,
                        h,
                    )?;
                    if is_mid {
                        ane_sc.loop_populated[mid_idx] = true;
                    }
                }
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal CB failed in Inkling ANE gate prep (slot {slot_idx}): {}",
                        err.localizedDescription()
                    );
                }

                // Stage B: CONCURRENTLY execute ANE `attn_gate` while Metal GPU executes
                // `attn_q`, `attn_k`, `attn_v`, `attn_rel`, `attn_sink_proj`, `k/v_conv_proj`,
                // `k/v_conv`, `q/k/r clip`, and `v_norm`!
                let prog = ane.programs.get(&t_len).expect("ANE program compiled");
                let req = if is_mid {
                    &ane_sc.req_loop[mid_idx]
                } else {
                    &ane_sc.req_scratch
                };

                std::thread::scope(|s| -> Result<()> {
                    let ane_handle = s.spawn(|| prog.eval(req));

                    let cb_gpu = self.ctx.new_command_buffer();
                    let enc_gpu = MetalContext::new_concurrent_encoder(&cb_gpu);
                    self.encode_qkv_r_sink_conv_clip(
                        &enc_gpu,
                        sc,
                        slot,
                        verify_conv,
                        slot_idx,
                        layer,
                        q_bf_raw,
                        k_bf_raw,
                        v_bf_raw,
                        t_len,
                        pos_start,
                        false, // skip GPU attn_gate — ANE computes it concurrently!
                        verify_mode,
                        None,
                        pso_conv_bf16,
                        pso_hist_bf16,
                        pso_bf16_to_f32,
                        pso_q_clip,
                        pso_k_clip,
                        pso_v_norm,
                        pso_r_clip,
                    )?;
                    enc_gpu.endEncoding();
                    cb_gpu.commit();
                    crate::metal::wait_command_buffer(&cb_gpu);
                    if let Some(err) = cb_gpu.error() {
                        bail!(
                            "Metal CB failed in Inkling GPU||ANE QKVR (slot {slot_idx}): {}",
                            err.localizedDescription()
                        );
                    }

                    ane_handle
                        .join()
                        .map_err(|_| anyhow!("ANE attn_gate thread panicked (slot {slot_idx})"))?
                        .with_context(|| format!("ANE attn_gate eval failed (slot {slot_idx})"))
                })?;

                // Stage C: Open fresh CB for Attention (reading ANE's zero-copy FP16 y_gate!) -> MoE
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
                (ane_sc.y_gate.mtl_buf().raw(), 1u32)
            } else {
                self.encode_qkv_r_sink_conv_clip(
                    &enc,
                    sc,
                    slot,
                    verify_conv,
                    slot_idx,
                    layer,
                    q_bf_raw,
                    k_bf_raw,
                    v_bf_raw,
                    t_len,
                    pos_start,
                    true, // compute GPU attn_gate
                    verify_mode,
                    short_spec_step_idx,
                    pso_conv_bf16,
                    pso_hist_bf16,
                    pso_bf16_to_f32,
                    pso_q_clip,
                    pso_k_clip,
                    pso_v_norm,
                    pso_r_clip,
                )?;
                (sc.gate_bf16.raw(), 0u32)
            };

            // 4. NoPE GQA Relative-Position Bias + Sink Attention + Fused Sigmoid Gate -> sc.attn_gated_bf16
            let eff_keys = if is_swa {
                (pos_start + t_len).min(hp.swa_window)
            } else {
                pos_start + t_len
            };
            let n_splits = if t_len <= 16 && eff_keys > 256 {
                (eff_keys / 128).clamp(2, INKLING_MAX_ATTN_SPLITS)
            } else {
                1
            };
            let attn_p = InkAttnParams {
                t: t_len as u32,
                n_head: hp.n_head as u32,
                n_head_kv: hp.n_head_kv as u32,
                head_dim: hp.head_dim as u32,
                pos_start: pos_start as u32,
                k_cap: slot.k_cap as u32,
                is_swa: u32::from(is_swa),
                swa_window: hp.swa_window as u32,
                rel_len: hp.rel_len as u32,
                rel_extent: hp.rel_extent as u32,
                n_splits: n_splits as u32,
                scale: 1.0f32 / (hp.head_dim as f32).sqrt(),
                gate_is_fp16,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            if n_splits == 1 {
                let gqa_ratio = hp.n_head / hp.n_head_kv;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_1pass,
                    &[
                        (sc.q_f32.raw(), 0),
                        (slot.k_cache.raw(), 0),
                        (slot.v_cache.raw(), 0),
                        (sc.r_f32.raw(), 0),
                        (w_raw, layer.attn_rel_bias.off),
                        (sc.sinks_f32.raw(), 0),
                        (gate_raw_buf, 0),
                        (sc.attn_gated_bf16.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&attn_p))],
                    (hp.n_head_kv, t_len, 1),
                    (32, gqa_ratio, 1),
                );
            } else {
                let gqa_ratio = hp.n_head / hp.n_head_kv;
                let max_t_tile = (12 / gqa_ratio.max(1)).clamp(1, 4);
                let t_tile = t_len.min(max_t_tile);
                MetalContext::dispatch_3d(
                    &enc,
                    pso_attn_part,
                    &[
                        (sc.q_f32.raw(), 0),
                        (slot.k_cache.raw(), 0),
                        (slot.v_cache.raw(), 0),
                        (sc.r_f32.raw(), 0),
                        (w_raw, layer.attn_rel_bias.off),
                        (sc.sinks_f32.raw(), 0),
                        (sc.part_o.raw(), 0),
                        (sc.part_ml.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&attn_p))],
                    (hp.n_head_kv, n_splits, t_len.div_ceil(t_tile)),
                    (32, gqa_ratio, t_tile),
                );
                MetalContext::barrier_all(&enc);
                MetalContext::dispatch_2d(
                    &enc,
                    pso_attn_red,
                    &[
                        (sc.part_o.raw(), 0),
                        (sc.part_ml.raw(), 0),
                        (gate_raw_buf, 0),
                        (sc.attn_gated_bf16.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&attn_p))],
                    (hp.n_head, t_len, 1),
                    (32, 1, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            // 5. Output projection `attn_output` -> `attn_post_conv` + block residual update (`inkling2.cpp:452-466`)
            self.encode_quant_proj(
                &enc,
                sc.attn_gated_bf16.raw(),
                0,
                w_raw,
                layer.attn_output,
                sc.attn_o_bf16.raw(),
                0,
                h,
                hp.q_dim,
                t_len,
            )?;
            MetalContext::barrier_all(&enc);

            let is_block_start = phys % hp.attn_res_block_size == 0;
            if is_block_start {
                // Push normalized `inpSA` (= `sc.cur`) onto `sc.norm_blocks[n_blocks]` BEFORE replacing `cur`!
                let norm_p = InkNormParams {
                    t: t_len as u32,
                    h: h as u32,
                    eps: 1e-6,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_unit_norm,
                    &[
                        (sc.cur.raw(), 0),
                        (sc.norm_blocks.raw(), n_blocks * tok_act_bytes),
                    ],
                    &[(2, bytemuck::bytes_of(&norm_p))],
                    (t_len, 1, 1),
                    (256, 1, 1),
                );
                n_blocks += 1;
            }

            // `attn_post_conv`: if `!is_block_start`, fuse `+ inpSA` (`sc.cur`) into `sc.ffn_inp`!
            // If `is_block_start`, write directly to `sc.ffn_inp` with `add_res = 0`!
            let post_p = InkShortConvParams {
                t: t_len as u32,
                c: h as u32,
                head_dim: hp.head_dim as u32,
                has_dynamic: 0,
                inv_sqrt_n: 1.0f32 / ((hp.l_cache + 1) as f32).sqrt(),
                add_res: u32::from(!is_block_start),
                pad0: 0,
                pad1: 0,
            };
            if use_bf16_act {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_conv_bf16_to_bf16,
                    &[
                        (sc.attn_o_bf16.raw(), 0),
                        (w_raw, layer.attn_post_conv.off),
                        (slot.attn_post_hist.raw(), 0),
                        (sc.cur.raw(), 0),
                        (sc.ffn_inp.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&post_p))],
                    (h.div_ceil(32), t_len.div_ceil(4), 1),
                    (32, 4, 1),
                );
            } else {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_conv_bf16,
                    &[
                        (sc.attn_o_bf16.raw(), 0),
                        (w_raw, layer.attn_post_conv.off),
                        (sc.k_dyn_f32.raw(), 0), // unused when has_dynamic==0
                        (slot.attn_post_hist.raw(), 0),
                        (sc.cur.raw(), 0),
                        (sc.ffn_inp.raw(), 0),
                    ],
                    &[(6, bytemuck::bytes_of(&post_p))],
                    (h.div_ceil(32), t_len.div_ceil(4), 1),
                    (32, 4, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            if verify_mode {
                let vc = verify_conv.expect("verify_conv allocated");
                let n_el = (t_len * h) as u32;
                MetalContext::dispatch_1d(
                    &enc,
                    pso_bf16_to_f32,
                    &[(sc.attn_o_bf16.raw(), 0), (vc.attn_post_raw[slot_idx].raw(), 0)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    ((n_el as usize).div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
            } else {
                MetalContext::dispatch_1d(
                    &enc,
                    pso_hist_bf16,
                    &[(sc.attn_o_bf16.raw(), 0), (slot.attn_post_hist.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&post_p))],
                    (h.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                if let Some(s_idx) = short_spec_step_idx {
                    let vc = verify_conv.expect("verify_conv allocated for short_spec");
                    let n_el = h as u32;
                    let dst_off = ((hp.l_cache - 1) + s_idx) * h * 4;
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_bf16_to_f32,
                        &[(sc.attn_o_bf16.raw(), 0), (vc.attn_post_raw[slot_idx].raw(), dst_off)],
                        &[(2, bytemuck::bytes_of(&n_el))],
                        (h.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                }
            }
            MetalContext::barrier_all(&enc);

            // 6. MoE FFN (`inkling2.cpp:470-496`)
            self.encode_mix(
                &enc,
                sc.norm_blocks.raw(),
                sc.ffn_inp.raw(),
                w_raw,
                layer.ffn_res_query.off,
                sc.mixed.raw(),
                n_blocks,
                1,
                t_len,
                use_bf16_act,
            )?;
            MetalContext::barrier_all(&enc);

            let ffn_ctrl_raw = if let Some(lw) = loop_w {
                self.encode_loop_control(
                    &enc,
                    sc,
                    w_raw,
                    lw,
                    3,
                    sc.mixed.raw(),
                    0,
                    3 * tok_act_bytes,
                    sc.inp_q_f32.raw(),
                    t_len,
                    use_bf16_act,
                )?;
                sc.inp_q_f32.raw()
            } else {
                sc.mixed.raw()
            };

            self.encode_rms_norm_act_to_bf16(
                &enc,
                ffn_ctrl_raw,
                0,
                w_raw,
                layer.ffn_norm.off,
                sc.ffn_norm_bf16.raw(),
                t_len,
                use_bf16_act,
            )?;
            MetalContext::barrier_all(&enc);

            // 6a. Router matmul (`ffn_gate_inp`) + top-8 selection (`sigmoid` + `exp_probs_b` + norm + scale=8.0)
            let rmat_p = InkMatParams {
                m: hp.n_expert as u32,
                k: h as u32,
                t: t_len as u32,
                pad0: 0,
            };
            if t_len >= INKLING_MMA_64X32_THRESHOLD {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_router_gemm_64,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_inp.off),
                        (sc.router_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rmat_p))],
                    (hp.n_expert.div_ceil(32), t_len.div_ceil(64), 1),
                    (128, 1, 1),
                );
            } else if t_len >= 8 {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_router_gemm,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_inp.off),
                        (sc.router_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rmat_p))],
                    (hp.n_expert.div_ceil(32), t_len.div_ceil(32), 1),
                    (128, 1, 1),
                );
            } else {
                MetalContext::dispatch_2d(
                    &enc,
                    pso_router_mat,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_inp.off),
                        (sc.router_logits.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&rmat_p))],
                    (hp.n_expert.div_ceil(4), t_len, 1),
                    (64, 1, 1),
                );
            }
            MetalContext::barrier_all(&enc);

            let (bias_off, has_bias) = match layer.exp_probs_b {
                Some(b) => (b.off, 1u32),
                None => (layer.ffn_norm.off, 0u32), // dummy valid offset when has_bias==0
            };
            let rtop_p = InkRouterParams {
                t: t_len as u32,
                n_expert: hp.n_expert as u32,
                k_used: hp.n_expert_used as u32,
                weight_scale: hp.expert_weights_scale,
                norm_eps: hp.expert_weights_norm_eps,
                has_bias,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_router_topk,
                &[
                    (sc.router_logits.raw(), 0),
                    (w_raw, bias_off),
                    (sc.topk_ids.raw(), 0),
                    (sc.topk_w.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&rtop_p))],
                (t_len, 1, 1),
                (32, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 6b. MoE `ffn_gate_up_exps` (fused SiTU) + `ffn_down_exps`
            let gu_prefix = moe_gu_prefix(layer.ffn_gate_up_exps.dtype)?;
            let dn_prefix = match layer.ffn_down_exps.dtype {
                GgmlType::Q2_0 => "q2_0",
                GgmlType::IQ4_NL => "iq4nl",
                other => bail!("Unsupported MoE down dtype {other:?} in blk.{phys}"),
            };

            let gu_p = InkMoeParams {
                t: t_len as u32,
                k: h as u32,
                n_out: hp.n_ff_exp as u32,
                k_used: hp.n_expert_used as u32,
                n_expert: hp.n_expert as u32,
                situ_beta: hp.situ_beta,
                situ_lb: hp.situ_linear_beta,
                act_bf16: u32::from(use_bf16_act),
            };
            let dn_p = InkMoeParams {
                t: t_len as u32,
                k: hp.n_ff_exp as u32,
                n_out: h as u32,
                k_used: hp.n_expert_used as u32,
                n_expert: hp.n_expert as u32,
                situ_beta: hp.situ_beta,
                situ_lb: hp.situ_linear_beta,
                act_bf16: u32::from(use_bf16_act),
            };

            if t_len >= 16 {
                // Prefill Grouped Batched MoE MMA GEMM:
                // Dual `BM=64, BN=32` (`cnt >= 48`) + `32x32` fallback (`rem < 48`), concurrent!
                let total_slots = t_len * hp.n_expert_used;
                let max_tiles_32 = hp.n_expert + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
                let max_tiles_64 = total_slots / INKLING_MMA_64X32_THRESHOLD;
                let grp_p = InkGroupBuildParams {
                    total_slots: total_slots as u32,
                    n_expert: hp.n_expert as u32,
                    tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
                    k_used: hp.n_expert_used as u32,
                };
                MetalContext::dispatch_1d(
                    &enc,
                    pso_grp_build,
                    &[
                        (sc.topk_ids.raw(), 0),
                        (sc.grp_sorted_slots.raw(), 0),
                        (sc.grp_sorted_toks.raw(), 0),
                        (sc.grp_tile_expert.raw(), 0),
                        (sc.grp_tile_start.raw(), 0),
                        (sc.grp_tile_count.raw(), 0),
                        (sc.grp_meta.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                let gu_bufs = [
                    (sc.ffn_norm_bf16.raw(), 0),
                    (w_raw, layer.ffn_gate_up_exps.off),
                    (self.iq_tables.raw(), 0),
                    (sc.grp_sorted_slots.raw(), 0),
                    (sc.grp_sorted_toks.raw(), 0),
                    (sc.grp_tile_expert.raw(), 0),
                    (sc.grp_tile_start.raw(), 0),
                    (sc.grp_tile_count.raw(), 0),
                    (sc.grp_meta.raw(), 0),
                    (sc.moe_h.raw(), 0),
                ];
                let pso_gu = self
                    .ctx
                    .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_grouped"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_gu,
                    &gu_bufs,
                    &[(10, bytemuck::bytes_of(&gu_p))],
                    (hp.n_ff_exp.div_ceil(16), max_tiles_32, 1),
                    (128, 1, 1),
                );
                if max_tiles_64 > 0 {
                    let pso_gu_64 = self
                        .ctx
                        .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_grouped_64x32"))?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_gu_64,
                        &gu_bufs,
                        &[(10, bytemuck::bytes_of(&gu_p))],
                        (hp.n_ff_exp.div_ceil(16), max_tiles_64, 1),
                        (128, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);

                let dn_bufs = [
                    (sc.moe_h.raw(), 0),
                    (w_raw, layer.ffn_down_exps.off),
                    (sc.grp_sorted_slots.raw(), 0),
                    (sc.grp_tile_expert.raw(), 0),
                    (sc.grp_tile_start.raw(), 0),
                    (sc.grp_tile_count.raw(), 0),
                    (sc.grp_meta.raw(), 0),
                    (sc.moe_y_slot.raw(), 0),
                ];
                let pso_dn = self
                    .ctx
                    .pipeline(&format!("ink_moe_down_{dn_prefix}_grouped"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_dn,
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(32), max_tiles_32, 1),
                    (128, 1, 1),
                );
                if max_tiles_64 > 0 {
                    let pso_dn_64 = self
                        .ctx
                        .pipeline(&format!("ink_moe_down_{dn_prefix}_grouped_64x32"))?;
                    MetalContext::dispatch_2d(
                        &enc,
                        pso_dn_64,
                        &dn_bufs,
                        &[(8, bytemuck::bytes_of(&dn_p))],
                        (h.div_ceil(32), max_tiles_64, 1),
                        (128, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);

                MetalContext::dispatch_2d(
                    &enc,
                    pso_moe_wsum,
                    &[
                        (sc.moe_y_slot.raw(), 0),
                        (sc.topk_w.raw(), 0),
                        (sc.moe_out.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(32), t_len.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::barrier_all(&enc);
            } else {
                // Decode / Small-batch (`T = 1..15`)
                let pso_gu = self
                    .ctx
                    .pipeline(&format!("ink_moe_gu_situ_{gu_prefix}_decode"))?;
                MetalContext::dispatch_3d(
                    &enc,
                    pso_gu,
                    &[
                        (sc.ffn_norm_bf16.raw(), 0),
                        (w_raw, layer.ffn_gate_up_exps.off),
                        (self.iq_tables.raw(), 0),
                        (sc.topk_ids.raw(), 0),
                        (sc.moe_h.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&gu_p))],
                    (hp.n_ff_exp.div_ceil(8), hp.n_expert_used, t_len),
                    (64, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                let pso_dn = self
                    .ctx
                    .pipeline(&format!("ink_moe_down_{dn_prefix}_decode"))?;
                MetalContext::dispatch_2d(
                    &enc,
                    pso_dn,
                    &[
                        (sc.moe_h.raw(), 0),
                        (w_raw, layer.ffn_down_exps.off),
                        (sc.topk_ids.raw(), 0),
                        (sc.topk_w.raw(), 0),
                        (sc.moe_out.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&dn_p))],
                    (h.div_ceil(8), t_len, 1),
                    (64, 1, 1),
                );
                MetalContext::barrier_all(&enc);
            }

            // 6c. `ffn_post_conv` + fused residual add `ffn_inp + ffn_out` -> `sc.cur`
            let fpost_p = InkShortConvParams {
                t: t_len as u32,
                c: h as u32,
                head_dim: hp.head_dim as u32,
                has_dynamic: 0,
                inv_sqrt_n: 1.0f32 / ((hp.l_cache + 1) as f32).sqrt(),
                add_res: 1,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_2d(
                &enc,
                if use_bf16_act {
                    pso_conv_bf16_to_bf16
                } else {
                    pso_conv_f32
                },
                &[
                    (sc.moe_out.raw(), 0),
                    (w_raw, layer.ffn_post_conv.off),
                    (slot.ffn_post_hist.raw(), 0),
                    (sc.ffn_inp.raw(), 0),
                    (sc.cur.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&fpost_p))],
                (h.div_ceil(32), t_len.div_ceil(4), 1),
                (32, 4, 1),
            );
            MetalContext::barrier_all(&enc);

            if verify_mode {
                let vc = verify_conv.expect("verify_conv allocated");
                if use_bf16_act {
                    let n_el = (t_len * h) as u32;
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_bf16_to_f32,
                        &[(sc.moe_out.raw(), 0), (vc.ffn_post_raw[slot_idx].raw(), 0)],
                        &[(2, bytemuck::bytes_of(&n_el))],
                        ((n_el as usize).div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                    MetalContext::barrier_all(&enc);
                } else {
                    enc.endEncoding();
                    Self::encode_copy_f32(
                        &cb,
                        sc.moe_out.raw(),
                        0,
                        vc.ffn_post_raw[slot_idx].raw(),
                        0,
                        tok_act_bytes,
                    );
                    enc = MetalContext::new_concurrent_encoder(&cb);
                }
            } else {
                MetalContext::dispatch_1d(
                    &enc,
                    if use_bf16_act {
                        pso_hist_bf16
                    } else {
                        pso_hist_f32
                    },
                    &[(sc.moe_out.raw(), 0), (slot.ffn_post_hist.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&fpost_p))],
                    (h.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                if let Some(s_idx) = short_spec_step_idx {
                    let vc = verify_conv.expect("verify_conv allocated for short_spec");
                    let n_el = h as u32;
                    let dst_off = ((hp.l_cache - 1) + s_idx) * h * 4;
                    MetalContext::dispatch_1d(
                        &enc,
                        pso_copy_f32,
                        &[(sc.moe_out.raw(), 0), (vc.ffn_post_raw[slot_idx].raw(), dst_off)],
                        &[(2, bytemuck::bytes_of(&n_el))],
                        (h.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);
            }

            // Periodic CB split during non-ANE long prefills to keep macOS GPU watchdog happy
            if !use_ane && t_len >= 128 && (visit_idx + 1) % 8 == 0 && visit_idx + 1 < sched.len() {
                enc.endEncoding();
                cb.commit();
                crate::metal::wait_command_buffer(&cb);
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal CB failed during Inkling prefill (slot {slot_idx}): {}",
                        err.localizedDescription()
                    );
                }
                cb = self.ctx.new_command_buffer();
                enc = MetalContext::new_concurrent_encoder(&cb);
            }
        }

        // 7. Final Output Mix + Norm + Softcapped LM Head (`inkling2.cpp:501-532`)
        let mut argmax_computed = false;
        if compute_logits > 0 {
            self.encode_mix(
                &enc,
                sc.norm_blocks.raw(),
                sc.cur.raw(),
                self.output_res_query.buf.raw(),
                self.output_res_query.inner_offset,
                sc.mixed.raw(),
                n_blocks,
                1,
                t_len,
                use_bf16_act,
            )?;
            MetalContext::barrier_all(&enc);

            match short_spec {
                ShortSpecStep::Draft {
                    step_idx,
                    run_shortlist,
                    verify_batch_m,
                    ..
                } => {
                    let h_off = step_idx * h * 2;
                    self.encode_rms_norm_act_to_bf16_off(
                        &enc,
                        sc.mixed.raw(),
                        0,
                        self.output_norm.buf.raw(),
                        self.output_norm.inner_offset,
                        sc.short_spec_h.raw(),
                        h_off,
                        1,
                        false,
                    )?;
                    MetalContext::barrier_all(&enc);

                    if verify_batch_m > 0 {
                        self.encode_lm_head_from(
                            &enc,
                            sc.short_spec_h.raw(),
                            0,
                            sc.logits.raw(),
                            verify_batch_m,
                        )?;
                        MetalContext::barrier_all(&enc);
                        self.encode_argmax_batch(
                            &enc,
                            sc.logits.raw(),
                            sc.argmax_id.raw(),
                            verify_batch_m,
                        )?;
                    } else if run_shortlist {
                        self.encode_lm_head_shortlist(
                            &enc,
                            sc.short_spec_h.raw(),
                            h_off,
                            sc.logits.raw(),
                            self.shortlist_ids.raw(),
                            self.shortlist_k,
                        )?;
                        MetalContext::barrier_all(&enc);
                        self.encode_argmax_shortlist(
                            &enc,
                            sc.logits.raw(),
                            self.shortlist_ids.raw(),
                            sc.argmax_id.raw(),
                            self.shortlist_k,
                        )?;
                    }
                }
                ShortSpecStep::None => {
                    let (logit_rows, src_off_bytes) = if compute_logits == 1 {
                        (1usize, (t_len - 1) * h * act_elem_bytes)
                    } else {
                        (compute_logits.min(t_len), 0usize)
                    };

                    self.encode_rms_norm_act_to_bf16(
                        &enc,
                        sc.mixed.raw(),
                        src_off_bytes,
                        self.output_norm.buf.raw(),
                        self.output_norm.inner_offset,
                        sc.ffn_norm_bf16.raw(),
                        logit_rows,
                        use_bf16_act,
                    )?;
                    MetalContext::barrier_all(&enc);

                    self.encode_lm_head(&enc, sc, logit_rows)?;
                    MetalContext::barrier_all(&enc);

                    if greedy_argmax && logit_rows == 1 {
                        let ap = InkArgmaxParams {
                            vocab_unpadded: hp.vocab_unpadded as u32,
                            pad0: 0,
                            pad1: 0,
                            pad2: 0,
                        };
                        let pso_am = self.ctx.pipeline("ink_argmax_f32")?;
                        MetalContext::dispatch_1d(
                            &enc,
                            pso_am,
                            &[(sc.logits.raw(), 0), (sc.argmax_id.raw(), 0)],
                            &[(2, bytemuck::bytes_of(&ap))],
                            (1, 1, 1),
                            (256, 1, 1),
                        );
                        argmax_computed = true;
                    }
                }
            }
        }

        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in Inkling forward: {}",
                err.localizedDescription()
            );
        }

        if !verify_mode {
            state.seq_pos += t_len;
        }

        if argmax_computed {
            let best = state.scratch.argmax_id.as_slice::<u32>(1)[0];
            Ok(Some(best))
        } else {
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qkv_r_sink_conv_clip(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        slot: &InklingSlotState,
        verify_conv: Option<&InklingVerifyConvBuf>,
        slot_idx: usize,
        layer: &InklingPhysLayer,
        q_bf_raw: &ProtocolObject<dyn MTLBuffer>,
        k_bf_raw: &ProtocolObject<dyn MTLBuffer>,
        v_bf_raw: &ProtocolObject<dyn MTLBuffer>,
        t_len: usize,
        pos_start: usize,
        run_gpu_gate: bool,
        verify_mode: bool,
        short_spec_step_idx: Option<usize>,
        pso_conv_bf16: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_hist_bf16: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_bf16_to_f32: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_q_clip: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_k_clip: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_v_norm: &ProtocolObject<dyn MTLComputePipelineState>,
        pso_r_clip: &ProtocolObject<dyn MTLComputePipelineState>,
    ) -> Result<()> {
        let hp = &self.hp;
        let w_raw = layer.slice.buf.raw();
        let is_swa = layer.is_swa;

        // Concurrent Q, K, V, R, Sink, Dynamic Conv Taps, and (optionally) Gate!
        self.encode_quant_proj(enc, q_bf_raw, 0, w_raw, layer.attn_q, sc.q_bf16.raw(), 0, hp.q_dim, hp.hidden, t_len)?;
        self.encode_quant_proj(enc, k_bf_raw, 0, w_raw, layer.attn_k, sc.k_bf16.raw(), 0, hp.kv_dim, hp.hidden, t_len)?;
        self.encode_quant_proj(enc, v_bf_raw, 0, w_raw, layer.attn_v, sc.v_bf16.raw(), 0, hp.kv_dim, hp.hidden, t_len)?;
        self.encode_bf16_mat_f32(enc, q_bf_raw, w_raw, layer.attn_rel, sc.r_f32.raw(), hp.n_head * hp.rel_len, hp.hidden, t_len)?;
        self.encode_bf16_mat_f32(enc, q_bf_raw, w_raw, layer.attn_sink_proj, sc.sinks_f32.raw(), hp.n_head, hp.hidden, t_len)?;
        if !is_swa {
            let kp = layer.attn_k_conv_proj.expect("full attn_k_conv_proj");
            let vp = layer.attn_v_conv_proj.expect("full attn_v_conv_proj");
            self.encode_bf16_mat_f32(enc, k_bf_raw, w_raw, kp, sc.k_dyn_f32.raw(), hp.l_cache * hp.n_head_kv, hp.hidden, t_len)?;
            self.encode_bf16_mat_f32(enc, v_bf_raw, w_raw, vp, sc.v_dyn_f32.raw(), hp.l_cache * hp.n_head_kv, hp.hidden, t_len)?;
        }
        if run_gpu_gate {
            self.encode_quant_proj(enc, q_bf_raw, 0, w_raw, layer.attn_gate, sc.gate_bf16.raw(), 0, hp.q_dim, hp.hidden, t_len)?;
        }
        MetalContext::barrier_all(enc);

        // K & V causal short convolutions (static-only for SWA -> 1/sqrt(5), static+dynamic for full -> 1/3)
        let conv_denom = if is_swa { hp.l_cache + 1 } else { 2 * hp.l_cache + 1 };
        let kv_conv_p = InkShortConvParams {
            t: t_len as u32,
            c: hp.kv_dim as u32,
            head_dim: hp.head_dim as u32,
            has_dynamic: u32::from(!is_swa),
            inv_sqrt_n: 1.0f32 / (conv_denom as f32).sqrt(),
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_conv_bf16,
            &[
                (sc.k_bf16.raw(), 0),
                (w_raw, layer.attn_k_conv.off),
                (sc.k_dyn_f32.raw(), 0),
                (slot.k_hist.raw(), 0),
                (sc.cur.raw(), 0),
                (sc.k_conv_f32.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&kv_conv_p))],
            (hp.kv_dim.div_ceil(32), t_len.div_ceil(4), 1),
            (32, 4, 1),
        );
        MetalContext::dispatch_2d(
            enc,
            pso_conv_bf16,
            &[
                (sc.v_bf16.raw(), 0),
                (w_raw, layer.attn_v_conv.off),
                (sc.v_dyn_f32.raw(), 0),
                (slot.v_hist.raw(), 0),
                (sc.cur.raw(), 0),
                (sc.v_conv_f32.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&kv_conv_p))],
            (hp.kv_dim.div_ceil(32), t_len.div_ceil(4), 1),
            (32, 4, 1),
        );
        // Q & R clips run concurrently with K/V convs!
        let q_clip_p = InkQkClipParams {
            t: t_len as u32,
            n_heads: hp.n_head as u32,
            head_dim: hp.head_dim as u32,
            has_scale: 1,
            threshold: hp.qk_clip,
            apply_tau: u32::from(!is_swa),
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            write_kv: 0,
            log_floor_inv: 1.0f32 / (hp.log_scale_floor as f32),
            log_alpha: hp.log_scale_alpha,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_q_clip,
            &[
                (sc.q_bf16.raw(), 0),
                (w_raw, layer.attn_q_clip.off),
                (sc.q_f32.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&q_clip_p))],
            (hp.n_head, t_len, 1),
            (32, 1, 1),
        );
        let r_clip_p = InkQkClipParams {
            t: t_len as u32,
            n_heads: hp.n_head as u32,
            head_dim: hp.rel_len as u32,
            has_scale: 1,
            threshold: hp.rel_clip,
            apply_tau: u32::from(!is_swa),
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            write_kv: 0,
            log_floor_inv: 1.0f32 / (hp.log_scale_floor as f32),
            log_alpha: hp.log_scale_alpha,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_r_clip,
            &[(sc.r_f32.raw(), 0), (w_raw, layer.attn_rel_clip.off)],
            &[(2, bytemuck::bytes_of(&r_clip_p))],
            (hp.n_head.div_ceil(2), t_len, 1),
            (32, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Update K/V conv histories (or save raw for verify rollback) + K clip->KV + V norm->KV
        if verify_mode {
            let vc = verify_conv.expect("verify_conv allocated");
            let n_el = (t_len * hp.kv_dim) as u32;
            MetalContext::dispatch_1d(
                enc,
                pso_bf16_to_f32,
                &[(sc.k_bf16.raw(), 0), (vc.k_raw[slot_idx].raw(), 0)],
                &[(2, bytemuck::bytes_of(&n_el))],
                ((n_el as usize).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                pso_bf16_to_f32,
                &[(sc.v_bf16.raw(), 0), (vc.v_raw[slot_idx].raw(), 0)],
                &[(2, bytemuck::bytes_of(&n_el))],
                ((n_el as usize).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        } else {
            MetalContext::dispatch_1d(
                enc,
                pso_hist_bf16,
                &[(sc.k_bf16.raw(), 0), (slot.k_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_conv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                pso_hist_bf16,
                &[(sc.v_bf16.raw(), 0), (slot.v_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_conv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            if let Some(s_idx) = short_spec_step_idx {
                let vc = verify_conv.expect("verify_conv allocated for short_spec");
                let n_el = hp.kv_dim as u32;
                let dst_off = ((hp.l_cache - 1) + s_idx) * hp.kv_dim * 4;
                MetalContext::dispatch_1d(
                    enc,
                    pso_bf16_to_f32,
                    &[(sc.k_bf16.raw(), 0), (vc.k_raw[slot_idx].raw(), dst_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (hp.kv_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    enc,
                    pso_bf16_to_f32,
                    &[(sc.v_bf16.raw(), 0), (vc.v_raw[slot_idx].raw(), dst_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (hp.kv_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
            }
        }

        let k_clip_p = InkQkClipParams {
            t: t_len as u32,
            n_heads: hp.n_head_kv as u32,
            head_dim: hp.head_dim as u32,
            has_scale: 0,
            threshold: hp.qk_clip,
            apply_tau: 0,
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            write_kv: 1,
            log_floor_inv: 1.0f32 / (hp.log_scale_floor as f32),
            log_alpha: hp.log_scale_alpha,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_k_clip,
            &[(sc.k_conv_f32.raw(), 0), (slot.k_cache.raw(), 0)],
            &[(2, bytemuck::bytes_of(&k_clip_p))],
            (hp.n_head_kv, t_len, 1),
            (32, 1, 1),
        );

        let v_norm_p = InkVNormParams {
            t: t_len as u32,
            n_head_kv: hp.n_head_kv as u32,
            head_dim: hp.head_dim as u32,
            eps: hp.rms_eps,
            pos_start: pos_start as u32,
            k_cap: slot.k_cap as u32,
            is_swa: u32::from(is_swa),
            pad0: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_v_norm,
            &[(sc.v_conv_f32.raw(), 0), (slot.v_cache.raw(), 0)],
            &[(2, bytemuck::bytes_of(&v_norm_p))],
            (hp.n_head_kv, t_len, 1),
            (32, 1, 1),
        );
        MetalContext::barrier_all(enc);
        Ok(())
    }

    fn encode_lm_head(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sc: &InklingScratch,
        logit_rows: usize,
    ) -> Result<()> {
        self.encode_lm_head_from(enc, sc.ffn_norm_bf16.raw(), 0, sc.logits.raw(), logit_rows)
    }

    fn encode_lm_head_from(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        logits_buf: &ProtocolObject<dyn MTLBuffer>,
        logit_rows: usize,
    ) -> Result<()> {
        let hp = &self.hp;
        let v_out = hp.vocab_unpadded;

        if self.output_weight_dtype == GgmlType::Q8_0 {
            let mut row_off = 0usize;
            let pso = self.ctx.pipeline("ink_lm_head_batch_q8_0")?;
            while row_off < logit_rows {
                let chunk_b = (logit_rows - row_off).min(8);
                let p = InkLmBatchParams {
                    m: v_out as u32,
                    k: hp.hidden as u32,
                    b: chunk_b as u32,
                    softcap: hp.final_logit_softcapping,
                };
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &[
                        (x_buf, x_off + row_off * hp.hidden * 2),
                        (self.output_weight.buf.raw(), self.output_weight.inner_offset),
                        (logits_buf, row_off * v_out * 4),
                    ],
                    &[(3, bytemuck::bytes_of(&p))],
                    (v_out.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
                row_off += chunk_b;
            }
            return Ok(());
        }

        let lm_p = Q4kGemvParams {
            m: v_out as u32,
            n: hp.hidden as u32,
            b: logit_rows as u32,
            out_f32: 1,
            logit_scale: 1.0,
            softcap: hp.final_logit_softcapping,
            pad0: 0,
            pad1: 0,
        };

        if self.output_weight_dtype == GgmlType::Q4_K {
            let bufs = [
                (x_buf, x_off),
                (self.output_weight.buf.raw(), self.output_weight.inner_offset),
                (logits_buf, 0),
            ];
            let (name, rows_tg, tgs) = if logit_rows == 1 {
                ("q4k_lm_head_t1", 16, 64)
            } else if logit_rows <= 4 {
                ("q4k_lm_head_t24", 16, 64)
            } else if logit_rows <= 8 {
                ("q4k_lm_head_batch_b8", 32, 32)
            } else {
                ("q4k_lm_head_batch", 32, 32)
            };
            let pso = self.ctx.pipeline(name)?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
            return Ok(());
        }

        let prefix = iq_kernel_prefix(self.output_weight_dtype)?;
        let bufs = [
            (x_buf, x_off),
            (self.output_weight.buf.raw(), self.output_weight.inner_offset),
            (logits_buf, 0),
            (self.iq_tables.raw(), 0),
        ];
        if logit_rows == 1 {
            let (rows_tg, tgs) = iq_t1_rows_tgs(self.output_weight_dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_lm_head_t1"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else if (2..=4).contains(&logit_rows) {
            let (rows_tg, tgs) = iq_t24_rows_tgs(self.output_weight_dtype);
            let pso = self
                .ctx
                .pipeline(&format!("iq_{prefix}_lm_head_t{logit_rows}"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        } else {
            let (rows_tg, tgs) = iq_smallb_rows_tgs(self.output_weight_dtype);
            let pso = self.ctx.pipeline(&format!("iq_{prefix}_lm_head_batch"))?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&lm_p))],
                (v_out.div_ceil(rows_tg), 1, 1),
                (tgs, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_shortlist(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        out_logits: &ProtocolObject<dyn MTLBuffer>,
        shortlist_buf: &ProtocolObject<dyn MTLBuffer>,
        k_short: usize,
    ) -> Result<()> {
        let name = shortlist_lm_kernel_name(self.output_weight_dtype).ok_or_else(|| {
            anyhow!(
                "No shortlist LM head kernel for output.weight dtype {:?}",
                self.output_weight_dtype
            )
        })?;
        let p = InkShortlistLmParams {
            k_short: k_short as u32,
            h: self.hp.hidden as u32,
            softcap: self.hp.final_logit_softcapping,
            pad0: 0,
        };
        let pso = self.ctx.pipeline(name)?;
        if self.output_weight_dtype == GgmlType::Q8_0 {
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[
                    (x_buf, x_off),
                    (self.output_weight.buf.raw(), self.output_weight.inner_offset),
                    (shortlist_buf, 0),
                    (out_logits, 0),
                ],
                &[(4, bytemuck::bytes_of(&p))],
                (k_short.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
        } else {
            MetalContext::dispatch_1d(
                enc,
                pso,
                &[
                    (x_buf, x_off),
                    (self.output_weight.buf.raw(), self.output_weight.inner_offset),
                    (shortlist_buf, 0),
                    (self.iq_tables.raw(), 0),
                    (out_logits, 0),
                ],
                &[(5, bytemuck::bytes_of(&p))],
                (k_short.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
        }
        Ok(())
    }

    fn encode_argmax_shortlist(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shortlist_logits: &ProtocolObject<dyn MTLBuffer>,
        shortlist_buf: &ProtocolObject<dyn MTLBuffer>,
        out_id: &ProtocolObject<dyn MTLBuffer>,
        k_short: usize,
    ) -> Result<()> {
        let ap = InkArgmaxParams {
            vocab_unpadded: k_short as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let pso = self.ctx.pipeline("ink_argmax_shortlist_f32")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(shortlist_logits, 0), (shortlist_buf, 0), (out_id, 0)],
            &[(3, bytemuck::bytes_of(&ap))],
            (1, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_argmax_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        logits_buf: &ProtocolObject<dyn MTLBuffer>,
        out_ids_buf: &ProtocolObject<dyn MTLBuffer>,
        n_rows: usize,
    ) -> Result<()> {
        let ap = InkArgmaxBatchParams {
            vocab_unpadded: self.hp.vocab_unpadded as u32,
            n_rows: n_rows as u32,
            row_stride: self.hp.vocab_unpadded as u32,
            pad0: 0,
        };
        let pso = self.ctx.pipeline("ink_argmax_batch_f32")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(logits_buf, 0), (out_ids_buf, 0)],
            &[(2, bytemuck::bytes_of(&ap))],
            (n_rows, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    /// Run a standalone batched full-vocab `lm_head` + per-row GPU argmax over `sc.short_spec_h[0..m]`
    /// (used when a short-spec mini-burst stops early on a drafted EOS before reaching `K`).
    fn verify_short_spec_batch(&self, state: &mut InklingState, m: usize) -> Result<Vec<u32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        let sc = &state.scratch;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        self.encode_lm_head_from(&enc, sc.short_spec_h.raw(), 0, sc.logits.raw(), m)?;
        MetalContext::barrier_all(&enc);
        self.encode_argmax_batch(&enc, sc.logits.raw(), sc.argmax_id.raw(), m)?;
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in verify_short_spec_batch: {}",
                err.localizedDescription()
            );
        }
        Ok(self.read_argmax_batch(state, m))
    }

    fn read_argmax_batch(&self, state: &InklingState, m: usize) -> Vec<u32> {
        state.scratch.argmax_id.as_slice::<u32>(m).to_vec()
    }

    /// Roll back `state.seq_pos` and all 48 slots' 3-slot short-conv histories to `pos_0 + n_keep`
    /// after a mid-burst mismatch in short-vocab self-speculative decode (`0-ULP` bit-exact!).
    ///
    /// Because `vc.*_raw[slot]` holds `[h_{-3}, h_{-2}, h_{-1}, x_0, x_1, ..., x_{K-1}]`,
    /// the exact 3-slot history after `n_keep` steps is the contiguous slice `[n_keep .. n_keep + 3]`.
    pub fn rollback_short_spec_state(
        &self,
        state: &mut InklingState,
        pos_0: usize,
        n_keep: usize,
    ) -> Result<()> {
        let vc = state
            .verify_conv
            .as_ref()
            .ok_or_else(|| anyhow!("rollback_short_spec_state called without verify_conv"))?;
        let hp = &self.hp;
        let kv_hist_bytes = (hp.l_cache - 1) * hp.kv_dim * 4;
        let h_hist_bytes = (hp.l_cache - 1) * hp.hidden * 4;
        let kv_src_off = n_keep * hp.kv_dim * 4;
        let h_src_off = n_keep * hp.hidden * 4;

        let cb = self.ctx.new_command_buffer();
        let blit = cb
            .blitCommandEncoder()
            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
        for (slot_idx, slot) in state.slots.iter().enumerate() {
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.k_raw[slot_idx].raw(),
                    kv_src_off,
                    slot.k_hist.raw(),
                    0,
                    kv_hist_bytes,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.v_raw[slot_idx].raw(),
                    kv_src_off,
                    slot.v_hist.raw(),
                    0,
                    kv_hist_bytes,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.attn_post_raw[slot_idx].raw(),
                    h_src_off,
                    slot.attn_post_hist.raw(),
                    0,
                    h_hist_bytes,
                );
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    vc.ffn_post_raw[slot_idx].raw(),
                    h_src_off,
                    slot.ffn_post_hist.raw(),
                    0,
                    h_hist_bytes,
                );
            }
        }
        blit.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in rollback_short_spec_state: {}",
                err.localizedDescription()
            );
        }
        state.seq_pos = pos_0 + n_keep;
        Ok(())
    }

    /// Commit exactly `n_keep` (`1..=T`) accepted tokens from a `verify_mode = true` forward pass
    /// into every slot's persistent 3-slot short-conv history and advance `state.seq_pos`.
    pub fn commit_verify_state(&self, state: &mut InklingState, n_keep: usize) -> Result<()> {
        if n_keep == 0 {
            return Ok(());
        }
        let vc = state
            .verify_conv
            .as_ref()
            .ok_or_else(|| anyhow!("commit_verify_state called without active verify_conv"))?;
        let hp = &self.hp;
        let pso_hist_f32 = self.ctx.pipeline("ink_short_conv_update_hist_f32")?;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        let kv_p = InkShortConvParams {
            t: n_keep as u32,
            c: hp.kv_dim as u32,
            head_dim: hp.head_dim as u32,
            has_dynamic: 0,
            inv_sqrt_n: 1.0,
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };
        let h_p = InkShortConvParams {
            t: n_keep as u32,
            c: hp.hidden as u32,
            head_dim: hp.head_dim as u32,
            has_dynamic: 0,
            inv_sqrt_n: 1.0,
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };

        for (slot_idx, slot) in state.slots.iter().enumerate() {
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[(vc.k_raw[slot_idx].raw(), 0), (slot.k_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[(vc.v_raw[slot_idx].raw(), 0), (slot.v_hist.raw(), 0)],
                &[(2, bytemuck::bytes_of(&kv_p))],
                (hp.kv_dim.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[
                    (vc.attn_post_raw[slot_idx].raw(), 0),
                    (slot.attn_post_hist.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&h_p))],
                (hp.hidden.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_hist_f32,
                &[
                    (vc.ffn_post_raw[slot_idx].raw(), 0),
                    (slot.ffn_post_hist.raw(), 0),
                ],
                &[(2, bytemuck::bytes_of(&h_p))],
                (hp.hidden.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        }
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer_if(&cb, true);
        if let Some(err) = cb.error() {
            bail!(
                "Metal CB failed in commit_verify_state: {}",
                err.localizedDescription()
            );
        }
        state.seq_pos += n_keep;
        Ok(())
    }

    /// Release ephemeral ANE + large prefill scratch buffers after prefill finishes.
    pub fn release_prefill_scratch(&self, state: &mut InklingState) -> Result<()> {
        if let Ok(mut guard) = self.ane.lock() {
            if let Some(ane) = guard.as_mut() {
                ane.release_scratch();
            }
        }
        state.shrink_scratch_after_prefill(&self.ctx.device, &self.hp)
    }

    /// Read row `row_idx` (`0..logit_rows`) of unpadded FP32 logits (`0..vocab_unpadded`).
    pub fn logits_row<'a>(&self, state: &'a InklingState, row_idx: usize) -> &'a [f32] {
        let v = self.hp.vocab_unpadded;
        let all = state.scratch.logits.as_slice::<f32>((row_idx + 1) * v);
        &all[row_idx * v..(row_idx + 1) * v]
    }
}

// =============================================================================
// High-Level InklingRuntime (Prefill + Standalone & ContextCopyOnly Decode)
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct InklingDecodeStats {
    pub tokens_generated: usize,
    pub decode_sec: f64,
    pub tok_per_sec: f64,
    pub verify_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub short_spec_bursts: usize,
    pub short_spec_drafted: usize,
    pub short_spec_accepted: usize,
}

pub struct InklingRuntime {
    pub engine: InklingEngine,
    pub state: InklingState,
    pub context_copy_only: bool,
    pub reasoning_effort: String,
    pub load_ms: f64,
    pub global_sam: Option<Arc<GlobalSamCache>>,
    history: Vec<u32>,
    sam: SuffixAutomatonDrafter,
}

impl InklingRuntime {
    pub fn load(cfg: &InklingConfig) -> Result<(Self, Arc<InklingTokenizer>)> {
        let t0 = Instant::now();
        let (mut engine, gguf) = InklingEngine::load(&cfg.model_path)?;
        let tokenizer = Arc::new(InklingTokenizer::from_gguf(&gguf)?);
        {
            let sl_k = inkling_shortlist_k(engine.hp.vocab_unpadded);
            let sl_ids = build_shortlist_ids(
                engine.hp.vocab_unpadded,
                sl_k,
                &tokenizer.special_shortlist_ids(),
            );
            engine.set_shortlist_ids(&sl_ids)?;
        }
        let state = InklingState::new(&engine.ctx.device, &engine.hp, cfg.max_seq)?;
        {
            let mut state_bufs: Vec<&MtlBuffer> = Vec::with_capacity(state.slots.len() * 6);
            for sl in &state.slots {
                state_bufs.push(&sl.k_cache);
                state_bufs.push(&sl.v_cache);
                state_bufs.push(&sl.k_hist);
                state_bufs.push(&sl.v_hist);
                state_bufs.push(&sl.attn_post_hist);
                state_bufs.push(&sl.ffn_post_hist);
            }
            engine.ctx.register_resident(&state_bufs);
        }
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if !cfg.quiet {
            let ane_tag = if engine.ane_prefill_active() {
                " | ane_prefill=on(3x-loop-reuse)"
            } else {
                ""
            };
            let spec_tag = if cfg.context_copy_only {
                " | spec=ContextCopyOnly(7->15)"
            } else {
                ""
            };
            eprintln!(
                "[Inkling-2-Mini] Loaded {} ({} phys / {} logical slots, H={}, 128E top-8, ctx={}) in {:.0} ms | RAM {:.2} GB (SSD-streamed token_embd){ane_tag}{spec_tag}",
                cfg.model_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("inkling.gguf"),
                engine.hp.n_phys,
                engine.hp.n_slots,
                engine.hp.hidden,
                cfg.max_seq,
                load_ms,
                engine.active_ram_bytes(&state) as f64 / 1e9,
            );
        }

        Ok((
            Self {
                engine,
                state,
                context_copy_only: cfg.context_copy_only,
                reasoning_effort: cfg.reasoning_effort.clone(),
                load_ms,
                global_sam: None,
                history: Vec::new(),
                sam: SuffixAutomatonDrafter::new(),
            },
            tokenizer,
        ))
    }

    pub fn active_ram_bytes(&self) -> usize {
        self.engine.active_ram_bytes(&self.state)
    }

    /// Prefill `prompt_ids` in chunks (choosing ANE-aligned buckets `{512, 256, 128}` when active),
    /// release ephemeral prefill scratch, and sample/argmax the first generated token.
    pub fn prefill(
        &mut self,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(u32, f64)> {
        self.prefill_with_grammar(prompt_ids, sampling, rng, None, None)
    }

    /// Prefill `prompt_ids` with optional [`InklingGrammarGuard`] structured-output constraint.
    pub fn prefill_with_grammar(
        &mut self,
        prompt_ids: &[u32],
        sampling: SamplingParams,
        rng: &mut Rng64,
        mut grammar: Option<&mut InklingGrammarGuard>,
        grammar_tok: Option<&InklingTokenizer>,
    ) -> Result<(u32, f64)> {
        if prompt_ids.is_empty() {
            bail!("Cannot prefill empty prompt");
        }
        self.state.reset(&self.engine.hp);
        self.history.clear();
        self.history.extend_from_slice(prompt_ids);
        self.sam.reset();
        self.sam.feed_slice(prompt_ids);

        let t0 = Instant::now();
        let total = prompt_ids.len();
        let greedy = sampling.temperature <= 0.0;
        let grammar_active = grammar.as_deref().is_some_and(|g| !g.is_bypassed());
        let ane_on = self.engine.ane_prefill_active();

        let mut offset = 0usize;
        let mut last_argmax: Option<u32> = None;
        while offset < total {
            let rem = total - offset;
            let chunk = if ane_on {
                if rem >= 512 {
                    512
                } else if rem >= 256 {
                    256
                } else if rem >= 128 {
                    128
                } else {
                    rem
                }
            } else {
                rem.min(INKLING_DEFAULT_PREFILL_CHUNK)
            };
            let is_last = offset + chunk == total;
            last_argmax = self.engine.forward_tokens(
                &mut self.state,
                &prompt_ids[offset..offset + chunk],
                if is_last { 1 } else { 0 },
                false,
                is_last && greedy && !grammar_active,
            )?;
            offset += chunk;
        }

        let first_tok = if let (Some(guard), Some(tk)) = (grammar.as_deref_mut(), grammar_tok)
            && !guard.is_bypassed()
        {
            let logits = self.engine.logits_row(&self.state, 0);
            guard.select_token(logits, sampling, rng, |id| tk.decode_token_piece(id))
        } else if greedy {
            last_argmax.unwrap_or_else(|| {
                let logits = self.engine.logits_row(&self.state, 0);
                sample_from_logits(logits, sampling, rng) as u32
            })
        } else {
            let logits = self.engine.logits_row(&self.state, 0);
            sample_from_logits(logits, sampling, rng) as u32
        };

        // Release ephemeral ANE + prefill scratch buffers immediately so decode RAM stays minimal!
        self.engine.release_prefill_scratch(&mut self.state)?;
        let pp_sec = t0.elapsed().as_secs_f64();
        Ok((first_tok, pp_sec))
    }

    /// Decode up to `max_tokens` starting from `first_tok`, using zero-RAM `ContextCopyOnly`
    /// speculation (`ContextCopyWindow` `7->15` + `SuffixAutomatonDrafter`) when enabled,
    /// falling back to short-vocab self-speculative `lm_head` amortization (`INKLING_SHORT_SPEC`)
    /// during standalone greedy decode!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_logprobs<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_spec: bool,
        eos_set: &HashSet<u32>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        top_logprobs: Option<usize>,
        lp_tok: Option<&InklingTokenizer>,
        on_token: F,
    ) -> Result<InklingDecodeStats>
    where
        F: FnMut(u32, Option<TokenLogprob>) -> bool,
    {
        self.decode_with_grammar(
            first_tok,
            max_tokens,
            use_spec,
            eos_set,
            sampling,
            rng,
            top_logprobs,
            lp_tok,
            None,
            None,
            on_token,
        )
    }

    /// Decode up to `max_tokens` with optional [`InklingGrammarGuard`] (JSON grammar + automatic
    /// tool-call escape), `ContextCopyOnly` speculation, and short-vocab self-speculative `lm_head`
    /// amortization (`INKLING_SHORT_SPEC`, default on for greedy decode).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_grammar<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_spec: bool,
        eos_set: &HashSet<u32>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        top_logprobs: Option<usize>,
        lp_tok: Option<&InklingTokenizer>,
        mut grammar: Option<&mut InklingGrammarGuard>,
        grammar_tok: Option<&InklingTokenizer>,
        mut on_token: F,
    ) -> Result<InklingDecodeStats>
    where
        F: FnMut(u32, Option<TokenLogprob>) -> bool,
    {
        let mut stats = InklingDecodeStats::default();
        if max_tokens == 0 {
            return Ok(stats);
        }

        let t_start = Instant::now();
        let greedy = sampling.temperature <= 0.0;
        let want_lp = top_logprobs.is_some();
        let short_spec_env = inkling_short_spec_enabled();
        let short_spec_k = inkling_short_spec_k();
        let engine_short_spec_ok = self.engine.supports_short_spec();

        // Emit first_tok (already sampled from prefill logits)
        let first_lp = if let (Some(k), Some(tk)) = (top_logprobs, lp_tok) {
            let logits = self.engine.logits_row(&self.state, 0);
            Some(compute_token_logprob(logits, first_tok, k, |id| {
                tk.decode_token_piece(id).unwrap_or_default()
            }))
        } else {
            None
        };
        stats.tokens_generated += 1;
        let mut cur_tok = first_tok;
        if eos_set.contains(&cur_tok) || !on_token(cur_tok, first_lp) || stats.tokens_generated >= max_tokens {
            stats.decode_sec = t_start.elapsed().as_secs_f64();
            stats.tok_per_sec = stats.tokens_generated as f64 / stats.decode_sec.max(1e-6);
            return Ok(stats);
        }
        self.history.push(cur_tok);
        self.sam.feed_token(cur_tok);

        let mut copy_win = ContextCopyWindow::default();

        while stats.tokens_generated < max_tokens && self.state.seq_pos + 1 < self.state.max_seq {
            let grammar_active = grammar.as_deref().is_some_and(|g| !g.is_bypassed());
            let spec_active = use_spec && !want_lp && !grammar_active;
            let short_spec_active = greedy
                && !want_lp
                && !grammar_active
                && short_spec_env
                && short_spec_k >= 2
                && engine_short_spec_ok;

            let rem_tokens = max_tokens - stats.tokens_generated;
            let rem_ctx = self.state.max_seq - self.state.seq_pos - 1;
            let max_draft = if spec_active {
                let cap = copy_win
                    .current_window(MAX_PROMPT_LOOKUP_DRAFT)
                    .min(INKLING_MAX_VERIFY_T - 1);
                cap.min(rem_tokens.saturating_sub(1)).min(rem_ctx)
            } else {
                0
            };

            let draft: Vec<u32> = if max_draft >= 2 {
                self.sam
                    .propose(max_draft)
                    .or_else(|| {
                        self.global_sam
                            .as_ref()
                            .and_then(|gsam| gsam.propose_suffix(&self.history, max_draft))
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            if draft.len() >= 2 {
                // 1. ContextCopyOnly speculative verification: verify `[cur_tok, draft[0], ..., draft[m-1]]`!
                let mut batch = Vec::with_capacity(1 + draft.len());
                batch.push(cur_tok);
                batch.extend_from_slice(&draft);
                let b_len = batch.len();

                self.engine
                    .forward_tokens(&mut self.state, &batch, b_len, true, false)?;
                stats.verify_steps += 1;
                stats.draft_proposed += draft.len();

                let mut accepted = 0usize;
                let mut next_tok = 0u32;
                let mut stopped = false;

                for (i, &cand) in draft.iter().enumerate() {
                    let logits = self.engine.logits_row(&self.state, i);
                    let target_tok = if greedy {
                        sample_from_logits(logits, sampling, rng) as u32
                    } else {
                        let probs = compute_probs_top_p(logits, sampling);
                        let p_cand = probs.get(cand as usize).copied().unwrap_or(0.0);
                        if rng.next_f32() < p_cand {
                            cand
                        } else {
                            sample_categorical(&probs, rng) as u32
                        }
                    };
                    if target_tok == cand {
                        accepted += 1;
                        stats.draft_accepted += 1;
                        stats.tokens_generated += 1;
                        self.history.push(cand);
                        self.sam.feed_token(cand);
                        if eos_set.contains(&cand) || !on_token(cand, None) || stats.tokens_generated >= max_tokens {
                            next_tok = cand;
                            stopped = true;
                            break;
                        }
                    } else {
                        next_tok = target_tok;
                        break;
                    }
                }

                // If all drafted tokens matched and we haven't stopped, sample bonus token from row `draft.len()`!
                if !stopped && accepted == draft.len() {
                    let bonus_logits = self.engine.logits_row(&self.state, draft.len());
                    next_tok = sample_from_logits(bonus_logits, sampling, rng) as u32;
                }

                copy_win.observe(draft.len(), accepted);
                self.sam.observe_outcome(draft.len(), accepted);

                // Commit EXACT `1 + accepted` tokens to KV & short-conv histories!
                let n_keep = 1 + accepted;
                self.engine.commit_verify_state(&mut self.state, n_keep)?;

                if stopped {
                    break;
                }

                // Emit the correction / bonus token `next_tok`
                stats.tokens_generated += 1;
                cur_tok = next_tok;
                if eos_set.contains(&cur_tok) || !on_token(cur_tok, None) || stats.tokens_generated >= max_tokens {
                    break;
                }
                self.history.push(cur_tok);
                self.sam.feed_token(cur_tok);
                continue;
            } else if spec_active {
                copy_win.observe_miss();
            }

            // 2. Short-Vocab Self-Speculative `lm_head` Amortization (`koshibatRL/dram-per-token`):
            //    Run `K` sequential trunk steps with the ~50x smaller 4096-row shortlist `lm_head`,
            //    then ONE batched `M=K` full-vocab `output.weight` GEMM + per-row GPU argmax!
            if short_spec_active {
                let rem_ctx_steps = self.state.max_seq.saturating_sub(self.state.seq_pos);
                let burst_k = short_spec_k.min(rem_tokens).min(rem_ctx_steps);
                if burst_k >= 2 {
                    let pos_0 = self.state.seq_pos;
                    let mut step_tok = cur_tok;
                    let mut drafted: Vec<u32> = Vec::with_capacity(burst_k);
                    let mut steps_run = 0usize;
                    let mut verified_opt: Option<Vec<u32>> = None;

                    for s in 0..burst_k {
                        let is_last = s + 1 == burst_k;
                        self.engine.forward_short_spec_step(
                            &mut self.state,
                            step_tok,
                            s,
                            s == 0,
                            !is_last,
                            if is_last { burst_k } else { 0 },
                        )?;
                        steps_run = s + 1;

                        if is_last {
                            verified_opt = Some(self.engine.read_argmax_batch(&self.state, burst_k));
                        } else {
                            let d_tok = self.engine.read_argmax_batch(&self.state, 1)[0];
                            drafted.push(d_tok);
                            step_tok = d_tok;
                            if eos_set.contains(&d_tok) {
                                verified_opt =
                                    Some(self.engine.verify_short_spec_batch(&mut self.state, steps_run)?);
                                break;
                            }
                        }
                    }

                    let verified = verified_opt.unwrap_or_default();
                    stats.short_spec_bursts += 1;
                    stats.short_spec_drafted += steps_run.saturating_sub(1);

                    let mut n_keep = 0usize;
                    let mut stopped = false;
                    let mut next_cur_tok = cur_tok;
                    for (j, &tok) in verified.iter().enumerate().take(steps_run) {
                        n_keep = j + 1;
                        stats.tokens_generated += 1;
                        next_cur_tok = tok;
                        if eos_set.contains(&tok)
                            || !on_token(tok, None)
                            || stats.tokens_generated >= max_tokens
                        {
                            stopped = true;
                            break;
                        }
                        self.history.push(tok);
                        self.sam.feed_token(tok);
                        if j + 1 < steps_run {
                            if drafted[j] == tok {
                                stats.short_spec_accepted += 1;
                            } else {
                                // First mismatch at `j`: `t_0..=t_j` are 100% exact; roll back
                                // `seq_pos` and all 48 short-conv histories cleanly to `pos_0 + j + 1`.
                                break;
                            }
                        }
                    }

                    if n_keep < steps_run {
                        self.engine
                            .rollback_short_spec_state(&mut self.state, pos_0, n_keep)?;
                    }
                    cur_tok = next_cur_tok;
                    if stopped {
                        break;
                    }
                    continue;
                }
            }

            // 3. Standard T=1 decode step (sampling, logprobs, active JSON grammar, or final token)
            let am = self.engine.forward_tokens(
                &mut self.state,
                &[cur_tok],
                1,
                false,
                greedy && !want_lp && !grammar_active,
            )?;
            let next_tok = if let (Some(guard), Some(tk)) = (grammar.as_deref_mut(), grammar_tok)
                && !guard.is_bypassed()
            {
                let logits = self.engine.logits_row(&self.state, 0);
                guard.select_token(logits, sampling, rng, |id| tk.decode_token_piece(id))
            } else if greedy && !want_lp {
                am.unwrap_or_else(|| {
                    sample_from_logits(self.engine.logits_row(&self.state, 0), sampling, rng) as u32
                })
            } else {
                sample_from_logits(self.engine.logits_row(&self.state, 0), sampling, rng) as u32
            };

            let lp_entry = if let (Some(k), Some(tk)) = (top_logprobs, lp_tok) {
                let logits = self.engine.logits_row(&self.state, 0);
                Some(compute_token_logprob(logits, next_tok, k, |id| {
                    tk.decode_token_piece(id).unwrap_or_default()
                }))
            } else {
                None
            };

            stats.tokens_generated += 1;
            cur_tok = next_tok;
            if eos_set.contains(&cur_tok) || !on_token(cur_tok, lp_entry) || stats.tokens_generated >= max_tokens {
                break;
            }
            self.history.push(cur_tok);
            self.sam.feed_token(cur_tok);
        }

        stats.decode_sec = t_start.elapsed().as_secs_f64();
        stats.tok_per_sec = stats.tokens_generated as f64 / stats.decode_sec.max(1e-6);
        Ok(stats)
    }
}

// =============================================================================
// Server Integration (`InferenceBackend` for `pewter serve`)
// =============================================================================

pub struct InklingBundle {
    model_id: String,
    runtime: Mutex<InklingRuntime>,
    tokenizer: Arc<InklingTokenizer>,
    telemetry: Option<TelemetryStore>,
    sysmon: Mutex<SysMonitor>,
}

impl InklingBundle {
    pub fn load(cfg: InklingConfig) -> Result<Self> {
        let (rt, tokenizer) = InklingRuntime::load(&cfg)?;
        Ok(Self {
            model_id: INKLING_MODEL_ID.to_string(),
            runtime: Mutex::new(rt),
            tokenizer,
            telemetry: None,
            sysmon: Mutex::new(SysMonitor::new()),
        })
    }

    pub fn with_telemetry(mut self, store: TelemetryStore) -> Self {
        self.telemetry = Some(store);
        self
    }

    pub fn build_config_info(&self, bind_addr: &str, stuck_mode: &str) -> EngineConfigInfo {
        let rt = self.runtime.lock().expect("InklingRuntime mutex poisoned");
        EngineConfigInfo {
            model_id: self.model_id.clone(),
            quant_label: if rt.context_copy_only {
                "GSQ-RCO-IQ2_S+CopyOnly".to_string()
            } else {
                "GSQ-RCO-IQ2_S".to_string()
            },
            embed_mode: "SsdStream".to_string(),
            engram_mode: "none".to_string(),
            experts_mode: "resident-loop3x".to_string(),
            dflash_enabled: rt.context_copy_only,
            adaptive_draft: rt.context_copy_only,
            max_seq: rt.state.max_seq,
            kv_cache_mb: rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
            load_ms: rt.load_ms,
            metal_active_gb: rt.active_ram_bytes() as f64 / 1e9,
            metal_max_working_set_gb: rt.engine.ctx.max_working_set_bytes() as f64 / 1e9,
            bind_addr: bind_addr.to_string(),
            stuck_mode: stuck_mode.to_string(),
        }
    }
}

impl InferenceBackend for InklingBundle {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn attach_global_sam(&self, sam: Arc<GlobalSamCache>) {
        if let Ok(mut rt) = self.runtime.lock() {
            rt.global_sam = Some(sam);
        }
    }

    fn count_tokens(&self, req: &crate::server::CountTokensInput) -> Result<usize> {
        let effort = InklingTokenizer::resolve_effort_str(
            req.reasoning_effort.as_deref(),
            req.enable_thinking,
        );
        let rendered = if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                effort,
                req.tools.as_deref(),
            )
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effort, req.tools.as_deref())
        };
        Ok(self.tokenizer.encode(&rendered)?.len())
    }

    fn generate_stream(
        &self,
        req: GenRequest,
        tx: mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()> {
        let mut rt = self
            .runtime
            .lock()
            .map_err(|_| anyhow!("InklingRuntime mutex poisoned"))?;

        let configured = (!rt.reasoning_effort.is_empty()).then_some(rt.reasoning_effort.as_str());
        let effort = InklingTokenizer::resolve_effort_str(
            req.reasoning_effort.as_deref().or(configured),
            req.enable_thinking,
        );

        if let Some(ref store) = self.telemetry {
            let kv_bytes = rt.state.kv_bytes();
            let weights_gb = rt
                .active_ram_bytes()
                .saturating_sub(kv_bytes) as f64
                / 1e9;
            store.update_memory_breakdown(weights_gb, kv_bytes as f64 / 1e9);
        }

        let rendered = if let Some(ref raw) = req.raw_prompt {
            raw.clone()
        } else if !req.raw_messages.is_empty() {
            self.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                effort,
                req.tools.as_deref(),
            )
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effort, req.tools.as_deref())
        };
        let prompt_ids = self.tokenizer.encode(&rendered)?;
        let prompt_len = prompt_ids.len();
        if tx.is_closed() {
            return Err(anyhow!("{}", crate::server::CLIENT_DISCONNECTED_ERR));
        }

        let sampling = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
        };
        let mut rng = Rng64::from_entropy();
        let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
        let json_think_budget = if req.enable_thinking {
            ((req.max_tokens / 2).clamp(64, 4096)) * 4
        } else {
            0
        };
        let mut grammar_guard = req.response_format.as_ref().map(|spec| {
            InklingGrammarGuard::new(
                spec,
                InklingGrammarControlIds::from_tokenizer(&self.tokenizer),
                has_tools,
                req.enable_thinking,
                json_think_budget,
            )
        });
        let use_spec = req.use_dflash && rt.context_copy_only && !req.logprobs;

        if let Some(ref store) = self.telemetry {
            store.begin_prefill(prompt_len, 0);
        }
        let (first_tok, pp_sec) = rt.prefill_with_grammar(
            &prompt_ids,
            sampling,
            &mut rng,
            grammar_guard.as_mut(),
            Some(self.tokenizer.as_ref()),
        )?;
        if let Some(ref store) = self.telemetry {
            store.finish_prefill(prompt_len, 0, pp_sec);
        }

        let mut eos_set = HashSet::new();
        eos_set.insert(self.tokenizer.eos_id);
        eos_set.insert(self.tokenizer.eot_id);

        let tok_ref = self.tokenizer.clone();
        let mut stream_dec = InklingStreamDecoder::new(req.enable_thinking);
        let mut full_emitted = String::new();
        let mut emitted_len = 0usize;
        let stop_seqs = req.stop.clone();
        let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut hit_custom_stop = false;
        let t_dec = Instant::now();
        let mut token_count = 0usize;
        let lp_opt = req.logprobs.then_some(req.top_logprobs);
        let lp_tok_ref = req.logprobs.then_some(self.tokenizer.as_ref());
        let mut pending_lps: Vec<TokenLogprob> = Vec::new();

        let stats = rt.decode_with_grammar(
            first_tok,
            req.max_tokens,
            use_spec,
            &eos_set,
            sampling,
            &mut rng,
            lp_opt,
            lp_tok_ref,
            grammar_guard.as_mut(),
            Some(self.tokenizer.as_ref()),
            |tid, lp| {
                token_count += 1;
                if let Some(entry) = lp {
                    pending_lps.push(entry);
                }
                let piece = stream_dec.push_token(&tok_ref, tid);
                if !piece.is_empty() {
                    full_emitted.push_str(&piece);
                    if !stop_seqs.is_empty() {
                        for seq in &stop_seqs {
                            if !seq.is_empty()
                                && let Some(pos) = full_emitted.find(seq.as_str())
                            {
                                let tail = if pos > emitted_len {
                                    full_emitted[emitted_len..pos].to_string()
                                } else {
                                    String::new()
                                };
                                emitted_len = pos;
                                hit_custom_stop = true;
                                if !tail.is_empty() {
                                    let _ = tx.send(Ok(GenChunk {
                                        text: tail,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: token_count,
                                        tok_per_sec: token_count as f64
                                            / t_dec.elapsed().as_secs_f64().max(1e-6),
                                        token_logprobs: (!pending_lps.is_empty())
                                            .then(|| std::mem::take(&mut pending_lps)),
                                    }));
                                }
                                return false;
                            }
                        }
                    }
                    let safe_end = full_emitted.len().saturating_sub(max_stop_len);
                    let mut flush_to = safe_end;
                    while flush_to > emitted_len && !full_emitted.is_char_boundary(flush_to) {
                        flush_to -= 1;
                    }
                    if flush_to > emitted_len {
                        let out = full_emitted[emitted_len..flush_to].to_string();
                        emitted_len = flush_to;
                        let _ = tx.send(Ok(GenChunk {
                            text: out,
                            finish_reason: None,
                            prompt_tokens: prompt_len,
                            completion_tokens: token_count,
                            tok_per_sec: token_count as f64
                                / t_dec.elapsed().as_secs_f64().max(1e-6),
                            token_logprobs: (!pending_lps.is_empty())
                                .then(|| std::mem::take(&mut pending_lps)),
                        }));
                    }
                }
                !tx.is_closed()
            },
        )?;

        let tail = if !hit_custom_stop && emitted_len < full_emitted.len() {
            full_emitted[emitted_len..].to_string()
        } else {
            String::new()
        };
        let finish_reason = if hit_custom_stop {
            "stop"
        } else if stats.tokens_generated >= req.max_tokens {
            "length"
        } else {
            "stop"
        };
        let _ = tx.send(Ok(GenChunk {
            text: tail,
            finish_reason: Some(finish_reason.to_string()),
            prompt_tokens: prompt_len,
            completion_tokens: stats.tokens_generated,
            tok_per_sec: stats.tok_per_sec,
            token_logprobs: (!pending_lps.is_empty()).then(|| std::mem::take(&mut pending_lps)),
        }));

        if let Ok(mut mon) = self.sysmon.lock() {
            let _ = mon.sample();
        }
        Ok(())
    }
}

// =============================================================================
// CLI Subcommands: generate, chat, bench
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_generate(
    cfg: InklingConfig,
    prompt: &str,
    max_tokens: usize,
    thinking: bool,
    raw: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let (mut rt, tok) = InklingRuntime::load(&cfg)?;
    let effort = InklingTokenizer::resolve_effort_str(
        (!cfg.reasoning_effort.is_empty()).then_some(cfg.reasoning_effort.as_str()),
        thinking,
    );
    let rendered = if raw {
        prompt.to_string()
    } else {
        tok.apply_chat_template(&[("user".to_string(), prompt.to_string())], effort, None)
    };
    let prompt_ids = tok.encode(&rendered)?;
    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();

    let (first_tok, pp_sec) = rt.prefill(&prompt_ids, sampling, &mut rng)?;
    let mut eos_set = HashSet::new();
    eos_set.insert(tok.eos_id);
    eos_set.insert(tok.eot_id);

    let mut dec = InklingStreamDecoder::new(thinking);
    let stdout = io::stdout();
    let mut out = stdout.lock();

    let stats = rt.decode_with_logprobs(
        first_tok,
        max_tokens,
        rt.context_copy_only,
        &eos_set,
        sampling,
        &mut rng,
        None,
        None,
        |tid, _| {
            let piece = dec.push_token(&tok, tid);
            if !piece.is_empty() {
                let _ = write!(out, "{piece}");
                let _ = out.flush();
            }
            true
        },
    )?;
    let _ = writeln!(out);

    let metal_gb = rt.engine.ctx.device.currentAllocatedSize() as f64 / 1e9;
    let (rss_gb, phys_gb) = sysmon::process_memory_gb();
    eprintln!(
        "\n[Inkling-2-Mini] prefill: {} tok in {:.3}s ({:.1} tok/s) | decode: {} tok in {:.3}s ({:.2} tok/s) | spec accept: {}/{} | RAM: Metal={:.2} GB Phys={:.2} GB RSS={:.2} GB",
        prompt_ids.len(),
        pp_sec,
        prompt_ids.len() as f64 / pp_sec.max(1e-6),
        stats.tokens_generated,
        stats.decode_sec,
        stats.tok_per_sec,
        stats.draft_accepted,
        stats.draft_proposed,
        metal_gb,
        phys_gb,
        rss_gb,
    );
    Ok(())
}

pub fn run_chat(
    cfg: InklingConfig,
    max_tokens: usize,
    thinking: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let (mut rt, tok) = InklingRuntime::load(&cfg)?;
    let effort = InklingTokenizer::resolve_effort_str(
        (!cfg.reasoning_effort.is_empty()).then_some(cfg.reasoning_effort.as_str()),
        thinking,
    );
    let mut messages: Vec<(String, String)> = Vec::new();
    let mut eos_set = HashSet::new();
    eos_set.insert(tok.eos_id);
    eos_set.insert(tok.eot_id);
    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();

    println!("Inkling-2-Mini interactive chat (type '/quit' to exit, '/clear' to reset):");
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let user_text = line?;
        let trimmed = user_text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/clear" {
            messages.clear();
            println!("[Conversation cleared]");
            continue;
        }
        messages.push(("user".to_string(), trimmed.to_string()));
        let rendered = tok.apply_chat_template(&messages, effort, None);
        let prompt_ids = tok.encode(&rendered)?;
        let (first_tok, _) = rt.prefill(&prompt_ids, sampling, &mut rng)?;

        let mut dec = InklingStreamDecoder::new(thinking);
        let mut assistant_reply = String::new();
        let stdout = io::stdout();
        let mut out = stdout.lock();
        let stats = rt.decode_with_logprobs(
            first_tok,
            max_tokens,
            rt.context_copy_only,
            &eos_set,
            sampling,
            &mut rng,
            None,
            None,
            |tid, _| {
                let piece = dec.push_token(&tok, tid);
                if !piece.is_empty() {
                    assistant_reply.push_str(&piece);
                    let _ = write!(out, "{piece}");
                    let _ = out.flush();
                }
                true
            },
        )?;
        let _ = writeln!(out);
        eprintln!("[{:.2} tok/s]", stats.tok_per_sec);
        messages.push(("assistant".to_string(), assistant_reply));
    }
    Ok(())
}

pub fn run_bench(cfg: InklingConfig, pp_len: usize, tg_len: usize) -> Result<()> {
    let (mut rt, tok) = InklingRuntime::load(&cfg)?;
    let metal_gb = rt.engine.ctx.device.currentAllocatedSize() as f64 / 1e9;
    let (rss_gb, phys_gb) = sysmon::process_memory_gb();

    println!("\n=== Inkling-2-Mini Benchmark (M1 Pro / Apple Silicon) ===");
    println!("  Model      : {}", cfg.model_path.display());
    println!("  Load time  : {:.1} ms", rt.load_ms);
    println!(
        "  Memory     : Metal={:.2} GB | Phys={:.2} GB | RSS={:.2} GB (KV={:.1} MB)",
        metal_gb,
        phys_gb,
        rss_gb,
        rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
    );
    println!(
        "  ANE Prefill: {}",
        if rt.engine.ane_prefill_active() {
            "ON (3x middle-loop weight reuse)"
        } else {
            "OFF (100% Metal)"
        }
    );

    // 1. Prompt prefill benchmark (`pp_len`)
    let seed_text = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n";
    let seed_ids = tok.encode(seed_text)?;
    let mut pp_ids = Vec::with_capacity(pp_len);
    while pp_ids.len() < pp_len {
        let take = (pp_len - pp_ids.len()).min(seed_ids.len());
        pp_ids.extend_from_slice(&seed_ids[..take]);
    }
    let greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
    };
    let mut rng = Rng64::new(42);
    // Warmup short pass
    let _ = rt.prefill(&pp_ids[..pp_len.min(128)], greedy, &mut rng)?;
    let (_, pp_sec) = rt.prefill(&pp_ids, greedy, &mut rng)?;
    println!(
        "  Prefill pp{pp_len:<4} : {:8.2} tok/s  ({:.3} s)",
        pp_len as f64 / pp_sec.max(1e-6),
        pp_sec
    );

    // 2. 3-Domain (`code` / `math` / `prose`) tg benchmark: Standalone vs ContextCopyOnly
    let domains: &[(&str, &str)] = &[
        (
            "code",
            "Refactor this Python function by adding type annotations and docstrings without changing the logic:\n```python\ndef merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or merged[-1][1] < start:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged\n```",
        ),
        (
            "math",
            "Solve step by step: A train travels 180 km at 60 km/h and returns the same 180 km at 90 km/h. What is the average speed for the entire round trip?",
        ),
        (
            "prose",
            "Write a concise technical overview of how Apple Silicon unified memory architecture reduces latency for large language model inference.",
        ),
    ];

    let mut eos_set = HashSet::new();
    eos_set.insert(tok.eos_id);
    eos_set.insert(tok.eot_id);

    println!("\n  --- Standalone Decode (tg{tg_len}) ---");
    let mut standalone_tps = Vec::new();
    for &(label, p) in domains {
        let rendered = tok.apply_chat_template(&[("user".to_string(), p.to_string())], "0", None);
        let ids = tok.encode(&rendered)?;
        let (first_tok, _) = rt.prefill(&ids, greedy, &mut rng)?;
        let st = rt.decode_with_logprobs(
            first_tok,
            tg_len,
            false,
            &eos_set,
            greedy,
            &mut rng,
            None,
            None,
            |_, _| true,
        )?;
        standalone_tps.push(st.tok_per_sec);
        println!(
            "    {label:<6}: {:7.2} tok/s  ({} tok in {:.3}s)",
            st.tok_per_sec, st.tokens_generated, st.decode_sec
        );
    }
    let standalone_mean = standalone_tps.iter().sum::<f64>() / standalone_tps.len() as f64;
    println!("    Mean  : {:7.2} tok/s", standalone_mean);

    println!("\n  --- ContextCopyOnly Speculation (0 MB RAM, SAM 7->15, tg{tg_len}) ---");
    let mut copy_tps = Vec::new();
    for &(label, p) in domains {
        let rendered = tok.apply_chat_template(&[("user".to_string(), p.to_string())], "0", None);
        let ids = tok.encode(&rendered)?;
        let (first_tok, _) = rt.prefill(&ids, greedy, &mut rng)?;
        let st = rt.decode_with_logprobs(
            first_tok,
            tg_len,
            true,
            &eos_set,
            greedy,
            &mut rng,
            None,
            None,
            |_, _| true,
        )?;
        copy_tps.push(st.tok_per_sec);
        println!(
            "    {label:<6}: {:7.2} tok/s  ({} tok in {:.3}s | accept {}/{})",
            st.tok_per_sec, st.tokens_generated, st.decode_sec, st.draft_accepted, st.draft_proposed
        );
    }
    let copy_mean = copy_tps.iter().sum::<f64>() / copy_tps.len() as f64;
    println!(
        "    Mean  : {:7.2} tok/s  ({:.2}x vs standalone)",
        copy_mean,
        copy_mean / standalone_mean.max(1e-6)
    );

    let metal_end_gb = rt.engine.ctx.device.currentAllocatedSize() as f64 / 1e9;
    let (rss_end_gb, phys_end_gb) = sysmon::process_memory_gb();
    println!(
        "\n  Post-Bench Memory: Metal={:.2} GB | Phys={:.2} GB | RSS={:.2} GB\n",
        metal_end_gb,
        phys_end_gb,
        rss_end_gb,
    );
    Ok(())
}

// =============================================================================
// Unit & Metal / ANE Hardware Parity Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::dequant_row_f32;
    use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
    use half::f16;

    fn make_test_ctx() -> MetalContext {
        let mut ctx = MetalContext::new().expect("MetalContext::new");
        ctx.compile_library(INKLING_SHADER_SOURCES, None)
            .expect("compile Inkling shader library");
        ctx
    }

    fn run_cb(ctx: &MetalContext, f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>)) {
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        f(&enc);
        enc.endEncoding();
        cb.commit();
        crate::metal::wait_command_buffer(&cb);
        if let Some(err) = cb.error() {
            panic!("Metal CB error: {}", err.localizedDescription());
        }
    }

    #[test]
    fn test_inkling_metal_q8_0_q2_0_iq4_nl_iq1_s_situ_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. Q8_0 dense GEMV (`ink_q8_0_gemv_bf16`)
        let (m, k, t) = (32usize, 256usize, 3usize);
        let rb_q8 = GgmlType::Q8_0.row_bytes(k);
        let mut w_q8 = vec![0u8; m * rb_q8];
        for r in 0..m {
            for b in 0..(k / 32) {
                let off = r * rb_q8 + b * 34;
                w_q8[off..off + 2].copy_from_slice(&f16::from_f32(0.03 + 0.002 * r as f32).to_le_bytes());
                for j in 0..32 {
                    w_q8[off + 2 + j] = next_u8();
                }
            }
        }
        let mut x_bf16 = vec![0u16; t * k];
        for (i, v) in x_bf16.iter_mut().enumerate() {
            *v = f32_to_bf16_rne(((i % 19) as f32 - 9.0) * 0.125);
        }
        let x_buf = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let w_buf = MtlBuffer::from_slice(dev, &w_q8).unwrap();
        let y_buf = MtlBuffer::alloc(dev, t * m * 2).unwrap();
        let mp = InkMatParams { m: m as u32, k: k as u32, t: t as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_q8_0_gemv_bf16").unwrap(),
                &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                (m.div_ceil(8), t, 1),
                (128, 1, 1),
            );
        });
        let y_got = y_buf.as_slice::<u16>(t * m);
        let mut row_f = vec![0.0f32; k];
        for ti in 0..t {
            for r in 0..m {
                dequant_row_f32(GgmlType::Q8_0, &w_q8[r * rb_q8..(r + 1) * rb_q8], &mut row_f).unwrap();
                let expected: f32 = (0..k).map(|c| row_f[c] * bf16_to_f32(x_bf16[ti * k + c])).sum();
                let got = bf16_to_f32(y_got[ti * m + r]);
                assert!(
                    (got - expected).abs() <= 0.05 * expected.abs().max(1.0),
                    "Q8_0 mismatch t={ti} r={r}: got={got} expected={expected}"
                );
            }
        }

        // 2. IQ1_S MoE gate_up + SiTU (`ink_moe_gu_situ_iq1s_decode`)
        let (k_gu, n_ff, k_used) = (256usize, 16usize, 2usize);
        let rb_iq1s = GgmlType::IQ1_S.row_bytes(k_gu);
        let exp_b = 2 * n_ff * rb_iq1s;
        let mut w_iq1s = vec![0u8; 4 * exp_b];
        for e in 0..4usize {
            for r in 0..(2 * n_ff) {
                let off = e * exp_b + r * rb_iq1s;
                w_iq1s[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.005 * e as f32).to_le_bytes());
                for j in 2..rb_iq1s {
                    w_iq1s[off + j] = next_u8();
                }
            }
        }
        let topk_ids = vec![2u32, 0u32];
        let x_gu_buf = MtlBuffer::from_slice(dev, &x_bf16[..k_gu]).unwrap();
        let w_gu_buf = MtlBuffer::from_slice(dev, &w_iq1s).unwrap();
        let ids_buf = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let h_buf = MtlBuffer::alloc(dev, k_used * n_ff * 4).unwrap();
        let moe_p = InkMoeParams {
            t: 1,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_used as u32,
            n_expert: 4,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[
                    (x_gu_buf.raw(), 0),
                    (w_gu_buf.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (ids_buf.raw(), 0),
                    (h_buf.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&moe_p))],
                (n_ff.div_ceil(8), k_used, 1),
                (64, 1, 1),
            );
        });
        let h_got = h_buf.as_slice::<f32>(k_used * n_ff);
        let mut wg_f = vec![0.0f32; k_gu];
        let mut wu_f = vec![0.0f32; k_gu];
        for (ki, &eid) in topk_ids.iter().enumerate() {
            for r in 0..n_ff {
                let g_off = eid as usize * exp_b + r * rb_iq1s;
                let u_off = eid as usize * exp_b + (n_ff + r) * rb_iq1s;
                dequant_row_f32(GgmlType::IQ1_S, &w_iq1s[g_off..g_off + rb_iq1s], &mut wg_f).unwrap();
                dequant_row_f32(GgmlType::IQ1_S, &w_iq1s[u_off..u_off + rb_iq1s], &mut wu_f).unwrap();
                let g: f32 = (0..k_gu).map(|c| wg_f[c] * bf16_to_f32(x_bf16[c])).sum();
                let u: f32 = (0..k_gu).map(|c| wu_f[c] * bf16_to_f32(x_bf16[c])).sum();
                let sig = 1.0 / (1.0 + (-g).exp());
                let exp_v = (4.0 * (g / 4.0).tanh() * sig) * (25.0 * (u / 25.0).tanh());
                assert!(
                    (h_got[ki * n_ff + r] - exp_v).abs() < 1e-3,
                    "IQ1_S+SiTU mismatch ki={ki} r={r}: got={} exp={exp_v}",
                    h_got[ki * n_ff + r]
                );
            }
        }

        // 3. Q2_0 & IQ4_NL MoE down (`ink_moe_down_q2_0_decode` & `ink_moe_down_iq4nl_decode`)
        let (k_dn, n_dn) = (128usize, 16usize);
        let h_in: Vec<f32> = (0..k_used * k_dn)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let topk_w = vec![3.0f32, 5.0f32];
        let h_in_buf = MtlBuffer::from_slice(dev, &h_in).unwrap();
        let w_rk_buf = MtlBuffer::from_slice(dev, &topk_w).unwrap();
        let out_buf = MtlBuffer::alloc(dev, n_dn * 4).unwrap();
        let dn_p = InkMoeParams {
            t: 1,
            k: k_dn as u32,
            n_out: n_dn as u32,
            k_used: k_used as u32,
            n_expert: 4,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        for &(ty, kname) in &[
            (GgmlType::Q2_0, "ink_moe_down_q2_0_decode"),
            (GgmlType::IQ4_NL, "ink_moe_down_iq4nl_decode"),
        ] {
            let rb = ty.row_bytes(k_dn);
            let eb = n_dn * rb;
            let mut w_dn = vec![0u8; 4 * eb];
            let blks_per_row = k_dn / ty.block_elems();
            let bb = ty.block_bytes();
            for e in 0..4usize {
                for r in 0..n_dn {
                    for b in 0..blks_per_row {
                        let off = e * eb + r * rb + b * bb;
                        w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.04 + 0.01 * e as f32).to_le_bytes());
                        for j in 2..bb {
                            w_dn[off + j] = next_u8();
                        }
                    }
                }
            }
            let w_dn_buf = MtlBuffer::from_slice(dev, &w_dn).unwrap();
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(kname).unwrap(),
                    &[
                        (h_in_buf.raw(), 0),
                        (w_dn_buf.raw(), 0),
                        (ids_buf.raw(), 0),
                        (w_rk_buf.raw(), 0),
                        (out_buf.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(8), 1, 1),
                    (64, 1, 1),
                );
            });
            let got = out_buf.as_slice::<f32>(n_dn);
            let mut wr = vec![0.0f32; k_dn];
            for r in 0..n_dn {
                let mut exp_sum = 0.0f32;
                for (ki, &eid) in topk_ids.iter().enumerate() {
                    let off = eid as usize * eb + r * rb;
                    dequant_row_f32(ty, &w_dn[off..off + rb], &mut wr).unwrap();
                    let dot: f32 = (0..k_dn).map(|c| wr[c] * h_in[ki * k_dn + c]).sum();
                    exp_sum += topk_w[ki] * dot;
                }
                assert!(
                    (got[r] - exp_sum).abs() < 1e-3 * exp_sum.abs().max(1.0),
                    "{ty:?} MoE down mismatch r={r}: got={} exp={exp_sum}",
                    got[r]
                );
            }
        }
    }

    #[test]
    fn test_inkling_short_conv_clip_mix_loop_ctrl_rel_attn_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        // 1. Dynamic + static short convolution (`ink_short_conv_bf16`)
        let (t, c, head_dim) = (4usize, 256usize, 128usize);
        let n_heads = c / head_dim;
        let cur_bf16: Vec<u16> = (0..t * c)
            .map(|i| f32_to_bf16_rne(((i % 17) as f32 - 8.0) * 0.25))
            .collect();
        let w_conv: Vec<f32> = (0..c * 4).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let dyn_taps: Vec<f32> = (0..t * n_heads * 4)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.15)
            .collect();
        let hist: Vec<f32> = (0..3 * c).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();

        let cur_b = MtlBuffer::from_slice(dev, &cur_bf16).unwrap();
        let w_b = MtlBuffer::from_slice(dev, &w_conv).unwrap();
        let dyn_b = MtlBuffer::from_slice(dev, &dyn_taps).unwrap();
        let hist_b = MtlBuffer::from_slice(dev, &hist).unwrap();
        let dummy_res = MtlBuffer::alloc(dev, t * c * 4).unwrap();
        let out_b = MtlBuffer::alloc(dev, t * c * 4).unwrap();
        let cp = InkShortConvParams {
            t: t as u32,
            c: c as u32,
            head_dim: head_dim as u32,
            has_dynamic: 1,
            inv_sqrt_n: 1.0 / 3.0,
            add_res: 0,
            pad0: 0,
            pad1: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_short_conv_bf16").unwrap(),
                &[
                    (cur_b.raw(), 0),
                    (w_b.raw(), 0),
                    (dyn_b.raw(), 0),
                    (hist_b.raw(), 0),
                    (dummy_res.raw(), 0),
                    (out_b.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&cp))],
                (c.div_ceil(32), t.div_ceil(4), 1),
                (32, 4, 1),
            );
        });
        let got_conv = out_b.as_slice::<f32>(t * c);
        for ti in 0..t {
            for ci in 0..c {
                let get_x = |lag: usize| -> f32 {
                    if ti >= lag {
                        bf16_to_f32(cur_bf16[(ti - lag) * c + ci])
                    } else {
                        hist[(3 - (lag - ti)) * c + ci]
                    }
                };
                let (x0, x1, x2, x3) = (get_x(0), get_x(1), get_x(2), get_x(3));
                let w = &w_conv[ci * 4..ci * 4 + 4];
                let h_i = ci / head_dim;
                let d = &dyn_taps[(ti * n_heads + h_i) * 4..(ti * n_heads + h_i) * 4 + 4];
                let static_v = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
                let dyn_v = x0 * d[0] + x1 * d[1] + x2 * d[2] + x3 * d[3];
                let exp_v = (x0 + static_v + dyn_v) / 3.0;
                assert!(
                    (got_conv[ti * c + ci] - exp_v).abs() < 1e-4,
                    "short_conv mismatch t={ti} c={ci}: got={} exp={exp_v}",
                    got_conv[ti * c + ci]
                );
            }
        }

        // 2. Relative-position bias + sink attention (`ink_attn_single_pass`)
        let (n_h, n_kv, d_h, rel_len, rel_ext, kv_len) = (3usize, 1usize, 128usize, 16usize, 8usize, 5usize);
        let q: Vec<f32> = (0..n_h * d_h).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let k_h16: Vec<u16> = (0..kv_len * n_kv * d_h)
            .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.1).to_bits())
            .collect();
        let v_h16: Vec<u16> = (0..kv_len * n_kv * d_h)
            .map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.2).to_bits())
            .collect();
        let r_vec: Vec<f32> = (0..n_h * rel_len).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let rel_bias: Vec<f32> = (0..rel_ext * rel_len).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let sinks = vec![0.5f32, -0.3f32, 1.2f32];
        let gate_fp16: Vec<u16> = (0..n_h * d_h)
            .map(|i| f16::from_f32(((i % 9) as f32 - 4.0) * 0.3).to_bits())
            .collect();

        let q_b = MtlBuffer::from_slice(dev, &q).unwrap();
        let k_b = MtlBuffer::from_slice(dev, &k_h16).unwrap();
        let v_b = MtlBuffer::from_slice(dev, &v_h16).unwrap();
        let r_b = MtlBuffer::from_slice(dev, &r_vec).unwrap();
        let rb_b = MtlBuffer::from_slice(dev, &rel_bias).unwrap();
        let s_b = MtlBuffer::from_slice(dev, &sinks).unwrap();
        let g_b = MtlBuffer::from_slice(dev, &gate_fp16).unwrap();
        let o_b = MtlBuffer::alloc(dev, n_h * d_h * 2).unwrap();

        let ap = InkAttnParams {
            t: 1,
            n_head: n_h as u32,
            n_head_kv: n_kv as u32,
            head_dim: d_h as u32,
            pos_start: (kv_len - 1) as u32,
            k_cap: kv_len as u32,
            is_swa: 0,
            swa_window: 1024,
            rel_len: rel_len as u32,
            rel_extent: rel_ext as u32,
            n_splits: 1,
            scale: 1.0 / (d_h as f32).sqrt(),
            gate_is_fp16: 1,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_attn_single_pass").unwrap(),
                &[
                    (q_b.raw(), 0),
                    (k_b.raw(), 0),
                    (v_b.raw(), 0),
                    (r_b.raw(), 0),
                    (rb_b.raw(), 0),
                    (s_b.raw(), 0),
                    (g_b.raw(), 0),
                    (o_b.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&ap))],
                (n_kv, 1, 1),
                (32, n_h / n_kv, 1),
            );
        });
        let got_o = o_b.as_slice::<u16>(n_h * d_h);
        for hi in 0..n_h {
            let mut scores = vec![0.0f32; kv_len];
            for pos_k in 0..kv_len {
                let mut dot = 0.0f32;
                for d in 0..d_h {
                    dot += q[hi * d_h + d] * f16::from_bits(k_h16[pos_k * d_h + d]).to_f32();
                }
                let dist = (kv_len - 1) - pos_k;
                let mut rb = 0.0f32;
                for rl in 0..rel_len {
                    rb += r_vec[hi * rel_len + rl] * rel_bias[dist * rel_len + rl];
                }
                scores[pos_k] = dot / (d_h as f32).sqrt() + rb;
            }
            let m = scores.iter().copied().fold(sinks[hi], f32::max);
            let mut denom = (sinks[hi] - m).exp();
            let mut acc = vec![0.0f32; d_h];
            for pos_k in 0..kv_len {
                let w = (scores[pos_k] - m).exp();
                denom += w;
                for d in 0..d_h {
                    acc[d] += w * f16::from_bits(v_h16[pos_k * d_h + d]).to_f32();
                }
            }
            for d in 0..d_h {
                let g = f16::from_bits(gate_fp16[hi * d_h + d]).to_f32();
                let sig = 1.0 / (1.0 + (-g).exp());
                let exp_v = (acc[d] / denom) * sig;
                let got_v = bf16_to_f32(got_o[hi * d_h + d]);
                assert!(
                    (got_v - exp_v).abs() < 5e-3,
                    "rel_attn mismatch h={hi} d={d}: got={got_v} exp={exp_v}"
                );
            }
        }
    }

    #[test]
    fn test_inkling_ane_bridge_iq4xs_q2_0_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let bridge = AneBridgePipelines::from_context(&ctx).expect("AneBridgePipelines");
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let (m, k) = (64usize, 256usize);
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        for &ty in &[
            GgmlType::Q2_0,
            GgmlType::IQ4_NL,
            GgmlType::Q8_0,
            GgmlType::IQ1_S,
            GgmlType::IQ4_XS,
        ] {
            let rb = ty.row_bytes(k);
            let blks = k / ty.block_elems();
            let bb = ty.block_bytes();
            let mut raw = vec![0u8; m * rb];
            for r in 0..m {
                for b in 0..blks {
                    let off = r * rb + b * bb;
                    raw[off..off + 2].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
                    for j in 2..bb {
                        raw[off + j] = next_u8();
                    }
                }
            }
            let w_buf = MtlBuffer::from_slice(dev, &raw).unwrap();
            let dst = MtlBuffer::alloc(dev, m * k * 2).unwrap();
            run_cb(&ctx, |enc| {
                bridge
                    .encode_dequant_ggml_tile(
                        enc,
                        ty,
                        &w_buf,
                        0,
                        Some(&iq_tbl),
                        &dst,
                        m,
                        k,
                        0,
                        0,
                        m,
                        k,
                    )
                    .unwrap();
            });
            let got = dst.as_slice::<u16>(m * k);
            let mut ref_row = vec![0.0f32; k];
            for r in 0..m {
                dequant_row_f32(ty, &raw[r * rb..(r + 1) * rb], &mut ref_row).unwrap();
                for c in 0..k {
                    let exp_h = f16::from_f32(ref_row[c]).to_f32();
                    let got_h = f16::from_bits(got[r * k + c]).to_f32();
                    assert!(
                        (got_h - exp_h).abs() <= 1e-2 * exp_h.abs().max(1.0),
                        "ANE tile dequant mismatch for {ty:?} at ({r},{c}): got={got_h} exp={exp_h}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_inkling_mma_prefill_gemm_and_grouped_moe_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0x5EED_C0DE_1122_3344u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. F32 32x32 MMA GEMM (`ink_f32_gemm_f32_in`) with non-multiple T=37, M=48, K=64
        let (m, k, t) = (48usize, 64usize, 37usize);
        let x: Vec<f32> = (0..t * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let xb = MtlBuffer::from_slice(dev, &x).unwrap();
        let wb = MtlBuffer::from_slice(dev, &w).unwrap();
        let yb = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let mp = InkMatParams { m: m as u32, k: k as u32, t: t as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_f32_in").unwrap(),
                &[(xb.raw(), 0), (wb.raw(), 0), (yb.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                (m.div_ceil(32), t.div_ceil(32), 1),
                (128, 1, 1),
            );
        });
        let yg = yb.as_slice::<f32>(t * m);
        for ti in 0..t {
            for r in 0..m {
                let exp: f32 = (0..k).map(|c| x[ti * k + c] * w[r * k + c]).sum();
                assert!(
                    (yg[ti * m + r] - exp).abs() < 1e-3,
                    "ink_f32_gemm_f32_in mismatch t={ti} r={r}: got={} exp={exp}",
                    yg[ti * m + r]
                );
            }
        }

        // 2. Grouped BT=32 MMA MoE (`ink_moe_build_groups` + `ink_moe_gu_situ_iq1s_grouped` + `ink_moe_down_q2_0_grouped`)
        let (t_m, k_gu, n_ff, k_used, n_exp) = (20usize, 256usize, 32usize, 2usize, 4usize);
        let total_slots = t_m * k_used;
        let max_tiles = n_exp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let x_bf16: Vec<u16> = (0..t_m * k_gu)
            .map(|i| f32_to_bf16_rne(((i % 15) as f32 - 7.0) * 0.1))
            .collect();
        let topk_ids: Vec<u32> = (0..total_slots).map(|i| (i * 3 + 1) as u32 % n_exp as u32).collect();

        let rb_iq1s = GgmlType::IQ1_S.row_bytes(k_gu);
        let eb_gu = 2 * n_ff * rb_iq1s;
        let mut w_gu = vec![0u8; n_exp * eb_gu];
        for e in 0..n_exp {
            for r in 0..(2 * n_ff) {
                let off = e * eb_gu + r * rb_iq1s;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.004 * e as f32).to_le_bytes());
                for j in 2..rb_iq1s {
                    w_gu[off + j] = next_u8();
                }
            }
        }
        let xb_m = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let wg_m = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let ids_m = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let s_slots = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
        let t_st = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
        let t_cnt = MtlBuffer::alloc(dev, max_tiles * 4).unwrap();
        let meta = MtlBuffer::alloc(dev, 16).unwrap();
        let h_grp = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();
        let h_dec = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: n_exp as u32,
            tile_bt: INKLING_MOE_GROUP_BT as u32,
            k_used: k_used as u32,
        };
        let gu_p = InkMoeParams {
            t: t_m as u32,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_used as u32,
            n_expert: n_exp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_build_groups").unwrap(),
                &[
                    (ids_m.raw(), 0),
                    (s_slots.raw(), 0),
                    (s_toks.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&grp_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(),
                &[
                    (xb_m.raw(), 0),
                    (wg_m.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (s_slots.raw(), 0),
                    (s_toks.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                    (h_grp.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(16), max_tiles, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[
                    (xb_m.raw(), 0),
                    (wg_m.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (ids_m.raw(), 0),
                    (h_dec.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(8), k_used, t_m),
                (64, 1, 1),
            );
        });
        let g_out = h_grp.as_slice::<f32>(total_slots * n_ff);
        let d_out = h_dec.as_slice::<f32>(total_slots * n_ff);
        for i in 0..(total_slots * n_ff) {
            assert!(
                (g_out[i] - d_out[i]).abs() < 5e-3 * d_out[i].abs().max(1.0),
                "Grouped MMA vs decode IQ1_S+SiTU mismatch at {i}: grp={} dec={}",
                g_out[i],
                d_out[i]
            );
        }
    }

    #[test]
    fn test_inkling_mma_64x32_dense_and_grouped_moe_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        let mut seed = 0xD00D_F00D_CAFE_1234u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        // 1. Dense BM=64, BN=32 GEMMs with non-multiple T=73 (>= 48), M=48, K=64 (and K=256 for Q8_0)
        let (m, k, t) = (48usize, 64usize, 73usize);
        let x_f32: Vec<f32> = (0..t * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let w_f32: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();

        let xb_f = MtlBuffer::from_slice(dev, &x_f32).unwrap();
        let xb_b = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let wb_f = MtlBuffer::from_slice(dev, &w_f32).unwrap();
        let wb_b = MtlBuffer::from_slice(dev, &w_bf16).unwrap();
        let y_f32_buf = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let y_bf_w_buf = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let y_bf_in_buf = MtlBuffer::alloc(dev, t * m * 4).unwrap();
        let y_bf_out_buf = MtlBuffer::alloc(dev, t * m * 2).unwrap();
        let mp = InkMatParams { m: m as u32, k: k as u32, t: t as u32, pad0: 0 };

        run_cb(&ctx, |enc| {
            let grid = (m.div_ceil(32), t.div_ceil(64), 1);
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_f32_in_64x32").unwrap(),
                &[(xb_f.raw(), 0), (wb_f.raw(), 0), (y_f32_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_bf16_gemm_f32_64x32").unwrap(),
                &[(xb_b.raw(), 0), (wb_b.raw(), 0), (y_bf_w_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_bf16_in_64x32").unwrap(),
                &[(xb_b.raw(), 0), (wb_f.raw(), 0), (y_bf_in_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_f32_gemm_bf16_to_bf16_64x32").unwrap(),
                &[(xb_b.raw(), 0), (wb_f.raw(), 0), (y_bf_out_buf.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mp))],
                grid,
                (128, 1, 1),
            );
        });

        let g_f32 = y_f32_buf.as_slice::<f32>(t * m);
        let g_bf_w = y_bf_w_buf.as_slice::<f32>(t * m);
        let g_bf_in = y_bf_in_buf.as_slice::<f32>(t * m);
        let g_bf_out = y_bf_out_buf.as_slice::<u16>(t * m);
        for ti in 0..t {
            for r in 0..m {
                let exp_f: f32 = (0..k).map(|c| x_f32[ti * k + c] * w_f32[r * k + c]).sum();
                let exp_b: f32 = (0..k)
                    .map(|c| bf16_to_f32(x_bf16[ti * k + c]) * bf16_to_f32(w_bf16[r * k + c]))
                    .sum();
                let exp_bi: f32 = (0..k)
                    .map(|c| bf16_to_f32(x_bf16[ti * k + c]) * w_f32[r * k + c])
                    .sum();
                assert!((g_f32[ti * m + r] - exp_f).abs() < 2e-3, "f32_64x32 mismatch ({ti},{r})");
                assert!((g_bf_w[ti * m + r] - exp_b).abs() < 2e-3, "bf16_64x32 mismatch ({ti},{r})");
                assert!((g_bf_in[ti * m + r] - exp_bi).abs() < 2e-3, "f32_bf16in_64x32 mismatch ({ti},{r})");
                let got_bo = bf16_to_f32(g_bf_out[ti * m + r]);
                assert!(
                    (got_bo - exp_bi).abs() <= 0.02 * exp_bi.abs().max(0.5),
                    "f32_bf16_to_bf16_64x32 mismatch ({ti},{r}): got={got_bo} exp={exp_bi}"
                );
            }
        }

        // 2. Q8_0 BM=64, BN=32 GEMM (`ink_q8_0_gemm_bf16_64x32`)
        let (mq, kq, tq) = (48usize, 256usize, 73usize);
        let rb_q8 = GgmlType::Q8_0.row_bytes(kq);
        let mut w_q8 = vec![0u8; mq * rb_q8];
        for r in 0..mq {
            for b in 0..(kq / 32) {
                let off = r * rb_q8 + b * 34;
                w_q8[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.001 * r as f32).to_le_bytes());
                for j in 0..32 {
                    w_q8[off + 2 + j] = next_u8();
                }
            }
        }
        let xq_bf16: Vec<u16> = (0..tq * kq)
            .map(|i| f32_to_bf16_rne(((i % 19) as f32 - 9.0) * 0.1))
            .collect();
        let xq_b = MtlBuffer::from_slice(dev, &xq_bf16).unwrap();
        let wq_b = MtlBuffer::from_slice(dev, &w_q8).unwrap();
        let yq_b = MtlBuffer::alloc(dev, tq * mq * 2).unwrap();
        let mpq = InkMatParams { m: mq as u32, k: kq as u32, t: tq as u32, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_q8_0_gemm_bf16_64x32").unwrap(),
                &[(xq_b.raw(), 0), (wq_b.raw(), 0), (yq_b.raw(), 0)],
                &[(3, bytemuck::bytes_of(&mpq))],
                (mq.div_ceil(32), tq.div_ceil(64), 1),
                (128, 1, 1),
            );
        });
        let yq_got = yq_b.as_slice::<u16>(tq * mq);
        let mut row_f = vec![0.0f32; kq];
        for r in 0..mq {
            dequant_row_f32(GgmlType::Q8_0, &w_q8[r * rb_q8..(r + 1) * rb_q8], &mut row_f).unwrap();
            for ti in 0..tq {
                let exp: f32 = (0..kq).map(|c| row_f[c] * bf16_to_f32(xq_bf16[ti * kq + c])).sum();
                let got = bf16_to_f32(yq_got[ti * mq + r]);
                assert!(
                    (got - exp).abs() <= 0.05 * exp.abs().max(1.0),
                    "q8_0_64x32 mismatch t={ti} r={r}: got={got} exp={exp}"
                );
            }
        }

        // 3. Dual 64x32 (`cnt >= 48`) + 32x32 (`rem < 48`) Grouped MoE (`gate_up` + `down` Q2_0 & IQ4_NL)
        // Construct expert counts [112 (64+48), 75 (64+11), 47 (32+15), 22 (22)] => total_slots = 256 (T=128, k_used=2)
        // Expected tiles: n64 = 2 + 1 + 0 + 0 = 3; n32 = 0 + 1 + 2 + 1 = 4!
        let (t_m, k_gu, n_ff, k_used, n_exp) = (128usize, 256usize, 32usize, 2usize, 4usize);
        let total_slots = t_m * k_used;
        let mut topk_ids = Vec::with_capacity(total_slots);
        topk_ids.extend(std::iter::repeat_n(0u32, 112));
        topk_ids.extend(std::iter::repeat_n(1u32, 75));
        topk_ids.extend(std::iter::repeat_n(2u32, 47));
        topk_ids.extend(std::iter::repeat_n(3u32, 22));
        assert_eq!(topk_ids.len(), total_slots);

        let max_tiles_32 = n_exp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let max_tiles_64 = total_slots / INKLING_MMA_64X32_THRESHOLD;
        let x_m_bf16: Vec<u16> = (0..t_m * k_gu)
            .map(|i| f32_to_bf16_rne(((i % 15) as f32 - 7.0) * 0.08))
            .collect();
        let rb_iq1s = GgmlType::IQ1_S.row_bytes(k_gu);
        let eb_gu = 2 * n_ff * rb_iq1s;
        let mut w_gu = vec![0u8; n_exp * eb_gu];
        for e in 0..n_exp {
            for r in 0..(2 * n_ff) {
                let off = e * eb_gu + r * rb_iq1s;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.02 + 0.003 * e as f32).to_le_bytes());
                for j in 2..rb_iq1s {
                    w_gu[off + j] = next_u8();
                }
            }
        }
        let xb_m = MtlBuffer::from_slice(dev, &x_m_bf16).unwrap();
        let wg_m = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let ids_m = MtlBuffer::from_slice(dev, &topk_ids).unwrap();
        let s_slots = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_st = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_cnt = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let meta = MtlBuffer::alloc(dev, 16).unwrap();
        let h_grp = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();
        let h_dec = MtlBuffer::alloc(dev, total_slots * n_ff * 4).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: n_exp as u32,
            tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
            k_used: k_used as u32,
        };
        let gu_p = InkMoeParams {
            t: t_m as u32,
            k: k_gu as u32,
            n_out: n_ff as u32,
            k_used: k_used as u32,
            n_expert: n_exp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_build_groups").unwrap(),
                &[
                    (ids_m.raw(), 0),
                    (s_slots.raw(), 0),
                    (s_toks.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&grp_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            let gu_bufs = [
                (xb_m.raw(), 0),
                (wg_m.raw(), 0),
                (iq_tbl.raw(), 0),
                (s_slots.raw(), 0),
                (s_toks.raw(), 0),
                (t_exp.raw(), 0),
                (t_st.raw(), 0),
                (t_cnt.raw(), 0),
                (meta.raw(), 0),
                (h_grp.raw(), 0),
            ];
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(),
                &gu_bufs,
                &[(10, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(16), max_tiles_32, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_2d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_grouped_64x32").unwrap(),
                &gu_bufs,
                &[(10, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(16), max_tiles_64, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_3d(
                enc,
                ctx.pipeline("ink_moe_gu_situ_iq1s_decode").unwrap(),
                &[
                    (xb_m.raw(), 0),
                    (wg_m.raw(), 0),
                    (iq_tbl.raw(), 0),
                    (ids_m.raw(), 0),
                    (h_dec.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&gu_p))],
                (n_ff.div_ceil(8), k_used, t_m),
                (64, 1, 1),
            );
        });
        let m_slice = meta.as_slice::<u32>(2);
        assert_eq!(m_slice[0], 4, "expected 4 32-tiles for counts [112,75,47,22]");
        assert_eq!(m_slice[1], 3, "expected 3 64-tiles for counts [112,75,47,22]");
        let g_out = h_grp.as_slice::<f32>(total_slots * n_ff);
        let d_out = h_dec.as_slice::<f32>(total_slots * n_ff);
        for i in 0..(total_slots * n_ff) {
            assert!(
                (g_out[i] - d_out[i]).abs() < 5e-3 * d_out[i].abs().max(1.0),
                "Dual 64x32+32x32 IQ1_S+SiTU mismatch at {i}: grp={} dec={}",
                g_out[i],
                d_out[i]
            );
        }

        // Verify both Q2_0 and IQ4_NL dual 64x32+32x32 grouped down vs BOTH pure 32x32 grouped (near 0-ULP) and FP32 decode
        let (k_dn, n_dn) = (128usize, 48usize);
        let h_in_dn: Vec<f32> = (0..total_slots * k_dn)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.15)
            .collect();
        let topk_w: Vec<f32> = (0..total_slots).map(|i| 0.5 + 0.25 * (i % 5) as f32).collect();
        let h_dn_b = MtlBuffer::from_slice(dev, &h_in_dn).unwrap();
        let tw_b = MtlBuffer::from_slice(dev, &topk_w).unwrap();
        let y_slot_b = MtlBuffer::alloc(dev, total_slots * n_dn * 4).unwrap();
        let y_slot_32_b = MtlBuffer::alloc(dev, total_slots * n_dn * 4).unwrap();
        let y_grp_b = MtlBuffer::alloc(dev, t_m * n_dn * 4).unwrap();
        let y_grp32_b = MtlBuffer::alloc(dev, t_m * n_dn * 4).unwrap();
        let y_dec_b = MtlBuffer::alloc(dev, t_m * n_dn * 4).unwrap();
        let s_slots32 = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks32 = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp32 = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_st32 = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let t_cnt32 = MtlBuffer::alloc(dev, max_tiles_32 * 4).unwrap();
        let meta32 = MtlBuffer::alloc(dev, 16).unwrap();
        let grp32_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: n_exp as u32,
            tile_bt: INKLING_MOE_GROUP_BT as u32,
            k_used: k_used as u32,
        };
        let dn_p = InkMoeParams {
            t: t_m as u32,
            k: k_dn as u32,
            n_out: n_dn as u32,
            k_used: k_used as u32,
            n_expert: n_exp as u32,
            situ_beta: 4.0,
            situ_lb: 25.0,
            act_bf16: 0,
        };
        for &(ty, prefix) in &[(GgmlType::Q2_0, "q2_0"), (GgmlType::IQ4_NL, "iq4nl")] {
            let rb = ty.row_bytes(k_dn);
            let eb = n_dn * rb;
            let blks = k_dn / ty.block_elems();
            let bb = ty.block_bytes();
            let mut w_dn = vec![0u8; n_exp * eb];
            for e in 0..n_exp {
                for r in 0..n_dn {
                    for b in 0..blks {
                        let off = e * eb + r * rb + b * bb;
                        w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.03 + 0.005 * e as f32).to_le_bytes());
                        for j in 2..bb {
                            w_dn[off + j] = next_u8();
                        }
                    }
                }
            }
            let w_dn_b = MtlBuffer::from_slice(dev, &w_dn).unwrap();
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_moe_build_groups").unwrap(),
                    &[
                        (ids_m.raw(), 0),
                        (s_slots32.raw(), 0),
                        (s_toks32.raw(), 0),
                        (t_exp32.raw(), 0),
                        (t_st32.raw(), 0),
                        (t_cnt32.raw(), 0),
                        (meta32.raw(), 0),
                    ],
                    &[(7, bytemuck::bytes_of(&grp32_p))],
                    (1, 1, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                let dn_bufs = [
                    (h_dn_b.raw(), 0),
                    (w_dn_b.raw(), 0),
                    (s_slots.raw(), 0),
                    (t_exp.raw(), 0),
                    (t_st.raw(), 0),
                    (t_cnt.raw(), 0),
                    (meta.raw(), 0),
                    (y_slot_b.raw(), 0),
                ];
                let dn32_bufs = [
                    (h_dn_b.raw(), 0),
                    (w_dn_b.raw(), 0),
                    (s_slots32.raw(), 0),
                    (t_exp32.raw(), 0),
                    (t_st32.raw(), 0),
                    (t_cnt32.raw(), 0),
                    (meta32.raw(), 0),
                    (y_slot_32_b.raw(), 0),
                ];
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_grouped")).unwrap(),
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), max_tiles_32, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_grouped_64x32")).unwrap(),
                    &dn_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), max_tiles_64, 1),
                    (128, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_grouped")).unwrap(),
                    &dn32_bufs,
                    &[(8, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), max_tiles_32, 1),
                    (128, 1, 1),
                );
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_weighted_sum").unwrap(),
                    &[(y_slot_b.raw(), 0), (tw_b.raw(), 0), (y_grp_b.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), t_m.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_moe_weighted_sum").unwrap(),
                    &[(y_slot_32_b.raw(), 0), (tw_b.raw(), 0), (y_grp32_b.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(32), t_m.div_ceil(4), 1),
                    (32, 4, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline(&format!("ink_moe_down_{prefix}_decode")).unwrap(),
                    &[
                        (h_dn_b.raw(), 0),
                        (w_dn_b.raw(), 0),
                        (ids_m.raw(), 0),
                        (tw_b.raw(), 0),
                        (y_dec_b.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&dn_p))],
                    (n_dn.div_ceil(8), t_m, 1),
                    (64, 1, 1),
                );
            });
            let g_dn = y_grp_b.as_slice::<f32>(t_m * n_dn);
            let g32_dn = y_grp32_b.as_slice::<f32>(t_m * n_dn);
            let d_dn = y_dec_b.as_slice::<f32>(t_m * n_dn);
            for i in 0..(t_m * n_dn) {
                assert!(
                    (g_dn[i] - g32_dn[i]).abs() < 1e-5,
                    "Dual 64x32+32x32 vs pure 32x32 {ty:?} down mismatch at {i}: grp64={} grp32={}",
                    g_dn[i],
                    g32_dn[i]
                );
                assert!(
                    (g_dn[i] - d_dn[i]).abs() < 2.5e-2 * d_dn[i].abs().max(1.0),
                    "Dual 64x32+32x32 {ty:?} down vs FP32 decode mismatch at {i}: grp={} dec={}",
                    g_dn[i],
                    d_dn[i]
                );
            }
        }
    }

    #[test]
    fn test_inkling_bf16_prefill_activations_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        // 1. Verify BF16 prefill scratch RAM is substantially smaller (~45%+ savings) than FP32 scratch
        let hp_mock = InklingHyperParams {
            n_phys: 24,
            core_start: 6,
            core_end: 18,
            n_passes: 3,
            n_slots: 48,
            gate_rank: 64,
            hidden: 2304,
            n_head: 24,
            n_head_kv: 8,
            head_dim: 128,
            q_dim: 3072,
            kv_dim: 1024,
            n_expert: 128,
            n_expert_used: 8,
            n_ff_exp: 1152,
            vocab_padded: 201_024,
            vocab_unpadded: 200_058,
            rms_eps: 1e-6,
            qk_clip: 22.627_417,
            rel_len: 16,
            rel_extent: 1024,
            rel_clip: 8.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            swa_window: 1024,
            is_swa_phys: vec![true; 24],
            l_cache: 4,
            attn_res_block_size: 6,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            expert_weights_scale: 8.0,
            expert_weights_norm_eps: 1e-20,
            final_logit_softcapping: 30.0,
        };
        let sc_bf16 = InklingScratch::alloc(dev, &hp_mock, 128, true).unwrap();
        let sc_f32 = InklingScratch::alloc(dev, &hp_mock, 128, false).unwrap();
        assert_eq!(sc_bf16.act_elem_bytes, 2);
        assert_eq!(sc_f32.act_elem_bytes, 4);
        assert!(
            sc_bf16.total_bytes() * 100 < sc_f32.total_bytes() * 68,
            "BF16 prefill scratch {} should save >32% vs FP32 {}",
            sc_bf16.total_bytes(),
            sc_f32.total_bytes()
        );

        // 2. Compare BF16 vs FP32 `attn_res_mix`, `loop_ctrl_concat_norm`, `loop_ctrl_apply`, `short_conv_bf16_to_bf16` at H=2304, T=12
        let (t, h, n_blocks, n_q) = (12usize, 2304usize, 2usize, 3usize);
        let cur_f: Vec<f32> = (0..t * h).map(|i| ((i % 23) as f32 - 11.0) * 0.125).collect();
        let cur_b: Vec<u16> = cur_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let nb_f: Vec<f32> = (0..n_blocks * t * h).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let nb_b: Vec<u16> = nb_f.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let q_w: Vec<f32> = (0..n_q * h).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();

        let cur_fb = MtlBuffer::from_slice(dev, &cur_f).unwrap();
        let cur_bb = MtlBuffer::from_slice(dev, &cur_b).unwrap();
        let nb_fb = MtlBuffer::from_slice(dev, &nb_f).unwrap();
        let nb_bb = MtlBuffer::from_slice(dev, &nb_b).unwrap();
        let qw_b = MtlBuffer::from_slice(dev, &q_w).unwrap();
        let mix_f_out = MtlBuffer::alloc(dev, n_q * t * h * 4).unwrap();
        let mix_b_out = MtlBuffer::alloc(dev, n_q * t * h * 2).unwrap();
        let cat_f_out = MtlBuffer::alloc(dev, t * 2 * h * 4).unwrap();
        let cat_b_out = MtlBuffer::alloc(dev, t * 2 * h * 2).unwrap();
        let app_f_out = MtlBuffer::alloc(dev, t * h * 4).unwrap();
        let app_b_out = MtlBuffer::alloc(dev, t * h * 2).unwrap();

        let mix_p = InkMixParams {
            t: t as u32,
            h: h as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_q as u32,
            inv_sqrt_h: 1.0 / (h as f32).sqrt(),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let lcp = InkLoopCtrlParams { t: t as u32, h: h as u32, pad0: 0, pad1: 0 };

        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_attn_res_mix").unwrap(),
                &[(nb_fb.raw(), 0), (cur_fb.raw(), 0), (qw_b.raw(), 0), (mix_f_out.raw(), 0)],
                &[(4, bytemuck::bytes_of(&mix_p))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_attn_res_mix_bf16").unwrap(),
                &[(nb_bb.raw(), 0), (cur_bb.raw(), 0), (qw_b.raw(), 0), (mix_b_out.raw(), 0)],
                &[(4, bytemuck::bytes_of(&mix_p))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_concat_norm").unwrap(),
                &[(cur_fb.raw(), 0), (nb_fb.raw(), 0), (cat_f_out.raw(), 0)],
                &[(3, bytemuck::bytes_of(&lcp))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_concat_norm_bf16").unwrap(),
                &[(cur_bb.raw(), 0), (nb_bb.raw(), 0), (cat_b_out.raw(), 0)],
                &[(3, bytemuck::bytes_of(&lcp))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_apply").unwrap(),
                &[
                    (cur_fb.raw(), 0),
                    (nb_fb.raw(), 0),
                    (cur_fb.raw(), 0),
                    (nb_fb.raw(), 0),
                    (app_f_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&lcp))],
                ((t * h).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_loop_ctrl_apply_bf16").unwrap(),
                &[
                    (cur_bb.raw(), 0),
                    (nb_bb.raw(), 0),
                    (cur_bb.raw(), 0),
                    (nb_bb.raw(), 0),
                    (app_b_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&lcp))],
                ((t * h).div_ceil(256), 1, 1),
                (256, 1, 1),
            );
        });
        let mf = mix_f_out.as_slice::<f32>(n_q * t * h);
        let mb = mix_b_out.as_slice::<u16>(n_q * t * h);
        for i in 0..(n_q * t * h) {
            let b = bf16_to_f32(mb[i]);
            assert!(
                (b - mf[i]).abs() <= 0.02 * mf[i].abs().max(0.25),
                "attn_res_mix_bf16 mismatch at {i}: bf16={b} f32={}",
                mf[i]
            );
        }
        let cf = cat_f_out.as_slice::<f32>(t * 2 * h);
        let cb_out = cat_b_out.as_slice::<u16>(t * 2 * h);
        for i in 0..(t * 2 * h) {
            let b = bf16_to_f32(cb_out[i]);
            assert!(
                (b - cf[i]).abs() <= 0.02 * cf[i].abs().max(0.25),
                "loop_ctrl_concat_norm_bf16 mismatch at {i}: bf16={b} f32={}",
                cf[i]
            );
        }
        let af = app_f_out.as_slice::<f32>(t * h);
        let ab = app_b_out.as_slice::<u16>(t * h);
        for i in 0..(t * h) {
            let b = bf16_to_f32(ab[i]);
            assert!(
                (b - af[i]).abs() <= 0.02 * af[i].abs().max(0.25),
                "loop_ctrl_apply_bf16 mismatch at {i}: bf16={b} f32={}",
                af[i]
            );
        }

        // 3. MoE SiTU + down + weighted_sum with `act_bf16 = 1` vs `act_bf16 = 0`
        let (tm, km, nff, ku, nexp) = (64usize, 256usize, 64usize, 2usize, 4usize);
        let total_slots = tm * ku;
        let max_t32 = nexp + total_slots.div_ceil(INKLING_MOE_GROUP_BT);
        let max_t64 = total_slots / INKLING_MMA_64X32_THRESHOLD;
        let mut seed = 0x9988_7766_5544_3322u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        let x_bf: Vec<u16> = (0..tm * km).map(|i| f32_to_bf16_rne(((i % 13) as f32 - 6.0) * 0.1)).collect();
        let ids: Vec<u32> = (0..total_slots).map(|i| if i < 60 { 0 } else { (i % nexp) as u32 }).collect();
        let tw: Vec<f32> = (0..total_slots).map(|i| 1.0 + 0.2 * (i % 4) as f32).collect();

        let rb_gu = GgmlType::IQ1_S.row_bytes(km);
        let eb_gu = 2 * nff * rb_gu;
        let mut w_gu = vec![0u8; nexp * eb_gu];
        for e in 0..nexp {
            for r in 0..(2 * nff) {
                let off = e * eb_gu + r * rb_gu;
                w_gu[off..off + 2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
                for j in 2..rb_gu { w_gu[off + j] = next_u8(); }
            }
        }
        let rb_dn = GgmlType::Q2_0.row_bytes(nff);
        let eb_dn = 64 * rb_dn;
        let mut w_dn = vec![0u8; nexp * eb_dn];
        for e in 0..nexp {
            for r in 0..64 {
                let off = e * eb_dn + r * rb_dn;
                w_dn[off..off + 2].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
                for j in 2..rb_dn { w_dn[off + j] = next_u8(); }
            }
        }

        let xb = MtlBuffer::from_slice(dev, &x_bf).unwrap();
        let wgb = MtlBuffer::from_slice(dev, &w_gu).unwrap();
        let wdb = MtlBuffer::from_slice(dev, &w_dn).unwrap();
        let idb = MtlBuffer::from_slice(dev, &ids).unwrap();
        let twb = MtlBuffer::from_slice(dev, &tw).unwrap();
        let s_slots = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let s_toks = MtlBuffer::alloc(dev, total_slots * 4).unwrap();
        let t_exp = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
        let t_st = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
        let t_cnt = MtlBuffer::alloc(dev, max_t32 * 4).unwrap();
        let meta = MtlBuffer::alloc(dev, 16).unwrap();

        let h_f32 = MtlBuffer::alloc(dev, total_slots * nff * 4).unwrap();
        let h_bf16 = MtlBuffer::alloc(dev, total_slots * nff * 2).unwrap();
        let ys_f32 = MtlBuffer::alloc(dev, total_slots * 64 * 4).unwrap();
        let ys_bf16 = MtlBuffer::alloc(dev, total_slots * 64 * 2).unwrap();
        let out_f32 = MtlBuffer::alloc(dev, tm * 64 * 4).unwrap();
        let out_bf16 = MtlBuffer::alloc(dev, tm * 64 * 2).unwrap();

        let grp_p = InkGroupBuildParams {
            total_slots: total_slots as u32,
            n_expert: nexp as u32,
            tile_bt: INKLING_MOE_GROUP_BT_64 as u32,
            k_used: ku as u32,
        };
        let gu_f = InkMoeParams { t: tm as u32, k: km as u32, n_out: nff as u32, k_used: ku as u32, n_expert: nexp as u32, situ_beta: 4.0, situ_lb: 25.0, act_bf16: 0 };
        let gu_b = InkMoeParams { act_bf16: 1, ..gu_f };
        let dn_f = InkMoeParams { t: tm as u32, k: nff as u32, n_out: 64, k_used: ku as u32, n_expert: nexp as u32, situ_beta: 4.0, situ_lb: 25.0, act_bf16: 0 };
        let dn_b = InkMoeParams { act_bf16: 1, ..dn_f };

        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_moe_build_groups").unwrap(),
                &[(idb.raw(), 0), (s_slots.raw(), 0), (s_toks.raw(), 0), (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0)],
                &[(7, bytemuck::bytes_of(&grp_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            for (gp, dp, hb, ysb, ob) in [
                (&gu_f, &dn_f, &h_f32, &ys_f32, &out_f32),
                (&gu_b, &dn_b, &h_bf16, &ys_bf16, &out_bf16),
            ] {
                let gbufs = [(xb.raw(), 0), (wgb.raw(), 0), (iq_tbl.raw(), 0), (s_slots.raw(), 0), (s_toks.raw(), 0), (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0), (hb.raw(), 0)];
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_gu_situ_iq1s_grouped").unwrap(), &gbufs, &[(10, bytemuck::bytes_of(gp))], (nff.div_ceil(16), max_t32, 1), (128, 1, 1));
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_gu_situ_iq1s_grouped_64x32").unwrap(), &gbufs, &[(10, bytemuck::bytes_of(gp))], (nff.div_ceil(16), max_t64, 1), (128, 1, 1));
                MetalContext::barrier_all(enc);
                let dbufs = [(hb.raw(), 0), (wdb.raw(), 0), (s_slots.raw(), 0), (t_exp.raw(), 0), (t_st.raw(), 0), (t_cnt.raw(), 0), (meta.raw(), 0), (ysb.raw(), 0)];
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_down_q2_0_grouped").unwrap(), &dbufs, &[(8, bytemuck::bytes_of(dp))], (64usize.div_ceil(32), max_t32, 1), (128, 1, 1));
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_down_q2_0_grouped_64x32").unwrap(), &dbufs, &[(8, bytemuck::bytes_of(dp))], (64usize.div_ceil(32), max_t64, 1), (128, 1, 1));
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(enc, ctx.pipeline("ink_moe_weighted_sum").unwrap(), &[(ysb.raw(), 0), (twb.raw(), 0), (ob.raw(), 0)], &[(3, bytemuck::bytes_of(dp))], (64usize.div_ceil(32), tm.div_ceil(4), 1), (32, 4, 1));
                MetalContext::barrier_all(enc);
            }
        });
        let of = out_f32.as_slice::<f32>(tm * 64);
        let ob = out_bf16.as_slice::<u16>(tm * 64);
        for i in 0..(tm * 64) {
            let bv = bf16_to_f32(ob[i]);
            assert!(
                (bv - of[i]).abs() <= 0.03 * of[i].abs().max(0.25),
                "BF16 MoE pipeline mismatch at {i}: bf16={bv} f32={}",
                of[i]
            );
        }
    }

    #[test]
    fn test_inkling_shared_kv_splitk_attention_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;

        let (n_h, n_kv, d_h, rel_len, rel_ext) = (24usize, 8usize, 128usize, 16usize, 32usize);
        let gqa_ratio = n_h / n_kv;
        let max_t_tile = (12 / gqa_ratio).clamp(1, 4);

        // Test both global (T=1, T=5, T=10) and SWA ring-wrapped (T=6, pos_start=60, k_cap=48, swa_window=32)!
        let cases: &[(usize, usize, usize, u32, usize, usize)] = &[
            (1, 40, 80, 0, 1024, 4),
            (5, 40, 80, 0, 1024, 4),
            (10, 35, 80, 0, 1024, 3),
            (6, 60, 48, 1, 32, 3),
        ];

        for &(t_len, pos_start, k_cap, is_swa, swa_window, n_splits) in cases {
            let q: Vec<f32> = (0..t_len * n_h * d_h).map(|i| ((i % 11) as f32 - 5.0) * 0.09).collect();
            let k_h16: Vec<u16> = (0..k_cap * n_kv * d_h)
                .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.08).to_bits())
                .collect();
            let v_h16: Vec<u16> = (0..k_cap * n_kv * d_h)
                .map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.18).to_bits())
                .collect();
            let r_vec: Vec<f32> = (0..t_len * n_h * rel_len).map(|i| ((i % 5) as f32 - 2.0) * 0.15).collect();
            let rel_bias: Vec<f32> = (0..rel_ext * rel_len).map(|i| ((i % 9) as f32 - 4.0) * 0.08).collect();
            let sinks: Vec<f32> = (0..t_len * n_h).map(|i| ((i % 7) as f32 - 3.0) * 0.35).collect();
            let gate_bf16: Vec<u16> = (0..t_len * n_h * d_h)
                .map(|i| f32_to_bf16_rne(((i % 9) as f32 - 4.0) * 0.25))
                .collect();

            let q_b = MtlBuffer::from_slice(dev, &q).unwrap();
            let k_b = MtlBuffer::from_slice(dev, &k_h16).unwrap();
            let v_b = MtlBuffer::from_slice(dev, &v_h16).unwrap();
            let r_b = MtlBuffer::from_slice(dev, &r_vec).unwrap();
            let rb_b = MtlBuffer::from_slice(dev, &rel_bias).unwrap();
            let s_b = MtlBuffer::from_slice(dev, &sinks).unwrap();
            let g_b = MtlBuffer::from_slice(dev, &gate_bf16).unwrap();
            let part_o = MtlBuffer::alloc(dev, t_len * n_h * n_splits * d_h * 4).unwrap();
            let part_ml = MtlBuffer::alloc(dev, t_len * n_h * n_splits * 8).unwrap();
            let out_split = MtlBuffer::alloc(dev, t_len * n_h * d_h * 2).unwrap();
            let out_1pass = MtlBuffer::alloc(dev, t_len * n_h * d_h * 2).unwrap();

            let ap = InkAttnParams {
                t: t_len as u32,
                n_head: n_h as u32,
                n_head_kv: n_kv as u32,
                head_dim: d_h as u32,
                pos_start: pos_start as u32,
                k_cap: k_cap as u32,
                is_swa,
                swa_window: swa_window as u32,
                rel_len: rel_len as u32,
                rel_extent: rel_ext as u32,
                n_splits: n_splits as u32,
                scale: 1.0 / (d_h as f32).sqrt(),
                gate_is_fp16: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let t_tile = t_len.min(max_t_tile);
            run_cb(&ctx, |enc| {
                MetalContext::dispatch_3d(
                    enc,
                    ctx.pipeline("ink_attn_splitk_part").unwrap(),
                    &[
                        (q_b.raw(), 0),
                        (k_b.raw(), 0),
                        (v_b.raw(), 0),
                        (r_b.raw(), 0),
                        (rb_b.raw(), 0),
                        (s_b.raw(), 0),
                        (part_o.raw(), 0),
                        (part_ml.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&ap))],
                    (n_kv, n_splits, t_len.div_ceil(t_tile)),
                    (32, gqa_ratio, t_tile),
                );
                MetalContext::barrier_all(enc);
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_attn_splitk_reduce").unwrap(),
                    &[
                        (part_o.raw(), 0),
                        (part_ml.raw(), 0),
                        (g_b.raw(), 0),
                        (out_split.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&ap))],
                    (n_h, t_len, 1),
                    (32, 1, 1),
                );
                MetalContext::dispatch_2d(
                    enc,
                    ctx.pipeline("ink_attn_single_pass").unwrap(),
                    &[
                        (q_b.raw(), 0),
                        (k_b.raw(), 0),
                        (v_b.raw(), 0),
                        (r_b.raw(), 0),
                        (rb_b.raw(), 0),
                        (s_b.raw(), 0),
                        (g_b.raw(), 0),
                        (out_1pass.raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&ap))],
                    (n_kv, t_len, 1),
                    (32, gqa_ratio, 1),
                );
            });
            let got_s = out_split.as_slice::<u16>(t_len * n_h * d_h);
            let got_1 = out_1pass.as_slice::<u16>(t_len * n_h * d_h);
            for i in 0..(t_len * n_h * d_h) {
                let vs = bf16_to_f32(got_s[i]);
                let v1 = bf16_to_f32(got_1[i]);
                assert!(
                    (vs - v1).abs() <= 5e-3 * v1.abs().max(0.25),
                    "Shared-KV Split-K mismatch (T={t_len}, is_swa={is_swa}) at {i}: splitk={vs} single_pass={v1}"
                );
            }
        }
    }

    #[test]
    fn test_inkling_rmsnorm_h2304_register_resident_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let (t, h, eps) = (17usize, 2304usize, 1e-6f32);

        let x_f32: Vec<f32> = (0..t * h)
            .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.125)
            .collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let w_f32: Vec<f32> = (0..h).map(|i| 0.5 + ((i % 17) as f32) * 0.0625).collect();

        let xf_b = MtlBuffer::from_slice(dev, &x_f32).unwrap();
        let xb_b = MtlBuffer::from_slice(dev, &x_bf16).unwrap();
        let w_b = MtlBuffer::from_slice(dev, &w_f32).unwrap();

        let y_b2f = MtlBuffer::alloc(dev, t * h * 4).unwrap();
        let y_b2b = MtlBuffer::alloc(dev, t * h * 2).unwrap();
        let y_f2b = MtlBuffer::alloc(dev, t * h * 2).unwrap();
        let y_uf = MtlBuffer::alloc(dev, t * h * 4).unwrap();
        let y_ub = MtlBuffer::alloc(dev, t * h * 2).unwrap();

        let np = InkNormParams { t: t as u32, h: h as u32, eps, pad0: 0 };
        run_cb(&ctx, |enc| {
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_bf16_to_f32").unwrap(),
                &[(xb_b.raw(), 0), (w_b.raw(), 0), (y_b2f.raw(), 0)],
                &[(3, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_bf16_to_bf16").unwrap(),
                &[(xb_b.raw(), 0), (w_b.raw(), 0), (y_b2b.raw(), 0)],
                &[(3, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_f32_to_bf16").unwrap(),
                &[(xf_b.raw(), 0), (w_b.raw(), 0), (y_f2b.raw(), 0)],
                &[(3, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_unit_f32").unwrap(),
                &[(xf_b.raw(), 0), (y_uf.raw(), 0)],
                &[(2, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
            MetalContext::dispatch_1d(
                enc,
                ctx.pipeline("ink_rms_norm_unit_bf16").unwrap(),
                &[(xb_b.raw(), 0), (y_ub.raw(), 0)],
                &[(2, bytemuck::bytes_of(&np))],
                (t, 1, 1),
                (256, 1, 1),
            );
        });

        let g_b2f = y_b2f.as_slice::<f32>(t * h);
        let g_b2b = y_b2b.as_slice::<u16>(t * h);
        let g_f2b = y_f2b.as_slice::<u16>(t * h);
        let g_uf = y_uf.as_slice::<f32>(t * h);
        let g_ub = y_ub.as_slice::<u16>(t * h);

        for ti in 0..t {
            let ss_f: f64 = (0..h).map(|d| (x_f32[ti * h + d] as f64).powi(2)).sum();
            let inv_f = 1.0f32 / ((ss_f / h as f64) as f32 + eps).sqrt();
            let ss_b: f64 = (0..h).map(|d| (bf16_to_f32(x_bf16[ti * h + d]) as f64).powi(2)).sum();
            let inv_b = 1.0f32 / ((ss_b / h as f64) as f32 + eps).sqrt();

            for d in 0..h {
                let idx = ti * h + d;
                let xf = x_f32[idx];
                let xb = bf16_to_f32(x_bf16[idx]);
                let wd = w_f32[d];

                let exp_b2f = xb * inv_b * wd;
                assert!(
                    (g_b2f[idx] - exp_b2f).abs() < 1e-5,
                    "rms_norm_bf16_to_f32 H=2304 mismatch ({ti},{d}): got={} exp={exp_b2f}",
                    g_b2f[idx]
                );
                assert_eq!(
                    g_b2b[idx],
                    f32_to_bf16_rne(g_b2f[idx]),
                    "rms_norm_bf16_to_bf16 H=2304 not bit-exact with bf16(bf16_to_f32) at ({ti},{d})"
                );
                let exp_f2b = f32_to_bf16_rne(xf * inv_f * wd);
                assert!(
                    (bf16_to_f32(g_f2b[idx]) - bf16_to_f32(exp_f2b)).abs() <= 1e-2 * exp_b2f.abs().max(0.1),
                    "rms_norm_f32_to_bf16 H=2304 mismatch ({ti},{d})"
                );
                let exp_uf = xf * inv_f;
                assert!(
                    (g_uf[idx] - exp_uf).abs() < 1e-5,
                    "rms_norm_unit_f32 H=2304 mismatch ({ti},{d}): got={} exp={exp_uf}",
                    g_uf[idx]
                );
                assert_eq!(
                    g_ub[idx],
                    f32_to_bf16_rne(xb * inv_b),
                    "rms_norm_unit_bf16 H=2304 not 0-ULP bit-exact at ({ti},{d})"
                );
            }
        }
    }

    #[test]
    fn test_inkling_short_spec_lm_head_and_conv_rollback_parity() {
        let ctx = make_test_ctx();
        let dev = &ctx.device;
        let iq_tbl = MtlBuffer::from_slice(dev, &build_iq_tables_gpu_bytes()).unwrap();

        // 1. Verify shortlist construction: sorted, deduplicated, exact K_short, includes 0.. and special IDs
        let specials = [200_006u32, 200_008, 200_004, 200_010, 200_001, 200_049, 200_006, 999_999];
        let sl = build_shortlist_ids(200_058, 4096, &specials);
        assert_eq!(sl.len(), 4096);
        assert!(sl.windows(2).all(|w| w[0] < w[1]), "shortlist must be strictly sorted & deduped");
        assert_eq!(sl[0], 0);
        assert!(sl.contains(&4080));
        for &sp in &[200_001u32, 200_004, 200_006, 200_008, 200_010, 200_049] {
            assert!(sl.binary_search(&sp).is_ok(), "missing special token {sp} in shortlist");
        }
        assert!(sl.binary_search(&999_999).is_err(), "out-of-range ID must be filtered");

        // 2. GPU 0-ULP argmax parity: batched M=4 full-vocab lm_head + ink_argmax_batch_f32
        //    vs 4x M=1 full-vocab lm_head + ink_argmax_f32, AND zero-RAM shortlist lm_head parity!
        let (v_out, h, m_batch, softcap) = (1024usize, 2304usize, 4usize, 30.0f32);
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        let h_batch_bf16: Vec<u16> = (0..m_batch * h)
            .map(|i| {
                let row = i / h;
                let col = i % h;
                let v = ((((col * (row + 3) + row * 19) % 29) as f32) - 14.0) * 0.08;
                f32_to_bf16_rne(v)
            })
            .collect();
        let h_batch_buf = MtlBuffer::from_slice(dev, &h_batch_bf16).unwrap();

        let sl_ids = build_shortlist_ids(v_out, 256, &[900, 950, 1001, 1023]);
        let sl_k = sl_ids.len();
        let sl_buf = MtlBuffer::from_slice(dev, &sl_ids).unwrap();

        // Test IQ4_XS (Inkling-2-Mini's actual output.weight dtype) + Q4_K + Q8_0!
        let test_dtypes = [
            (GgmlType::IQ4_XS, "iq_iq4xs_lm_head_t1", "iq_iq4xs_lm_head_t4", "ink_lm_head_shortlist_iq4xs", true),
            (GgmlType::Q4_K, "q4k_lm_head_t1", "q4k_lm_head_t24", "ink_lm_head_shortlist_q4k", false),
            (GgmlType::Q8_0, "ink_lm_head_batch_q8_0", "ink_lm_head_batch_q8_0", "ink_lm_head_shortlist_q8_0", false),
        ];

        let logits_m4 = MtlBuffer::alloc(dev, m_batch * v_out * 4).unwrap();
        let logits_m1 = MtlBuffer::alloc(dev, m_batch * v_out * 4).unwrap();
        let logits_sl = MtlBuffer::alloc(dev, sl_k * 4).unwrap();
        let argmax_m4 = MtlBuffer::alloc(dev, m_batch * 4).unwrap();
        let argmax_m1 = MtlBuffer::alloc(dev, m_batch * 4).unwrap();
        let argmax_sl = MtlBuffer::alloc(dev, 16).unwrap();

        for &(dtype, k_t1, k_t4, k_sl, uses_iq_tbl) in &test_dtypes {
            let row_b = dtype.row_bytes(h);
            let blk_b = dtype.block_bytes();
            let n_blk = h / dtype.block_elems();
            let mut w_raw = vec![0u8; v_out * row_b];
            for r in 0..v_out {
                for b in 0..n_blk {
                    let off = r * row_b + b * blk_b;
                    let scale = 0.015 + ((r % 11) as f32) * 0.0025;
                    w_raw[off..off + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
                    if dtype == GgmlType::Q4_K {
                        w_raw[off + 2..off + 4].copy_from_slice(&f16::from_f32(0.004).to_le_bytes());
                        for j in 4..blk_b {
                            w_raw[off + j] = next_u8();
                        }
                    } else {
                        for j in 2..blk_b {
                            w_raw[off + j] = next_u8();
                        }
                    }
                }
            }
            let w_buf = MtlBuffer::from_slice(dev, &w_raw).unwrap();

            run_cb(&ctx, |enc| {
                // Batched M=4 full-vocab lm_head
                if dtype == GgmlType::Q8_0 {
                    let p4 = InkLmBatchParams { m: v_out as u32, k: h as u32, b: m_batch as u32, softcap };
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline(k_t4).unwrap(),
                        &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (logits_m4.raw(), 0)],
                        &[(3, bytemuck::bytes_of(&p4))],
                        (v_out.div_ceil(8), 1, 1),
                        (128, 1, 1),
                    );
                } else {
                    let p4 = Q4kGemvParams {
                        m: v_out as u32,
                        n: h as u32,
                        b: m_batch as u32,
                        out_f32: 1,
                        logit_scale: 1.0,
                        softcap,
                        pad0: 0,
                        pad1: 0,
                    };
                    if uses_iq_tbl {
                        let (rows_tg, tgs) = iq_t24_rows_tgs(dtype);
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline(k_t4).unwrap(),
                            &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (logits_m4.raw(), 0), (iq_tbl.raw(), 0)],
                            &[(4, bytemuck::bytes_of(&p4))],
                            (v_out.div_ceil(rows_tg), 1, 1),
                            (tgs, 1, 1),
                        );
                    } else {
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline(k_t4).unwrap(),
                            &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (logits_m4.raw(), 0)],
                            &[(3, bytemuck::bytes_of(&p4))],
                            (v_out.div_ceil(16), 1, 1),
                            (64, 1, 1),
                        );
                    }
                }
                MetalContext::barrier_all(enc);
                let abp = InkArgmaxBatchParams {
                    vocab_unpadded: v_out as u32,
                    n_rows: m_batch as u32,
                    row_stride: v_out as u32,
                    pad0: 0,
                };
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_argmax_batch_f32").unwrap(),
                    &[(logits_m4.raw(), 0), (argmax_m4.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&abp))],
                    (m_batch, 1, 1),
                    (256, 1, 1),
                );

                // 4 separate M=1 full-vocab lm_head + ink_argmax_f32 calls
                for r in 0..m_batch {
                    let x_off = r * h * 2;
                    let y_off = r * v_out * 4;
                    if dtype == GgmlType::Q8_0 {
                        let p1 = InkLmBatchParams { m: v_out as u32, k: h as u32, b: 1, softcap };
                        MetalContext::dispatch_1d(
                            enc,
                            ctx.pipeline(k_t1).unwrap(),
                            &[(h_batch_buf.raw(), x_off), (w_buf.raw(), 0), (logits_m1.raw(), y_off)],
                            &[(3, bytemuck::bytes_of(&p1))],
                            (v_out.div_ceil(8), 1, 1),
                            (128, 1, 1),
                        );
                    } else {
                        let p1 = Q4kGemvParams {
                            m: v_out as u32,
                            n: h as u32,
                            b: 1,
                            out_f32: 1,
                            logit_scale: 1.0,
                            softcap,
                            pad0: 0,
                            pad1: 0,
                        };
                        if uses_iq_tbl {
                            let (rows_tg, tgs) = iq_t1_rows_tgs(dtype);
                            MetalContext::dispatch_1d(
                                enc,
                                ctx.pipeline(k_t1).unwrap(),
                                &[(h_batch_buf.raw(), x_off), (w_buf.raw(), 0), (logits_m1.raw(), y_off), (iq_tbl.raw(), 0)],
                                &[(4, bytemuck::bytes_of(&p1))],
                                (v_out.div_ceil(rows_tg), 1, 1),
                                (tgs, 1, 1),
                            );
                        } else {
                            MetalContext::dispatch_1d(
                                enc,
                                ctx.pipeline(k_t1).unwrap(),
                                &[(h_batch_buf.raw(), x_off), (w_buf.raw(), 0), (logits_m1.raw(), y_off)],
                                &[(3, bytemuck::bytes_of(&p1))],
                                (v_out.div_ceil(16), 1, 1),
                                (64, 1, 1),
                            );
                        }
                    }
                    MetalContext::barrier_all(enc);
                    let ap1 = InkArgmaxParams { vocab_unpadded: v_out as u32, pad0: 0, pad1: 0, pad2: 0 };
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline("ink_argmax_f32").unwrap(),
                        &[(logits_m1.raw(), y_off), (argmax_m1.raw(), r * 4)],
                        &[(2, bytemuck::bytes_of(&ap1))],
                        (1, 1, 1),
                        (256, 1, 1),
                    );
                }

                // Shortlist lm_head + ink_argmax_shortlist_f32 on row 0
                let slp = InkShortlistLmParams { k_short: sl_k as u32, h: h as u32, softcap, pad0: 0 };
                if dtype == GgmlType::Q8_0 {
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline(k_sl).unwrap(),
                        &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (sl_buf.raw(), 0), (logits_sl.raw(), 0)],
                        &[(4, bytemuck::bytes_of(&slp))],
                        (sl_k.div_ceil(8), 1, 1),
                        (128, 1, 1),
                    );
                } else {
                    MetalContext::dispatch_1d(
                        enc,
                        ctx.pipeline(k_sl).unwrap(),
                        &[(h_batch_buf.raw(), 0), (w_buf.raw(), 0), (sl_buf.raw(), 0), (iq_tbl.raw(), 0), (logits_sl.raw(), 0)],
                        &[(5, bytemuck::bytes_of(&slp))],
                        (sl_k.div_ceil(8), 1, 1),
                        (64, 1, 1),
                    );
                }
                MetalContext::barrier_all(enc);
                let ap_sl = InkArgmaxParams { vocab_unpadded: sl_k as u32, pad0: 0, pad1: 0, pad2: 0 };
                MetalContext::dispatch_1d(
                    enc,
                    ctx.pipeline("ink_argmax_shortlist_f32").unwrap(),
                    &[(logits_sl.raw(), 0), (sl_buf.raw(), 0), (argmax_sl.raw(), 0)],
                    &[(3, bytemuck::bytes_of(&ap_sl))],
                    (1, 1, 1),
                    (256, 1, 1),
                );
            });

            let am4 = argmax_m4.as_slice::<u32>(m_batch);
            let am1 = argmax_m1.as_slice::<u32>(m_batch);
            assert_eq!(am4, am1, "{dtype:?} batched M=4 full-vocab lm_head must have 0-ULP argmax parity with M=1");

            let l4 = logits_m4.as_slice::<f32>(m_batch * v_out);
            let l1 = logits_m1.as_slice::<f32>(m_batch * v_out);
            for i in 0..(m_batch * v_out) {
                assert!(
                    (l4[i] - l1[i]).abs() < 1e-4,
                    "{dtype:?} M=4 vs M=1 logit diff at {i}: m4={} m1={}",
                    l4[i],
                    l1[i]
                );
            }

            let lsl = logits_sl.as_slice::<f32>(sl_k);
            let mut exp_best_v = f32::NEG_INFINITY;
            let mut exp_best_id = 0u32;
            for (slot_i, &vid) in sl_ids.iter().enumerate() {
                let ref_v = l1[vid as usize];
                assert!(
                    (lsl[slot_i] - ref_v).abs() < 1e-3 * ref_v.abs().max(1.0),
                    "{dtype:?} shortlist logit mismatch at slot {slot_i} (vocab {vid}): got={} exp={ref_v}",
                    lsl[slot_i]
                );
                if ref_v > exp_best_v {
                    exp_best_v = ref_v;
                    exp_best_id = vid;
                }
            }
            let got_sl_id = argmax_sl.as_slice::<u32>(1)[0];
            assert_eq!(
                got_sl_id, exp_best_id,
                "{dtype:?} shortlist argmax mismatch: got={got_sl_id} exp={exp_best_id}"
            );
        }

        // 3. GPU 0-ULP short-conv snapshot + 4-step burst + mid-burst rollback parity (`n_keep = 1, 2, 3`)
        let c_dim = 256usize;
        let l_hist = 3usize;
        let init_hist: Vec<f32> = (0..l_hist * c_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let step_x_f32: Vec<Vec<f32>> = (0..4)
            .map(|s| {
                (0..c_dim)
                    .map(|c| (((s * 31 + c * 7 + 5) % 23) as f32 - 11.0) * 0.125)
                    .collect()
            })
            .collect();
        let step_x_bf16: Vec<Vec<u16>> = step_x_f32
            .iter()
            .map(|v| v.iter().map(|&x| f32_to_bf16_rne(x)).collect())
            .collect();

        for n_keep in 1..=3usize {
            // Burst path: snapshot -> run all 4 steps updating live_hist + capturing to vc_raw[3 + s] -> rollback to n_keep!
            let live_hist_bf = MtlBuffer::from_slice(dev, &init_hist).unwrap();
            let live_hist_f32 = MtlBuffer::from_slice(dev, &init_hist).unwrap();
            let vc_raw_bf = MtlBuffer::alloc(dev, (l_hist + 4) * c_dim * 4).unwrap();
            let vc_raw_f32 = MtlBuffer::alloc(dev, (l_hist + 4) * c_dim * 4).unwrap();

            // Reference path: run ONLY `n_keep` steps on clean histories!
            let ref_hist_bf = MtlBuffer::from_slice(dev, &init_hist).unwrap();
            let ref_hist_f32 = MtlBuffer::from_slice(dev, &init_hist).unwrap();

            let x_bf_bufs: Vec<MtlBuffer> = step_x_bf16
                .iter()
                .map(|v| MtlBuffer::from_slice(dev, v).unwrap())
                .collect();
            let x_f32_bufs: Vec<MtlBuffer> = step_x_f32
                .iter()
                .map(|v| MtlBuffer::from_slice(dev, v).unwrap())
                .collect();

            let cp = InkShortConvParams {
                t: 1,
                c: c_dim as u32,
                head_dim: 128,
                has_dynamic: 0,
                inv_sqrt_n: 1.0,
                add_res: 0,
                pad0: 0,
                pad1: 0,
            };
            let n_el = c_dim as u32;
            let hist_bytes = l_hist * c_dim * 4;

            // Step 0 snapshot + 4 sequential burst steps + rollback blit
            let cb = ctx.new_command_buffer();
            InklingEngine::encode_copy_f32(&cb, live_hist_bf.raw(), 0, vc_raw_bf.raw(), 0, hist_bytes);
            InklingEngine::encode_copy_f32(&cb, live_hist_f32.raw(), 0, vc_raw_f32.raw(), 0, hist_bytes);
            let enc = MetalContext::new_concurrent_encoder(&cb);
            for s in 0..4usize {
                let cap_off = (l_hist + s) * c_dim * 4;
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_short_conv_update_hist_bf16").unwrap(),
                    &[(x_bf_bufs[s].raw(), 0), (live_hist_bf.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&cp))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_bf16_to_f32_vec").unwrap(),
                    &[(x_bf_bufs[s].raw(), 0), (vc_raw_bf.raw(), cap_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_short_conv_update_hist_f32").unwrap(),
                    &[(x_f32_bufs[s].raw(), 0), (live_hist_f32.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&cp))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                MetalContext::dispatch_1d(
                    &enc,
                    ctx.pipeline("ink_copy_f32_vec").unwrap(),
                    &[(x_f32_bufs[s].raw(), 0), (vc_raw_f32.raw(), cap_off)],
                    &[(2, bytemuck::bytes_of(&n_el))],
                    (c_dim.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );
                if s < n_keep {
                    MetalContext::dispatch_1d(
                        &enc,
                        ctx.pipeline("ink_short_conv_update_hist_bf16").unwrap(),
                        &[(x_bf_bufs[s].raw(), 0), (ref_hist_bf.raw(), 0)],
                        &[(2, bytemuck::bytes_of(&cp))],
                        (c_dim.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                    MetalContext::dispatch_1d(
                        &enc,
                        ctx.pipeline("ink_short_conv_update_hist_f32").unwrap(),
                        &[(x_f32_bufs[s].raw(), 0), (ref_hist_f32.raw(), 0)],
                        &[(2, bytemuck::bytes_of(&cp))],
                        (c_dim.div_ceil(256), 1, 1),
                        (256, 1, 1),
                    );
                }
                MetalContext::barrier_all(&enc);
            }
            enc.endEncoding();
            // Contiguous 3-row rollback blit from offset `n_keep * c_dim * 4`!
            InklingEngine::encode_copy_f32(
                &cb,
                vc_raw_bf.raw(),
                n_keep * c_dim * 4,
                live_hist_bf.raw(),
                0,
                hist_bytes,
            );
            InklingEngine::encode_copy_f32(
                &cb,
                vc_raw_f32.raw(),
                n_keep * c_dim * 4,
                live_hist_f32.raw(),
                0,
                hist_bytes,
            );
            cb.commit();
            crate::metal::wait_command_buffer_if(&cb, true);
            assert!(cb.error().is_none(), "conv rollback CB failed");

            let got_bf = live_hist_bf.as_slice::<u32>(l_hist * c_dim);
            let exp_bf = ref_hist_bf.as_slice::<u32>(l_hist * c_dim);
            assert_eq!(
                got_bf, exp_bf,
                "BF16 short-conv rollback (n_keep={n_keep}) must restore 0-ULP bit-exact history"
            );

            let got_f32 = live_hist_f32.as_slice::<u32>(l_hist * c_dim);
            let exp_f32 = ref_hist_f32.as_slice::<u32>(l_hist * c_dim);
            assert_eq!(
                got_f32, exp_f32,
                "F32 short-conv rollback (n_keep={n_keep}) must restore 0-ULP bit-exact history"
            );
        }
    }

    #[test]
    fn test_inkling_grammar_and_tools_interop_transitions() {
        // Synthetic mini-vocabulary matching Inkling-2 control tags + JSON + tool blocks
        const T_EOS: u32 = 0;
        const T_MODEL: u32 = 1;
        const T_THINK: u32 = 2;
        const T_TEXT: u32 = 3;
        const T_END_MSG: u32 = 4;
        const T_INVOKE_TOOL_JSON: u32 = 5;
        const T_PROSE: u32 = 6;
        const T_LBRACE: u32 = 7;
        const T_KEY_ANSWER: u32 = 8;
        const T_KEY_BAD: u32 = 9;
        const T_COLON_VAL: u32 = 10;
        const T_RBRACE: u32 = 11;
        const T_TOOL_TAG: u32 = 12;
        const T_LT: u32 = 13;
        const T_TOOL_WORD: u32 = 14;
        const T_GT: u32 = 15;
        const T_DIV_WORD: u32 = 16;
        const T_THINK_TEXT: u32 = 17;
        const V: usize = 18;

        let decode = |id: u32| -> Option<String> {
            let s = match id {
                T_EOS => "<|content_model_end_sampling|>",
                T_MODEL => "<|message_model|>",
                T_THINK => "<|content_thinking|>",
                T_TEXT => "<|content_text|>",
                T_END_MSG => "<|end_message|>",
                T_INVOKE_TOOL_JSON => "<|content_invoke_tool_json|>",
                T_PROSE => "Sure! Here is",
                T_LBRACE => "{",
                T_KEY_ANSWER => "\"answer\"",
                T_KEY_BAD => "\"forbidden\"",
                T_COLON_VAL => ": 42",
                T_RBRACE => "}",
                T_TOOL_TAG => "<tool>",
                T_LT => "<",
                T_TOOL_WORD => "tool",
                T_GT => ">",
                T_DIV_WORD => "div>",
                T_THINK_TEXT => "reasoning step...",
                _ => return None,
            };
            Some(s.to_string())
        };

        let ctrl = InklingGrammarControlIds {
            eos_id: T_EOS,
            eot_id: T_EOS,
            model_msg_id: Some(T_MODEL),
            thinking_start_id: Some(T_THINK),
            text_start_id: Some(T_TEXT),
            end_msg_id: Some(T_END_MSG),
            invoke_tool_json_id: Some(T_INVOKE_TOOL_JSON),
            invoke_tool_text_id: None,
        };
        let schema_spec = ResponseFormatSpec::JsonSchema {
            allowed_root_keys: Some(vec!["answer".to_string()]),
            required_root_keys: vec!["answer".to_string()],
        };
        let greedy = SamplingParams { temperature: 0.0, top_p: 1.0 };
        let mut rng = Rng64::new(42);
        let mk_logits = |scores: &[(u32, f32)]| -> Vec<f32> {
            let mut l = vec![-10.0f32; V];
            for &(id, s) in scores {
                l[id as usize] = s;
            }
            l
        };

        // Case 1: Strict JSON Schema (has_tools = false) masks prose AND tool tokens!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, false, false, 0);
            assert_eq!(g.phase(), InklingGrammarPhase::PendingChannel);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);

            // Even if prose and `<tool>` and `<|content_invoke_tool_json|>` have highest logits,
            // `has_tools == false` MUST mask them all and force `{`!
            let tok = g.select_token(
                &mk_logits(&[(T_INVOKE_TOOL_JSON, 12.0), (T_TOOL_TAG, 11.0), (T_PROSE, 10.0), (T_LBRACE, 2.0)]),
                greedy,
                &mut rng,
                decode,
            );
            assert_eq!(tok, T_LBRACE);
            assert!(!g.is_bypassed());

            // Rejects forbidden key & premature `}` (required key "answer" missing), selects `"answer"`!
            let tok = g.select_token(
                &mk_logits(&[(T_KEY_BAD, 10.0), (T_RBRACE, 9.0), (T_KEY_ANSWER, 3.0)]),
                greedy,
                &mut rng,
                decode,
            );
            assert_eq!(tok, T_KEY_ANSWER);
            assert_eq!(g.select_token(&mk_logits(&[(T_COLON_VAL, 8.0)]), greedy, &mut rng, decode), T_COLON_VAL);
            assert_eq!(g.select_token(&mk_logits(&[(T_RBRACE, 8.0)]), greedy, &mut rng, decode), T_RBRACE);
            assert!(g.is_json_complete());
            // Once JSON completes, `<|end_message|>` or EOS terminates cleanly
            assert_eq!(g.select_token(&mk_logits(&[(T_PROSE, 10.0), (T_EOS, 1.0)]), greedy, &mut rng, decode), T_EOS);
        }

        // Case 2: Thinking channel + budget cap -> transitions cleanly to strict JSON!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, false, true, 16);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(g.select_token(&mk_logits(&[(T_THINK, 9.0)]), greedy, &mut rng, decode), T_THINK);
            assert_eq!(g.phase(), InklingGrammarPhase::InThinkingChannel);
            // 17 chars > 16 char budget on first reasoning token -> second token forces `<|end_message|>`!
            assert_eq!(g.select_token(&mk_logits(&[(T_THINK_TEXT, 9.0)]), greedy, &mut rng, decode), T_THINK_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_THINK_TEXT, 9.0)]), greedy, &mut rng, decode), T_END_MSG);
            assert_eq!(g.phase(), InklingGrammarPhase::PendingChannel);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);
            assert_eq!(
                g.select_token(&mk_logits(&[(T_PROSE, 10.0), (T_LBRACE, 1.0)]), greedy, &mut rng, decode),
                T_LBRACE
            );
        }

        // Case 3A: Tools + JSON interop -> `<|content_invoke_tool_json|>` bypasses grammar!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_MODEL, 9.0)]), greedy, &mut rng, decode), T_MODEL);
            assert_eq!(
                g.select_token(&mk_logits(&[(T_INVOKE_TOOL_JSON, 10.0), (T_LBRACE, 2.0)]), greedy, &mut rng, decode),
                T_INVOKE_TOOL_JSON
            );
            assert!(g.is_bypassed());
            assert_eq!(g.phase(), InklingGrammarPhase::BypassedForTools);
            // Subsequent arbitrary tokens pass unconstrained!
            assert_eq!(g.select_token(&mk_logits(&[(T_PROSE, 10.0)]), greedy, &mut rng, decode), T_PROSE);
        }

        // Case 3B: Tools + JSON interop -> single-token `<tool>` after `<|content_text|>` bypasses grammar!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);
            assert_eq!(
                g.select_token(&mk_logits(&[(T_TOOL_TAG, 10.0), (T_LBRACE, 2.0)]), greedy, &mut rng, decode),
                T_TOOL_TAG
            );
            assert!(g.is_bypassed());
            assert_eq!(g.select_token(&mk_logits(&[(T_PROSE, 10.0)]), greedy, &mut rng, decode), T_PROSE);
        }

        // Case 3C: Tools + JSON interop -> multi-token `<` + `tool` + `>` bypasses grammar!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_LT, 10.0), (T_LBRACE, 1.0)]), greedy, &mut rng, decode), T_LT);
            assert_eq!(g.phase(), InklingGrammarPhase::MatchingToolPrefix);
            assert_eq!(g.select_token(&mk_logits(&[(T_TOOL_WORD, 10.0)]), greedy, &mut rng, decode), T_TOOL_WORD);
            assert_eq!(g.phase(), InklingGrammarPhase::MatchingToolPrefix);
            assert_eq!(g.select_token(&mk_logits(&[(T_GT, 10.0)]), greedy, &mut rng, decode), T_GT);
            assert_eq!(g.phase(), InklingGrammarPhase::BypassedForTools);
            assert!(g.is_bypassed());
        }

        // Case 3D: Divergent `<` + `div>` reverts from `MatchingToolPrefix` back to `ConstrainingJson`!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_LT, 10.0)]), greedy, &mut rng, decode), T_LT);
            assert_eq!(g.phase(), InklingGrammarPhase::MatchingToolPrefix);
            let tok = g.select_token(&mk_logits(&[(T_DIV_WORD, 10.0), (T_LBRACE, 2.0)]), greedy, &mut rng, decode);
            assert_eq!(tok, T_LBRACE);
            assert_eq!(g.phase(), InklingGrammarPhase::ConstrainingJson);
            assert!(!g.is_bypassed());
        }

        // Case 3E: Once `{` starts JSON with `has_tools = true`, `<tool>` cannot bypass mid-JSON!
        {
            let mut g = InklingGrammarGuard::new(&schema_spec, ctrl, true, false, 0);
            assert_eq!(g.select_token(&mk_logits(&[(T_TEXT, 9.0)]), greedy, &mut rng, decode), T_TEXT);
            assert_eq!(g.select_token(&mk_logits(&[(T_LBRACE, 10.0)]), greedy, &mut rng, decode), T_LBRACE);
            let tok = g.select_token(
                &mk_logits(&[(T_TOOL_TAG, 12.0), (T_INVOKE_TOOL_JSON, 11.0), (T_KEY_ANSWER, 3.0)]),
                greedy,
                &mut rng,
                decode,
            );
            assert_eq!(tok, T_KEY_ANSWER);
            assert!(!g.is_bypassed());
        }
    }
}
