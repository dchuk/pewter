#[allow(dead_code)]
mod dflash;
#[allow(dead_code)]
mod embed_stream;
#[allow(dead_code)]
mod engram;
#[allow(dead_code)]
mod expert_cache;
#[allow(dead_code)]
mod format;
#[allow(dead_code)]
mod metal;
#[allow(dead_code)]
mod model;
#[allow(dead_code)]
mod pack;
#[allow(dead_code)]
mod server;
#[allow(dead_code)]
mod state;
#[allow(dead_code)]
mod tokenizer;

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use objc2_metal::MTLCommandBuffer;

use crate::dflash::{DFlashDrafter, DFlashRingState, DFlashShortlist, verify_greedy, verify_greedy_k};
use crate::embed_stream::EmbedMode;
use crate::engram::EngramMode;
use crate::metal::MtlBuffer;
use crate::model::{LogitsMode, PupEngine};
use crate::pack::PackOptions;
use crate::server::{GenChunk, GenRequest, InferenceBackend};
use crate::state::{DEFAULT_MAX_SEQ, ModelState};
use crate::tokenizer::PupTokenizer;

fn default_pupbin_path() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("pups-metal")
            .join("pack-of-pups.pupbin")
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

#[derive(Parser)]
#[command(
    name = "pups",
    about = "Native Apple Silicon Rust + Metal inference engine for LoyalAI/Pack-of-Pups"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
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
        #[arg(long)]
        no_adaptive_draft: bool,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ)]
        max_seq: usize,
    },
    /// Generate text from a prompt
    Generate {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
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
        #[arg(long)]
        no_adaptive_draft: bool,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ)]
        max_seq: usize,
        #[arg(long)]
        thinking: bool,
        #[arg(long)]
        raw: bool,
    },
    /// Interactive streaming chat CLI
    Chat {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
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
        #[arg(long)]
        no_adaptive_draft: bool,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ)]
        max_seq: usize,
        #[arg(long)]
        thinking: bool,
    },
    /// Benchmark prefill (pp512) and 3-domain decode (tg128) + RAM footprint
    Bench {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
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
        #[arg(long)]
        no_adaptive_draft: bool,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ)]
        max_seq: usize,
    },
    /// Profile cold-DRAM per-component GPU breakdown (T=1, T=8, T=512) + DFlash2 diagnostics
    Profile {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ)]
        max_seq: usize,
    },
    /// Start an OpenAI-compatible HTTP + SSE streaming server
    Serve {
        #[arg(default_value_os_t = default_pupbin_path())]
        pupbin: PathBuf,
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
        #[arg(long)]
        no_adaptive_draft: bool,
        #[arg(long, default_value_t = DEFAULT_MAX_SEQ)]
        max_seq: usize,
    },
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
    #[repr(C)]
    struct TaskVmInfoRev1 {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
        min_address: u64,
        max_address: u64,
    }
    const TASK_VM_INFO: u32 = 22;
    let mut info: TaskVmInfoRev1 = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<TaskVmInfoRev1>() / std::mem::size_of::<u32>()) as u32;
    #[allow(deprecated)]
    let task = unsafe { libc::mach_task_self() };
    let kr = unsafe {
        libc::task_info(
            task,
            TASK_VM_INFO,
            (&mut info as *mut TaskVmInfoRev1) as *mut i32,
            &mut count,
        )
    };
    if kr == 0 {
        (
            info.phys_footprint as f64 / 1e9,
            info.resident_size as f64 / 1e9,
        )
    } else {
        (0.0, 0.0)
    }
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
    prefill_taps_buf: Option<MtlBuffer>,
    adaptive_draft: bool,
    lm_head_bits: u8,
    lm_q_or_ql_off: usize,
    lm_qh_off: usize,
    lm_s_off: usize,
    /// Exact sequence of token IDs currently committed in `self.state` (and `self.df_ring`)
    /// for zero-copy multi-turn prefix reuse in `pups serve`.
    fed_tokens: Vec<u32>,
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
        let t0 = Instant::now();
        let engine = PupEngine::new_full(
            pupbin,
            engram_mode,
            embed_mode,
            expert_cache_mib,
            max_seq,
            enable_dflash,
        )?;
        let state = ModelState::new_with_options(
            &engine.ctx.device,
            engine.manifest.num_layers,
            max_seq,
            engine.manifest.vocab_size,
            enable_dflash,
        )?;
        let tok_dir = PathBuf::from(&engine.manifest.engram_dir);
        let tokenizer = Arc::new(
            PupTokenizer::from_dir(&tok_dir)
                .with_context(|| format!("Failed to load tokenizer from {}", tok_dir.display()))?,
        );

        let (lm_head_bits, lm_q_or_ql_off, lm_qh_off, lm_s_off) = engine.lm_head_offsets();

        let (drafter, df_ring, df_shortlist, prefill_taps_buf) = if enable_dflash {
            let df_buf = engine
                .dflash_buf
                .clone()
                .ok_or_else(|| anyhow!("--dflash requested but .pupbin has no DFlash2 section"))?;
            let dr = DFlashDrafter::from_manifest(&engine.manifest, df_buf)?;
            let ring = DFlashRingState::with_max_chunk(&engine.ctx.device, 512)?;
            let sl = DFlashShortlist::new(&engine.ctx.device, engine.manifest.valid_vocab)?;
            let taps = MtlBuffer::alloc(&engine.ctx.device, 512 * 10240 * 2)?;
            (Some(dr), Some(ring), Some(sl), Some(taps))
        } else {
            (None, None, None, None)
        };

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let active_gb = engine.active_ram_bytes(&state) as f64 / 1e9;
        let (phys_gb, rss_gb) = macos_memory_gb();
        eprintln!(
            "[pups-metal] Loaded in {:.1} ms | quant=d{}/lm{}/df{}{} | embed={:?} | engram={:?} | experts={} | dflash={} | max_seq={} | metal_active={:.2} GB | phys={:.2} GB | rss={:.2} GB",
            load_ms,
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
            if drafter.is_some() {
                if adaptive_draft {
                    "on(L=4..8)"
                } else {
                    "on(L=8)"
                }
            } else {
                "off"
            },
            max_seq,
            active_gb,
            phys_gb,
            rss_gb,
        );

        Ok(Self {
            engine,
            state,
            tokenizer,
            drafter,
            df_ring,
            df_shortlist,
            prefill_taps_buf,
            adaptive_draft,
            lm_head_bits,
            lm_q_or_ql_off,
            lm_qh_off,
            lm_s_off,
            fed_tokens: Vec::new(),
        })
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

    /// Run prefill with exact-prefix state reuse when `reuse_prefix == true`:
    /// if `prompt_ids` strictly extends `self.fed_tokens`, skips re-prefilling the matched prefix!
    fn prefill_impl(
        &mut self,
        prompt_ids: &[u32],
        use_dflash: bool,
        reuse_prefix: bool,
    ) -> Result<(u32, f64, usize)> {
        let reused = if reuse_prefix
            && !self.fed_tokens.is_empty()
            && prompt_ids.len() > self.fed_tokens.len()
            && prompt_ids.starts_with(&self.fed_tokens)
        {
            self.fed_tokens.len()
        } else {
            self.reset();
            0
        };
        let suffix = &prompt_ids[reused..];
        let t0 = Instant::now();
        let chunk_sz = 512usize;
        let mut first_tok = 0u32;

        if use_dflash {
            if let Some(ref mut sl) = self.df_shortlist {
                sl.observe_tokens(suffix);
            }
        }

        let n = suffix.len();
        let mut pos = 0usize;
        while pos < n {
            let end = (pos + chunk_sz).min(n);
            let is_last = end == n;
            let chunk = &suffix[pos..end];
            let lmode = if is_last {
                LogitsMode::LastTokenOnly
            } else {
                LogitsMode::None
            };
            let taps_clone = if use_dflash {
                self.prefill_taps_buf.clone()
            } else {
                None
            };
            let tap_arg = taps_clone.as_ref().map(|b| (b, 0usize));
            let out = self
                .engine
                .forward_step(&mut self.state, chunk, lmode, tap_arg, false)?;
            self.fed_tokens.extend_from_slice(chunk);
            if use_dflash {
                if let (Some(dr), Some(ring), Some(taps)) = (
                    self.drafter.as_ref(),
                    self.df_ring.as_mut(),
                    taps_clone.as_ref(),
                ) {
                    dr.append_context_hidden(&self.engine.ctx, ring, taps, chunk.len())?;
                }
            }
            if is_last {
                first_tok = *out
                    .argmax_ids
                    .last()
                    .ok_or_else(|| anyhow!("Empty argmax from prefill"))?;
            }
            pos = end;
        }
        Ok((first_tok, t0.elapsed().as_secs_f64(), reused))
    }

    /// Run fresh prefill (auto-chunked in 512-token chunks) and return `(first_token_id, prefill_sec)`.
    fn prefill(&mut self, prompt_ids: &[u32], use_dflash: bool) -> Result<(u32, f64)> {
        let (tok, sec, _) = self.prefill_impl(prompt_ids, use_dflash, false)?;
        Ok((tok, sec))
    }

    /// Run multi-turn prefix-cached prefill and return `(first_token_id, prefill_sec, reused_tokens)`.
    fn prefill_cached(&mut self, prompt_ids: &[u32], use_dflash: bool) -> Result<(u32, f64, usize)> {
        self.prefill_impl(prompt_ids, use_dflash, true)
    }

    /// Run greedy decode (`max_tokens`, optionally streaming via callback `on_token`).
    fn decode_greedy<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        mut on_token: F,
    ) -> Result<DecodeStats>
    where
        F: FnMut(u32),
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

        generated.push(first_tok);
        on_token(first_tok);
        if (stop_on_eos && self.tokenizer.is_eos(first_tok)) || generated.len() >= max_tokens {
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

        if use_dflash && self.drafter.is_some() {
            if let Some(ref mut sl) = self.df_shortlist {
                sl.observe_tokens(&[cur_tok]);
            }

            // Initial block proposal before the loop; subsequent proposals are fused with
            // `append_context_hidden` in ONE single command buffer on `aux_queue` via `append_and_propose`.
            let mut drafts = {
                let dr = self.drafter.as_ref().unwrap();
                let ring = self.df_ring.as_mut().unwrap();
                let sl = self.df_shortlist.as_mut().unwrap();
                dr.propose_block(
                    &self.engine.ctx,
                    &self.engine.shared_buf,
                    &self.engine.embed,
                    self.lm_head_bits,
                    self.lm_q_or_ql_off,
                    self.lm_qh_off,
                    self.lm_s_off,
                    ring,
                    sl,
                    cur_tok,
                )?
            };

            let mut ema_acc: f64 = 4.5;
            while generated.len() < max_tokens {
                cycles += 1;
                let k_draft = if self.adaptive_draft {
                    if ema_acc < 1.8 {
                        3
                    } else if ema_acc < 3.2 {
                        5
                    } else {
                        7
                    }
                } else {
                    7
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
                let (n_acc, next_tok) = verify_greedy_k(&drafts[..k_draft], &out.argmax_ids);
                let keep = n_acc + 1;
                total_accepted += n_acc;

                ema_acc = 0.7 * ema_acc + 0.3 * (n_acc as f64);
                if n_acc == k_draft {
                    ema_acc = ema_acc.max(3.5);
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
                for tok in emitted {
                    if generated.len() >= max_tokens {
                        break;
                    }
                    generated.push(tok);
                    on_token(tok);
                    if stop_on_eos && self.tokenizer.is_eos(tok) {
                        hit_eos = true;
                        break;
                    }
                }

                // Enqueue GPU rollback asynchronously on primary `queue` so it overlaps concurrently
                // with disjoint DFlash2 `append_and_propose` on `aux_queue` (only 2 syncs/cycle!).
                let rb_cb = self.engine.rollback_async(&mut self.state, verify_len, keep)?;
                self.fed_tokens.extend_from_slice(&verify_toks[..keep]);
                cur_tok = next_tok;

                if hit_eos || generated.len() >= max_tokens {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    dr.append_context_hidden(&self.engine.ctx, ring, &taps_buf, keep)?;
                    rb_cb.waitUntilCompleted();
                    break;
                }

                // Single-CB chained append_context_hidden(keep) + next cycle's propose_block(cur_tok)
                drafts = {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    dr.append_and_propose(
                        &self.engine.ctx,
                        &self.engine.shared_buf,
                        &self.engine.embed,
                        self.lm_head_bits,
                        self.lm_q_or_ql_off,
                        self.lm_qh_off,
                        self.lm_s_off,
                        ring,
                        sl,
                        &taps_buf,
                        keep,
                        cur_tok,
                    )?
                };
                rb_cb.waitUntilCompleted();
            }
        } else {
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
                let nxt = out.argmax_ids[0];
                generated.push(nxt);
                on_token(nxt);
                if stop_on_eos && self.tokenizer.is_eos(nxt) {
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

struct PupsServerBackend {
    model_id: String,
    bundle: Mutex<RuntimeBundle>,
}

impl InferenceBackend for PupsServerBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate_stream(
        &self,
        req: GenRequest,
        tx: tokio::sync::mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()> {
        let mut guard = self
            .bundle
            .lock()
            .map_err(|_| anyhow!("Runtime mutex poisoned"))?;
        let prompt_str = if !req.raw_messages.is_empty() {
            guard.tokenizer.apply_chat_template_json(
                &req.raw_messages,
                req.tools.as_deref(),
                req.enable_thinking,
            )?
        } else {
            guard
                .tokenizer
                .apply_chat_template(&req.messages, req.enable_thinking)?
        };
        let prompt_ids = guard.tokenizer.encode(&prompt_str, false)?;
        let prompt_len = prompt_ids.len();
        let use_df = req.use_dflash && guard.drafter.is_some();

        let (first_tok, pp_sec, reused_toks) = guard.prefill_cached(&prompt_ids, use_df)?;
        let preserve_special =
            req.tools.as_ref().is_some_and(|t| !t.is_empty()) || req.enable_thinking;
        let mut all_ids = Vec::with_capacity(req.max_tokens);
        let mut prev_text = String::new();
        let t_dec = Instant::now();
        let tok_ref = guard.tokenizer.clone();

        let stats =
            guard.decode_greedy(first_tok, req.max_tokens, use_df, true, |tid| {
                if !tok_ref.is_eos(tid) {
                    all_ids.push(tid);
                    if let Ok(full) = tok_ref.decode(&all_ids, !preserve_special) {
                        if full.len() > prev_text.len() && full.starts_with(&prev_text) {
                            let delta = full[prev_text.len()..].to_string();
                            prev_text = full;
                            let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                            let _ = tx.send(Ok(GenChunk {
                                text: delta,
                                finish_reason: None,
                                prompt_tokens: prompt_len,
                                completion_tokens: all_ids.len(),
                                tok_per_sec: all_ids.len() as f64 / elapsed,
                            }));
                        }
                    }
                }
            })?;
        let gen_ids = stats.tokens;
        let dec_sec = stats.elapsed_sec;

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
        eprintln!(
            "[pups-serve] prompt={prompt_len} (cached={reused_toks}, new={} in {:.0}ms) | gen={} ({:.1} tok/s) | finish={finish}",
            prompt_len - reused_toks,
            pp_sec * 1000.0,
            gen_ids.len(),
            tps,
        );
        let _ = tx.send(Ok(GenChunk {
            text: String::new(),
            finish_reason: Some(finish.to_string()),
            prompt_tokens: prompt_len,
            completion_tokens: gen_ids.len(),
            tok_per_sec: tps,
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

fn run_parity(
    pupbin: &Path,
    ref_json: &Path,
    engram: EngramMode,
    embed: EmbedMode,
    expert_cache_mib: Option<usize>,
    use_dflash: bool,
    adaptive_draft: bool,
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
    let (first_tok, pp_sec) = bundle.prefill(&ref_data.prompt_ids, use_dflash)?;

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
        bundle.decode_greedy(first_tok, ref_data.gen_ids.len(), use_dflash, false, |_| {})?;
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
fn run_bench(
    pupbin: &Path,
    pp_len: usize,
    tg_len: usize,
    engram: EngramMode,
    embed: EmbedMode,
    expert_cache_mib: Option<usize>,
    use_dflash: bool,
    adaptive_draft: bool,
    max_seq: usize,
) -> Result<()> {
    let mut bundle = RuntimeBundle::load(
        pupbin,
        engram,
        embed,
        expert_cache_mib,
        use_dflash,
        adaptive_draft,
        max_seq,
    )?;

    // Warmup GPU pipelines
    eprintln!("[Bench] Warming up Apple Silicon Metal pipelines...");
    let (w_tok, _) = bundle.prefill(&[785, 6722, 315, 9625, 374], use_dflash)?;
    let _ = bundle.decode_greedy(w_tok, 8, use_dflash, false, |_| {})?;

    // 1. Prompt processing benchmark (pp_len tokens)
    let base_prompt = "Explain the architecture of modern Mixture-of-Experts transformers, including rotary positional embeddings, linear gated delta recurrence, hyper-connections, sparse attention indexers, and ternary weight quantization on Apple Silicon unified memory. ";
    let mut pp_ids = Vec::with_capacity(pp_len + 64);
    let base_ids = bundle.tokenizer.encode(base_prompt, false)?;
    while pp_ids.len() < pp_len {
        pp_ids.extend_from_slice(&base_ids);
    }
    pp_ids.truncate(pp_len);
    let (_, pp_sec) = bundle.prefill(&pp_ids, use_dflash)?;
    let pp_tps = pp_len as f64 / pp_sec;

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

    println!("========================================================================");
    println!(
        "pups-metal Benchmark — {} (engram={:?}, experts={}, max_seq={})",
        if use_dflash {
            if adaptive_draft {
                "DFlash2(L=4..8 adaptive, kv=tq4)"
            } else {
                "DFlash2(L=8 fixed, kv=tq4)"
            }
        } else {
            "Standalone (kv=tq4)"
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

    let mut tps_sum = 0.0f64;
    for (label, prompt) in domains {
        let chat = bundle
            .tokenizer
            .apply_chat_template(&[("user".to_string(), prompt.to_string())], true)?;
        let ids = bundle.tokenizer.encode(&chat, false)?;
        let (first_tok, _) = bundle.prefill(&ids, use_dflash)?;
        let stats = bundle.decode_greedy(first_tok, tg_len, use_dflash, false, |_| {})?;
        let n_dec = stats.tokens.len().saturating_sub(1);
        let tps = n_dec as f64 / stats.elapsed_sec.max(1e-9);
        tps_sum += tps;
        if use_dflash {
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
    let active_gb = bundle.engine.active_ram_bytes(&bundle.state) as f64 / 1e9;
    let (phys_gb, rss_gb) = macos_memory_gb();
    println!("  3-Domain Mean (tg{tg_len})     : {:8.2} tok/s", tps_sum / 3.0);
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
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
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
            no_adaptive_draft,
            max_seq,
        } => {
            run_parity(
                &pupbin,
                &ref_json,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
        }
        Command::Generate {
            pupbin,
            prompt,
            max_tokens,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            no_adaptive_draft,
            max_seq,
            thinking,
            raw,
        } => {
            let mut bundle = RuntimeBundle::load(
                &pupbin,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
            let text_in = if raw {
                prompt
            } else {
                bundle
                    .tokenizer
                    .apply_chat_template(&[("user".to_string(), prompt)], thinking)?
            };
            let ids = bundle.tokenizer.encode(&text_in, false)?;
            let (first_tok, pp_sec) = bundle.prefill(&ids, dflash)?;
            let mut printed = String::new();
            let mut acc_ids = Vec::new();
            let tok = bundle.tokenizer.clone();
            let stats =
                bundle.decode_greedy(first_tok, max_tokens, dflash, true, |tid| {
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
                })?;
            println!();
            let n_dec = stats.tokens.len().saturating_sub(1);
            eprintln!(
                "[pups-metal] pp={} ({:.1} tok/s) | tg={} ({:.2} tok/s)",
                ids.len(),
                ids.len() as f64 / pp_sec.max(1e-6),
                stats.tokens.len(),
                n_dec as f64 / stats.elapsed_sec.max(1e-6),
            );
        }
        Command::Chat {
            pupbin,
            max_tokens,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            no_adaptive_draft,
            max_seq,
            thinking,
        } => {
            let mut bundle = RuntimeBundle::load(
                &pupbin,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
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
                let (first_tok, _, _) = bundle.prefill_cached(&ids, dflash)?;
                print!("Pup> ");
                io::stdout().flush()?;
                let mut printed = String::new();
                let mut acc_ids = Vec::new();
                let tok = bundle.tokenizer.clone();
                let stats =
                    bundle.decode_greedy(first_tok, max_tokens, dflash, true, |tid| {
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
                    })?;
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
            pp_len,
            tg_len,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            no_adaptive_draft,
            max_seq,
        } => {
            run_bench(
                &pupbin,
                pp_len,
                tg_len,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
        }
        Command::Profile { pupbin, max_seq } => {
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
            addr,
            engram,
            embed,
            expert_cache_mib,
            dflash,
            no_adaptive_draft,
            max_seq,
        } => {
            let bundle = RuntimeBundle::load(
                &pupbin,
                parse_engram_mode(&engram)?,
                EmbedMode::resolve(&embed)?,
                expert_cache_mib,
                dflash,
                !no_adaptive_draft,
                max_seq,
            )?;
            let backend = Arc::new(PupsServerBackend {
                model_id: "LoyalAI/Pack-of-Pups".to_string(),
                bundle: Mutex::new(bundle),
            });
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(server::serve_openai(&addr, backend))?;
        }
    }
    Ok(())
}
