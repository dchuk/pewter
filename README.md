# pups-metal

A standalone, zero-Python, zero-MLX **Rust + direct Apple Metal 3.1** inference engine purpose-built for **[LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups)** (40-layer Qwen4-35B-A3B ternary MoE + dense projections + ternary Engram) with native **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative decoding and an OpenAI-compatible HTTP/SSE server with native tool calling and multi-turn prefix caching.

Designed to maximize **decode throughput**, **prompt processing speed**, and **cold-start latency** while minimizing **Apple Silicon unified memory usage**:
- **Lossless target (`Q8` + `Q4` DFlash2 + SSD Embed/Engram):** **`67.1 tok/s`** 3-domain mean (**`101.1 tok/s`** on math), **`404 tok/s`** prefill, **`11.87–12.17 GB`** active Metal RAM (`0.35 GB` dirty phys), **`0.33 s`** cold load, and **3/3 pass in `79.7 s`** (**17/17 cached turns** via Session Bank + prefix reuse) on live [`pi`](https://github.com/badlogic/pi-mono) agentic coding tasks.
- **Tunable low-RAM SLRU modes (`Hadamard-Q4` + `--expert-cache-mib`):** **`45.2 tok/s`** in **`6.15 GB`**, **`14.4 tok/s`** in **`3.46 GB`** (matching Loyal's 3.4 GB active-params-in-RAM tier), or down to **`2.63 GB`** active Metal RAM (**`11.0 tok/s`**, **`246 tok/s`** prefill).
- **Realtime TUI Dashboard (`--tui` / `pups monitor`):** Zero-`sudo` Apple Silicon GPU utilization & `IOReport` power (W), Metal/Unified RAM gauges, live `tok/s` sparklines, DFlash2 acceptance, TQ4 KV context fill, SLRU hit rates, and stuck-loop telemetry.

---

## Realtime Dashboard TUI (`--tui` / `pups monitor`)

Launch with `--tui` (alias `--dashboard`) on `pups serve` or `pups bench`, or attach to any running server from another terminal with `pups monitor http://127.0.0.1:8080` (hotkeys: `q` quit, `r` reset stats, `p` pause/resume):

![pups-metal Realtime Dashboard — Live DFlash2 Decode](docs/tui-serve-live.png)

![pups-metal Realtime Dashboard — Live 3-Domain Benchmark](docs/tui-bench-live.png)

---

## Benchmarks (Apple M1 Pro, 14-Core GPU, 32 GiB Unified RAM, `kv=tq4`, `max_seq=4096`)

All runs use `--engram ssd --embed ssd` (zero-bloat `F_NOCACHE` NVMe streaming) unless noted.

| Pack / Mode | Active Metal RAM *(Std / DFlash2)* | Dirty Phys RAM | Cold Load | `pp512` | Standalone `tg128` | DFlash2 `tg128` *(Code / Math / Prose → Mean)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8` target + `Q4` DFlash2** *(Recommended Default)* | **11.87 / 12.17 GB** | **0.30–0.35 GB** | **0.33 s** | **404.3 tok/s** | **39.02 tok/s** | 53.7 / **101.1** / 46.4 → **67.07 tok/s** |
| **`Q6_0` dense + `Q6` LM + `Q4` DFlash2** | **11.31 / 11.61 GB** | **0.30–0.34 GB** | **0.32 s** | **392.5 tok/s** | **42.90 tok/s** | **60.1** / 95.9 / 41.5 → **65.83 tok/s** |
| **`Hadamard-Q4` dense + `Q6` LM + `Q4` DFlash2** | **10.86 / 11.16 GB** | **0.30–0.35 GB** | **0.34 s** | **396.4 tok/s** | **46.43 tok/s** | 59.6 / 81.8 / 43.2 → **61.54 tok/s** |
| **`Hadamard-Q4` + `--expert-cache-mib 4096`** *(Low RAM)* | **~5.85 / 6.15 GB** | 4.65 GB | **0.33 s** | **305.9 tok/s** | — | 43.3 / 61.7 / 30.8 → **45.24 tok/s** (`82.3%` hit) |
| **`Hadamard-Q4` + `--expert-cache-mib 1536`** *(3.4 GB Tier)* | **~3.16 / 3.46 GB** | **2.04 GB** | **0.26 s** | **244.9 tok/s** | — | 12.1 / 17.8 / 13.3 → **14.38 tok/s** (`30.5%` hit) |
| **`Hadamard-Q4` + `--expert-cache-mib 1024`** *(Ultra-Low RAM)* | **2.63 / 2.93 GB** | **1.40–1.46 GB** | **0.24 s** | **245.9 tok/s** | **10.99 tok/s** (`61.7%` hit) | 12.1 / 17.8 / 9.7 → **13.18 tok/s** (`14.9%` hit, `16.5%` pf) |
| **`Q8` target + `--engram metal`** *(All-Resident)* | 16.81 / 17.23 GB | 4.72–4.78 GB | 1.73 s | **385 tok/s** | 36.90 tok/s | 50.8 / 98.5 / 38.4 → **62.5 tok/s** |

- **Why `12.17 GB` vs. `2.63–3.46 GB`:** Pack-of-Pups has `9.31 GB` of routed ternary experts (256 experts × 40 layers) plus `4.42 GB` of Layer-2 Engram. Keeping all experts in RAM (`12.17 GB`) eliminates SSD reads during decode (`67–101 tok/s`); capping the SLRU expert cache (`--expert-cache-mib 1024..4096`) streams cold experts from NVMe on demand down to **`2.63 GB`** active Metal RAM.

- **Exact parity:** 16/16 greedy token match against the reference runtime across all three packs (`Q8`, `Q6_0`, and `Hadamard-Q4` — `Hadamard-Q4` top-1 prefill logit diff is just `0.0246` on `17.125`), plus exact byte-for-byte `chat_template.jinja` rendering.
- **Peak GPU efficiency:** `q4_gemv_t1` hits **181.4 GB/s** (`1.99×` faster than Q8), `q6_gemv_t1` hits **191.1 GB/s** (95% of M1 Pro's 200 GB/s bus), `q6_lm_head_t1` hits **187.4 GB/s** (`2.08 ms`), and `q4/q8_gemm_prefill` reach **3.49–3.51 TFLOPS** (near M1 Pro G13 TG+MMA hardware peak).

---

## Real-World Agentic Coding Eval (`pi` Harness → `pups serve`)

Tested end-to-end by hooking the [`pi`](https://github.com/badlogic/pi-mono) coding agent (`read`, `bash`, `edit`, `write` tools over streaming OpenAI `/v1/chat/completions` with `--max-seq 8192`) to `pups serve` on three multi-turn bug-fix / feature / performance refactoring tasks (`token-bucket` rate limiter, escaped-pipe Markdown table parser, and `O(N log N)` timezone-aware log deduplicator):

| Quantization Pack | Active Metal RAM (`max_seq=8192`) | Tasks Passed | Total Wall Time (3 Tasks) | Prefix-Cached Turn TTFT | Peak Agent Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8` target + `Q4` DFlash2** *(Recommended)* | **12.20 GB** | **3 / 3 (100%)** | **79.7 s** *(24.9 / 28.5 / 26.3 s)* | **193–454 ms** *(17/17 hits w/ Session Bank)* | **62.2 tok/s** *(80.6 peak)* |
| **`Q6_0` dense + `Q6` LM + `Q4` DFlash2** | **11.63 GB** | **2 / 3 (67%)** | 121.7 s | **179–430 ms** | **79.0 tok/s** |
| **`Hadamard-Q4` + `Q6` LM + `Q4` DFlash2** | **11.19 GB** | **1 / 3 (33%)** | 102.5 s | **172–456 ms** | **57.9 tok/s** |

**Key takeaway:** Keeping target dense weights at **lossless `Q8`** while quantizing the **DFlash2 drafter to `Q4_0`** (100% lossless on target output!) and streaming `embed` + `engram` from NVMe delivers the **best accuracy (`3/3`), fastest DFlash2 speed (`67.1 tok/s` mean / `101.1 tok/s` math), and only `12.17 GB` active Metal RAM**.

---

## Key Architecture & Optimizations

1. **Zero-Copy `.pupbin` v2 Container (`~0.32 s` Cold Start)**
   - One-time `pups pack` converts HuggingFace safetensors shards into a single 4 KB-aligned binary mapped straight into GPU memory via `mmap` + `MTLDevice::newBufferWithBytesNoCopy` (zero weight copies, zero startup repacking; backward-compatible with v1 `.pupbin`).
   - Supports flexible quantization profiles (`--dense-bits 8|6|4`, `--lm-head-bits 8|6`, `--embed-bits 8|6`, `--dflash-bits 4|8`, with optional `H_128` Walsh-Hadamard + Rademacher sign rotation for Q4_0 dense projections).
   - Separates the `embed` table (`~516 MB` Q8 / `~394 MB` Q6) into its own 4 KB-aligned section so `--embed ssd` streams 1–8 token rows per step via `F_NOCACHE` `pread` in `< 0.03 ms` — saving **516 MB RAM** with zero speed loss.
   - Pre-fuses vertically aligned projections (`in_proj_qkvz`, `in_proj_qkv`, `in_proj_ab`, `ple.kv_proj`, `shared_gate_up`), permutes HyperConnection `up_proj` weights `[4, 2048, 256] → [2048, 4, 256]`, and pre-adds `+1.0` to zero-centered RMSNorm weights in FP32.

2. **Contiguous 9-Bit LUT SoA Ternary Experts (`2.3125 bpw`, `9.31 GB` for 32.2B Params)**
   - Each 4-weight ternary micro-group (`{-1, 0, +1}^4`, 81 states) + 2-bit adaptive step code packs into a 9-bit index (`lo_u4` + `hi_u4` + `sc_f16`) into a **2.62 KB Threadgroup SRAM `half4` LUT**, eliminating base-3 division, popcount, `sqrt`, and clamping from inner loops.
   - **Activation-side WHT-512 + signs:** Applies `H_512 * signs` once per token in-register instead of rotating weights.
   - **Expert-major page-aligned layout (`909,312 B = 222 × 4 KB` per expert):** Identical Metal shaders run unmodified in both all-resident mode (`slot_id = exp_id`) and bounded SLRU cache mode (`slot_id = slot_map[exp_id]`).

3. **Direct Metal 3.1 Compute Engine (`87` Custom Shaders, `MTLBinaryArchive` Cached)**
   - **Single-command-buffer 40-layer decode** using `MTLDispatchType::Concurrent` with fine-grained `memoryBarrierWithResources` (`GDN qkvz || ab`, `QSA qkv || idx_qk`, `MoE routed || shared`).
   - **SWAR IEEE-754 FP16 Magic-Bias Dequant (`0x64006400u`):** Zero `int→float` conversions in `q4_gemv_t1` (`181 GB/s`), `q6_gemv_t1` (`191 GB/s`), and `q6_lm_head_t1` (`187 GB/s`), plus in-register 32-lane `wht128_sign_bf16`/`f32` (`2 µs` at `T=1`, `177 GB/s` at `T=512`).
   - **Fused `hc_inject_and_prologue_8192`:** Eliminates 40 launches, 40 barriers, and 40 `h_4stream` DRAM round-trips per forward pass.
   - **Bank-conflict-free `simdgroup_half8x8` MMA:** 2D `GROUP_N=4` L2 panel swizzling + transposed `sW[32*72]` staging + exact single-FMA XOR Q8 dequant in prefill (`3.5 TFLOPS`) and 32 rows/TG `K=64` (`5,760 B` = 5 TGs/core) in small-batch verify.
   - **3-Tier Heavy-First MoE Bucketing + Prefill Split-K:** Launches `cnt >= 3` and `cnt == 2` experts first to eliminate GPU wave-tail stalls (`1.16×` faster `pup_moe_smallb_gu`), unrolled 1-ahead prefetch for `cnt == 1`, and dedicated `tok_cnt <= 8` Split-K fast path (`-45 ms` on `pp512`).
   - **TQ4 Block-H64 Hadamard-Domain KV Cache (`4.25 bits/dim`):** 16-level Lloyd-Max centroids with deterministic Rademacher signs and orthonormal FWHT-64 (`26.2 MB` for all 10 QSA layers at `max_seq=4096`), paired with Qwen4's native sparse indexer.
   - **5-Pool Aliased Static Arena + Lazy DFlash2 Mapping:** Conflict-free scratch pooling (`~80 MB` saved), optional verify/replay state allocation, and lazy `dflash_buf` mapping (`-0.53 GB` when standalone).

4. **Flexible Low-RAM Streaming Modes**
   - **Async-Overlapped Parallel `F_NOCACHE` Engram (`--engram ssd`, default):** Streams the `4.42 GB` Layer-2 ternary Engram table (`lookup/000..127.tern`) overlapped behind Layer 0 GPU execution, with shard-sorted deduplication and 4 KB scale-page coalescing during prefill — matching all-resident `--engram metal` prefill (`404 tok/s`) at `4.42 GB` less RAM and zero OS page-cache bloat.
   - **TinyLFU Frequency-Weighted SLRU Expert Pool + Router-Guided Lookahead Prefetch (`--expert-cache-mib N`):** Fixed-size `StorageModeShared` Metal slab pool with scan-resistant TinyLFU frequency-decay eviction, `O(1)` per-layer residency bitmasks, and a zero-stall background 8-slot `F_NOCACHE` prefetcher that scores Layer `L+1`'s actual BF16 router weights against Layer `L`'s residual (`3.2×` higher prefetch hit rate at `1024 MiB`!), enabling **2.63–6.15 GB** active Metal RAM with zero swap bloat.

5. **Native DFlash2 Speculative Decoding (`--dflash`) & Dual OpenAI + Anthropic Agent Server**
   - **Lossless Q4_0 DFlash2 Drafter + Exact Temperature Rejection Sampling:** Quantizes the 5-layer drafter to Q4_0 (`~210 MB`), overlaps single-CB `append_and_propose` on `aux_queue` with target `rollback_async` on the primary queue (`L=4..8` adaptive), and supports **mathematically lossless Leviathan-Chen rejection sampling with residual correction `(p - q)_+`** at any `temperature > 0` / `top_p` (zero-overhead GPU argmax when `temperature = 0`).
   - **Dual OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) Server (`pups serve`):** Speaks both OpenAI and Anthropic SSE streaming & tool-calling schemas (`tool_use` / `tool_result` / `thinking`) on a single port so **Claude Code**, **`pi`**, OpenCode, and Cline plug straight in. Includes **incremental JSON / JSON-Schema grammar-constrained decoding** (`response_format`), order-preserving + Python-spaced `tojson` rendering for 100% multi-turn prefix reuse (`193–454 ms` TTFT), a server-side stuck-loop guard (`--stuck-detector enforce|observe|off`), and a **Hybrid Session Bank with NVMe Conversation Parking (`--prefix-cache-slots 4`, `--session-cache-dir`)** that persists pinned system+tools and evicted GDN+QSA+DFlash2 states to `.pupcp` files for instant cross-restart restores (`~244 ms` cold-server restore!).
   - **Per-Chip Apple Silicon Auto-Tuner (`pups tune`):** Benchmarks prefill chunking (`256` vs `512`) and DFlash2 adaptive vs. fixed verification on the local Apple Silicon chip (`M1 / M2 / M3 / M4 / M5`) and caches the winning hardware profile at `~/.cache/pups-metal/tune_<chip>.json`.
   - **Realtime TUI Dashboard & Live `/v1/metrics` (`--tui` / `pups monitor`):** Lightweight Ratatui dashboard displaying live decode `tok/s` & GPU utilization sparklines, zero-`sudo` Apple Silicon GPU load (`IOKit` `IOAccelerator`) and GPU/CPU/ANE power draw (`libIOReport.dylib`), Metal active vs. system Unified RAM gauges, TQ4 KV fill, prefix-cache & Session Bank stats, DFlash2 acceptance, SLRU cache hit rates, stuck-loop trips, and scrolling activity logs.

---

## Quick Start

### Prerequisites
- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5)
- Rust toolchain (`rustup` / `cargo` 1.85+)
- HuggingFace CLI (`hf` / `huggingface-cli`) to download model weights

### 1. Download Weights
```bash
huggingface-cli download LoyalAI/Pack-of-Pups
# Recommended for 1.6-2.5x faster lossless decode:
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2
```

### 2. Build & Pack Once
```bash
cargo build --release

# Recommended default: lossless Q8 target + Q4 DFlash2 + separate SSD-streamable embed
# (~12.4 GB on disk, 12.17 GB active Metal RAM, 67 tok/s mean / 101 tok/s math):
./target/release/pups pack

# Optional: Q6_0 dense + Q6 LM head + Q4 DFlash2 (~11.6 GB active Metal RAM):
./target/release/pups pack --dense-bits 6 --out ~/.cache/pups-metal/pack-of-pups-q6.pupbin

# Optional: Hadamard-rotated Q4_0 dense + Q6 LM head + Q4 DFlash2 (~11.1 GB full / 6.15 GB SLRU):
./target/release/pups pack --dense-bits 4 --out ~/.cache/pups-metal/pack-of-pups-q4h.pupbin
```

### 3. Run Chat, Generate, Benchmark, or OpenAI Server
```bash
# Interactive streaming chat (12.17 GB Metal RAM, ~67 tok/s mean DFlash2)
./target/release/pups chat --engram ssd --embed ssd --dflash

# Single prompt generation (add --thinking for reasoning mode)
./target/release/pups generate --engram ssd --embed ssd --dflash -p "Write a Python LRU cache."

# Ultra-low RAM mode (6.15 GB active Metal RAM with Hadamard-Q4 + SLRU 4 GiB)
./target/release/pups chat ~/.cache/pups-metal/pack-of-pups-q4h.pupbin \
  --engram ssd --embed ssd --expert-cache-mib 4096 --dflash

# Benchmark pp512 + 3-domain tg128 + RAM footprint (add --tui for live dashboard!)
./target/release/pups bench --engram ssd --embed ssd --dflash --tui

# Cold-DRAM per-component GPU profiler (T=1, T=8, T=512)
./target/release/pups profile

# OpenAI-compatible HTTP + SSE server with realtime TUI dashboard, prefix caching & stuck-loop guard
./target/release/pups serve --engram ssd --embed ssd --dflash --max-seq 8192 --addr 127.0.0.1:8080 --tui

# Or attach the realtime dashboard to an already-running `pups serve` instance from another terminal:
./target/release/pups monitor http://127.0.0.1:8080
```

#### Example: Using `pups serve` with Claude Code (Anthropic `/v1/messages`)
```bash
./target/release/pups serve --engram ssd --embed ssd --dflash --max-seq 8192 --addr 127.0.0.1:8080 --tui
# In another terminal:
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model LoyalAI/Pack-of-Pups
```

#### Example: Using `pups serve` with the `pi` Coding Agent
Add a provider block in `~/.pi/agent/models.json`:
```json
{
  "providers": {
    "pups-local": {
      "api": "openai-completions",
      "apiKey": "local",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "compat": { "maxTokensField": "max_tokens", "supportsDeveloperRole": false, "supportsReasoningEffort": false, "supportsStore": false },
      "models": [
        { "id": "LoyalAI/Pack-of-Pups", "name": "Pack-of-Pups (pups-metal)", "contextWindow": 8192, "maxTokens": 1024, "input": ["text"], "reasoning": false }
      ]
    }
  }
}
```
Then run:
```bash
pi --provider pups-local --model LoyalAI/Pack-of-Pups --thinking off
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `pups pack` | One-time repack from HuggingFace `LoyalAI/Pack-of-Pups` (+ optional `DFlash2`) to `.pupbin` v2 |
| `pups info` | Verify `.pupbin` manifest and measure zero-copy Metal `mmap` load latency |
| `pups generate` | Single-shot streaming generation (`--prompt`, `--max-tokens`, `--thinking`, `--raw`) |
| `pups chat` | Interactive multi-turn streaming chat CLI (with prefix reuse) |
| `pups serve` | Dual OpenAI + Anthropic server (`GET /health`, `GET /v1/models`, `GET /v1/metrics`, `POST /v1/chat/completions`, `POST /v1/messages` + `response_format` JSON grammar + `--tui` + `--stuck-detector` + NVMe Session Bank) |
| `pups monitor` | Attach the realtime Ratatui dashboard TUI to a running `pups serve` instance (`pups monitor [URL]`) |
| `pups tune` | Auto-tune prefill chunking & DFlash2 profile for this Apple Silicon chip (`~/.cache/pups-metal/tune_<chip>.json`) |
| `pups bench` | Benchmark prompt processing (`--pp-len`) and 3-domain decode (`--tg-len`) + RAM (supports `--tui`) |
| `pups profile` | Cold-DRAM GPU component breakdown across `T=1`, `T=8`, `T=512` + DFlash2 diagnostics |
| `pups parity` | Compare prefill top-5 logits & greedy tokens against a reference JSON dump |

Common flags across inference commands:
- `--engram <ssd|mmap|metal|auto>` — Layer-2 Engram backing mode (`ssd` default: parallel `F_NOCACHE` `pread` overlapped with Layer 0)
- `--embed <ssd|metal|auto>` — Token embedding backing mode (`ssd` default on v2 `.pupbin`: saves `~516 MB` RAM)
- `--dflash` — Enable DFlash2 lossless greedy speculative decoding (adaptive `L=4..8` by default)
- `--no-adaptive-draft` — Force fixed `L=8` (`k=7`) DFlash2 verification blocks
- `--expert-cache-mib <MiB>` — Cap routed expert memory using the 2-segment SLRU slab cache + Layer-`L+1` prefetcher
- `--max-seq <N>` — Pre-allocated QSA KV cache capacity in tokens (default `4096`)
- `--tui` *(alias `--dashboard`)* — Launch the realtime Ratatui performance, GPU, and Unified Memory dashboard (`pups serve --tui`, `pups bench --tui`; tune refresh via `--tui-interval-ms`)
- `--stuck-detector <enforce|observe|off>` — Server-side agent stuck-loop guard on `pups serve` (`enforce` default; configure thresholds via `--stuck-repeat`, `--stuck-alt`, `--stuck-error`, `--stuck-whitelist`)
- `--prefix-cache-slots <N>` / `--session-cache-dir <DIR>` / `--session-disk-mib <MiB>` — Hybrid GDN+QSA+DFlash2 Session Bank in CPU RAM (`default 4`) with NVMe `.pupcp` conversation parking across restarts (`default 2048 MiB`; `0` disables)
- `--temperature <T>` / `--top-p <P>` — Sampling controls on `generate` / `chat` (and via API requests); `temperature > 0` uses exact Leviathan-Chen rejection sampling under DFlash2

---

## Credits & Attribution

`pups-metal` builds directly on open models, research papers, and techniques from the Apple Silicon and local-LLM community:

- **Models & Architectures:**
  - **[LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups)** — 40-layer Qwen4-35B-A3B ternary MoE, 4-stream HyperConnections, Layer-1 PLE / ternary Engram, Gated DeltaNet (GDN), and QSA sparse attention.
  - **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — DFlash2 block-diffusion speculative drafter, 16-row shortlist tile LM head, and Q8 bilinear lattice selector.
- **Inference & Kernel Techniques:**
  - **`coastline-mlx`** — Reference MLX + Metal implementation for Pack-of-Pups (9-bit LUT ternary MoE layout, TQ4 Hadamard KV cache math, DFlash2 rollback semantics, and parity reference).
  - **[llama.cpp / ggml-metal](https://github.com/ggml-org/llama.cpp)** (MIT, Georgi Gerganov & contributors) — Inspiration for Apple Silicon `simdgroup_matrix` MMA tiling, Q4_0 / Q6_0 / Q8 quantization idioms, and Metal threadgroup occupancy patterns.
  - **[Apple MLX / mlx-lm](https://github.com/ml-explore/mlx)** (MIT, Apple) — Apple Silicon Metal shader conventions and zero-copy unified memory buffer patterns.
  - **QuIP# & SpinQuant** (Tseng et al., Liu et al.) — Randomized Rademacher signs + orthonormal Fast Walsh-Hadamard Transform (`H_512` / `H_128` / `H_64`) for outlier-suppressed low-bit quantization and Hadamard-domain KV compression.
  - **TurboQuant (TQ4)** — 16-level Lloyd-Max scalar quantization directly in Hadamard transform space.
  - **[HKV](https://github.com/ashhart/HKV)** (Ash Hart), **[oxil](https://github.com/zach0028/oxil)** (Zach), **[Fermion Research](https://github.com/fermionresearch/collider)**, **[MTPLX](https://github.com/youssofal/MTPLX)** (Youssof Al Toukhi), **[Strata](https://github.com/Niko1221/Strata)** (MIT), & **[Splash](https://github.com/incoai/splash)** (Apache-2.0) — Conceptual inspiration around Apple Silicon unified-memory KV management, hybrid GDN+KV prefix checkpointing & NVMe conversation parking, TinyLFU / router-guided MoE lookahead prefetching, per-chip tuning, JSON-schema constrained decoding, server-side agent stuck-loop detection, dual OpenAI/Anthropic agent APIs, and exact Leviathan-Chen rejection sampling (all implemented clean-room in Rust/Metal).
  - **[macmon](https://github.com/vladkens/macmon)** (MIT, Vladislav K.), **[llm-visuals](https://github.com/DingoOz/llm-visuals)** (MIT), & **[llamamon](https://llamamon.com)** (Apache 2.0) — Inspiration for zero-`sudo` Apple Silicon GPU/power telemetry (`IOKit` `IOAccelerator` + `libIOReport.dylib`) and realtime LLM terminal dashboard layout.
  - **Community Apple Silicon Field Notes** (including [pratikgx/local-ai-field-notes](https://github.com/pratikgx/local-ai-field-notes)) — Analysis of Apple Silicon GPU vs. ANE tradeoffs and `F_NOCACHE` NVMe streaming for cold tables.
- **Rust & Agent Ecosystem:**
  - Built with [`objc2-metal`](https://crates.io/crates/objc2-metal), [`ratatui`](https://crates.io/crates/ratatui), [`crossterm`](https://crates.io/crates/crossterm), [`rayon`](https://crates.io/crates/rayon), [`memmap2`](https://crates.io/crates/memmap2), [`safetensors`](https://crates.io/crates/safetensors), [`tokenizers`](https://crates.io/crates/tokenizers), [`minijinja`](https://crates.io/crates/minijinja), [`axum`](https://crates.io/crates/axum), [`tokio`](https://crates.io/crates/tokio), [`half`](https://crates.io/crates/half), and [`bytemuck`](https://crates.io/crates/bytemuck). Evaluated end-to-end with [`pi`](https://github.com/badlogic/pi-mono).

---

## License

MIT License — see [LICENSE](LICENSE).
