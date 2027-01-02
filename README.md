<p align="center">
  <img src="docs/pewter-logo.png" alt="pewter logo" width="96" />
</p>

<h1 align="center">pewter</h1>

<p align="center">
  <em>Native Rust + direct Apple Metal 4.0 / 3.1 + Hybrid ANE inference engine for Apple Silicon</em>
</p>

<p align="center">
  <img src="docs/pewter-banner.png" alt="pewter abstract brushed metal banner" width="100%" />
</p>

<p align="center">
  <a href="#supported-models">Models</a> ·
  <a href="#performance-vs-baseline-apple-m1-pro">Performance vs. Baseline</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#benchmarks-apple-m1-pro">Benchmarks</a> ·
  <a href="#how-pewter-works-plain-english--technical-deep-dive">How It Works</a> ·
  <a href="#cli-reference">CLI Reference</a> ·
  <a href="#acknowledgments--attribution">Attribution</a>
</p>

*(Formerly `pups-metal` — all existing `github.com/dchuk/pups-metal` links and git remotes redirect here automatically.)*

**`pewter`** is a standalone, zero-Python, zero-MLX inference engine written from scratch in **Rust** and **Apple Metal 4.0** *(with automatic Metal 3.1 fallback)* plus **Apple Neural Engine (ANE)** acceleration.

It is built to run frontier **26B–95B local AI models** fast, privately, and offline on M1–M5 Macs — even in tight unified memory on a 5-year-old MacBook. Everything ships in one binary (`pewter`) alongside a native macOS **GPUI** desktop app (`Pewter.app`), simple one-flag presets (`--pups-fast`, `--pups-low-ram`, `--glimmer-fast`, `--inkling-fast`, `--nemochonk-fast`, `--neutrino-fast`), drop-in **OpenAI + Anthropic + Ollama** HTTP APIs, one-command coding-agent launching (`pewter launch claude|pi|opencode`), and a zero-`sudo` live performance dashboard.

---

## Supported Models

One binary automatically detects and runs all five model families:

| Model | What It's Great For | Resident / Auto M1 Pro Speed *(Read / Write)* | RAM Footprint *(Fast / Low-RAM)* | License |
| :--- | :--- | :---: | :---: | :--- |
| **[LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups)** *(Qwen4-35B-A3B MoE)* | Fastest all-around coding & reasoning | **`399–424 tok/s`** read<br>**`71.4 tok/s`** write *(93 math / 73 code)* | **`12.0 GB`** resident<br>**`2.7–6.0 GB`** streaming SLRU | Apache-2.0 |
| **[Meta Muse Glimmer 1.5-30B](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)** *(Dense 30B GGUF)* | Strong 30B dense writing, math & code | **`62–87 tok/s`** read *(w/ ANE)*<br>**`14.3–15.2 tok/s`** write *(`14.2–14.7` Q4_K)* | **`10.2 GB`** (`Ora-2.5bpw`)<br>**`8.5 GB`** (`--context-copy-only`) | Apache-2.0 |
| **[Inkling-2-Mini 26.4B](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** *(GSQ-RCO-IQ2_S)* | Open looped 26.4B MoE reasoning | **`164 tok/s`** read *(w/ ANE)*<br>**`21.9 tok/s`** write *(+5.7% Ora/UZU IQ*)* | **`8.5 GB`** Metal<br>(`0.14 GB` dirty Phys RAM) | Apache-2.0 |
| **[Mistral 5 NemoChonk 95B-A7B](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)** *(GSQ-RCO-IQ3_XXS)* | Frontier 95B MoE coding & reasoning | **`87–97 tok/s`** read *(`pp512`/`pp1024`)*<br>**`15.0–17.4 tok/s`** write *(8/28 pinned)* | **`20.5 GB`** Metal (`8.5 GB` Phys)<br>**`8.6 GB`** Low-RAM (`16 GB` Mac) | Mistral 5 Open-Weight |
| **[Fermion Research Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)** *(Looped 26.4B)* | Compact 32K-context reasoning | **`184–201 tok/s`** read<br>**`26.8–30.0 tok/s`** write | **`5.4–5.5 GB`** Resident<br>(`0.08–0.11 s` cold load) | Fermion v1.1 |

> **Powered by Neutrino, Fermion Research.** Neutrino-2 weights and runtime libraries are licensed under the Fermion Community License v1.1. Mistral 5 NemoChonk weights are licensed under the Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`). See [Acknowledgments & Attribution](#acknowledgments--attribution).

---

## Performance vs. Baseline (Apple M1 Pro)

Measured on a 5-year-old **Apple M1 Pro (14-core GPU, 32 GB RAM, 200 GB/s DRAM)** comparing `pewter`'s early baselines against **`v0.10.0`** (all gains verified with paired alternating `A,B / B,A` and multi-arm `--combo-arm` runs in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`docs/TECHNIQUES.md`](docs/TECHNIQUES.md)):

| Model Family & Preset | Metric | Early Baseline | `v0.10.0` Now | Stacked Improvement |
| :--- | :--- | :---: | :---: | :--- |
| **Pack-of-Pups 35B MoE** (`--pups-fast`, `12.0 GB`) | Prompt Read (`pp512`)<br>3-Domain Write (`tg128`)<br>2K Verbatim Copy (`--bulk-copy`) | `386.0 tok/s`<br>`~61.0 tok/s`<br>`97.5 tok/s` | **`423.9 tok/s`**<br>**`71.4 tok/s`**<br>**`132.8 tok/s`** | **`+9.8%`** prefill (Hybrid ANE)<br>**`+17.1%`** write *(`block_gain` + 98K draft prefix + nontemporal loads, 5/5 wins)*<br>**`+36.1%`** file rewrites & quoting *(bit-exact)* |
| **Pack-of-Pups 35B MoE** (`--pups-low-ram`, `3.3 GB`) | Prompt Read (`pp512`)<br>3-Domain Write (`tg128`) | `~326 tok/s`<br>`~16.5–20 tok/s` | **`361–371 tok/s`**<br>**`23.8–25.6 tok/s`** | **`+2.6%–10.0%`** prefill via coalesced Engram SSD (`PEWTER_ENGRAM_COALESCE=1`)<br>**`+38.7%`** via zero-syscall UMA sentinel spin-wait (`-22.0%` wall) |
| **Muse Glimmer 1.5-30B** (`--glimmer-fast`, `10.2 GB`) | Prompt Read (`pp512`)<br>DFlash-2 Write (`tg128` / `tg64`)<br>Long-Context KV (`--kv-quant k8v4`) | `57.3 tok/s`<br>`9.1–12.45 tok/s`<br>`272 B/head/tok` (`Q8`) | **`87.4 tok/s`**<br>**`14.3–15.2 tok/s`**<br>**`208 B/head/tok`** | **`+52.6%`** prefill (Hybrid ANE + `BM64`)<br>**`+3.55%`** `R=2` + roofline + `B=2..4` synergy (**`1.67×`** vs standalone)<br>**`−23.5%`** KV RAM vs `Q8` (**`2.46×`** smaller than BF16) |
| **Muse Glimmer 1.5-30B** (`--glimmer-low-ram`) | Active Metal RAM | `16.76 GB` (`Q4_K`) | **`8.46 GB`** | **`−49.5%` RAM** (zero-RAM `ContextCopyOnly`, `9.1–13.9 tok/s`) |
| **Inkling-2-Mini 26.4B** (`--inkling-fast`, `8.5 GB`) | Prompt Read (`pp512`)<br>Standalone Write (`tg128` / `tg64`) | `139.9 tok/s`<br>`18.15 tok/s` | **`163.9 tok/s`**<br>**`21.9 tok/s`** | **`+17.2%`** prefill (ANE 3× loop reuse + `BM64` + BF16 acts)<br>**`+20.7%`** total decode vs early baseline (`INKLING_ORA_IQ_OPT=1` + loop ctrl + MoE fuse + 0-ULP `M=2..8` verify) |
| **Mistral 5 NemoChonk 95B-A7B** (`--nemochonk-fast`, `20.5 GB`) | Prompt Read (`pp512` / `pp1024`)<br>Cold Code / ContextCopy (`tg64`)<br>Dirty Phys RAM / Warm Load | `46.6 tok/s`<br>`11.4 / 16.4 tok/s`<br>`17.4 GB` / `3.5 s` | **`87.2 / 96.9 tok/s`**<br>**`16.9 / 17.4 tok/s`**<br>**`8.5 GB` / `1.3 s`** | **`+87.0%`** `pp512` & **`+13.6%`** `pp1024` (wide `1024` chunk + tiled MMA + 16-head MQA + `trim8`)<br>**`+48%`** cold code decode (sparse `w2` + fused wide-res + 1-dispatch GDP + `342 MB` opt-in MTP)<br>**`−50.9%` dirty Phys RAM (`-8.9 GB`)** & **`2.7×` faster load** via zero-copy early-layer pinning (`8/28`) |
| **Mistral 5 NemoChonk 95B-A7B** (`--nemochonk-low-ram`, `8.6 GB`) | Prompt Read (`pp512`)<br>Write (`tg64`, `5 GiB` SLRU) | `34.5 GiB` GGUF | **`76.2–79.3 tok/s`**<br>**`10.6–12.7 tok/s`** | Runs a **95B MoE** in **`8.6 GB` Metal** (`5.5 GB` Phys, `0.92 s` load) on 16 GB Macs (**`+23.8%`** pp vs v1) |
| **Neutrino-2 26.4B** (`--neutrino-fast`, `5.5 GB`) | Prompt Read (`pp512`)<br>Speculative Write (`tg128`) | `183.8 tok/s`<br>`26.8 tok/s` | **`195–201 tok/s`**<br>**`28.3–30.0 tok/s`** | **`+9.6%`** prefill · **`+11.9%`** decode (`k3v2` `--neutrino-compact` hits `29.4 tok/s`, `+3.9%` & `-40 MB` KV) |

- **How these stack out of the box:** Hybrid `GPU || ANE` prefill (Pups/Glimmer/Inkling), Pack-of-Pups `block_gain` + 98K draft prefix + nontemporal loads + coalesced Engram + UMA sentinel spin-wait, Glimmer `R=2` KV-share + roofline + `B=2..4` verify + auto-cached 70.7K `vocab.bin`, Inkling loop ctrl + MoE fuse + `INKLING_ORA_IQ_OPT=1`, NemoChonk ping-pong prefill + prefill SLRU admit + warm-start + coalesced `pread`, and 32-wide NEON sampling are all **on by default**.
- **Optional workload boosters:** Pass `--bulk-copy` for `+36%` faster long file rewrites/quoting, `--block-sparse` (`GLIMMER_BSA_MODE=cumulant|cauchy|centroid`) for deep-context Glimmer KV pruning, `--kv-quant k8v4` / `tq4` for `23.5%–50%` smaller Glimmer KV, `GLIMMER_IMMUNE_GATE=1` for trap-prompt DFlash bypass, `--dspine2` for zero-draft-KV Pack-of-Pups drafting on 400–800 GB/s Macs, `INKLING_KV_QUANT=q4_hybrid` for `1.21 GiB` 128K Inkling KV, or `--prefill int8` on Apple M5+ hardware.

---

## Quick Start

### Prerequisites
- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5)
- HuggingFace CLI (`hf` or `huggingface-cli`) for downloading model weights
- Rust toolchain (`cargo` 1.85+ for CLI, 1.101+ for `pewter-gui`) only if building from source

### Install (Homebrew, Cargo, or `Pewter.app`)

```bash
# Homebrew (macOS Apple Silicon — prebuilt binary)
brew install dchuk/tap/pewter

# Cargo (crates.io — installs the `pewter` CLI binary)
cargo install pewter-metal

# Or download `Pewter-v0.10.0-aarch64-apple-darwin.zip` from GitHub Releases for the native macOS app
```

<details>
<summary><strong>Build from source (CLI & native macOS GPUI app)</strong></summary>

```bash
git clone https://github.com/dchuk/pewter.git
cd pewter
cargo build --release

# Optional: build and launch the native macOS GPUI desktop app
cargo build --release -p pewter-gui
./target/release/pewter gui

# Or build a double-clickable Pewter.app bundle with app icon
./scripts/bundle-macos-app.sh
open target/release/Pewter.app
```

</details>

### 1-Command Usage (No Flag Memorization Needed)

Run `pewter` with **no arguments** to open the interactive model & mode picker, use **`pewter gui`** for the native desktop app, or pass a single preset flag:

```bash
# Interactive TUI picker (choose model, RAM mode, and chat/serve/bench)
pewter

# List all 9 presets, local install status, and speed estimates for your exact Mac
pewter presets

# Download models into the standard shared ~/.cache/huggingface/hub/ cache
# (reused automatically by mlx-lm, omlx, llama.cpp, and transformers — zero duplicates)
pewter download glimmer-fast
pewter download inkling-fast
pewter download nemochonk-fast

# Chat, serve, or launch a coding agent with a single preset flag
# (Hybrid GPU || ANE prefill is enabled automatically; set PEWTER_ANE_PREFILL=0 to disable)
pewter chat --pups-fast                     # 12.0 GB Metal, ~71 tok/s on M1 Pro
pewter serve --pups-low-ram --tui           # 3.3 GB Metal, fits 8–16 GB Macs
pewter chat --glimmer-fast                  # 10.2 GB Metal, 87 pp / 14.3 tok/s
pewter chat --glimmer-low-ram               # 8.5 GB Metal, 87 pp / 9.1–13.9 tok/s (no drafter)
pewter chat --inkling-fast                  # 8.5 GB Metal, 164 pp / 21.9 tok/s
pewter chat --nemochonk-fast                # 20.5 GB Metal (8.5 GB Phys), 87–97 pp / 15.0–17.4 tok/s (95B MoE)
pewter chat --nemochonk-low-ram             # 8.6 GB Metal (5.5 GB Phys), 76–79 pp / 10.6–12.7 tok/s (16 GB Macs)
pewter launch claude --neutrino-fast        # 5.5 GB Resident, 32K ctx
```

### Named Presets at a Glance

Nine clear presets aligned to Apple Silicon RAM tiers (both hyphenated `--pups-low-ram` and underscored `--pups_low_ram` work everywhere; legacy `--pups-ultra-low` and `--neutrino-compact` remain supported as hidden CLI aliases). Hybrid `GPU || ANE` prefill is **on by default** for Pups, Glimmer, and Inkling (`PEWTER_ANE_PREFILL=0` to disable; opt-in on NemoChonk via `NEMOCHONK_ANE_PREFILL=1`).

| Preset Flag | RAM Footprint *(Metal / Dirty Phys)* | M1 Pro Speed *(Write · Read)* | Best For |
| :--- | :---: | :---: | :--- |
| `--pups-fast` | `~12.0 GB` / `0.3 GB` | `71.4 tok/s` · `424 pp` | 24–32+ GB Macs, fastest coding & reasoning |
| `--pups-balanced` | `~6.0 GB` Metal | `37–45 tok/s` · `381 pp` | 16 GB Macs (4 GiB SLRU expert cache) |
| `--pups-low-ram` | `~3.3 GB` / `1.9 GB` | `23.8–25.6 tok/s` · `371 pp` | 8–16 GB Macs alongside heavy apps (`--expert-cache-mib 1024` for `2.7 GB`) |
| `--glimmer-fast` | `~10.2 GB` (`Ora-2.5bpw`)<br>`~16.8 GB` (`Q4_K`) | `14.3–15.2 tok/s` · `87 pp` (`Ora`)<br>`14.2–14.7 tok/s` (`Q4_K`) | 16–32+ GB Macs, dense 30B quality + DFlash-2 |
| `--glimmer-low-ram` | `~8.5 GB` (`Ora-2.5bpw`) | `9.1–13.9 tok/s` · `87 pp` | Tight 16 GB Macs (skips DFlash-2 drafter, `-1.74 GB` RAM, ContextCopy edits) |
| `--inkling-fast` | `~8.5 GB` / `0.14 GB` | `21.9 tok/s` · `164 pp` | Open Apache-2.0 looped 26.4B reasoning on 16+ GB Macs |
| `--nemochonk-fast` | `~20.5 GB` / `8.5 GB` | `15.0–17.4 tok/s` · `87–97 pp` | 32–48+ GB Macs, frontier 95B MoE (zero-copy `8/28` pin; full resident on 48+ GB) |
| `--nemochonk-low-ram` | `~8.6 GB` / `5.5 GB` | `10.6–12.7 tok/s` · `76–79 pp` | 16–24 GB Macs, 95B MoE in 5 GiB exact-stride SLRU (`0.9 s` load) |
| `--neutrino-fast` | `~5.5 GB` Resident | `26.8–30.0 tok/s` · `184–201 pp` | Fast 32K-context reasoning on 8–16+ GB Macs |

### Desktop App (`Pewter.app`) & Live Dashboard (`--tui`)

`pewter gui` launches a native Apple Silicon desktop app built with Zed's [`gpui`](https://gpui.rs) and [`gpui-kit`](https://gpui-kit.com) (zero Xcode MetalToolchain required):
- **Models & Server:** Pick a model family card (`Pack-of-Pups`, `Muse Glimmer`, `Inkling-2-Mini`, `Mistral 5 NemoChonk`, `Neutrino-2`), choose a preset card with live RAM and chip-calibrated speed estimates, download missing weights directly to `~/.cache/huggingface/hub/` in one click, and start the local API server.
- **Built-In Chat:** Streaming Markdown with syntax-highlighted code blocks, collapsible `<think>` reasoning panels, smooth auto-scroll, and a live telemetry sidebar.
- **Live Dashboard:** Full parity with `pewter --tui` / `pewter monitor` — live GPU/CPU/ANE power (without `sudo`), Metal/Phys/Unified RAM, NVMe MB/s, KV usage, prefix cache hits, speculative acceptance, and SLRU cache stats.

![pewter Realtime Dashboard — Live DFlash2 Decode](docs/tui-serve-live.png)

![pewter Realtime Dashboard — Live 3-Domain Benchmark](docs/tui-bench-live.png)

<details>
<summary><strong>Step-by-step setup commands per model & coding-agent launchers</strong></summary>

#### Pack-of-Pups (35B MoE)
```bash
hf download LoyalAI/Pack-of-Pups
hf download RadixArk/Qwen4-35B-A3B-Dflash2

# One-time pack to zero-copy .pupbin (~12.0 GB Metal, ~71 tok/s mean)
pewter pack

# Optional Hadamard-Q4 pack for 2.7–6.0 GB Low-RAM streaming modes
pewter pack --dense-bits 4 --out ~/.cache/pewter/pack-of-pups-q4h.pupbin

pewter chat --pups-fast
pewter serve --pups-low-ram --addr 127.0.0.1:8080 --tui
```

#### Meta Muse Glimmer 1.5-30B
```bash
pewter download glimmer-fast
pewter chat --glimmer-fast         # 10.2 GB Metal (DFlash-2 + Hybrid ANE)
pewter chat --glimmer-low-ram      # 8.5 GB Metal (ContextCopy, no drafter)
```

#### Inkling-2-Mini 26.4B (Apache-2.0)
```bash
pewter download inkling-fast
pewter chat --inkling-fast
pewter serve --inkling-fast --addr 127.0.0.1:8080 --tui
```

#### Mistral 5 NemoChonk 95B-A7B (`GSQ-RCO-IQ3_XXS`)
```bash
pewter download nemochonk-fast
pewter chat --nemochonk-fast         # ~20.5 GB Metal on 32 GB Mac (Auto SLRU; full resident on 48+ GB)
pewter chat --nemochonk-low-ram      # ~8.6 GB Metal (5 GiB SLRU, fits 16 GB Macs)
```

#### Fermion Research Neutrino-2
```bash
pewter chat --neutrino-fast
pewter serve --neutrino-fast --addr 127.0.0.1:8080 --tui
```

#### One-Command Coding Agents (`claude`, `pi`, `opencode`)
```bash
# Starts pewter on an ephemeral port, launches the agent, and cleans up on exit
pewter launch claude --pups-fast --max-seq 8192
pewter launch pi --glimmer-fast --max-seq 8192
pewter launch opencode --neutrino-fast --max-seq 32768

# Print exact env vars & command without loading the model
pewter launch claude --args

# Or point any Ollama / Anthropic / OpenAI client at a running `pewter serve`
OLLAMA_HOST=http://127.0.0.1:8080 curl -s http://127.0.0.1:8080/api/tags
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model LoyalAI/Pack-of-Pups
pewter monitor http://127.0.0.1:8080
```

</details>

---

## Benchmarks (Apple M1 Pro)

Measured on an **Apple M1 Pro** (14-core G13 GPU, 16-core H13 ANE, 32 GiB Unified RAM, 200 GB/s DRAM, macOS 26, Metal 4.0) using reproducible `pewter bench` runs across three domains (**code / math / prose**).

> **Quick glossary for non-specialists:**
> - **`pp512` / `pp2048` (Prefill):** How fast the Mac *reads* your prompt (512 or 2,048 tokens) before typing starts.
> - **`tg128` (Decode):** How fast the Mac *writes* new tokens in its reply.
> - **Active Metal RAM vs. Dirty Phys RAM:** Metal RAM is everything mapped for the GPU; Dirty Phys RAM is private writable memory that macOS cannot silently discard and re-read from disk. Lower dirty RAM keeps the rest of your Mac snappy.

### 1. Hybrid GPU + Apple Neural Engine Prefill (On by Default)

Normally, Apple Silicon's 16-core Neural Engine sits completely idle while the GPU reads your prompt. By default on Apple Silicon (`PEWTER_ANE_PREFILL=0` to disable), `pewter` runs dense prompt math on both the **GPU and ANE at the same time** and frees all ANE scratch memory the instant reading finishes (**+0.00 GB** decode RAM):

| Model | GPU-Only `pp512` | Hybrid `GPU \|\| ANE` `pp512` | GPU-Only `pp2048` | Hybrid `GPU \|\| ANE` `pp2048` | Parity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Muse Glimmer 1.5-30B** (`Ora-2.5bpw`) | `62.07 tok/s` *(`57.26` pre-`BM64`)* | **`87.37 tok/s`** *(+40.8% vs GPU, +52.6% vs v0.3)* | `56.53 tok/s` | **`80.92+ tok/s`** *(+43.1%, -10.9 s)* | 64/64 exact greedy match |
| **Pack-of-Pups 35B MoE** (`--pups-fast`) | `385.96 tok/s` | **`417.28–423.91 tok/s`** *(+8.1–9.8%)* | `386.51 tok/s` | **`417.30 tok/s`** *(+8.0%)* | Bit-exact |
| **Inkling-2-Mini 26.4B** (`GSQ-RCO-IQ2_S`) | `139.86 tok/s` | **`163.92 tok/s`** *(ANE + `BM64` + BF16 acts)* | `106.04 tok/s` | **`107.13+ tok/s`** | Exact retrieval & math parity |

### 2. Pack-of-Pups 35B MoE (`Qwen4-35B-A3B`, `kv=tq4`, `thinking=true`)

| Preset | Active Metal RAM | Dirty Phys RAM *(Load → Post)* | Load / Warm-Start | `pp512` | 3-Domain `tg128` *(Code / Math / Prose → Mean)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`--pups-fast`** (`Q8+DF4`, `8K`) | **12.00 GB** | **0.08 → 0.26 GB** | **0.25 s** | **399.4** *(**423.9** `ANE=1`)* | **72.6** / **93.0** / **48.8–51.9** → **71.44 tok/s** |
| **`--pups-balanced`** (`Q4H`, `4096 MiB` SLRU) | **5.95 GB** | ~4.5 GB | **0.25 s** | **380.9 tok/s** | 30.1 / **48.9** / 30.7 → **36.57 tok/s** *(45.2 warm)* |
| **`--pups-low-ram`** (`Q4H`, `1536 MiB` SLRU) | **3.26 GB** | **1.63 → 1.86 GB** | **202 ms** warm | **370.6 tok/s** | **23.6** / **26.0** / **21.2** → **23.59 tok/s** *(53.5% hit)* |
| **`--pups-ultra-low`** (`Q4H`, `1024 MiB` SLRU) | **2.73 GB** | **1.09 → 1.32 GB** | **93 ms** warm | **355.8 tok/s** | **19.1** / **23.1** / **18.4** → **20.2–21.2 tok/s** *(43.5% hit)* |

### 3. Meta Muse Glimmer 1.5-30B (`Ora-2.5bpw` / `UD-Q4_K_XL` + DFlash-2, `4K`)

| Preset / Quant | Active Metal RAM | Dirty Phys RAM | Cold Load | `pp512` | Standalone `tg128` | DFlash-2 `tg128` *(Code / Math / Prose → Mean)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--glimmer-fast`** (`Ora-2.5bpw`, `52/52`) | **10.20 GB** *(`9.88 GB` 4L)* | **0.16 → 0.26 GB** | **0.60–0.73 s** | **87.4 tok/s** *(`62.1` GPU)* | **9.12 tok/s**<br>*(`10.24` `S3_G128`)* | **14.26 tok/s** default *(auto `vocab.bin`)*<br>*(`13.55` full vocab · `13.02` v0.5.1 · `12.46` 4L)* |
| **`--glimmer-low-ram`** (`Ora-2.5bpw`, `--context-copy-only`) | **8.46 GB** *(-1.74 GB, no drafter)* | **0.16 → 0.24 GB** | **0.60 s** | **87.4 tok/s** | **9.12 tok/s** | **9.1–13.9 tok/s** *(up to `1.90×` on code edits)* |
| **`--glimmer-fast`** (`UD-Q4_K_XL`, `52/52`) | **16.76 GB** *(16.28 `NVFP-Dual`)* | **0.16 → 0.26 GB** | **0.51–0.67 s** | **57.4** *(63.3 cool)* | **9.52 tok/s** *(10.20 cool)* | **12.98** / **18.55** / 11.18 → **14.24 tok/s** *(14.72 cool)* |
| `Q4_K` NVMe stream (`--layer-cache-mib 8192`) | **11.05 GB** | **0.17 → 0.90 GB** | **0.48 s** | **58.3** *(pp256)* | **2.54 tok/s** | 5.35 / **11.33** / 3.92 → **6.87 tok/s** *(2.71× speedup)* |

### 4. Inkling-2-Mini 26.4B (Apache-2.0) vs. Neutrino-2

Both models share the Thinking Machines Lab looped `24 physical / 48 logical` 26.4B MoE design: `--inkling-fast` runs **100% open Apache-2.0 GGUF weights** natively in Rust + Metal + ANE, while `--neutrino-fast` wraps Fermion Research's compressed runtime + EAGLE-3 Tree16.

| Preset | License & Runtime | Active Metal / Phys RAM | Cold Load | `pp512` | Standalone `tg128` | Speculative `tg128` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`--inkling-fast`** (`GSQ-RCO-IQ2_S`, `4K`) | **Apache-2.0** · Native Rust + Metal + ANE | **8.46 / 0.14 GB** | **0.41 s** | **163.9 tok/s** *(`ANE=1`)* | **19.70 tok/s** *(18.4 / 20.2 / 20.5)* | `19.60 tok/s` zero-RAM `ContextCopyOnly` *(up to 77.8% accept on edits)* |
| **`--neutrino-fast`** (`k4v2`, `32K`) | Fermion v1.1 · `libfermion_n2` FFI | **5.47 / 5.52 GB** | **0.08–0.11 s** | **183.8–201.4 tok/s** | **23.88 tok/s** *(25.61 cool)* | **26.81–30.01 tok/s** *(27.9–33.3 code / 28.3–30.5 math)* |

### 5. Mistral 5 NemoChonk 95B-A7B (`GSQ-RCO-IQ3_XXS`, `34.47 GiB` GGUF, `8K`)

Runs a **95-billion-parameter** Latent Shortcut-MoE (`512E / top-10`, Wide Residual `S=3`, Gated DeltaProduct + Sparse NoPE MQA-16 + OCP FP8 Lightning Indexer) on a 16–32 GB Mac without swap storms:

| Preset | Active Metal / Phys RAM | Cold Load | SLRU Hit | `pp512` | Standalone `tg64` *(Code / Math / Prose → Mean)* | ContextCopy `tg64` *(Code / Math / Prose → Mean)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--nemochonk-fast`** *(Zero-Copy Pin `8/28` + SLRU, `32 GB` Mac)* | **20.56 / 8.53 GB** *(-8.9 GB Phys!)* | **1.25–1.34 s** | **80.4%** *(eff.)* | **87.16 tok/s** *(`96.86` `pp1024`)* | **16.90** / **14.71** / **13.35** → **14.99 tok/s** | **17.36** / **17.06** / **16.19** → **16.87 tok/s** *(`16.08` MTP `d=1`)* |
| **`--nemochonk-low-ram`** *(5 GiB SLRU, `16+ GB` Mac)* | **8.58 / 5.52 GB** | **0.92 s** | **45.0%** | **76.2–79.3 tok/s** *(+23.8% vs v1)* | **12.67** / **9.73** / **9.43** → **10.61 tok/s** | **11.90** / **10.53** / **10.68** → **11.04 tok/s** |

### 6. Real-World Agentic Coding Eval (`pi` Harness → `pewter serve`)

End-to-end multi-turn bug-fix, feature, and refactoring tasks using the [`pi`](https://github.com/badlogic/pi-mono) coding agent (`read`, `bash`, `edit`, `write` tools over `/v1/chat/completions`, `--max-seq 8192`, Pack-of-Pups):

| Quantization Pack | Active Metal RAM | Tasks Passed | Total Wall Time (3 Tasks) | Prefix-Cached Turn TTFT | Peak Agent Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8` target + `Q4` DFlash2** *(Recommended)* | **12.00 GB** | **3 / 3 (100%)** | **79.7 s** *(24.9 / 28.5 / 26.3 s)* | **193–454 ms** *(17/17 hits)* | **62.2 tok/s** *(80.6 peak)* |
| **`Q6_0` dense + `Q6` LM + `Q4` DFlash2** | **11.43 GB** | **2 / 3 (67%)** | 121.7 s | **179–430 ms** | **79.0 tok/s** |
| **`Hadamard-Q4` + `Q6` LM + `Q4` DFlash2** | **10.99 GB** | **1 / 3 (33%)** | 102.5 s | **172–456 ms** | **57.9 tok/s** |

---

## How Pewter Works (Plain English + Technical Deep Dive)

Running a 30-billion-parameter AI model on a laptop hits three physical walls: **compute speed** while reading long prompts, **memory bandwidth** while generating replies, and **RAM capacity** so macOS doesn't swap to disk.

Below is how `pewter` tackles each wall — explained in plain English first, with the exact Metal/Rust implementation right underneath.

---

### 1. Faster Prompt Reading (Prefill & Apple Neural Engine)

- **Putting the Apple Neural Engine to work alongside the GPU (`+44%` Glimmer, `+8%` Pack-of-Pups)**
  Every Apple Silicon Mac has a 16-core Neural Engine that normally sits idle during Metal LLM inference. `pewter` splits large prompt matrix multiplications across **both** the GPU and ANE simultaneously using zero-copy shared memory, then frees the ANE working buffers immediately after reading finishes so decode RAM doesn't increase by a single byte.
  - *Under the hood:* Zero-Python, zero-SIP Rust FFI to `AppleNeuralEngine.framework` (`_ANEInMemoryModel` compiling textual MIL v1.3 in `22–38 ms`, `16 KiB`-aligned `Metal ↔ IOSurface` tiles kept inside the `~24 MB` ANE SRAM cliff at `3.3–3.6 TFLOPS`, `src/ane.rs` + `shaders/ane_bridge.metal`). On looped Inkling-2-Mini, middle-loop weights are dequantized once and reused 3× across passes. On by default (`PEWTER_ANE_PREFILL=0` to disable).

- **Reusing unpacked weights across twice as many prompt tokens (`+8%` to `+15%` prefill)**
  Compressed weights (`IQ*`, `Q4_K`) have to be unpacked into floating-point numbers before the GPU can multiply them. By tiling prompt math across **64 tokens at a time instead of 32**, the GPU unpacks each weight block half as often — cutting unpacking math in half with zero extra RAM and identical numerical results.
  - *Under the hood:* `BM=64, BN=32` prefill MMA tiling (`[[max_total_threads_per_threadgroup(128)]]`, 2D L2 swizzle, `0-ULP` vs `32×64`) in `shaders/iq_gemv.metal`, `shaders/q4k_gemv.metal`, and `shaders/inkling.metal` (`B >= 48` fast path).

- **Lighter 16-bit intermediate states for looped prefill (`+15%` Inkling prefill)**
  While reading a long prompt through 48 looped layers, shuttling 32-bit intermediate tensors back and forth wastes memory bandwidth. Keeping prefill intermediates in compact 16-bit `bfloat` (while still doing attention and normal decoding in full precision) halves activation memory traffic.
  - *Under the hood:* BF16 residual stream, `norm_blocks`, loop-control intermediates, and MoE SiTU activations during `t_len > 8` prefill in `src/inkling.rs` / `shaders/inkling.metal` (opt-out: `INKLING_PREFILL_FP32=1`).

- **Eliminating GPU tail stalls & wasted final-layer work**
  When reading a prompt, later tokens have more history to attend to than earlier tokens. Launching the longest rows *first* prevents a few slow rows from straggling at the end while other GPU cores sit idle, and skipping unused feed-forward work on the final layer of non-final chunks avoids compute that never affects the next token.
  - *Under the hood:* Reverse causal Q-block launch (`q_idx = T - 1 - q_idx`) in `shaders/glimmer.metal`; `0-ULP` final-untapped-layer post-KV skip on layer 51 (Glimmer) and layer 39 (Pups); 8-layer prefill command-buffer slicing (`GLIMMER_PREFILL_CB_LAYERS=8`); Split-KV `qsa_tq4_attn_decode_gqa8` routing (`T=2..16 && pos0 >= 256`); and opt-in Apple10/M5 `--prefill int8|bf16|auto` (`src/int8_prefill.rs`, block-64/256 asymmetric INT8 packing + Metal 4 TG-staged INT8×Q4/Q8 kernels, auto-falling back to BF16 on M1–M4).

---

### 2. Faster Reply Generation (Custom Metal Kernels & Speculative Decoding)

- **Guessing multiple words ahead without changing a single output token (`1.4×–2.7×` faster)**
  Normally an LLM reads its entire 10–16 GB weight file just to produce *one* word. `pewter` pairs the main model with a tiny fast drafter (**DFlash-2**, **EAGLE-3**, or zero-RAM **ContextCopy / SAM** suffix matching) that proposes up to 8–16 candidate words or a branching draft tree at once. The main model verifies all of them in one parallel pass and rejects any mismatch — so the output is **100% mathematically identical** to running without speculation, just much faster.
  - *Under the hood:* Unified 16-node DFlash-2 + Unary Rescue + `O(1)` Suffix Automaton (SAM) tree (`k <= 15`, full 202k vocab, lossless greedy & exact Leviathan-Chen sampled), FuseSpec online DP verify-width selector (`GLIMMER_DP_BUDGET=1`), fused DFlash-2 draft epilogue (`-10` dispatches/round), zero-RAM `--context-copy-only` (`8.46 GB` Metal RAM, `13.9 tok/s` on code edits), and opt-in 64K Global SAM (`PEWTER_GLOBAL_SAM=1`).
  - *Pruned draft vocab (auto-cached & ON by default), neural tree & bulk-copy (100% lossless):* `pewter` auto-caches and uses AtomicBot's 282 KB `vocab.bin` (70,659 frequent IDs + dynamic history via per-row indexed MMA across all 10 Glimmer quant types: **`+5.23%`**, `13.55 → 14.26 tok/s`, bit-exact; `GLIMMER_DRAFT_VOCAB=0` to disable). Opt-in `--neural-selector 1` adds the 6.5 KB `MUSETR01` 1,634-param tree MLP (**`+1.36%–3.03%`**); opt-in `--bulk-copy` escalates 3 consecutive full copy blocks to 64–128-row prefill verification (**`+36.1%`**, `97.5 → 132.8 tok/s` on 2K verbatim code copies, exact SHA-256 parity).
  - *Exact joint block sampling, `block_gain` pruning & lazy copy drafting:* Sun et al. exact joint block verification (`PEWTER_BLOCK_ACCEPT=1`) maximizes acceptance at `temp > 0` with `0.000` KLD, deterministic per-round `block_gain` pruning (`PEWTER_BLOCK_GAIN_PRUNE=1`, **`+2.48%`** `pp2048-tg64` / **`+16.44%`** coding decode, exact SHA-256) trims low-value draft tails alongside bounded `64→512` verify re-probing, and lazy JSON-unescaped context-copy drafting (`PEWTER_LAZY_COPY_INDEX=1`) boosts agent edit matches.
  - *Multi-feature synergy stacks (`+3.55%` Glimmer, `+1.91%` Inkling):* Combining multi-row `R=2` KV-sharing GQA (`GLIMMER_R2_KVSHARE=1`), adaptive roofline DFlash-2 trees with `epoch_moved` winsorized cost isolation (`GLIMMER_ROOFLINE_TREE=1`), and tight `B=2..4`/`B<=8` verify kernels (`GLIMMER_VERIFY_B24=1`) yields a **`+3.55%`** super-additive gain on Muse Glimmer (`2/2` wins, up to `15.11 tok/s`); stacking Inkling's 4 loop controllers + fusing 188 MoE/short-conv barriers/token (`INKLING_STACK_LOOP_CTRL=1`, `INKLING_MOE_FUSE=1`) lifts Inkling **`+1.91%`** (`2/2` wins, exact SHA-256).

- **Doing more work per trip to memory (kernel fusion, 32-bit inner loops & runtime probing)**
  Generating text on a Mac is almost always bottlenecked by how fast data travels between RAM and the GPU, not raw math speed. `pewter` merges back-to-back steps into single GPU dispatches, shrinks hot inner-loop address math to 32-bit integers, skips redundant softmax rescaling when the running maximum hasn't changed, and benchmarks competing attention kernels once on your actual chip at startup.
  - *Under the hood:* Single-pass register-resident RMSNorm (`H=2048`/`2304`), super-fused 1-dispatch GDN (`gdn_fused_step_1`, `1.58×`), concurrent `shared_expert` beside MoE routing, 32-bit `uint` inner-loop weight/KV offsets + lazy `tmax > m` running-max softmax (`+4.1%` Glimmer baseline decode), and a cached 4-pair alternating GPU-timing + parity probe for wrapped Muse SWA ring attention (`glimmer_gqa_swa_ring4_direct_l1` vs `1pass`).
  - *Attention & KV paths:* 1-pass `BK=32` MMA GQA, grouped 8-Q-head MMA QSA (`2.13×–5.24×`), Inkling shared-KV Split-K (`8 KB` TG SRAM) + 0-ULP `M=2..8` verify kernels (`INKLING_VERIFY_M1_ORDER=1`), mixed `--kv-quant k8v4` (`23.5%` smaller than `Q8`), opt-in `--block-sparse` GPU deep-context attention (`2 KB` TG SRAM, `pos > 3200`, 2nd-order Cumulant / Cauchy / Centroid modes via `GLIMMER_BSA_MODE`), auto-detected `PhaseWeight H64+Stein` (`GGML_TYPE_PHASE_Q3 = 44`) WHT-64 FFN kernels, plus Apple9+ 1-SG Q8 AMX / 2-row Q8 GEMV / 32-row MoE and Apple10/M5 detection.

- **Skipping math on impossible vocabulary words (`+4%–8%` standalone Pups, `0-ULP` exact)**
  At the end of every word, the model normally scores all 200,000+ words in its dictionary just to pick the top one. Using an exact mathematical upper bound (Cauchy-Schwarz inequality), `pewter` proves which candidate rows *cannot possibly beat* the current leader and skips reading them from memory altogether — achieving **245 GB/s effective throughput on a 200 GB/s memory bus** with zero accuracy loss.
  - *Under the hood:* Two-Phase `S=16` sorted progressive 0-ULP Cauchy-Schwarz pruned Q8 `lm_head` (`1.335×` kernel speedup, `0/64` mismatches), paired with `oxil`-style cooperative `tg_lut` / zero-spill `XT_h16` `IQ*` kernels (`+35.9%` on `Ora-2.5bpw`) and dedicated Q8 `M=1..16` kernels (`shaders/iq_gemv.metal`, `shaders/q8_gemv.metal`).

- **Keeping the CPU awake for microseconds between GPU steps (`+5.8%` bit-exact)**
  When the CPU goes to sleep waiting for a fast Metal GPU command buffer to finish, waking the thread back up through macOS adds `40–80 µs` of dead air — and sleeping CPU caches stall GPU snoop traffic. Spinning briefly with an Apple Silicon `yield` for up to `400 µs` eliminates that jitter in Resident mode (while auto-disabling during SSD streaming so NVMe threads get full CPU priority).
  - *Under the hood:* `PEWTER_WAIT_AWAKE` in `src/metal.rs` (`wait_command_buffer_if`), paired with macOS Mach `TASK_DEFAULT_APPLICATION` + `USER_INTERACTIVE` QoS elevation so background builds don't throttle inference.

---

### 3. Running 30B–95B Models in Tight RAM (Streaming, Caching & Compression)

- **Running a 95B model smoothly on a 16–32 GB Mac (`+87%` prefill, `-51%` dirty RAM, `8.6–20.5 GB` Metal)**
  Mistral 5 NemoChonk is a 34.5 GiB 95B MoE — larger than a 32 GB Mac's entire memory. `pewter` pins the earliest 8–12 high-entropy MoE layers **100% zero-copy from disk** (cutting dirty RAM in half and doubling load speed), skips **82%–94%** exact-zero `ClampedReLU2` expert weights losslessly, overlaps cold SSD reads with GPU math during both prefill and decode using `shortcut_moe_pos1`, and supports QuarkStar's `342 MB` pruned MTP draft head (`61.8%–74.2%` acceptance).
  - *Under the hood:* Front-loaded zero-copy `FullResident` early-layer pinning (`NEMOCHONK_EARLY_PIN=1`), `1.35×` layer-skew SLRU + 256 KiB striped `F_NOCACHE` `pread` + wide `M=1024` prefill chunks (`96.9 tok/s` `pp1024`), fused `ncr_write_bf16_read_norm`, 0-ULP sparse `w2` zero-skip (`NEMOCHONK_SPARSE_W2=1`), `trim8` ragged MoE skip, 16-head tiled Sparse MQA + 12 KiB H4 indexer + 1-head/TG decode (`NEMOCHONK_FAST_DSA=1`), 1-dispatch GDP + `exp(g)` Taylor fix, and opt-in `NEMOCHONK_MTP=1` (QuarkStar `342 MB` `blk.40` + EVICT v2 + 1-bit `lm_head` screen).

- **Keeping only the active experts in RAM (`2.7–6.0 GB` for a 35B model, `+38.7%` Low-RAM sync win)**
  Mixture-of-Experts models like Pack-of-Pups have 256 experts per layer, but only use 8 per word — and a small "hot core" of experts handles most tokens. In Low-RAM presets (`--pups-low-ram`, `--pups-ultra-low`), `pewter` keeps the hottest experts pinned in unified memory, streams cold misses directly from NVMe SSD via `F_NOCACHE`, and syncs per-layer GPU router handoffs through a 64-byte lock-free shared-memory atomic sentinel instead of sleeping through macOS kernel wakeups.
  - *Under the hood:* Per-layer dual-decay W-TinyLFU SLRU cache (`0.95`/`0.999` EMA + `640 B` cold prior + `40 KB` warm-start profile), **Split-Pass Resident/Miss MoE overlap** (`PUPS_SPLIT_MOE=1`, `+11.5%` on 1 GiB SLRU), **Zero-Syscall Metal 3 UMA Atomic Sentinel Spin-Wait** (`PEWTER_UMA_SENTINEL=1`, **`+38.67%`** decode `16.47 → 22.84 tok/s` / `-21.96%` wall on `--pups-low-ram`, default ON) + FIFO `VecDeque` DMA polling, `50 µs` `SpinPool` + `L→L+1` co-activation (`PUPS_EXPERT_COACT=1`), bypass absorption (`PEWTER_ABSORB_BYPASS=1`), and `HighPrioIoGuard` + `HUSH` priority NVMe scheduling.

- **Streaming cold lookup tables from SSD (`-516 MB` to `-963 MB` saved per model)**
  Token embedding tables and speculative selector codebooks are huge (`500 MB–930 MB`), yet only a few rows are touched per word. Reading just the needed rows straight from SSD with a tiny CPU hot cache cuts nearly a gigabyte of GPU RAM with essentially zero speed cost.
  - *Under the hood:* Zero-bloat `F_NOCACHE` `pread` streaming (1 GiB Darwin cap) with extent-coalesced Engram SSD read planning (`PEWTER_ENGRAM_COALESCE=1`, **`+2.58%`** Low-RAM `pp512` / **`+9.98%`** `generate` prefill, bit-exact), in-flight DFlash-2 anchor-token Engram prefetch, Muse Glimmer `token_embd` + selectors (`-963 MB`), Inkling-2-Mini BF16 `token_embd` (`-926 MB` → `0 B` GPU RAM), and 16 KiB-aligned `AlignedNoCacheReader` two-point shallow (`2048`-tok) + pre-`<think>` prefix checkpointing so multi-turn thinking chats and IDE switches avoid cold prefills.

- **Shrinking conversation memory (KV cache) without losing long context**
  Long chats normally eat gigabytes of KV cache RAM. `pewter` compresses KV caches to 4-bit (**TurboQuant TQ4** / **Fermion-KV**), grows global KV buffers dynamically on demand instead of pre-allocating everything up front (`-70.9%` upfront KV RAM at 32K), trims idle KV tail pages back to macOS between sessions, and supports **HorizonKV (`--kv-gpu-tokens`)** to cap active GPU KV memory to constant `O(1)` size even at 128K–1M context while spilling cold blocks to encrypted NVMe with zero-drop moment residuals.
  - *Under the hood:* Block-H64 FWHT-TurboQuant 4-bit KV (`26.2 MB` @ 4K Pups; opt-in `GLIMMER_KV_QUANT=tq4` = `39.7 MB` @ 4K Glimmer), `GLIMMER_DYNAMIC_KV=1`, Elastic Idle KV Trim (`MADV_FREE_REUSABLE`), **Quest Level-2 Super-Box** 32-thread Metal selector (`quest_score_boxes_f16`, `40.6×` faster @ 256K), one-pass sampled-floor Top-512 QSA selector (`>= 64K`), and **HorizonKV** (`src/hkv.rs`: dual `O_RDONLY`/`O_RDWR` `F_NOCACHE` FDs, coalesced `pwrite`, thread-local 4 KiB direct-I/O pool, disk-backed `.mbox` spilling, `WHT-4`/`WHT-3` cold codecs, and `--encrypt-cache` AES-256-GCM AEAD with crypto-shredding on exit).

- **Lossless drafter compression & optional 4-layer drafter (`-320 MB` to `-486 MB` saved)**
  Because the main target model verifies every draft token, compressing or trimming the small draft model never degrades final answer quality.
  - *Under the hood:* Load-time `NVFP3-DUAL` / `NVFP2.5-DUAL` DFlash-2 compression (`shaders/nvfp_dual.metal`, `-486 MB` on BF16/Q8 drafters) and opt-in lossless 4-layer DFlash-2 (`GLIMMER_SKIP_DRAFT_LAYER=1`, skips quiet `D1` for `-320 MB` Metal RAM: `10.20 → 9.88 GB` at `12.46 tok/s`), plus opt-in coalesced `S3_G128` (`GLIMMER_S3_PACK=1`, `3.25 bpw`, `10.24 tok/s` solo) and `GLIMMER_CASCADE_PCT` activation cascade.

---

### 4. Built for All-Day Coding Agents & Mac Reliability

- **Crash-proof Metal 4 memory residency & automatic fallback**
  Long-running local servers shouldn't hang when KV caches grow or macOS gets busy. `pewter` separates static model weights from dynamic scratch buffers so growing caches never stall static weights, refreshes residency cleanly, and automatically falls back to Metal 3 if a Metal 4 submission ever times out.
  - *Under the hood:* Partitioned `MTLResidencySet` pool (static `> 1 MiB` sealed at `1 GiB`, dynamic KV/scratch, and small `<= 1 MiB`) + bounded GPU-wait timeout (`PEWTER_GPU_TIMEOUT_SECS`) with handle quarantine and automatic Metal 3 queue demotion (`src/metal.rs`), plus `malloc_zone_pressure_relief` and a live macOS GCD memory-pressure watcher (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`) that trims idle checkpoints or returns `503 Retry-After: 5` instead of OOMing.

- **Protecting soldered Mac SSDs & thermal headroom**
  When disk caching is enabled for long coding sessions, uncontrolled checkpoint writes can wear out internal Mac SSDs or overheat fanless laptops. `pewter` enforces a rolling 24-hour SSD write budget, pauses disk spills automatically if free disk space drops below 8 GiB, and dials down NVMe queue depth automatically if macOS reports elevated thermals.
  - *Under the hood:* `RollingWriteBudget` (`PEWTER_SSD_WRITE_BUDGET_GIB`, default `50 GiB/24h`), `statvfs` `< 8 GiB` free-space guard, RAM-first selective persistence, time-thresholded short-chat parking skip (`PEWTER_PARK_MIN_PREFILL_MS=500`), and 2 s TTL-cached `NSProcessInfo.thermalState` NVMe QD scaling (`src/checkpoint.rs`, `src/expert_cache.rs`).

- **Drop-in coding-agent server (`OpenAI` + `Anthropic` + `Ollama`)**
  Point Claude Code, `pi`, OpenCode, or any Ollama/OpenAI client at one local port — with instant prefix reuse across multi-turn edits, exact token counting, instant cancellation when you press Ctrl-C, and guardrails that stop models from getting stuck in `<think>` loops.
  - *Under the hood (APIs):* `/v1/chat/completions`, `/v1/completions` (FIM `suffix`), `/v1/responses` (JSON + SSE), `/v1/messages`, lock-free `/v1/messages/count_tokens`, `/v1/sessions/fork` (instant APFS `clonefile()` CoW fork), `/api/{chat,generate,tags,version}`, and `/v1/metrics`.
  - *Under the hood (Guardrails & Parity):* OpenAI `logprobs`/`top_logprobs`, `/v1/responses` `text.format` (`json_schema`/`json_object`) + call-less tool `name` preservation, HTTP 400 negative-temperature guard, undeclared tool-call plain-text fallback, 32-wide NEON block-pruned CPU sampling + 24-bit `(0, 1)` RNG & greedy `0*inf=NaN` draft-tree guard, RFC 3629 UTF-8 stream buffering, JSON-Schema grammar + tool-call interop, and client-disconnect cancellation.
  - *Under the hood (Loops, Sessions & Tuning):* `--think-leash` (`CrossToolLoopDetector` + 129–512-tok `VerbatimLoopDetector`), `--thinking-answer-room <N>`, `--stuck-detector`, mid-speculative-block prefix preservation, pressure idle-tail trim (`PEWTER_REFILL_PAUSE_SECS=5`), SSE prefill progress comments, crash-safe `--session-dir` (`PUPGH001`), `flock`-safe per-shape `ShapeTuningStore` (`1.5%` ABBA gate), and `16 KiB` `plan_memory()`.

<details>
<summary><strong>Model-by-model technical architecture summary (for LLM & Metal engineers)</strong></summary>

- **Pack-of-Pups (`src/model.rs`, `shaders/pups.metal`, `shaders/pup_moe.metal`, `shaders/gdn_qsa.metal`, `shaders/q8_gemv.metal`):** Zero-copy `.pupbin` v2 container (`0.25 s` load), 9-bit LUT SoA ternary experts (`2.3125 bpw`, `9.31 GB`), activation-side WHT-512, 4-stream HyperConnections (`hc_inject_and_prologue_8192`), 30L Gated DeltaNet (`gdn_fused_step_1`, `gdn_step_multi_fused`, lazy GDN state commit for DFlash-2, opt-in Chunk-16 WY `PUPS_GDN_WY16=1` with 256-thread 4-step exact Neumann inverse), 10L QSA (`qsa_tq4_attn_decode_gqa8`, `qsa_indexer_score_t4`, `qsa_indexer_score_topk_sampled_floor`), SWAR `0x64006400u` `q8_gemm_prefill` (`3.509 TFLOPS`), short-`K` `190 GB/s` matvecs, quarter-SG `M=2..3` QMV, and in-CB GPU grammar bitmask + argmax.
- **Muse Glimmer 1.5-30B (`src/glimmer.rs`, `src/gguf.rs`, `shaders/glimmer.metal`, `shaders/iq_gemv.metal`, `shaders/q4k_gemv.metal`, `shaders/nvfp_dual.metal`, `shaders/s3_gemv.metal`):** Pure-Rust GGUF v3 zero-copy loader supporting `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`; 52L hybrid local-SWA / global-NoPE; subnormal FP16 `Q4_K` nibble unpack (`0x000F000Fu`/`0x00F000F0u`); `BM=64, BN=32` prefill MMA; zero-barrier `T=2..4` & `B<=8` 1-SG MMA; fused `glimmer_post_norm_add_prenorm` + inline BF16 DFlash-2 tap write; `glimmer_dflash_conv_res_rmsnorm` fused epilogue; double-buffered NVMe layer streaming (`--layer-cache-mib 8192`, 29/52 layers pinned).
- **Inkling-2-Mini 26.4B (`src/inkling.rs`, `shaders/inkling.metal`):** Native `inkling2_loop` GGUF backend (`Q2_0` type 42, `IQ1_S`, `IQ4_NL`, `Q8_0`, `IQ*`, `Q4_K`–`Q6_K`), embedded GGUF `o200k` BPE tokenizer + chat template + `<think>`/`<tool>` decoder, 24 physical / 48 logical looped layers (`6` prelude + `3 × 12` core passes + `6` tail), `attn_res`, rank-64 loop control gates, 4-stream short-conv (`l_cache=4`), NoPE `24Q/8KV` relative-bias GQA with sink & gate, 128-expert top-8 SiTU MoE (`beta=4.0, lb=25.0`), SSD-streamed BF16 `token_embd`, dual `64×32` / `32×32` grouped MoE MMA, BF16 prefill activations, shared-KV Split-K attention, and 3× middle-loop ANE weight reuse.
- **Mistral 5 NemoChonk 95B-A7B (`src/nemochonk.rs`, `shaders/nemochonk.metal`):** Native `mistral5` GGUF backend (`GSQ-RCO` `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`, `34.47 GiB`), 40L (`4` dense + `36` Latent Shortcut-MoE `512E/top-10`, `L=768`, `I=4096`, Clamped Squared-ReLU `c=16.0`, `routed_scale=3.16`), Wide Residual (`S=3` FP32 streams), 32L Gated DeltaProduct (`H=24, Dk=128, Dv=64, J=3, K=4` native `(j,h,d)` indexing + O(1) rollback), 8L Sparse NoPE MQA-16 + OCP FP8 E4M3FN Lightning Indexer + exact 4-pass radix Top-2048, Tekken v15 tokenizer (`0..999` control-token isolation) + V15 `[THINK]`/tool parser, gap-split dense mapping (`2.46 GiB`), exact-stride SLRU + warm-start + ping-pong prefill + coalesced `F_NOCACHE` `pread`, and zero-RAM `ContextCopyWindow`.
- **Neutrino-2 26.4B (`src/neutrino.rs`):** Zero-Python Rust `dlopen` FFI bridge into `libfermion_n2.dylib` + Metal 4 `fermion_n2.metallib`, native chat template with per-request `reasoning_effort`, `<think>`/`<tool_call>` translator, slot 0/1 prefix KV snapshots isolated from side-requests, Fermion-KV (`k4v2`/`k3v2`) dual seal-boundary guard, live M1 Pro `verify_tree` calibration, and strict suffix lookup.

</details>

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `pewter` *(no args)* | Interactive Ratatui **TUI Model, Mode & Action Picker** |
| `pewter gui` | Launch the native macOS **GPUI Desktop App** (`pewter-gui`) |
| `pewter download <TARGET>` | Download a preset (`glimmer-fast`, `inkling-fast`, `nemochonk-fast`, `pups-low-ram`, `neutrino-fast`, etc.) or `org/repo` into shared `~/.cache/huggingface/hub/` |
| `pewter presets` | List all 9 named presets, local install status, and live Apple Silicon speed estimates (`--json` supported) |
| `pewter audit` | Built-in Metal 4.0 / 3.1 shader compilation, GPU numerical parity, and macOS QoS/VM/telemetry self-test (`--json` supported) |
| `pewter pack` / `pewter info` | Repack HuggingFace `LoyalAI/Pack-of-Pups` (+ optional `DFlash2`) to `.pupbin` v2 and inspect load latency |
| `pewter generate [MODEL]` | Single-shot streaming generation (Pack-of-Pups, `glimmer`, `inkling`, `nemochonk`, `neutrino`) |
| `pewter chat [MODEL]` | Interactive multi-turn terminal chat with exact prefix reuse |
| `pewter serve [MODEL]` | OpenAI + Anthropic + Ollama HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/sessions/fork`, `/api/*`, `/v1/metrics`) |
| `pewter launch <claude\|pi\|opencode> [MODEL]` | Start an ephemeral `pewter` server and launch a coding agent (`--args` dry-run supported) |
| `pewter monitor [URL]` | Attach the realtime Ratatui dashboard to a running `pewter serve` instance |
| `pewter tune` | Auto-tune prefill chunking, ANE probe baseline, and DFlash2 profile for your chip (`~/.cache/pewter/tune_<chip>.json`) |
| `pewter bench [MODEL]` | Benchmark prompt processing (`--pp-len`), 3-domain decode (`--tg-len`), and RAM |
| `pewter bench-hkv` | Benchmark HorizonKV (`HKV`): bounded `O(1)` GPU KV scaling (`4K`–`1M`), Moment Residuals, `WHT-4`/`WHT-3`, and `--encrypt-cache` |
| `pewter profile [MODEL]` / `pewter parity` | Cold-DRAM component profiler and reference logit parity checker |

<details>
<summary><strong>Key CLI flags & environment toggles</strong></summary>

- **ANE Prefill:** Hybrid concurrent `GPU || ANE` prefill is **enabled by default** across Muse Glimmer, Pack-of-Pups, and Inkling-2-Mini (`+0.00 GB` decode RAM); set `PEWTER_ANE_PREFILL=0` to force GPU-only prefill (opt-in on NemoChonk via `NEMOCHONK_ANE_PREFILL=1`).
- **NemoChonk 95B Streaming & MTP:** `--expert-cache-mib <N>` overrides auto-sized SLRU (`--nemochonk-low-ram` sets `5120 MiB`); default-ON `NEMOCHONK_EARLY_PIN=1` (`8/28` zero-copy pinned), `NEMOCHONK_LAYER_SKEW=1`, `NEMOCHONK_STRIPED_SSD=1`, `NEMOCHONK_WIDE_PREFILL=1`, `NEMOCHONK_FUSE_WIDE_RES=1`, `NEMOCHONK_SPARSE_W2=1`, `NEMOCHONK_TRIM8_MOE=1`, `NEMOCHONK_FAST_DSA=1`, `NEMOCHONK_DENSE_MMA_PREFILL=1`, `NEMOCHONK_PREFILL_ROUTER_OVERLAP=1`, `NEMOCHONK_COMPACT_WAVE_TILES=1`, `NEMOCHONK_GROUPED_FAST_STAGE=1`, `NEMOCHONK_FUSED_GDP=1`, `NEMOCHONK_BRANCHLESS_SIGNS=1`, `NEMOCHONK_NONTEMPORAL_MISS=1`, `PEWTER_PROMPT_INDEX=1`; opt-in `NEMOCHONK_MTP=1` (342 MB QuarkStar MTP + `NEMOCHONK_MTP_DEPTH=1..3` + `NEMOCHONK_EVICT_V2=1` + `NEMOCHONK_MTP_1BIT_SCREEN=1`), `NEMOCHONK_IQ_REGTILE=1`, `NEMOCHONK_GDP_WY8=1`, `NEMOCHONK_ABSORB_BYPASS=1`, `NEMOCHONK_CAUCHY_LM_HEAD=1`, `NEMOCHONK_COACT_PREFETCH=1`, `NEMOCHONK_MOE_COST_CAP=1`, `NEMOCHONK_TG_LUT=1`, `NEMOCHONK_ANE_PREFILL=1`, `PEWTER_KNOWN_DRAWS=1`, `NEMOCHONK_PROFILE_STAGES=1|2`.
- **Speculative Decoding:** `--dflash`, `--dspine2 [PATH]` (opt-in zero-draft-KV `DSpine2` drafter for Pack-of-Pups, `PUPS_DSPINE2=1`), `--dflash-p-min <P>`, `--no-adaptive-draft`, `--context-copy-only` (zero-RAM `7→15` suffix speculation; `-1.74 GB` on Glimmer `Ora-2.5bpw`), `GLIMMER_DFLASH_TREE=0|1`, `GLIMMER_IMMUNE_GATE=1` (opt-in L39 archive-vs-frontier LSE DFlash bypass), `GLIMMER_SKIP_DRAFT_LAYER=1` (lossless 4-layer DFlash-2, `-320 MB` Metal RAM), `GLIMMER_DRAFT_LMQ_BITS=2` (opt-in 2-bit Gaussian Lloyd-Max full-vocab draft `lm_head`), `INKLING_DFLASH2=1` (opt-in lossless 5-layer `IQ4_NL` DFlash-2 drafter, `61%` accept), `PUPS_DRAFT_PREFIX_ROWS=98304` (default ON; `=0` disables), `PEWTER_STOCHASTIC_BULK_COPY=1`, `PEWTER_THINK_GEAR=1` (opt-in 4-gear `</think>` burst), `PEWTER_GLOBAL_SAM=1` (64K cross-request Global SAM), `INKLING_SHORT_SPEC=1` (opt-in 4K shortlist self-speculation).
- **Memory & Streaming:** `--engram <ssd|mmap|metal|auto>`, `--embed <ssd|metal|auto>`, `--expert-cache-mib <768..4096>` (Pack-of-Pups SLRU), `--layer-cache-mib 8192` (Muse Glimmer NVMe streaming), `--max-seq <N>` (supports `32k`/`128k` suffixes), `--kv-gpu-tokens <N>` (HorizonKV `O(1)` GPU KV window, 4-worker parallel cold-KV `pread` via `PEWTER_HKV_PARALLEL_PREAD=1`), `--block-sparse` (`GLIMMER_BSA_MODE=cumulant|cauchy|centroid`), `GLIMMER_KV_QUANT=tq4` (`2×` smaller 4-bit KV), `INKLING_KV_QUANT=q4_hybrid` (`1.21 GiB` 128K Inkling hybrid `Q4_0`+`Q8` KV), `PEWTER_ALIGNED_NOCACHE=1` (opt-in 16 KiB host-staged expert reads for tight RAM), `PEWTER_NONTEMPORAL_LOADS=1` (default ON for Pack-of-Pups; `=0` disables), `GLIMMER_FD_GEMV=1` (opt-in Field-Denormal `T=1` GEMV), `GLIMMER_S3_PACK=1` (`3.25 bpw` SoA cache), `PEWTER_REASONING_REPLAY_TURNS=<N>`.
- **Security, Sessions & Endurance:** `--session-dir <PATH>` (crash-safe `PUPGH001` cold-restart NVMe resume), `--encrypt-cache` / `PEWTER_ENCRYPT_CACHE=1` (per-session AES-256-GCM AEAD + crypto-shredding), `PEWTER_SSD_WRITE_BUDGET_GIB` (default `50 GiB/24h`), `PEWTER_PARK_MIN_PREFILL_MS` (default `500 ms`), `PEWTER_GPU_TIMEOUT_SECS` (default `60 s` Metal 4 timeout → Metal 3 fallback).
- **Agent Guardrails & UI:** `--tui` (alias `--dashboard`), `--stuck-detector <enforce|observe|off>`, `--think-leash`, `--thinking-answer-room <N>`, `--result-cache`, `--prefix-cache-slots <N>`.

</details>

---

## Agent Skills & Community Benchmarks

`pewter` bundles three portable Agent Skills under [`.agents/skills/`](.agents/skills/) (auto-discovered by **Antigravity**, **Codex**, **Pi**, and other `SKILL.md`-compatible coding agents):

| Skill | Path | What It Does |
| :--- | :--- | :--- |
| **`pewter-upstream-radar`** | [`.agents/skills/pewter-upstream-radar/SKILL.md`](.agents/skills/pewter-upstream-radar/SKILL.md) | Scans every upstream GitHub project referenced in this README since the last run, filters out ideas already in `pewter`, and outputs a ranked optimization backlog *(great on a weekly `/schedule`)* |
| **`pewter-profile-mac`** | [`.agents/skills/pewter-profile-mac/SKILL.md`](.agents/skills/pewter-profile-mac/SKILL.md) | Profiles your exact Apple Silicon Mac (chip, GPU cores, unified RAM, macOS, installed models), runs RAM-safe benchmarks, recommends presets, and formats a zero-PII benchmark row |
| **`pewter-optimize-for-chip`** | [`.agents/skills/pewter-optimize-for-chip/SKILL.md`](.agents/skills/pewter-optimize-for-chip/SKILL.md) | Profiles chip-specific bottlenecks (M1–M5 / Base–Ultra), validates runtime-gated non-regressing optimizations with A/B + bit-exact parity checks, and prepares a clean upstream PR |

- **Optimization Catalog & Combination Matrix:** Every discovered, shipped, opt-in, and rejected optimization — plus measured multi-feature synergies and conflicts — is tracked in **[`docs/TECHNIQUES.md`](docs/TECHNIQUES.md)** (generated from [`benchmarks/techniques.json`](benchmarks/techniques.json)), alongside paired A/B logs in **[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)**.
- **Community Benchmarks Registry:** Compare and submit verified Apple Silicon numbers across M1–M5 Macs in **[`docs/COMMUNITY_BENCHMARKS.md`](docs/COMMUNITY_BENCHMARKS.md)** (or via the [Benchmark Report issue template](.github/ISSUE_TEMPLATE/benchmark_report.md)).

---

## Acknowledgments & Attribution

> **Mandatory Model Attribution (Fermion Community License v1.1):**  
> **Powered by Neutrino, Fermion Research.** Neutrino-2 weights and runtime libraries are licensed by [Fermion Research](https://fermionresearch.com/research/neutrino-2/) under the Fermion Community License v1.1 (built on Thinking Machines Lab's Apache-2.0 `Inkling-2-Mini`).

`pewter` was written clean-room in Rust and Apple Metal (targeting **Metal 4.0** with automatic **Metal 3.1** fallback), standing on the shoulders of the open-source local-AI and Apple Silicon engineering community:

### Supported Models & Weights

| Project | Author / Org | License | Role |
| :--- | :--- | :--- | :--- |
| **[Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups)** | LoyalAI | Apache-2.0 | 40-layer Qwen4-35B-A3B ternary MoE + 4-stream HyperConnections + PLE/Engram + GDN/QSA |
| **[Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** | RadixArk | Apache-2.0 | DFlash-2 block-diffusion speculative drafter (`L=8`) for Pack-of-Pups |
| **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)**, **[Ora-GGUF](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)** & **[Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)** | Meta, Ora Computing & Unsloth | Apache-2.0 | 52-layer dense 30B model (`Ora-2.5bpw` `IQ1_M`–`Q5_K` & `UD-Q4_K_XL`) + DFlash-2 (`L=16`) speculative drafter |
| **[Inkling-2-Mini (GSQ-RCO-GGUF)](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | Thinking Machines Lab & ISTA-DASLab | Apache-2.0 | Open 26.4B looped MoE (`24` phys / `48` logical slots, 128E top-8 SiTU, `GSQ-RCO-IQ2_S` `8.98 GB` GGUF) |
| **[NemoChonk-Nano-95B-A7B (GSQ-RCO-GGUF)](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)** & **[QuarkStar MTP](https://huggingface.co/Ninnix96/NemoChonk-Nano-95B-A7B-Preview-MTP-GGUF)** | Mistral AI (`2026 - Mistral`), ISTA-DASLab & QuarkStar | Mistral 5 Ecosystem Open-Weight License | 95B-A7B Latent Shortcut-MoE (`512E/top-10`, Wide Residual `S=3`, 32L GDP + 8L Sparse NoPE MQA-16 + FP8 Indexer, `GSQ-RCO-IQ3_XXS` `34.47 GiB`) + optional `342 MB` pruned `blk.40` MTP draft head |
| **[Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)** & **[Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft)** | Fermion Research | Fermion Community License v1.1 | 26.4B compressed looped reasoning model (`4.84 GB`), Fermion-KV, and EAGLE-3 draft head (*Powered by Neutrino, Fermion Research*) |

### Open-Source Engines, Libraries & Engineering Inspiration

| Project | License | Techniques / Inspiration Adopted (Clean-Room in Rust / Metal) |
| :--- | :--- | :--- |
| **[jundot/omlx](https://github.com/jundot/omlx)** | Apache-2.0 | Split-Pass Resident/Miss MoE overlap, lossless sampled Glimmer draft-tree verification, short follow-up Split-KV QSA routing, one-pass sampled-floor Top-512 QSA selector (`>= 64K`), `<think>` + JSON grammar + tools interop, and integer tool-arg preservation |
| **[ouroborosofficial/Nest-LLM](https://github.com/ouroborosofficial/Nest-LLM)** *(formerly `basalt` / `muse-glimmer-30b-16gb-recipe`)* | MIT | Load-time 100%-target-lossless `NVFP-Dual` (`NVFP3-DUAL` / `NVFP2.5-DUAL`) DFlash-2 drafter compression (`-486 MB` Metal RAM, fused `nvfp25_dual_swiglu_pair_bf16`), Q8 KV validation, and 1-bit `DraftLmQ` screen research |
| **[hamb1y/nimblechonk](https://github.com/hamb1y/nimblechonk)** | Open Source | Mistral 5 NemoChonk long-memory GDP degree-5 Taylor `exp(g)` stability (`|g| < 1/32`) and hot-subset MTP / cross-layer router predictor research |
| **[paperniuk/splash](https://github.com/paperniuk/splash)** | Apache-2.0 | Apple7/8 zero-bias subnormal FP16 `Q4_K` nibble unpack (`0x000F000Fu`/`0x00F000F0u`) and continuous `MTLResidencySet::requestResidency()` anti-eviction heartbeat |
| **[enigma-labz](https://github.com/jarojarojaro-jaro/enigma-labz/tree/main/muse-glimmer-1.5-30b)** & **[Citri](https://github.com/kazuho/citri-museglimmer15-rx7900xtx)** | MIT | Likeliest-first greedy-reach DFlash-2 draft-tree ordering, lazy depth-7+8 scoring, client-disconnect cancellation, and time-thresholded short-chat parking skip |
| **[LocalMaxxer/LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer)** | MIT | `HUSH` demand-priority NVMe yielding, `50 µs` hybrid `SpinPool` router lookahead, `--think-leash` spiral detector, `640 B` cold-start hot-expert prior, and analytical chip-bandwidth / Zipfian SLRU estimator |
| **[haseebeqx/mist](https://github.com/haseebeqx/mist)** | MIT | `malloc_zone_pressure_relief` arena trimming, live GCD memory-pressure watcher, P-core `SpinPool` sizing, OpenAI `/v1/completions` FIM `suffix`, Anthropic `/v1/messages/count_tokens`, and rolling 24h SSD TBW / `statvfs` endurance guards |
| **[llama.cpp / ggml-metal](https://github.com/ggml-org/llama.cpp)** | MIT | GGUF v3 format, `Q2_0`/`Q4_K`/`Q6_0`/`Q8_0`/`IQ*` block math, `simdgroup_matrix` MMA tiling, Inkling-2-Mini BF16 prefill activations, Glimmer `response_format` template schema injection, and sparse Top-K sampling |
| **[Apple MLX / mlx-lm](https://github.com/ml-explore/mlx)** | MIT | Apple Silicon Metal shader conventions, `BM=64, BN=32` quantized prefill MMA tiling (`PR #5249`), balanced `BK=16` Split-K distribution, and zero-copy unified memory patterns |
| **[KarpelesLab/oxinfer](https://github.com/KarpelesLab/oxinfer)** | MIT | Pure-Rust Muse Glimmer 1.5-30B & DFlash-2 math reference, fused `post_norm_add_prenorm`, 3-stage MoE overlap, and DFlash-2 no-win probe suppression |
| **[justrach/nanoattention](https://github.com/justrach/nanoattention)** | MIT | Spine-First DFlash-2 draft-tree verification, fused DFlash-2 draft epilogue (`conv + residual + rmsnorm`, `-10` dispatches/round), opt-in lossless 4-layer DFlash-2 (`GLIMMER_SKIP_DRAFT_LAYER=1`, `-320 MB`), single-barrier Top-16 shortlist, and long-context DFlash prefill elision |
| **[cglab-public/warpgrid](https://github.com/cglab-public/warpgrid)** | Apache-2.0 | GQA + multi-query shared-KV Split-K attention, startup GPU scratch pre-wiring, tight-cache stale-victim SLRU aging, OpenAI sampling penalties / `logit_bias`, RFC 3629 UTF-8 stream buffering, and proxy-safe SSE headers |
| **[Kryzern/ember-engine](https://github.com/Kryzern/ember-engine)** | Open Source | Lazy GDN state commit for DFlash-2 (`-62.9 MB` replay/round), SSD-mapped selector codebooks, client-disconnect cancellation, and 1024-token prefill chunking |
| **[KyaniteLabs/SandRunes](https://github.com/KyaniteLabs/SandRunes)** | MIT | Chunk-16 WY `simdgroup_float8x8` GDN prefill, per-token `p_min` truncation, short-`K` zero-barrier `Q8`/`Q6`/`Q4` matvecs, crash-atomic `MTLBinaryArchive`, `EpochDedupIndexer`, and opt-in `SV-10` result cache |
| **[kvmem/kvmem](https://github.com/kvmem/kvmem)** | Apache-2.0 | Ephemeral prefill scratch reclamation (`-83.2 MB`) and `128`-token DFlash-2 draft ubatch cap |
| **[RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata)** *(AnviLLM)* | Open Source | Dual-decay (`0.95`/`0.999` EMA) MoE scoring, `40 KB` persistent warm-start profiles, split sync/async pre-warming, and single-pass register-resident RMSNorm (`H=2048`/`2304`) |
| **[recursive-oss/rec](https://github.com/recursive-oss/rec)** *(Flint)* | MIT | One-command coding-agent launcher ergonomics (`pewter launch pi\|opencode --args`) |
| **[rayanht/alloy](https://github.com/rayanht/alloy)** | Open Source | Ollama-compatible `/api/{chat,generate,tags,version}` endpoints and `pewter launch claude` ergonomics |
| **[Niko1221/Strata](https://github.com/Niko1221/Strata)** | MIT | 3-tier memory architecture, per-layer W-TinyLFU MoE caching, router-guided lookahead, 32 GiB macOS IOGPU working-set reserve, and NVMe `.pupcp` parking |
| **[incoai/splash](https://github.com/incoai/splash)** | Apache-2.0 | `GeneratedTurnsCache`, 1 GiB Darwin `pread` cap, `pewter tune`, JSON-Schema constrained decoding, O(1) `tool_call_id` map + dotted tool-name normalization, medium-prompt frequency-ordered expert prefetch, and busy-Mac ANE calibration re-validation guard |
| **[youssofal/MTPLX](https://github.com/youssofal/MTPLX)** | Apache-2.0 | macOS Mach QoS elevation, Claude Code side-request isolation, hybrid Session Bank checkpointing, dual OpenAI + Anthropic `/v1/messages`, and exact Leviathan-Chen rejection sampling |
| **[fermionresearch/collider](https://github.com/fermionresearch/collider)** | Apache-2.0 | Server-side stuck-loop detection, truncated tool-call `finish_reason == "length"` guard, per-request `reasoning_effort`, HTTP `400 context_length_exceeded`, and `--max-seq 32k\|128k` suffixes |
| **[ashhart/TensorFold](https://github.com/ashhart/TensorFold)** & **[mrv777/TensorFold](https://github.com/mrv777/TensorFold)** | Apache-2.0 | Super-fused GDN decode, 1-pass GQA decode/verify, final-untapped-layer prefill skip, partitioned Metal 4 `MTLResidencySet` pool, reverse causal Q-block launch, concurrent `shared_expert` beside MoE router + Apple9+ 32-row MoE decode, in-CB GPU grammar mask + argmax, OpenAI `/v1/responses`, and Critical `503 Retry-After: 5` pressure guard |
| **[Neroued/ninfer](https://github.com/Neroued/ninfer)** | Apache-2.0 | Dynamic decode-time bypass slot absorption (`PEWTER_ABSORB_BYPASS=1`), zero-probe `p_top1` speculative wakeup, and MoE saturation cost model |
| **[a2o-labs/zipsr-mlx](https://github.com/a2o-labs/zipsr-mlx)** | Apache-2.0 | Surgical `[[max_total_threads_per_threadgroup]]` occupancy tuning, typed `threadgroup union` scratch aliasing, Apple9+ direct-L1 DFlash-2 MMA, and `16 KiB` page-aligned `plan_memory()` estimator |
| **[maderix/ANE](https://github.com/maderix/ANE)** & **[Anemll/anemll-forge](https://github.com/Anemll/anemll-forge)** | MIT | Pure-Rust `AppleNeuralEngine.framework` `_ANEInMemoryModel` FFI + textual MIL v1.3 + zero-copy `Metal ↔ IOSurface` hybrid `GPU \|\| ANE` prefill (`PEWTER_ANE_PREFILL=1`), plus 256-thread closed-form 4-step Neumann WY inverse and branchless GDN softplus |
| **[b-ostrov/PreCog-kv](https://github.com/b-ostrov/PreCog-kv)** | Apache-2.0 | Opt-in 4 KiB lock-free atomic `AneSeqlockPage` + double-buffered `IOSurface` ping-pong (`PEWTER_ANE_SEQLOCK=1`) and pure-Rust 100%-ANE exact C=16 Euler-Product Gated DeltaNet MIL v1.3 prototype (`PUPS_ANE_GDN=1`, `P² = P@(I+P)-P`) |
| **[Kith-Precision-Services/annul](https://github.com/Kith-Precision-Services/annul)** | Apache-2.0 | Direct-L1 4-token QSA decode, `BK=32` MMA 1-pass Glimmer GQA, opt-in `GLIMMER_KV_QUANT=tq4`, Apple10 M5 probe, Apple9+ 1-SG zero-barrier Q8 AMX + small-N router BF16 GEMV, opt-in 4-gear `</think>` burst (`PEWTER_THINK_GEAR=1`), `--thinking-answer-room <N>`, and SSE prefill progress comments |
| **[1picassoai/orochi](https://github.com/1picassoai/orochi)** | Apache-2.0 | Unified 16-node DFlash-2 + Unary Rescue + SAM verification tree, dynamic growing global KV (`-70.9%` upfront @ 32K), 8-layer prefill CB slicing, opt-in `S3_G128` + `hi_plane` cascade, and opt-in INT8 `CandidateSelector` hot-row cache (`GLIMMER_SELECTOR_INT8=1`) |
| **[AtomicBot-ai/atomic-engine](https://github.com/AtomicBot-ai/atomic-engine)** | MIT | Grouped 8-Q-head MMA QSA decode (`2.13×–5.24×`), shared 4-query QSA index scorer, Direct-L1 4-Q-head SWA ring attention + PR #34 runtime parity/GPU-timing probe, `vocab.bin` (70.7K pruned draft `lm_head`, `+5.23%`), `selector.bin` (`MUSETR01` 1,634-param tree MLP), zero-alloc Engram rollback, and pressure-gated Session Bank safeguards |
| **[DeeStiz/quench](https://github.com/DeeStiz/quench)** | Apache-2.0 | 32-bit inner-loop weight/KV indexing & lazy running-max softmax (`+4.1%` Glimmer baseline), mixed `K8V4` KV cache (`-23.5%` vs `Q8`), opt-in `--bulk-copy` 64–128-row prefill verification (`+36.1%` verbatim copy), two-point shallow+deep prefix checkpointing, in-flight DFlash-2 anchor-token PLE/Engram prefetch, Apple10/M5 `--prefill int8` architecture, and paired alternating A/B benchmarking (`scripts/bench-ab.py` + `docs/EXPERIMENTS.md`) |
| **[FuseSpec](https://arxiv.org/html/2612.37709v1)** *(NVIDIA + Cornell Tech)* | CC BY 4.0 | Training-free online latency-calibrated Dynamic Programming verify-width selector (`GLIMMER_DP_BUDGET=1`, 100% bit-exact) |
| **[andginja/spark.cu](https://github.com/andginja/spark.cu)** | MIT | Two-Phase `S=16` 0-ULP Cauchy-Schwarz pruned Q8 `lm_head` (`245 GB/s` effective on 200 GB/s M1 Pro), opt-in 64K Global SAM (`PEWTER_GLOBAL_SAM=1`), `--think-leash` unfed trigger-token sync fix, and disconnect cancellation |
| **[VibeCodyH/glimmer15-16gb-mac](https://github.com/VibeCodyH/glimmer15-16gb-mac)** | MIT | Zero-RAM `ContextCopyOnly` widening `7→15` suffix speculation (`--context-copy-only`, `8.46 GB` Metal RAM on `Ora-2.5bpw`, `13.9 tok/s` on code edits) |
| **[koshibatRL/dram-per-token](https://github.com/koshibatRL/dram-per-token)** | MIT | Awake-CPU Metal wait (`PEWTER_WAIT_AWAKE`, `+5.8%` bit-exact), opt-in 4K-shortlist self-speculative `lm_head` amortization (`INKLING_SHORT_SPEC=1`), and DRAM-per-token roofline analysis |
| **[magnitudedev/magnitude](https://github.com/magnitudedev/magnitude)** | Apache-2.0 | Elastic Idle KV Trim (`MADV_FREE_REUSABLE` reclamation of unused KV tail pages between idle sessions) |
| **[NakliTechie/mlx-nvme](https://github.com/NakliTechie/mlx-nvme)** | Apache-2.0 | Quest Level-2 Super-Box Metal kernel (`40.6×` @ 256K), crash-safe `--session-dir` (`PUPGH001`), Unified Priority NVMe Scheduler, Online `L→L+1` Expert Co-Activation Table, coalesced `pwrite` + dedicated `O_RDONLY` FD + thermal QD backoff, and APFS `clonefile()` O(1) session forking |
| **[ashhart/HKV](https://github.com/ashhart/HKV)** *(HorizonKV v0.7–0.8)* | MIT | Bounded `O(1)` active GPU KV (`--kv-gpu-tokens`), Zero-Drop Moment Residuals, `WHT-4`/`WHT-3` cold codecs, disk-backed `.mbox` spilling, thread-local 4 KiB direct-I/O pool, and per-session AES-256-GCM AEAD encryption (`--encrypt-cache`) |
| **[zach0028/oxil](https://github.com/zach0028/oxil)** | Apache-2.0 | Apple7 FP16 MMA `1024×` FTZ prescale, bitwise `-ffast-math`-safe QSA guard, quarter-SG `M=2..3` QMV, `O(1)` SAM drafter, `ggml_fast16` / `XT_h16` `IQ*` kernels (`+35.9%` `Ora-2.5bpw`), dedicated Q8 `M=1..16` kernels, Metal 4 timeout/quarantine → Metal 3 fallback, and opt-in 2-zone `HOT+STAGE` / `PACER` eviction hints |
| **[macmon](https://github.com/vladkens/macmon)**, **[llm-visuals](https://github.com/DingoOz/llm-visuals)**, **[llamamon](https://llamamon.com)** | MIT / MIT / Apache-2.0 | Zero-`sudo` Apple Silicon GPU/CPU/ANE power telemetry (`IOKit` + `libIOReport.dylib`), live `proc_pid_rusage` NVMe MB/s, single-key `IOAccelerator` reads, and Ratatui dashboard layout |
| **[pratikgx/local-ai-field-notes](https://github.com/pratikgx/local-ai-field-notes)** | Community Notes | Apple Silicon GPU vs. ANE analysis and `F_NOCACHE` NVMe streaming hygiene |
| **[oy-ai/konyok](https://github.com/oy-ai/konyok)** | MIT / Apache-2.0 | Exact Sun et al. joint block speculative verification (`PEWTER_BLOCK_ACCEPT=1`) and opt-in prefill-driven prompt-routing expert seeding (`PUPS_PREFILL_SEED_SLOTS=1`) |
| **[beamivalice/sushi](https://github.com/beamivalice/sushi)** | Apache-2.0 | 16-TG split exact MSD radix-select QSA top-K (`PUPS_QSA_SPLIT_RADIX=1`), winsorized `epoch_moved` live round cost table + `>= 32K` adaptive serial cutoff, and opt-in per-layer router-gap auto cache bias (`PUPS_EXPERT_CACHE_BIAS`) |
| **[AmaLS367/AmaFloat](https://github.com/AmaLS367/AmaFloat)** | Apache-2.0 | FIFO `VecDeque` DMA completion polling (`expert_cache.rs`) and lossless checkpoint/KV research (`StateZ` / `KVZ`) |
| **[Zefan-Cai/LastKV](https://github.com/Zefan-Cai/LastKV)** | Apache-2.0 | `16 MiB` persistent prefill scratch pool residency cap (`memory_plan.rs`) and 10L→1L global KV retrofit research |
| **[luokelabs/qwen3.5-4b-ane](https://github.com/luokelabs/qwen3.5-4b-ane)** | Apache-2.0 | Opt-in Zero-Rollback Tree-GDN ancestor-matrix delta fold prototype (`PUPS_TREE_GDN=1`, `shaders/gdn_qsa.metal` + `hc_ple.metal`) |
| **[OraLLMCompress/ora-vllm](https://github.com/OraLLMCompress/ora-vllm)** | Apache-2.0 | Register-only `IQ4_NL`/`IQ4_XS` bit-table + `0x6400`/`0x5800` FP16-magic `IQ*` unpack (`INKLING_ORA_IQ_OPT=1`, `+5.68%` Inkling decode) and `flock`-safe per-shape ABBA `ShapeTuningStore` |
| **[trymirai/uzu](https://github.com/trymirai/uzu)** | MIT | Branchless `0x54005400u` IEEE-754 half high-nibble unpack, opt-in `__builtin_nontemporal_load` cache-control kernels (`PEWTER_NONTEMPORAL_LOADS=1`), `0*inf=NaN` greedy tree RNG fix, 24-bit open-interval `(0,1)` RNG, and Metal 4 `PlacementSparseKvPlan` |
| **[antirez/ds4](https://github.com/antirez/ds4)** | MIT | `CrossToolLoopDetector` + 129–512-tok `VerbatimLoopDetector`, mid-speculative-block prefix preservation, opt-in 98K vocab-prefix draft guard (`PUPS_DRAFT_PREFIX_ROWS`), opt-in `Q4_K` header/nibble register reuse, and opt-in progressive SSD MoE & `T=17..64` short-prefill MoE |
| **[gufo-org/gufo](https://github.com/gufo-org/gufo)** | MIT | Memory-pressure idle-tail KV trim with live-frontier protection (`PEWTER_REFILL_PAUSE_SECS=5`) and slow-Engram `pread` (`>2 ms`) telemetry + non-blocking anchor-prefetch yield |
| **[jacksonjp0311-gif/phase-attn](https://github.com/jacksonjp0311-gif/phase-attn)** | MIT / Apache-2.0 | PhaseGlimmer-30B zero-retraining Pure-NoPE KV compression (`PHMLA200` unified `[K\|V]` MLA), 2nd-order bilinear cumulant multipole sparse attention (`PHASEATTN_MULTIPOLE`), and block-64 Hadamard `PhaseWeight H64+Stein` quantization research |
| **[Tencent/DSpine](https://github.com/Tencent/DSpine)** | Apache-2.0 | `DSpine2` zero-draft-KV parallel speculative drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`) sharing target QSA KV + non-mutating GDN state with Token Spine & Causal Dual Tail |
| **[longbridge/gpui-kit](https://github.com/longbridge/gpui-kit)** & **[labcoder/gpui-ai](https://github.com/labcoder/gpui-ai)** | Apache-2.0 / MIT | Native macOS desktop UI component library (`TextView::markdown`, `MessageScroller`, `Bubble`, `Textarea`, `Collapsible`, `ShimmerText`, `TabBar`, `Progress`, `Switch`) and AI chat UX patterns |
| **[pi-mono](https://github.com/badlogic/pi-mono)** | MIT | End-to-end agentic coding evaluation harness |

### Core Algorithms & Rust Crates

- **Research Foundations:** **QuIP#** & **SpinQuant** (Hadamard-rotated 4-bit quantization); **TurboQuant (TQ4)** (Hadamard-rotated 4-bit KV compression); **Leviathan et al. / Chen et al.** (lossless speculative rejection sampling); **DFlash / DFlash-2** (block-diffusion speculative decoding); **EAGLE-3** (tree speculative decoding); **W-TinyLFU** (frequency-admitted expert caching); **Gated DeltaNet** (linear-time recurrent layers).
- **Rust Ecosystem:** [`objc2-metal`](https://crates.io/crates/objc2-metal), [`gpui`](https://gpui.rs), [`ratatui`](https://crates.io/crates/ratatui), [`crossterm`](https://crates.io/crates/crossterm), [`rayon`](https://crates.io/crates/rayon), [`memmap2`](https://crates.io/crates/memmap2), [`safetensors`](https://crates.io/crates/safetensors), [`tokenizers`](https://crates.io/crates/tokenizers), [`minijinja`](https://crates.io/crates/minijinja), [`axum`](https://crates.io/crates/axum), [`tokio`](https://crates.io/crates/tokio), [`half`](https://crates.io/crates/half), [`bytemuck`](https://crates.io/crates/bytemuck), and [`aes-gcm`](https://crates.io/crates/aes-gcm).

---

## License

MIT License — see [LICENSE](LICENSE). *(Individual model weights and external runtime libraries remain subject to their respective upstream licenses listed above.)*
