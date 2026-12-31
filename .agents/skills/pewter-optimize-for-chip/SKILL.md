---
name: pewter-optimize-for-chip
description: >-
  Profile bottlenecks on a specific Apple Silicon generation (M1/M2/M3/M4/M5,
  Base/Pro/Max/Ultra), prototype and verify chip-specific performance or RAM
  optimizations for pewter with strict non-regression and parity guardrails,
  and prepare a clean upstream PR plus zero-PII community benchmark entry.
---

# Pewter Machine-Specific Optimizer (Upstream-Safe)

Discover, validate, and upstream hardware-specific optimizations for a user's
Apple Silicon Mac (M1/M2/M3/M4/M5, Base/Pro/Max/Ultra) into `dchuk/pewter`
**without regressing any existing Apple Silicon generation or breaking bit-exact
greedy parity**.

## Non-Negotiable Upstream Guardrails

1. **Zero Regression on Other Chips:** Any parameter, tile size, threadgroup
   layout, or kernel variant tuned for a specific chip (e.g. M3/M4 Dynamic
   Caching, Metal 3.2/4 bfloat/tensor features, 30–80 GPU-core Max/Ultra
   occupancy, or higher NVMe queue depth) MUST either:
   - Be strictly Pareto-improving across Apple7 (M1) through Apple9+ (M3/M4/M5), OR
   - Be **runtime-gated** via `MTLDevice` name / GPU family (`supportsFamily`)
     or `~/.cache/pewter/tune_<chip>.json` (`src/tune.rs`).
2. **100% Bit-Exact Greedy Parity:** Never accept an optimization that alters
   greedy token output (`pewter parity`, Glimmer `std == lin == tree`, Neutrino
   greedy parity) or introduces NaN/Inf/ULP regressions in Metal shaders.
3. **Full Test Suite & Zero Warnings:** `cargo test --release` and
   `cargo build --release` must pass with **0 warnings** and **0 failures**.
4. **Zero Scratch Outside Repo / Zero PII:** Never write to `/tmp` or
   `/private/tmp` (use `target/scratch/` and remove before commit). Never commit
   personal paths, usernames, emails, or tokens.

## Procedure

### 1. Capture Uncontended Hardware Baseline

1. Confirm AC power (`pmset -g batt`), low background GPU/CPU load, and record
   chip, GPU cores, Unified RAM, macOS version, and `git rev-parse --short HEAD`.
2. Run component-level profiling + 3-domain benchmark on the target model(s):
   - Pack-of-Pups:
     ```bash
     ./target/release/pewter profile
     ./target/release/pewter bench --pups-fast --pp-len 512 --tg-len 128
     ./target/release/pewter bench --pups-low-ram --pp-len 512 --tg-len 128
     ```
   - Muse Glimmer 1.5-30B:
     ```bash
     ./target/release/pewter profile glimmer
     ./target/release/pewter bench --glimmer-fast --pp-len 512 --tg-len 128
     ```
   - Neutrino-2:
     ```bash
     ./target/release/pewter bench --neutrino-fast --pp-len 512 --tg-len 128
     ```
3. Compute effective DRAM bandwidth (`weights_read_gb / step_sec`) and compute
   utilization relative to this chip's theoretical spec (e.g. M1/M2 Base 100 GB/s,
   M1/M2/M3 Pro 150–200 GB/s, M4 Pro 273 GB/s, Max 400–546 GB/s, Ultra 800 GB/s).

### 2. Identify Chip-Specific Opportunity Hypotheses

Inspect the `pewter profile` breakdown and target the #1 bottleneck for this
Apple Silicon generation:

- **M3 / M4 / M5 (Apple9+ GPU):**
  - Dynamic Caching allows larger threadgroup register footprints and wider
    `simdgroup_matrix` prefill tiles (`BM=64` / `BN=64`) without occupancy cliffs.
  - Native `bfloat` / Metal 3.2+ ALU ops where `MTLGPUFamilyApple9` is supported.
  - Higher GPU core counts (16–40+ cores) may benefit from finer output-channel
    grid splits (`N` tiling) during `T=1` GEMV and `T=2..8` verify steps.
- **High-Bandwidth Max / Ultra Chips (400–800 GB/s):**
  - Speculative draft length (`L` / `dflash_k` / tree width `M`) shifts because
    target verify is faster relative to CPU/drafter overhead — verify with live
    calibration!
  - Larger `prefill_chunk` (`512` vs `1024`) and higher `PUPS_EXPERT_QD` (`4..8`)
    on multi-TB SSDs with higher NAND parallelism.
- **Tight-RAM Base Chips (8–16 GB Unified RAM):**
  - Lower `expert_cache_mib` / `layer_cache_mib` latency via `PUPS_EXPERT_QD`,
    `PUPS_EXPERT_PREFETCH_MAX`, `PUPS_EXPERT_DECAY`, and coalesced `pread` runs.
  - Reducing ephemeral scratch or KV allocation without hurting throughput.

### 3. Prototype & Gate Cleanly

1. Test runtime-tunable knobs first (zero code churn):
   - `PUPS_EXPERT_QD`, `PUPS_EXPERT_PREFETCH_MAX`, `PUPS_EXPERT_DECAY`,
     `PUPS_EXPERT_STALE_ADMIT`, `--prefill-chunk`, `--dflash-k`, `--dflash-p-min`,
     `GLIMMER_DFLASH_TREE=0|1`.
2. If a code or Metal shader change wins, gate chip-specific constants or kernel
   dispatch cleanly on `MetalContext` chip/family detection or `ChipTuneProfile`
   (`src/tune.rs`) so existing chips keep their proven paths unchanged.
3. Add a focused unit test verifying the new dispatch/math path.

### 4. Verify Strictly (A/B + Parity + Hygiene)

1. Run full test & release build:
   ```bash
   cargo test --release && cargo build --release
   ```
2. Verify greedy parity (identical generated tokens between standalone and
   speculative / new kernel path — `scripts/bench-ab.py` checks SHA-256 parity
   automatically on `pewter generate` runs).
3. Run **>= 3 alternating fresh-process A/B pairs** (`A,B` / `B,A`) on AC power
   using `./scripts/bench-ab.py` (pass `--technique-id <id>` for single changes
   or repeatable `--combo-arm "NAME|TECH_IDS|FLAGS"` for multi-technique stacking
   and synergy analysis; raw rows append to `benchmarks/experiments.csv`):
   ```bash
   ./scripts/bench-ab.py \
     --experiment-id <slug> \
     --technique-id <tech-id> \
     --binary-a ./target/release/pewter \
     --args "bench --pups-fast --pp-len 512 --tg-len 128" \
     --candidate-env <FLAG>=1 \
     --rounds 3 --warmup --cooldown 2.0 \
     --csv benchmarks/experiments.csv
   ```
   Only enable changes by default with a reproducible net win (`>= +2%` median
   paired speedup winning a majority of pairs, or meaningful RAM reduction) and
   zero parity/thermal/swap issues.
4. Record **both accepted wins and rejected / opt-in trials** in
   `docs/EXPERIMENTS.md` AND update `benchmarks/techniques.json` (`status`,
   `measured`, `synergies`, `conflicts`, `revisit_when`, and `combinations` for
   multi-flag sweeps), then regenerate `docs/TECHNIQUES.md` via
   `./scripts/render-techniques.py` so dead ends and interaction effects are
   permanently tracked.
5. Run zero-PII check before committing:
   ```bash
   git grep -E '/Users/|@gmail\.com|ghp_[A-Za-z0-9]|sk-[A-Za-z0-9]{16}|hf_[A-Za-z0-9]{16}' -- . ':!target'
   ```

### 5. Prepare Upstream PR & Community Benchmark Row

1. Append the verified zero-PII benchmark row(s) to
   `docs/COMMUNITY_BENCHMARKS.md` and record the experiment verdict in
   `docs/EXPERIMENTS.md` (alongside the raw rows in `benchmarks/experiments.csv`).
2. Update `README.md` (and `src/presets.rs` if preset stats changed) following
   `.agents/rules/docs-freshness.md`: keep the **two-layer plain-English +
   `*Under the hood:*` format** (no jargon walls), keep numbers synced across
   *Supported Models*, *Named Presets*, and *Benchmarks*, and verify with
   `./scripts/check-readme-hygiene.sh`.
3. Draft a concise PR description containing:
   - Hardware spec (chip, GPU cores, unified RAM, macOS, AC power)
   - Root cause / bottleneck shown by `pewter profile`
   - Exact change + how non-regression is guaranteed on other Apple Silicon chips
   - Before vs. After A/B benchmark table & parity confirmation
