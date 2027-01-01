# pewter Performance Experiments & Speedup Candidates

This document is the canonical A/B engineering ledger for **`pewter`**, modeled on [`DeeStiz/quench`](https://github.com/DeeStiz/quench)'s `docs/experiments.md` and `docs/speedup-candidates.md`. Every kernel, quantization, speculative decoding, ANE, and memory-streaming optimization is judged by **paired alternating fresh-process A/B measurements** with strict greedy output parity and zero-PII system telemetry.

> **Companion Optimization Catalog & Combination Matrix:** See [`docs/TECHNIQUES.md`](TECHNIQUES.md) (generated from [`benchmarks/techniques.json`](../benchmarks/techniques.json) via [`scripts/render-techniques.py`](../scripts/render-techniques.py)) for the permanent registry of every discovered, queued, shipped, opt-in, and rejected optimization across all upstream radar sweeps, plus multi-technique synergies, conflicts, and "Revisit When" triggers. Use `./scripts/bench-ab.py --combo-arm` to test combinations (`baseline`, `A`, `B`, `A+B`) in rotating rounds.

> **Why keep a Rejected & Opt-In Ledger?** On Apple Silicon, clever GPU optimizations frequently regress Apple7 (M1) while helping Apple9+ (M3/M4), or add speculative miss-tax that outweighs saved matmul bytes. Recording negative and opt-in results prevents repeating already-disproven experiments.

---

## Acceptance Protocol

All performance changes MUST be validated with [`scripts/bench-ab.py`](../scripts/bench-ab.py) before enabling by default:

1. **Paired Alternating Fresh Processes (`A,B` / `B,A`):**
   - Run at least **`--rounds 3`** pairs (more if variance > 1%) in **fresh processes** (`Round 1: A,B`, `Round 2: B,A`, `Round 3: A,B`, …) with `--cooldown 2.0` (and optional `--warmup`) to cancel thermal drift, OS page-cache warming, and clock ramp bias.
   - Example command:
     ```bash
     ./scripts/bench-ab.py \
       --experiment-id pups-kernel-v2 \
       --binary-a ./target/release/pewter \
       --args "bench --pups-fast --pp-len 512 --tg-len 128" \
       --candidate-env PEWTER_CANDIDATE_FLAG=1 \
       --rounds 3 --warmup --cooldown 2.0 \
       --csv benchmarks/experiments.csv
     ```
2. **100% Bit-Exact Greedy Parity (SHA-256):**
   - For decode/generation checks (`pewter generate --temperature 0.0`), every pair must produce an **exact SHA-256 match (`N/N`)** on generated output text. Any mismatch triggers an automatic `REJECT (PARITY MISMATCH)`.
   - Metal shader changes must also pass `cargo test --release` with zero warnings and zero NaN/Inf/ULP regressions.
3. **Thermal, Memory Pressure & Swap Telemetry (Zero PII):**
   - `scripts/bench-ab.py` records chip/RAM (`sysctl`), thermal state (`pmset -g therm`), memory pressure (`memory_pressure -Q`), and swap delta (`sysctl vm.swapusage`) before and after every run, appending rows to [`benchmarks/experiments.csv`](../benchmarks/experiments.csv).
   - Runs on AC power with `nominal` thermals (`CPU_Speed_Limit = 100`) and `swap_delta_mib <= 1.0 MiB` are required for acceptance. Discard and re-run if thermal throttling or swap-outs occur.
4. **Quantitative Acceptance Bar:**
   - **Accept (Default On):** Reproducible median paired gain `>= +2.0%` on the primary metric (winning a majority of pairs, e.g., `>= 2/3`) with `100%` parity and no RAM/other-chip regression — OR a meaningful RAM reduction with zero speed loss.
   - **Opt-In / Trade-Off:** Real RAM savings with a measurable speed cost, or workload-specific gains (must stay behind a CLI flag or env toggle and be logged below).
   - **Reject:** Neutral (`< +2.0%` / within noise), regressive, or parity-breaking — **still log the result below** so future contributors do not repeat the trial.
5. **Chip-Specific Runtime Gating Rules:**
   - **Apple7 / Apple8 (M1 / M2, `arch_gen < 15`):** Static threadgroup SRAM and register budgets. Never enable kernels by default that spill registers or lose occupancy on M1/M2.
   - **Apple9+ (M3 / M4, `arch_gen >= 15`):** Dynamic Caching unlocks larger register footprints, Direct-L1 SWA ring attention, 1-SG zero-barrier Q8 AMX, and 32-row routed MoE. Gate strictly on `MTLDevice` GPU family / `arch_gen >= 15`.
   - **Apple10+ (M5, `MTLGPUFamilyApple10 = 1010`):** Metal 4.1 / MPP Neural Accelerator paths must be runtime-gated with automatic Metal 4.0 / 3.1 fallback.

---

## Accepted Optimizations Ledger (Verified M1 Pro Baseline, v0.1–v0.5.1)

Reference machine: **Apple M1 Pro** (14-core G13 GPU, 16-core H13 ANE, 32 GiB Unified RAM, 200 GB/s DRAM, macOS 26, Metal 4.0). All numbers match [`README.md`](../README.md).

| Version / Area | Optimization | Target Model(s) | Verified M1 Pro Impact (Baseline → Accepted) | RAM / Parity |
| :--- | :--- | :--- | :--- | :--- |
| **ANE Prefill** | Hybrid `GPU \|\| ANE` prefill (`PEWTER_ANE_PREFILL=1`, default on; `src/ane.rs` + `ane_bridge.metal`) | Muse Glimmer 1.5-30B (`Ora-2.5bpw`) | `pp512`: **`62.07 → 87.37 tok/s`** (`+40.8%` vs GPU, `+52.6%` vs v0.3 `57.26`)<br>`pp2048`: **`56.53 → 80.92+ tok/s`** (`+43.1%`, `-10.9 s`) | `+0.00 GB` decode RAM · `64/64` exact greedy |
| **ANE Prefill** | Hybrid `GPU \|\| ANE` prefill (dense projections) | Pack-of-Pups (`--pups-fast`) | `pp512`: **`385.96 → 417.28–423.91 tok/s`** (`+8.1–9.8%`)<br>`pp2048`: **`386.51 → 417.30 tok/s`** (`+8.0%`) | `+0.00 GB` decode RAM · Bit-exact |
| **ANE + Prefill** | Hybrid `GPU \|\| ANE` (3× middle-loop reuse) + `BM64` + BF16 prefill activations (`src/inkling.rs`) | Inkling-2-Mini 26.4B (`GSQ-RCO-IQ2_S`) | `pp512`: **`139.86 → 163.92 tok/s`** (`+17.2%`; BF16 acts `+15%`)<br>`pp2048`: **`106.04 → 107.13+ tok/s`** | `8.46 GB` Metal (`0.14 GB` dirty Phys) · Exact parity |
| **Prefill MMA** | `BM=64, BN=32` quantized prefill MMA tiling (`iq_gemv.metal`, `q4k_gemv.metal`, `inkling.metal`) | Glimmer, Inkling | **`+8%` to `+15%`** GPU prefill (`57.26 → 62.07 tok/s` Glimmer GPU `pp512`) | `+0.00 GB` · `0-ULP` vs `32×64` |
| **Quant Kernels** | Cooperative `tg_lut` / zero-spill `XT_h16` `IQ*` kernels (`shaders/iq_gemv.metal`) | Muse Glimmer (`Ora-2.5bpw`) | **`+35.9%`** decode (`9.12 tok/s` standalone, `13.02 tok/s` DFlash-2 mean) | `10.20 GB` Metal · Exact parity |
| **LM Head** | Two-Phase `S=16` sorted `0-ULP` Cauchy-Schwarz pruned Q8 `lm_head` (`shaders/q8_gemv.metal`) | Pack-of-Pups (`--pups-fast`) | **`1.335×`** kernel speedup (`245 GB/s` effective on `200 GB/s` bus), **`+4%–8%`** standalone | `0/64` mismatches (`0-ULP` exact) |
| **Fusion & Attn** | Super-fused 1-dispatch GDN (`gdn_fused_step_1`) + grouped 8-Q-head MMA QSA (`qsa_tq4_attn_decode_gqa8`) + single-pass register-resident RMSNorm | Pack-of-Pups (`--pups-fast`) | **`1.58×`** GDN kernel; **`2.13×–5.24×`** QSA decode; **`71.44 tok/s`** 3-domain mean (`72.6` code / `93.0` math / `48.8–51.9` prose) | `12.00 GB` Metal (`0.08 → 0.26 GB` dirty Phys) · Bit-exact |
| **CPU Wait** | Awake-CPU Metal wait (`PEWTER_WAIT_AWAKE`, `src/metal.rs`, auto-off in SSD streaming) | Resident models | **`+5.8%`** decode throughput (eliminates `40–80 µs` thread wake jitter) | `+0.00 GB` · Bit-exact |
| **Speculative** | Unified 16-node DFlash-2 + Unary Rescue + SAM tree + fused DFlash-2 draft epilogue (`-10` dispatches/round) + FuseSpec DP verify budget | Muse Glimmer (`Ora-2.5bpw`, `UD-Q4_K_XL`, NVMe stream) | **`1.4×–2.7×`** decode (`13.02` Ora, `14.24–14.72` Q4_K, `2.54 → 6.87 tok/s` = `2.71×` NVMe stream) | 100% lossless greedy & Leviathan-Chen sampled |
| **Low-RAM Spec** | Zero-RAM `ContextCopyOnly` widening `7→15` (`--glimmer-low-ram`, `--context-copy-only`) | Muse Glimmer (`Ora-2.5bpw`), Inkling-2-Mini | **`-1.74 GB` Metal RAM** (`10.20 → 8.46 GB` Glimmer); `9.1–13.9 tok/s` (up to `1.90×` on code edits; `77.8%` accept on Inkling edits) | `0 B` drafter RAM · Lossless |
| **Drafter Quant** | Load-time `NVFP-Dual` (`NVFP3-DUAL` / `NVFP2.5-DUAL`) DFlash-2 compression (`nvfp_dual.metal`) | Muse Glimmer (`UD-Q4_K_XL`) | **`-486 MB` Metal RAM** (`16.76 → 16.28 GB`) | 100% target-lossless |
| **MoE Streaming** | Split-Pass Resident/Miss MoE overlap (`PUPS_SPLIT_MOE=1`) + dual-decay W-TinyLFU SLRU + `40 KB` warm-start + `HUSH` priority NVMe | Pack-of-Pups (`--pups-low-ram`, `--pups-ultra-low`, `--pups-balanced`) | **`+11.5%`** on 1 GiB SLRU (`2.73 GB` Metal, `20.2–21.2 tok/s`, `93 ms` warm); `--pups-low-ram` `3.26 GB` Metal, `23.59 tok/s` (`53.5%` hit) | `2.73–5.95 GB` Metal · Exact parity |
| **Cold Table SSD** | `F_NOCACHE` `pread` streaming for Engram / `token_embd` / selectors | Pups, Glimmer, Inkling | **`-645 MB`** Pups, **`-963 MB`** Glimmer, **`-926 MB`** (`0 B` GPU RAM) Inkling | Negligible decode tax · Bit-exact |
| **KV & Context** | Dynamic growing global KV + TurboQuant `TQ4` + Quest L2 Super-Box (`quest_score_boxes_f16`) + HorizonKV (`--kv-gpu-tokens`) | Pups, Glimmer | **`-70.9%`** upfront KV RAM @ 32K; `26.2 MB` @ 4K Pups (`39.7 MB` Glimmer `tq4`); **`40.6×`** Quest @ 256K | Bounded `O(1)` GPU KV option |
| **Neutrino-2** | Fermion-KV (`k4v2`, 32K) + EAGLE-3 Tree16 + live chip calibration + strict suffix lookup | Neutrino-2 (`--neutrino-fast`) | `pp512`: **`183.8–201.4 tok/s`** · `tg128`: **`26.81–30.01 tok/s`** (`0.08–0.11 s` cold load) | `5.47 GB` Resident (`5.52 GB` Phys) · Exact parity |
| **32-bit + Softmax** | 32-bit `uint` inner-loop weight/KV offsets + lazy `tmax > m` running-max softmax (`DeeStiz/quench`) | Muse Glimmer, Inkling-2-Mini | Baseline Glimmer DFlash-2 decode **`13.02 → 13.55 tok/s`** (`+4.1%`) | `+0.00 GB` · 46/46 GPU parity tests pass |
| **Pruned Draft Vocab** | Auto-cached & default-on `vocab.bin` (`70,659` IDs + dynamic history, per-row indexed MMA across all 10 quant types; `GLIMMER_DRAFT_VOCAB=0` opt-out; `AtomicBot`) | Muse Glimmer (`--glimmer-fast`) | **`13.55 → 14.26 tok/s`** (`+5.23%`, `2/2` alternating wins, `nominal/nominal`, 0 swap; **`+9.5%`** vs v0.5.1) | `-7.6 MB` draft logits · `1/1` exact SHA-256 `00a98a42` |
| **Bulk-Copy Spec** | Opt-in `--bulk-copy` 64–128-row prefill verification after 3 consecutive full copy blocks (`DeeStiz/quench`) | Pack-of-Pups, Muse Glimmer | **`97.53 → 132.76 tok/s`** (`+36.11%`, `2/2` alternating wins: `+35.34%` / `+36.89%`) on 2.2K verbatim copy | `+0.00 GB` Metal · `2/2` exact SHA-256 `fa077256` |
| **SWA Ring Probe** | Cached runtime parity + 4-pair alternating GPU-timing probe for wrapped SWA ring (`AtomicBot` PR #34) | Muse Glimmer (`--glimmer-fast`) | Live M1 Pro probe: `1pass=457.1 µs` vs `ring4=743.1 µs` (`0/4`, `rel_l2=1.54e-4`) → auto-keeps `1pass` on M1, unlocks `ring4` on M3–M5 | One-time `~1.4 MiB` probe · Bit-tight parity |
| **Mixed K8V4 KV** | Opt-in `--kv-quant k8v4` (`Q8_0` keys + group-32 signed 4-bit values; `DeeStiz/quench` PR #221) | Muse Glimmer (`--glimmer-fast`) | **`208 B/head/tok`** (**-23.5%** vs `Q8`, **2.46×** smaller than BF16); clean pair `14.29` vs `13.24 tok/s` (`+7.93%`; R1A swap-contaminated — re-test clean for headline speed) | GPU attention parity verified |
| **2-Point Prefix Cache** | Shallow (2,048-tok) + deep prefix cache checkpointing (`PEWTER_SHALLOW_PREFIX_TOKENS=2048`; `DeeStiz/quench`) | Session Bank + HorizonKV | Reuses shared 2K system/tool prefix across multi-session IDE switches instead of cold-prefilling from 0 | Fair LRU & pressure eviction (33/33 tests pass) |
| **Anchor Engram Prefetch** | In-flight DFlash-2 anchor-token Engram prefetch (`MADV_WILLNEED` / async `AnchorWarmup`; `DeeStiz/quench` PR #225) | Pack-of-Pups (`--pups-low-ram`, `--pups-fast`) | Overlaps token 0's 16 scattered Engram row reads with the 5-layer DFlash-2 draft GPU pass | Zero-cost no-op on `MetalNocopy` · Exact address parity |
| **INT8 Prefill Infra** | Opt-in `--prefill int8\|bf16\|auto` (block-64/256 asymmetric INT8 pack + Metal 4 TG-staged INT8×Q4/Q8; `DeeStiz/quench` PR #219) | Apple10 / M5+ (BF16 fallback on M1–M4) | Compiles cleanly on Metal 3.1 & 4.0; M1 Pro GPU numerical parity `rel_l2 < 1.5e-2` vs CPU FP32; cleanly falls back to BF16 on M1–M4 | Exposed in `GET /v1/models` (`pewter.prefill_precision`) |
| **UMA Sentinel Wait** | Lock-free Metal 3 UMA atomic sentinel spin-wait (`PEWTER_UMA_SENTINEL=1`, default ON for Low-RAM router syncs; `haseebeqx/mist`) + FIFO `VecDeque` DMA polling (`AmaFloat`) | Pack-of-Pups (`--pups-low-ram`, `--pups-ultra-low`) | **`16.47 → 22.84 tok/s`** (**`+38.67%`** decode, `2/2` wins), **`+4.95%`** prefill, **`-21.96%`** wall time (`pups-lowram-v07-combo`) | `64 B` UMA buffer · Live GPU parity verified |
| **Glimmer Synergy Stack** | Multi-row `R=2` KV-sharing GQA=16 Split-K (`TensorFold`) + adaptive roofline DFlash-2 tree (`annul`/`sushi`) + `B=2..4`/`B<=8` verify (`quench`) + partial prefill tile trim (`oxinfer`) | Muse Glimmer (`--glimmer-fast`) | Solo arms `-1.92%` / `-1.29%`, **combined `+3.55%` decode** (`2/2` wins, up to **`15.11 tok/s`** R1, `-5.21%` wall, **`+6.76 pp` super-additive synergy**; `glimmer-v07-combo`) | `+0.00 GB` Metal · `0-ULP` GPU unit parity |
| **Inkling Ctrl + Fuse** | 4-in-1 stacked `loop_{q,k,v,ffn}_ctrl` dispatch (`oxil`) + 188-dispatch/barrier MoE + short-conv fusion (`INKLING_STACK_LOOP_CTRL=1`, `INKLING_MOE_FUSE=1`) | Inkling-2-Mini (`--inkling-fast`) | **`20.90 → 21.33`** / **`20.98 → 21.35 tok/s`** (**`+1.91%`** decode, `2/2` wins, `-10.8%` wall; `inkling-v07-combo`) | `+0.00 GB` Metal · `1/1` exact SHA-256 `01ba4719` |
| **Exact Spec + QSA + Hygiene** | Sun et al. exact `block_accept` (`konyok`), lazy JSON-unescaped copy + `follow()` (`omlx`), 16-TG split QSA radix-select (`sushi`), hoisted `q8_gemm_prefill_opt` (`MTPLX`), WaveFit IOKit `gpu-core-count` `split_k` (`HKV`), 16B `ane_bridge` (`SandRunes`), ANE min-row floor + 10 ms watchdog (`splash`), XNU `speculative_count` fix, CB error propagation, `mtime_ns` `.pupcp`, `64 MiB` archive cap, GUI `Esc`-stop | All models | 358/358 workspace tests passing (incl. 0-ULP GPU parity on QSA ties, hoisted Q8, 16B ANE bridge, `220987fb` Pups SHA-256 parity) | Zero extra RAM · Bit-exact |

---

## Rejected & Opt-In Ledger ("Do Not Repeat Without New Evidence")

Every entry below was tested on real Apple Silicon hardware (or disproven by rigorous upstream paired A/B logs in `DeeStiz/quench`) and must **not** be turned on by default on Apple7 M1 Pro without new hardware evidence or an algorithmic change.

| Flag / Candidate | Category | Measured Result / Evidence | Status & Decision |
| :--- | :--- | :--- | :--- |
| **`PEWTER_Q8_1SG=1`** *(1-SG zero-barrier Q8 AMX)* | Kernel (Apple7 vs Apple9+) | Regressed on Apple7 M1 Pro due to static register pressure & lower occupancy vs multi-SG path. | **Gated to Apple9+ (`arch_gen >= 15`)** — do not enable on Apple7/8. |
| **`PEWTER_MOE_32ROW=1`** *(32-row routed MoE decode)* | Kernel (Apple7 vs Apple9+) | Regressed on Apple7 M1 Pro compared to default routed MoE tiling. | **Gated to Apple9+ (`arch_gen >= 15`)** — do not enable on Apple7/8. |
| **`INKLING_SHORT_SPEC=1`** *(4K shortlist `lm_head` self-speculation)* | Speculative (`Inkling-2-Mini`) | **`7.41` vs `19.70 tok/s`** (`-62.4%`) on M1 Pro: `output.weight` is only ~2% of step time, while shortlist misses discard full 48-layer looped passes. | **Opt-in only** (`INKLING_SHORT_SPEC=1`). Do not enable by default. |
| **`GLIMMER_SKIP_DRAFT_LAYER=1`** *(4-layer DFlash-2, skip `D1`)* | Drafter RAM vs Speed | Saves **`320 MB`** Metal RAM (`10.20 → 9.88 GB`), but costs **`-4.3%`** decode (`12.46` vs `13.02 tok/s` on `Ora-2.5bpw`). | **Opt-in only** (`GLIMMER_SKIP_DRAFT_LAYER=1`). Useful for tight RAM; not default. |
| **`PEWTER_THINK_GEAR=1`** *(4-gear `</think>` draft burst)* | Speculative scheduling | Mixed / no consistent net win on M1 Pro 3-domain A/B vs default adaptive scheduler. | **Opt-in only** (`PEWTER_THINK_GEAR=1`). Revisit only with longer reasoning traces. |
| **`GLIMMER_SELECTOR_INT8=1`** *(INT8 `CandidateSelector` hot-row cache)* | Drafter memory / speed | Neutral / no reproducible speedup on M1 Pro paired A/B (`Ora-2.5bpw`). | **Opt-in only** (`GLIMMER_SELECTOR_INT8=1`). |
| **`PEWTER_SLRU_PACER=1`** *(2-zone `HOT+STAGE` / `PACER` eviction hints)* | Low-RAM MoE cache | Neutral / underperformed existing dual-decay W-TinyLFU SLRU on M1 Pro Low-RAM A/B. | **Opt-in only** (`PEWTER_SLRU_PACER=1`). |
| **`inferrax` frequency-decay expert eviction** | Low-RAM MoE cache | Disproven in [`DeeStiz/quench` PR #236](https://github.com/DeeStiz/quench/pull/236): frequency-decay expert eviction regressed hit rate / throughput vs LRU/W-TinyLFU baselines. | **Rejected (Upstream Negative Evidence)** — do not implement without new workload data. |
| **3-bit KV & training-free old-KV block selection** | KV compression / sparse KV | Disproven in [`DeeStiz/quench` PR #233](https://github.com/DeeStiz/quench/pull/233): degraded perplexity / quality and/or regressed decode latency relative to 4-bit KV. | **Rejected (Upstream Negative Evidence)** — keep 4-bit `TQ4` / `k4v2` as the floor. |
| **`--neural-selector 1` (`selector.bin`, 1,634-param `MUSETR01` MLP)** | Speculative (`Muse Glimmer`) | Paired M1 Pro A/B: **`13.31 → 13.50 tok/s`** (`+1.36%`, `2/2` wins on 3-domain bench; **`+3.03%`** on `code-lru-tg64`, `1/1` exact SHA-256 `00a98a42` parity). | **Opt-in (`--neural-selector 1`)** — consistent modest win over Spine-First tree, kept opt-in since it requires external `selector.bin` (6.5 KB). |
| **`MUSERP01` (`muse-rep.bin`, 1,601-param draftless repeat net)** | Speculative (`Muse Glimmer` Low-RAM) | Disproven in `AtomicBot-ai/atomic-engine` `SHORT.md`: `+0.26%` (RTX 3060) and `-0.93%` (RTX 3070) vs longest-match heuristics. | **Rejected (Upstream Negative Evidence)** — Global SAM + `--bulk-copy` already outperforms it without external weights. |
| **`PEWTER_ANE_SEQLOCK=1`** *(4 KiB lock-free seqlock + double-buffered `IOSurface` ping-pong; `b-ostrov/PreCog-kv`)* | ANE Bridge (`Pack-of-Pups`) | Clean 3-round M1 Pro A/B (`0.0 MiB` swap, `nominal`): `pp512` **`409.49 → 410.66 tok/s`** (`+0.29%`, `2/3` wins), wall **`-1.02%`** (`3/3` wins), `0-ULP` bit-exact. | **Opt-in only** (`PEWTER_ANE_SEQLOCK=1`) — below `+2.0%` default-on bar; clean foundation for future cross-layer ANE pipelining. |
| **`PUPS_ANE_GDN=1`** *(100%-ANE exact C=16 Euler-Product GDN MIL v1.3 via `P² = P@(I+P)-P`; `b-ostrov/PreCog-kv`)* | ANE Recurrence (`Pack-of-Pups`) | Verified live on M1 Pro `H13` ANE (`cos = 0.999997` `y_out`, `cos = 0.999999` `state_out`, `1/1` exact SHA-256 `758ed6d4`), but regressed `pp512` **`407.91 → 213.44 tok/s`** (**`-47.63%`**, `0/2` wins): 30L × 32 sequential 16-tok ANE chunks (`~729 ms`) + 1.7s compile lose to Metal GPU `gdn_recurrence_prefill_4lane`. | **Rejected for default (Opt-in `PUPS_ANE_GDN=1`)** — keep ANE focused on dense GEMMs (`in_proj_qkv` / `out_proj`) and GPU on GDN recurrence. |
| **`PUPS_ADAPTIVE_MOE_TILES=1`** *(4-tier adaptive `BM ∈ {8,16,32,64}` MoE prefill tiles)* | MoE Prefill (`Pack-of-Pups`) | M1 Pro paired combo (`pups-fast-v07-combo`, `pups-v07-parity`): regressed prefill **`-5.12%`**, decode **`-5.30%`** (`0/3` wins) AND caused greedy SHA-256 mismatch (`220987fb ≠ 24646b17`). | **Rejected (Default OFF)** — keep legacy fixed `BM=32`; revisit only after debugging live tile divergence on `>= 2K` prefills. |
| **`INKLING_DSPARK=1`** *(GGUF `dspark-Inkling-2-Mini-Q8_0.gguf` companion drafter; `quench` PR #246)* | Speculative (`Inkling-2-Mini` `IQ2_S`) | M1 Pro live test (`inkling-v07-combo`, `inkling-v07-parity`): `1/1` exact SHA-256 `01ba4719` & `64.5%` `k=1` / `52%` `k=2` accept, but regressed **`-15.57%`** bench (`18.65 tok/s` @ `k=1` vs `22.16` standalone) because 128E top-8 MoE verify + 3L Q8 DSpark costs `2.4×–4.4×` a `T=1` step on 200 GB/s M1 Pro. | **Opt-in only (`INKLING_DSPARK=1`)** — revisit on higher-bit Inkling Q4/Q6 quants or M3–M5 Max/Ultra (`400–800 GB/s`). |
| **`INKLING_SIMD_BALLOT_DEDUP=1` / `PUPS_SIMD_BALLOT_DEDUP=1`** *(128-slot scalar `uint64_t` SIMD-ballot MoE dedup; `SandRunes` PR #502)* | MoE Verify (`Inkling`, `Pack-of-Pups`) | `0-ULP` GPU parity (`220987fb` on Pups), but `-2.8 pp` with Inkling DSpark and neutral on Pups `T<=8` (`pups-fast-v07-combo`). | **Opt-in only** — revisit for `T=12..31` verify batches or smaller-expert-count MoEs (`32E–64E`). |
| **`PEWTER_ENGRAM_RAM_CACHE_MIB=32`** *(bounded 2-way hot-row Engram RAM cache; `mlx-nvme`/`RustingStrata`)* | Low-RAM Streaming (`Pack-of-Pups`) | Bit-exact, but neutral/slightly negative (`-1.39%` decode, `0/2` wins; `pups-lowram-v07-combo`) on short `tg64` bench while holding 32 MiB RAM. | **Opt-in only (`PEWTER_ENGRAM_RAM_CACHE_MIB=32`)** — test on long 4K–16K multi-turn sessions with higher token repetition. |
| **`PUPS_PREFILL_SEED_SLOTS=1`** *(end-of-prefill SLRU prompt-routing expert seeding; `oy-ai/konyok`)* | Low-RAM Streaming (`Pack-of-Pups`) | Regressed prefill **`-13.69%`** (sync NVMe reads at prefill end) and neutral **`-0.24%`** decode on `pp512-tg64` (`pups-lowram-v07-combo`). | **Opt-in only (`PUPS_PREFILL_SEED_SLOTS=1`)** — revisit if converted to zero-extra-I/O in-memory promotion or `>= 2K` prefills + long decode. |
| **`GLIMMER_CAUCHY_LM_HEAD=1`** *(ZeroLattice 4-bit/6-bit Cauchy-Schwarz `lm_head`; `TensorFold`)* | LM Head (`Muse Glimmer`) | `100%` bit-exact SHA-256 (`23b2e543`) & GPU argmax parity, but stacked `all-plus-cauchy` dipped `+3.55% → +1.54%` (`1/2` wins) on DFlash-2 decode (`glimmer-v07-combo`). | **Opt-in only (`GLIMMER_CAUCHY_LM_HEAD=1`)** — revisit on standalone `T=1` non-speculative Glimmer decode. |
| **`PUPS_TREE_GDN=1`** *(Zero-Rollback Tree-GDN ancestor delta fold + branching DFlash-2 tree; `luokelabs/qwen3.5-4b-ane`)* | Speculative / GDN (`Pack-of-Pups`) | GPU parity unit tests pass (`rel_l2 <= 1.31e-7`, 0-bit mutation during verify, `tree-8` token-identical to baseline), but live 3-round M1 Pro `--pups-fast` sweep (`pups-tree-gdn-sweep`) regressed **`71.01 → 55.96`** (**`-21.59%`** @ `T=8`), **`35.37`** (**`-50.16%`** @ `T=10`), and **`32.24 tok/s`** (**`-54.67%`** @ `T=12`, `0/3` wins): extra fold/compact DRAM passes vs lazy GDN + `T > 8` MoE/Q8 kernel cliff & 256E unique-expert fan-out. | **Rejected for default (Opt-in `PUPS_TREE_GDN=1`, 0 B RAM when off)** — revisit on dense GDN models or `T=9..12` MoE kernels + lazy-prologue fold on 400–800 GB/s Max/Ultra chips. |

---

## Active / Upcoming Candidates (Paired M1 Pro A/B Queue)

Each candidate below is queued for live alternating `A,B / B,A` evaluation on M1 Pro using `./scripts/bench-ab.py` (`--rounds 3 --warmup --cooldown 2.0 --csv benchmarks/experiments.csv`). Replace `PENDING` with the pasted Markdown summary verdict once measured.

| # | Candidate ID | Target Model(s) | Hypothesis & Mechanism | Primary Metric | M1 Pro Paired A/B Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `cand-01-q8-prefill-tile` | Pack-of-Pups (`--pups-fast`) | Tune `q8_gemm_prefill` `BM/BN` tile & L2 swizzle for Apple7 `pp512`/`pp2048` without register spill | `pp512` / `pp2048` (`tok/s`) | `PENDING` (Wave 2) |
| 2 | `cand-02-glimmer-iq-t2-t8` | Muse Glimmer (`Ora-2.5bpw`) | Fuse/vectorize `IQ*` `T=2..8` verify GEMM (`iq_gemv.metal`) to lower DFlash-2 tree verify latency | `tg128` spec (`tok/s`) | `PENDING` (Wave 2) |
| 3 | `cand-03-glimmer-q4k-t1-occ` | Muse Glimmer (`UD-Q4_K_XL`) | Occupancy-tuned `q4k_swiglu_pair_t1` / `[[max_total_threads_per_threadgroup]]` on Apple7 14-core GPU | `tg128` std & spec (`tok/s`) | `PENDING` (Wave 2) |
| 4 | `cand-04-inkling-moe-decode-fuse` | Inkling-2-Mini (`--inkling-fast`) | Reduce dispatch/barrier count across 48 looped MoE + short-conv slots (`ink_moe_gu_situ` + weighted sum) | `tg128` (`tok/s`) | `PENDING` (Wave 2) |
| 5 | `cand-05-pups-cb-merge` | Pack-of-Pups (`--pups-fast`) | Command-buffer / stage-barrier consolidation across 30L GDN + 10L QSA decode (`T=1` & `T=8` verify) | `tg128` (`tok/s`) | `PENDING` (Wave 2) |
| 6 | `cand-06-dflash-dp-verify-tune` | Muse Glimmer (`Ora-2.5bpw`) | Calibrate FuseSpec DP verify-width cost table (`GLIMMER_DP_BUDGET=1`) vs `auto-tps` on 3-domain suite | `tg128` spec (`tok/s`) | `PENDING` (Wave 2) |
| 7 | `cand-07-slru-coact-lookahead` | Pack-of-Pups (`--pups-low-ram`) | Paired A/B of `PUPS_EXPERT_COACT=1` + `PEWTER_ABSORB_BYPASS=1` + `PUPS_EXPERT_QD` sweep on 1.5 GiB SLRU | `tg128` low-RAM (`tok/s`) | `PENDING` (Wave 2) |
| 8 | `cand-08-ane-split-recal` | Glimmer & Inkling (`pp512`/`pp2048`) | Re-tune GPU vs ANE row-split ratio after `BM64` + BF16 prefill speedups to eliminate tail imbalance | `pp512` / `pp2048` (`tok/s`) | `PENDING` (Wave 2) |

---

## Logging New Results

1. Run your paired alternating A/B test with [`scripts/bench-ab.py`](../scripts/bench-ab.py) (which automatically appends structured rows to [`benchmarks/experiments.csv`](../benchmarks/experiments.csv)).
2. Paste the generated Markdown summary (or concise verdict row) into **Accepted Optimizations Ledger** or **Rejected & Opt-In Ledger** above, and update the candidate's status in **Active / Upcoming Candidates**.
3. If an optimization is **Accepted** and changes headline speed, RAM, flags, or presets, also sync [`README.md`](../README.md) (using the two-layer format) and run `./scripts/check-readme-hygiene.sh`.
