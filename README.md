<p align="center">
  <img src="docs/pewter-logo.png" alt="pewter logo" width="96" />
</p>

<h1 align="center">pewter</h1>

<p align="center">
  <em>Native Rust + direct Apple Metal 4.0 / 3.1 inference engine for Apple Silicon</em>
</p>

<p align="center">
  <img src="docs/pewter-banner.png" alt="pewter abstract brushed metal banner" width="100%" />
</p>

*(Formerly `pups-metal` — all existing `github.com/dchuk/pups-metal` links and git remotes redirect here automatically.)*

A standalone, zero-Python, zero-MLX **Rust + direct Apple Metal 4.0** *(auto-fallback to Metal 3.1)* inference engine for Apple Silicon — purpose-built to run frontier **26B–35B local models** fast and in tight unified memory on M1–M5 Macs with a single CLI binary (`pewter`), a native macOS **GPUI** desktop app (`pewter gui`), an interactive TUI model & mode picker, simple named presets (`--pups-low-ram`, `--glimmer-low-ram`, `--neutrino-fast`), triple OpenAI + Anthropic + Ollama HTTP APIs (including `logprobs` / `top_logprobs`), one-command coding-agent launching (`pewter launch`), a built-in Metal self-audit (`pewter audit`), and a zero-`sudo` realtime TUI & GUI dashboard.

### Supported Models (Auto-Detected in One Binary)

| Model | Architecture & Footprint | Resident M1 Pro Speed *(pp512 / 3-Domain tg128)* | Low-RAM Mode *(Active Metal / Dirty Phys)* | Speculative Decoding & ANE |
| :--- | :--- | :---: | :---: | :--- |
| **[LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups)** | 40L Qwen4-35B-A3B ternary MoE (`9.31 GB` experts) + 4-stream HC + PLE/Engram + 30L GDN / 10L QSA | **`399 / 424 tok/s`** pp *(GPU / `ANE=1`)* / **`71.44 tok/s`** mean @ 8K (**`93.0`** math, **`72.6`** code) in **`12.00 GB`** (`0.26 GB` Phys) | **`2.73–3.26 GB`** Metal (**`1.09–1.86 GB`** Phys): **`23.6 tok/s`** (`1536 MiB`, **`53.5%`** hit, **`371`** pp), **`20.2–21.2 tok/s`** (`1024 MiB`, **`43.5%`** hit, **`356`** pp, `93 ms` warm-start) | Hybrid Prompt-Lookup + Q4 **DFlash-2** (`L=4..8`, SSD selector) + **Hybrid `GPU \|\| ANE` prefill (`424 pp512`)** |
| **[Meta Muse Glimmer 1.5-30B](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)** | 52L dense 30B GGUF (`Ora-2.5bpw` `8.88 GB` `IQ1_M`–`Q5_K` or `UD-Q4_K_XL` `15.5 GB`, Dynamic Q8/TQ4 KV) | **`62.1 / 87.4 tok/s`** pp *(GPU / `ANE=1`, **+52.6% vs v0.3**)* / **`13.02 tok/s`** mean (**`15.75`** math, **`13.04`** code, **`10.42`** prose; **`9.12`** solo) in **`10.20 GB`** (`Ora-2.5bpw`) · **`14.2–14.7 tok/s`** in **`16.76 GB`** (`Q4_K`) | **`8.46 GB`** Metal (`--context-copy-only`, `13.9 tok/s` code edits, `603 ms` load) · **`10.20 GB`** resident w/ DFlash-2 (`Ora-2.5bpw`, fits 16 GB Macs natively) · **`11.05 GB`** (`Q4_K` `8 GiB` NVMe stream) | Unified 16-node **DFlash-2 + Unary Rescue + SAM** tree (`k<=15`, fused draft epilogue) + `BM=64, BN=32` `IQ*`/`Q4_K` MMA + **Hybrid `GPU \|\| ANE` prefill (`87.4 pp512`)** |
| **[Inkling-2-Mini (GSQ-RCO-IQ2_S)](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** | Apache-2.0 looped 26.4B MoE (`24` phys / `48` logical slots, 128E top-8 SiTU, `attn_res`, short-conv, NoPE rel-bias GQA, `8.98 GB` GGUF, SSD-streamed BF16 `token_embd`) | **`163.9 tok/s`** pp *(`ANE=1` + `BM64` + BF16 acts)* / **`19.70 tok/s`** standalone (**`20.50`** prose, **`20.15`** math, **`18.43`** code) in **`8.46 GB`** (`0.14 GB` Phys) | **`8.46 GB`** Metal / **`0.14 GB`** Phys (**`0.41 s`** warm load, embedded GGUF BPE tokenizer, `0 B` GPU for `0.93 GB` `token_embd`) | Zero-RAM **`ContextCopyOnly`** (`7→15` SAM, up to `77.8%` accept) + shared-KV Split-K + **Hybrid `GPU \|\| ANE` prefill (3× loop reuse)** |
| **[Fermion Research Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)** | 26.4B compressed looped reasoning model (`4.84 GB`, Fermion-KV `k4v2` = `303.3 MB` @ 32K ctx) | **`184–201 tok/s`** pp / **`26.8–30.0 tok/s`** mean (**`27.9–33.3`** code, **`28.3–30.5`** math, **`24.3–26.3`** prose) in **`5.47 GB`** | **`5.47 GB`** Res / **`5.52 GB`** Phys (**`0.08–0.11 s`** cold load, `k3v2` saves `-41.6 MB` KV) | Zero-Python Rust FFI + **EAGLE-3 Tree16** + live M1 Pro calibration + strict suffix lookup |

> **Powered by Neutrino, Fermion Research.** Neutrino-2 weights and runtime libraries are licensed under the Fermion Community License v1.1 (see [Acknowledgments & Attribution](#acknowledgments--attribution)).

---

## Realtime Dashboard TUI (`--tui` / `pewter monitor`)

Launch with `--tui` (alias `--dashboard`) on `pewter serve` or `pewter bench`, or attach to any running server from another terminal with `pewter monitor http://127.0.0.1:8080` (hotkeys: `q` quit, `r` reset stats, `p` pause/resume):

![pewter Realtime Dashboard — Live DFlash2 Decode](docs/tui-serve-live.png)

![pewter Realtime Dashboard — Live 3-Domain Benchmark](docs/tui-bench-live.png)

---

## Detailed Benchmarks (Apple M1 Pro, 14-Core G13 GPU, 32 GiB Unified RAM, 200 GB/s DRAM)

Measured via reproducible `pewter bench` runs (`code / math / prose` 3-domain suite, `tg128`, Metal 4.0 + `MTLResidencySet`, Rust `1.101.0`, `malloc_zone_pressure_relief` active).

### 1. Pack-of-Pups (Qwen4-35B-A3B Ternary MoE, `kv=tq4`, `thinking=true`)

All runs use `--engram ssd --embed ssd` (zero-bloat `F_NOCACHE` NVMe streaming), SSD-streamed DFlash-2 selector tables (`-129.1 MB`), ephemeral prefill scratch reclamation (`-83.2 MB`), and immediate `malloc_zone_pressure_relief` host arena trimming.

| Preset / Mode | Active Metal RAM | Dirty Phys RAM *(Load → Post)* | Load / Warm-Start | `pp512` | DFlash2 3-Domain `tg128` *(Code / Math / Prose → Mean)* | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`--pups-fast`** (`Q8+DF4`, `8K` ctx) | **12.00 GB** | **0.08 → 0.26 GB** | **0.25 s** | **399.4 tok/s** *(**423.9** w/ `ANE=1`)* | **72.6** / **93.0** / **48.8–51.9** → **71.44 tok/s** *(small-N BF16 + H=2048 RMSNorm + Split-KV QSA + 8Q QSA + GDN fusion)* | Recommended default; `0.24 GB` RSS |
| **`--pups-balanced`** (`Q4H`, `4096 MiB` SLRU) | **5.95 GB** | ~4.5 GB | **0.25 s** | **380.9 tok/s** | 30.1 / **48.9** / 30.7 → **36.57 tok/s** | `72.6%` cold / `45.2` warm |
| **`--pups-low-ram`** (`Q4H`, `1536 MiB` SLRU) | **3.26 GB** | **1.63 → 1.86 GB** | **202 ms** warm | **370.6 tok/s** | **23.6** / **26.0** / **21.2** → **23.59 tok/s** | Split-Pass MoE + Bypass Absorption (**`53.5%`** SLRU hit, `+1.7 pp`) |
| **`--pups-ultra-low`** (`Q4H`, `1024 MiB` SLRU) | **2.73 GB** | **1.09 → 1.32 GB** | **93 ms** warm *(387 ms total)* | **355.8 tok/s** | **19.1** / **23.1** / **18.4** → **20.18–21.23 tok/s** | Split-Pass MoE + Bypass Absorption (**`43.5%`** SLRU hit, `+1.6 pp`, `+21.7%` prose) |

- **Peak Metal 4.0 / 3.1 efficiency:** `q8_gemm_prefill` (SWAR `0x64006400u` dequant) hits **3.509 TFLOPS** (81.1% of M1 Pro register-only MMA peak, beating Apple `MPSMatrixMultiplication` FP16 by +2.8% to +8.2% with `0.000e+00` diff); `q8_lm_head_t1_shortk` & `q6_lm_head_t1` hit **190.1 / 190.0 GB/s** (95% of DRAM bus).

### 2. Meta Muse Glimmer 1.5-30B (`Ora-2.5bpw` / `UD-Q4_K_XL` + DFlash-2, `4K` ctx)

Zero-copy GGUF v3 reader with native Metal 4.0 / 3.1 kernels across **`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, and `IQ1_M`**, SSD-streamed `token_embd` (`-756.5 MB`), SSD-streamed DFlash-2 selectors (`-206.9 MB`), Q8 4-group KV (`79.4 MB` @ 4K), ephemeral prefill scratch, startup GPU pre-wiring, and 100% bit-exact greedy parity across Standalone, Linear DFlash-2, Spine-First Draft Tree, and Low-RAM 8192 MiB modes.

| Preset / Mode | Active Metal RAM | Dirty Phys RAM *(Load → Post)* | Cold Load | Prefill (`pp512`) | Standalone `tg128` | DFlash-2 3-Domain `tg128` *(Code / Math / Prose → Mean)* | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--glimmer-fast`** (`Ora-2.5bpw`, `52/52` pinned) | **10.20 GB** *(-6.56 GB vs Q4_K; `8.46 GB` `--context-copy-only`)* | **0.16 → 0.26 GB** | **0.60–0.73 s** | **62.1 tok/s** *(**87.4** w/ `ANE=1`, `BM64`)* | **9.12 tok/s** *(`10.24` w/ `S3_G128`)* | **13.04** / **15.75** / **10.42** → **13.02 tok/s** *(fused DFlash epilogue; `13.9` code edits w/ `--context-copy-only`)* | **1.43×** |
| **`--glimmer-fast`** (`UD-Q4_K_XL`, `52/52` pinned) | **16.76 GB** *(16.28 w/ NVFP-Dual)* | **0.16 → 0.26 GB** | **0.51–0.67 s** | **57.4 tok/s** *(63.3 cool)* | **9.52 tok/s** *(10.20 cool)* | **12.98** / **18.55** / 11.18 → **14.24 tok/s** *(14.72 cool)* | **1.50×** |
| **`--glimmer-low-ram`** (`UD-Q4_K_XL`, `--layer-cache-mib 8192`, `29/52` pinned) | **11.05 GB** | **0.17 → 0.90 GB** | **0.48 s** | **58.3 tok/s** *(pp256)* | **2.54 tok/s** | 5.35 / **11.33** / 3.92 → **6.87 tok/s** *(math up to `11.33 tok/s` in `-5.71 GB` less RAM)* | **2.71×** |

- **Custom `IQ*` & `Q4_K` Metal 4.0 / 3.1 kernel insights (`shaders/iq_gemv.metal`, `shaders/q4k_gemv.metal`):**
  - **`Ora-2.5bpw` (`8.88 GB` file → `10.20 GB` total Metal RAM with DFlash-2 + Q8 KV)** fits all 52 layers completely resident on 16 GB Macs with **39% less RAM** (`-6.56 GB`) than `UD-Q4_K_XL`, reaching **`58.9 tok/s` `pp512`** (`+15.9%`, 128-thread parallel dequant) and **`7.79 tok/s` standalone / `10.68 tok/s` DFlash-2** (`const device IqTables*` L1 cache gather beat `constant IqTables&` by `+20.5%` on Apple7 M1 Pro; zero-barrier `iq_*_gemv_t24`, subnormal FP16 `0x00FF00FFu` + multiply-magic sign-bit scatter). *(On Apple7 M1 Pro, 2.5bpw IQ decode hits the 14-core INT32 bit-unpack ALU ceiling rather than DRAM bandwidth, while M3/M4/M5 chips with higher ALU throughput scale even further.)*
  - **`Q4_K` kernels (`0` BF16 ULP error):** `q4k_gemv_t24`, fused `q4k_swiglu_pair_t24`, and `q4k_lm_head_t24` smash the `T=2..4` MMA cliff: **`T=2` `225.4 → ~124 ms` (`1.88×`)**, **`T=3` `225.8 → ~158 ms` (`1.45×`)**, **`T=4` `226.5 → ~199 ms` (`1.14×`)**; dedicated 1-SG `B<=8` MMA cuts `T=5..8` by `-8.5 to -9.5 ms/step`, and `glimmer_dflash_bf16_matmul_mma` (`13.5×`) + full-202k `glimmer_dflash_topk16_shortlist` (`31.3×`, `0.105 ms`) keep DFlash-2 drafting ultra-lean.

### 3. Hybrid Concurrent `GPU || ANE` Prefill (`PEWTER_ANE_PREFILL=1`)

On Apple Silicon, the 16-core Apple Neural Engine (`H13` on M1 Pro) sits idle during pure-Metal prompt processing. `pewter` includes a zero-Python, zero-SIP Rust FFI bridge to `AppleNeuralEngine.framework` (`_ANEInMemoryModel` compiling textual MIL v1.3 in `22–38 ms` with zero-copy `16 KiB`-aligned `Metal ↔ IOSurface` buffers, `src/ane.rs` + `shaders/ane_bridge.metal`) that splits dense prefill projections concurrently across the Metal GPU and ANE within the ANE's `~24 MB` SRAM sweet spot (`3.3–3.6 TFLOPS`), then frees all ANE scratch immediately after prefill (`+0.00 GB` decode RAM):

| Model (`PEWTER_ANE_PREFILL`) | GPU-Only `pp512` | Hybrid `GPU \|\| ANE` `pp512` | GPU-Only `pp2048` | Hybrid `GPU \|\| ANE` `pp2048` | Post-Prefill Decode RAM | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Muse Glimmer 1.5-30B** (`Ora-2.5bpw`) | `62.07 tok/s` *(`57.26` pre-`BM64`)* | **`87.37 tok/s` (`+40.8%` vs GPU, `+52.6%` vs v0.3)** | `56.53 tok/s` | **`80.92+ tok/s` (`+43.1%`, `-10.9 s`)** | `10.20 GB` (`+0.00 GB`) | 64/64 exact greedy match |
| **Pack-of-Pups 35B MoE** (`--pups-fast`) | `385.96 tok/s` | **`417.28–423.91 tok/s` (`+8.1–9.8%`)** | `386.51 tok/s` | **`417.30 tok/s` (`+8.0%`)** | `12.00 GB` (`+0.00 GB`) | Bit-exact (`30×GDN 1.29×`, `10×QSA 1.30×`) |
| **Inkling-2-Mini 26.4B** (`GSQ-RCO-IQ2_S`) | `139.86 tok/s` | **`163.92 tok/s` (`ANE=1` + `BM64` + BF16 acts)** | `106.04 tok/s` | **`107.13+ tok/s`** | `8.46 GB` (`+0.00 GB`) | Exact retrieval & math parity |

### 4. Inkling-2-Mini 26.4B (`GSQ-RCO-IQ2_S`, Apache-2.0) vs. Fermion Research Neutrino-2

Both models share the Thinking Machines Lab looped `24 phys / 48 logical` 26.4B MoE architecture: **`--inkling-fast`** runs **100% open Apache-2.0 GGUF weights** natively in Rust + Metal + Hybrid ANE (`src/inkling.rs`, `shaders/inkling.metal`) with embedded GGUF BPE tokenization and SSD-streamed BF16 embeddings (`0 B` GPU for `0.93 GB` `token_embd`), while **`--neutrino-fast`** wraps Fermion Research's closed-source `libfermion_n2.dylib` + Fermion-KV (`k4v2`/`k3v2`) + EAGLE-3 Tree16.

| Preset / Mode | License & Runtime | Active Metal / Phys RAM | Cold Load | `pp512` *(GPU / `ANE=1`)* | Standalone `tg128` | Speculative 3-Domain `tg128` *(Code / Math / Prose → Mean)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`--inkling-fast`** (`GSQ-RCO-IQ2_S`, `4K` ctx) | **Apache-2.0** · Native Rust + Metal + ANE | **8.46 GB** / **0.14 GB** | **0.41 s** | **163.9 tok/s** *(`ANE=1` + `BM64` + BF16)* | **19.70 tok/s** *(18.4 / 20.2 / 20.5)* | `19.60 tok/s` zero-RAM `ContextCopyOnly` *(up to `77.8%` accept on code edits)* |
| **`--neutrino-fast`** (`k4v2` + EAGLE-3 Tree16, `32K` ctx) | Fermion License v1.1 · Rust FFI (`libfermion_n2`) | **5.47 / 5.52 GB** | **0.08–0.11 s** | **183.8–201.4 tok/s** | **23.88 tok/s** *(25.61 cool)* | **27.89** / **28.25** / **24.29** → **26.81 tok/s** *(30.01 cool, `1.12–1.17×`)* |

---

## Real-World Agentic Coding Eval (`pi` Harness → `pewter serve`)

Tested end-to-end by hooking the [`pi`](https://github.com/badlogic/pi-mono) coding agent (`read`, `bash`, `edit`, `write` tools over streaming OpenAI `/v1/chat/completions` with `--max-seq 8192`) to `pewter serve` (Pack-of-Pups) on three multi-turn bug-fix / feature / performance refactoring tasks:

| Quantization Pack | Active Metal RAM (`max_seq=8192`) | Tasks Passed | Total Wall Time (3 Tasks) | Prefix-Cached Turn TTFT | Peak Agent Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q8` target + `Q4` DFlash2** *(Recommended)* | **12.00 GB** | **3 / 3 (100%)** | **79.7 s** *(24.9 / 28.5 / 26.3 s)* | **193–454 ms** *(17/17 hits w/ Session Bank)* | **62.2 tok/s** *(80.6 peak)* |
| **`Q6_0` dense + `Q6` LM + `Q4` DFlash2** | **11.43 GB** | **2 / 3 (67%)** | 121.7 s | **179–430 ms** | **79.0 tok/s** |
| **`Hadamard-Q4` + `Q6` LM + `Q4` DFlash2** | **10.99 GB** | **1 / 3 (33%)** | 102.5 s | **172–456 ms** | **57.9 tok/s** |

---

## Key Architecture & Optimizations

1. **Pack-of-Pups (Qwen4-35B-A3B Ternary MoE):**
   - Zero-copy `.pupbin` v2 container (`mmap` + `newBufferWithBytesNoCopy`, `0.25 s` load), **Metal 4.0 + `MTLResidencySet`** (with Apple10 / M5 `MTLGPUFamilyApple10` MPP detection), 9-bit LUT SoA ternary experts (`2.3125 bpw`, `9.31 GB`), activation-side WHT-512, fused `hc_inject_and_prologue_8192`, SWAR `0x64006400u` `q8_gemm_prefill` (`3.509 TFLOPS`), short-`K` zero-barrier `Q8`/`Q6`/`Q4` matvecs (`190 GB/s`), **Two-Phase S=16 Sorted Progressive 0-ULP Cauchy-Schwarz Pruned Q8 `lm_head` (`1.335×` kernel speedup / `245.1 GB/s` effective on 200 GB/s M1 Pro, `+4.0%–8.1%` standalone `T=1`, `0/64` mismatches)**, **quarter-SG cooperative `M=2..3` QMV** (`+7.6%` on Low-RAM `Q4H`, `+13.7%` code, `+9.1%` w/ `[[max_total_threads_per_threadgroup(128)]]`), **super-fused 1-dispatch `gdn_fused_step_1`** (`1.58×` faster, `-28.7%` 30×GDN cold-DRAM latency, 100% bit-exact) + **fused `gdn_step_multi_fused`** (`T=1..8`, `-16.1%` T=8 GDN, cuts 30 dispatches + 30 barriers/round), **Grouped 8-Q-head MMA QSA decode (`qsa_tq4_attn_decode_gqa8`: `2.13×–3.81×` @ `T=1` 1K–8K, `1.91×–5.24×` @ `T=4`)** + **Direct-L1 4-token branchless short-KV QSA decode** (`qsa_tq4_attn_decode`: `0 B` TG SRAM) + **Shared 4-query QSA index scorer (`qsa_indexer_score_t4`: `1.40×–2.43×` @ `T>=2`)**, **lazy GDN state commit for DFlash-2** (eliminates per-round `62.9 MB` `gdn_replay_ssm`, `+2.1%` Resident decode), **typed `threadgroup union` scratch aliasing** (`gdn_recurrence_prefill_4lane` `+6.1%`, 2 → 3 TGs/core), opt-in **Chunk-16 WY `simdgroup_float8x8` GDN prefill** (`PUPS_GDN_WY16=1` with 256-thread parallel 4-step exact Neumann inverse `(I+N)^-1 = (I-N)(I+N^2)(I+N^4)(I+N^8)` and branchless overflow-safe `pups_softplus_f32`), **Apple7 FP16 MMA `1024×` FTZ prescale**, **bitwise `-ffast-math`-safe QSA NaN/Inf guard**, **dynamic decode-time bypass slot absorption (`PEWTER_ABSORB_BYPASS=1`, `+48..+80` extra SLRU slots at `0` extra RAM, `+1.6–1.7 pp` SLRU hit)**, **corroborated copy-only suffix fast-path w/ `2→256` exponential backoff**, opt-in **zero-probe `p_top1` DFlash wakeup (`PEWTER_P_TOP1_WAKEUP=1`) & MoE saturation cost model (`PEWTER_MOE_COST_MODEL=1`)**, and TQ4 Block-H64 Hadamard KV (`26.2 MB` @ 4K).
   - **3-Tier Low-RAM Streaming (`2.46–5.95 GB`):** Async `F_NOCACHE` Engram (`EpochDedupIndexer`, 1 GiB Darwin `pread` cap, 32 GiB macOS IOGPU working-set reserve), SSD-streamed `embed` (`-516 MB`) & DFlash-2 selectors (`-129.1 MB`), ephemeral prefill scratch (`-83.2 MB`, host `malloc_zone_pressure_relief` gated to `>= 32 MiB` drops), **Split-Pass Resident/Miss MoE Overlap (`PUPS_SPLIT_MOE=1`, `+11.5%` on `1024 MiB`, `0.0` bit-exact GPU parity)** running GPU `shared_expert` + all resident routed experts concurrently behind NVMe cold-miss `pread`s, eager `rollback_async` auto-selected for SLRU (lazy GDN & `MTLResidencySet` auto-gated to Resident weights with periodic `MTLResidencySet` anti-eviction heartbeat), per-layer **dual-decay W-TinyLFU** (`0.95` fast / `0.999` slow EMA + 1-hit wonder guard + explicit stale-victim aging + **`640 B` embedded cold-start prior** + **`40 KB` persistent cross-session expert profile** with split `~92 ms` sync hot-core / async background warm-start + `MADV_FREE_REUSABLE`), **Unified Priority NVMe Scheduler (`HighPrioIoGuard`)** where high-priority Engram/PLE, SSD embed, and HorizonKV cold-KV reads preempt normal-priority MoE background prefetches alongside `HUSH` demand-priority yielding + dedicated P-core `QD=4` foreground `demand_io_pool`, 96-slot ping-pong bypass bank, **`50 µs` hybrid `SpinPool`** all-`T` `QD=4` router lookahead prefetcher + **Online `L→L+1` Expert Co-Activation Table** (`234 KiB` L2-resident, `< 1 µs` lookup, `PUPS_EXPERT_COACT=1`, `+4.5%` on `--pups-ultra-low` & `+1.7%` / `+1.2 pp` SLRU hit on `--pups-low-ram`, recycled scratch buffers — zero per-layer heap/`madvise` churn), **Quest Level-2 Super-Box + Staggered Refresh (`ri=16`) + 32-thread SIMD-group Metal Quest kernel** (`quest_score_boxes_f16`: `256K` `D=256` `961.9 → 23.68 µs`, `40.6×` faster, `99.61%` L1 skip, `1.48 µs/tok` amortized, `0.0%` false-prune violations), and hybrid skip-cached `1024`-token double-buffered async prefill (`>= 1024` slots, `353–372 tok/s` `pp512`).
   - **Long-Context DFlash-2 Prefill Elision & `128`-Token Ubatch Cap:** Skips target tap blits & drafter K/V projections before the final `2,040`-token sliding ring window and caps DFlash-2 context-injection ubatch scratch to `128` tokens.

2. **Muse Glimmer 1.5-30B (Zero-Copy GGUF v3 + Metal 4.0 / 3.1):**
   - Pure-Rust GGUF v3 zero-copy loader, **Metal 4.0 + `MTLResidencySet`** (`+5.2%` speculative decode, `+11.3%` code), 52-layer hybrid local-SWA/global-NoPE engine, **Dynamic Growing Global KV (`GLIMMER_DYNAMIC_KV`, `-70.9%` upfront KV RAM at 32K: `272.8 → 79.4 MB` Q8 / `136.4 → 39.7 MB` TQ4, GPU bit-exact growth)** + opt-in **`GLIMMER_KV_QUANT=tq4` Block-H64 FWHT-TurboQuant 4-bit KV**, **8-layer prefill CB slicing (`GLIMMER_PREFILL_CB_LAYERS=8`, 0% regression, smooth desktop preemption)**, SSD-streamed `token_embd` (`-756.5 MB`) & DFlash-2 selector tables (`-206.9 MB`), startup GPU scratch pre-wiring, and O(1) partial-prefix KV + DFlash-2 ring rollback.
   - **Custom `IQ*`, `Q4_K`, `S3_G128` & `NVFP-Dual` Metal Suite:** Native `IQ1_M`–`IQ4_XS` / `Q5_K` / `Q6_K` (`shaders/iq_gemv.metal`, `Ora-2.5bpw` fits 52/52 layers in `10.20 GB`), opt-in **coalesced split-plane SoA `S3_G128` (`GLIMMER_S3_PACK=1`, `3.25 bpw`, FWHT-128 + 3-step OLS + zero-copy `.pewters3` disk cache: `10.24 tok/s` standalone `+32.6%` over `Ora-2.5bpw` & `59.58 tok/s` `pp512`, plus opt-in `GLIMMER_CASCADE_PCT=30..100` 1-bit `hi_plane` popcount + Moving Markov EMA MLP cascade)**, `q4k_gemv_t1` / `q4k_swiglu_pair_t1` / `q4k_lm_head_t1` (`175–181.5 GB/s`) + zero-barrier `q4k_*_t24` (`T=2..4`, up to `1.88×`) with **subnormal FP16 nibble unpack** (`0x000F000Fu`/`0x00F000F0u`, `0.00e0` parity, zero bias/shifts), 1-SG `B<=8` MMA (`q4k_gemv_smallb_b8`, `q4k_lm_head_batch_b8`), `q4k_gemm_prefill` (`3.27 TFLOPS`), **1-pass `BK=32` (4×8) branchless MMA decode/verify GQA** (`glimmer_gqa_attn_gated_1pass`: `1.15×–1.32×` faster than `BK=16` 1-pass), **typed `threadgroup union` scratch aliasing** (`-27%` TG SRAM on `glimmer_gqa_attn_gated_p1` & `glimmer_dflash_ring_attn_p1`, jumping `2 → 3` TGs/core), **runtime-gated M3+ (`arch_gen >= 15`) direct-L1 zero-K-barrier DFlash-2 BF16 MMA** (`glimmer_dflash_bf16_matmul_mma_direct_l1`), **load-time 100%-target-lossless `NVFP3-DUAL` (3.50 bpw) + `NVFP2.5-DUAL` (2.50 bpw) DFlash-2 drafter compression** (`shaders/nvfp_dual.metal` + fused `nvfp25_dual_swiglu_pair_bf16`, auto-enabled for BF16/F16/Q8_0 drafters or opt-in via `GLIMMER_DFLASH_NVFP_DUAL=1` saving `-486 MB` Metal RAM), **fused `glimmer_post_norm_add_prenorm` + inline BF16 DFlash-2 tap write**, **wave-aligned `BK=16` Split-K GQA**, **single-barrier Top-16 shortlist**, **Apple7 FP16 `1024×` FTZ prescale**, **Unified Adaptive 16-Node DFlash-2 + Unary Rescue + SAM Verification Tree + Online Latency-Calibrated DP Verify Width (`GLIMMER_DP_BUDGET=1`: `+11.3%` math / `+23.5%` on code tree prompts, 100% lossless greedy & sampled)**, and `128`-token DFlash ubatch cap.
   - **Double-Buffered NVMe Layer Streaming (`--layer-cache-mib 8192`):** Pins `29/52` layers zero-copy in Metal and overlaps `QD=4` `F_NOCACHE` NVMe reads of layer `L+1` behind GPU compute of layer `L`.

3. **Neutrino-2 (Zero-Python Rust FFI):**
   - Direct `dlopen` into `libfermion_n2.dylib` + Metal 4 `fermion_n2.metallib`, native Rust chat template with per-request `reasoning_effort` (`none|low|medium|high|xhigh`) & `<think>`/`<tool_call>` translator (with EOF/length truncation guard), slot 0/1 prefix KV snapshots isolated from auxiliary side-requests, Fermion-KV dual seal-boundary guard, live M1 Pro `verify_tree` calibration, and strict unanimous suffix lookup.

4. **Shared Server, Agent & Observability Infrastructure:**
   - **Awake-CPU Metal Command-Buffer Wait (`PEWTER_WAIT_AWAKE`) & Elastic Idle KV Trim:** Auto-enabled on Resident Metal decode (`wait_command_buffer_if(&cb, is_resident)`), replacing kernel thread sleep/wakeup (`~40–80 µs/CB`) with a bounded `400 µs` Apple Silicon `yield`/poll spin before OS fallback — delivering **`+5.8%` bit-exact decode speedup** on `--pups-fast` (`61.75 → 65.35 tok/s` @ 8K) while auto-disabling on SLRU streaming modes to avoid P-core contention with `SpinPool` / `QD=4` NVMe workers. Elastic Idle KV Trim (`MADV_FREE_REUSABLE`) releases unused pre-allocated KV tail pages when idle between server sessions without losing the cached prompt prefix.
   - **Shared macOS HuggingFace Hub Downloads (`pewter download` + 1-Click GUI):** Downloads any preset or model alias directly into the standard shared HuggingFace Hub cache (`HF_HUB_CACHE` → `$HF_HOME/hub` → `~/.cache/huggingface/hub/`, never `--local-dir`), so weights are shared seamlessly across `pewter`, `mlx-lm`, `omlx`, `llama.cpp`, and other local engines without duplicate downloads.
   - **Triple OpenAI (`/v1/chat/completions`, `/v1/completions` + FIM `suffix`, `/v1/responses` JSON & SSE) + Anthropic (`/v1/messages`) + Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/version`) Server (`pewter serve`)** across all 3 models: **macOS Mach `TASK_DEFAULT_APPLICATION` + `USER_INTERACTIVE` QoS elevation** (prevents throttling under concurrent builds), **live macOS GCD memory-pressure watcher (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`) + `malloc_zone_pressure_relief` + Critical `503 Retry-After: 5` admission & chunk-boundary guard** (automatically trims idle RAM checkpoints under OS Warn/Critical pressure and refuses new work cleanly instead of OOMing), **exact `16 KiB` page-aligned `plan_memory()` pre-flight RAM estimator** (powering live context-aware `4K/8K/16K/32K` RAM updates in `Pewter.app` and `pewter presets --json`), **`CLAUDE_CODE_MAX_CONTEXT_TOKENS` auto-export in `pewter launch claude`**, **zero-alloc sparse Top-K/nucleus sampling** (`3–5×` faster `temp > 0` CPU sampling), **`O(1)` incremental SAM prompt-lookup drafter**, OpenAI **`logprobs` & `top_logprobs`** (`0..=20`, streaming & non-streaming), opt-in **`--think-leash`** reasoning-spiral early-stop guard, proxy-safe SSE headers + `5 s` keepalive, per-request `reasoning_effort`, truncated tool-call `finish_reason == "length"` guard, structured HTTP `400 context_length_exceeded` for client auto-compaction, `GeneratedTurnsCache` + Claude Code side-request isolation, streamed `.pupcp` v2 SSD hydration + partial-prefill rescue helper, human-readable `--max-seq 32k|128k` suffixes, one-command **`pewter launch <claude|pi|opencode>`**, built-in **`pewter audit`** Metal kernel parity self-test, analytical Apple Silicon DRAM/SLRU speed estimator in `pewter presets` & the TUI picker, crash-atomic shader-hashed `MTLBinaryArchive` cache, `pewter tune` per-chip auto-tuner, and both the Ratatui `--tui` / `pewter monitor` dashboard and native **GPUI 0.3 desktop app (`pewter gui`)** with **sudoless live NVMe MB/s (`proc_pid_rusage`)**, single-key IOKit `IOAccelerator` reads, and `Weights / KV` memory breakdown.

---

## Quick Start

### Prerequisites
- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5)
- Rust toolchain (`rustup` / `cargo` 1.85+ for CLI; 1.101+ for `pewter-gui` with GPUI 0.3.0)
- HuggingFace CLI (`hf` / `huggingface-cli`) to download model weights

### Install (Homebrew, Cargo, or Prebuilt `Pewter.app`)
```bash
# Homebrew (macOS Apple Silicon — prebuilt binary)
brew install dchuk/tap/pewter

# Cargo (crates.io — installs the `pewter` CLI binary)
cargo install pewter-metal

# Or download `Pewter-v0.4.0-aarch64-apple-darwin.zip` from GitHub Releases for the native macOS app
```

### Build from Source
```bash
git clone https://github.com/dchuk/pewter.git
cd pewter
cargo build --release

# Optional: build the native macOS GPUI desktop app (`pewter-gui`) or `.app` bundle
cargo build --release -p pewter-gui
./target/release/pewter gui

# Or package a double-clickable `target/release/Pewter.app` with app icon
./scripts/bundle-macos-app.sh
open target/release/Pewter.app
```

### Desktop App (`pewter gui` / `Pewter.app`)

`pewter-gui` is a native Apple Silicon desktop app built with Zed's [`gpui`](https://gpui.rs) and [`gpui-kit`](https://gpui-kit.com) (`runtime_shaders`, zero Xcode MetalToolchain download required, native macOS squircle Dock/app icon):
- **Models & Server:** Pick a **Model Family card** (Pack-of-Pups, Muse Glimmer, Neutrino-2), then pick a **Configuration Preset row card** showing RAM footprint, live `This Mac Est.` speed, and a 1-click **Download to Shared HF Cache** button when weights aren't installed yet (`~/.cache/huggingface/hub/`), choose bind address / context window / `--think-leash`, and click **Start Server**.
- **Built-In Chat:** Streaming multi-turn chat backed directly by the running `pewter serve` API — with full **Markdown rendering** (`syntect` syntax-highlighted fenced code blocks, tables, lists, selectable text), **collapsible `<think>` reasoning traces** with live shimmer indicators, **tail-following auto-scroll** (`MessageScroller` with a floating *Jump to latest* button when scrolled up), a multi-line `Textarea` composer, 1-click Copy buttons, and a live telemetry sidebar.
- **Live Dashboard:** Full parity with `pewter --tui` (decode/GPU sparklines, GPU/CPU/ANE power, Metal/Phys/Unified RAM, NVMe MB/s, Context KV, Prefix Cache + Session Bank, DFlash-2, SLRU, Stuck Guard, and Activity feed) — updating live whether requests come from the built-in chat or external API clients.

### Interactive TUI Picker & Simple Named Presets

Don't want to memorize flags? Run `pewter` with **no arguments** (or run `pewter chat` / `pewter serve` / `pewter bench` / `pewter launch claude` without a model) to open the interactive Ratatui model & mode picker — or pass a single named preset flag (both hyphenated and underscored forms work, e.g. `--pups-low-ram` or `--pups_low_ram`):

```bash
# Open the interactive TUI model, mode & action picker
./target/release/pewter

# List all named presets and see which models are already downloaded on your Mac
./target/release/pewter presets

# One-flag serving, chat, benchmarking, or agent launching:
./target/release/pewter serve --pups-low-ram --tui         # ~3.3 GB Metal / 1.9 GB Phys (alias: --pups_low_ram)
./target/release/pewter chat --pups-fast                   # ~12.0 GB Metal / 0.3 GB Phys, 61–67 tok/s mean
./target/release/pewter serve --glimmer-low-ram --tui      # ~11.1 GB Metal / 0.9 GB Phys
./target/release/pewter launch claude --neutrino-fast      # ~5.5 GB Resident, 32K ctx
```

| Preset Flag *(or `--preset <name>`)* | RAM Footprint *(Metal / Dirty Phys)* | M1 Pro 3-Domain Speed | Under the Hood |
| :--- | :---: | :---: | :--- |
| `--pups-fast` *(`--pups_fast`)* | `~12.0 GB` Metal / `0.3 GB` Phys | `62.7–65.4 tok/s` · `388–406 pp` | Pack-of-Pups Q8+DF4 resident, `max-seq 8192`, Awake-CPU Metal wait, SSD Engram/embed |
| `--pups-balanced` *(`--pups_balanced`)* | `~6.0 GB` Metal | `37–45 tok/s` · `381 pp` | Pack-of-Pups Q4H + `4096 MiB` dual-decay SLRU + DFlash-2 |
| `--pups-low-ram` *(`--pups_low_ram`)* | `~3.3 GB` Metal / `1.9 GB` Phys | `23.5 tok/s` · `377 pp` | Pack-of-Pups Q4H + `1536 MiB` SLRU + Split-Pass MoE + Co-Activation + hybrid prefill |
| `--pups-ultra-low` *(`--pups_ultra_low`)* | `~2.7 GB` Metal / `1.3 GB` Phys | `21.2 tok/s` · `353 pp` | Pack-of-Pups Q4H + `1024 MiB` SLRU + Split-Pass MoE + hybrid prefill (`92 ms` sync) |
| `--glimmer-fast` *(`--glimmer_fast`)* | `~10.2 GB` (`Ora-2.5bpw`) / `~16.8 GB` (`Q4_K`) | `10.1–10.7` (`Ora`) · `14.2–14.7` (`Q4_K`) | Muse Glimmer 1.5-30B resident (`IQ1_M`–`Q5_K`/`Q4_K`) + Spine-First DFlash-2 Tree |
| `--glimmer-low-ram` *(`--glimmer_low_ram`)* | `~11.1 GB` Metal / `0.9 GB` Phys | `6.9 tok/s` mean (`11.3` math) · `58 pp` | Muse Glimmer 1.5-30B `8192 MiB` NVMe stream + DFlash-2 |
| `--inkling-fast` *(`--inkling_fast`)* | `~8.5 GB` Metal / `0.15 GB` Phys | `18.2 tok/s` · `142 pp` (`ANE=1`) | Inkling-2-Mini 26.4B `GSQ-RCO-IQ2_S` (Apache-2.0) + Hybrid ANE 3× loop reuse |
| `--neutrino-fast` *(`--neutrino_fast`)* | `~5.5 GB` Resident / `5.5 GB` Phys | `26.8–30.0 tok/s` · `184–201 pp` | Neutrino-2 `k4v2` + EAGLE-3 Tree16, `max-seq 32768` |
| `--neutrino-compact` *(`--neutrino_compact`)* | `~5.4 GB` Resident (-42 MB KV) | `~27–30 tok/s` · `184–201 pp` | Neutrino-2 `k3v2` + block-skipping, `max-seq 32768` |

### 1. Run Pack-of-Pups (35B MoE)
```bash
huggingface-cli download LoyalAI/Pack-of-Pups
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2

# One-time pack: lossless Q8 target + Q4 DFlash2 + SSD-streamable embed (~12.00 GB Metal / 0.28 GB Phys, 61-67 tok/s mean)
./target/release/pewter pack

# Optional Hadamard-Q4 pack for ultra-low RAM (2.73-5.95 GB Metal RAM with --expert-cache-mib)
./target/release/pewter pack --dense-bits 4 --out ~/.cache/pewter/pack-of-pups-q4h.pupbin

# Chat, benchmark, or serve (auto-discovers ~/.cache/pewter or legacy ~/.cache/pups-metal)
./target/release/pewter chat --engram ssd --embed ssd --dflash
./target/release/pewter bench --engram ssd --embed ssd --dflash --tui
./target/release/pewter serve --engram ssd --embed ssd --dflash --max-seq 8192 --addr 127.0.0.1:8080 --tui

# Ultra-low RAM (2.73 GB Metal / 1.32 GB Phys, ~21.2 tok/s 3-domain mean, 353 tok/s pp512)
./target/release/pewter chat ~/.cache/pewter/pack-of-pups-q4h.pupbin \
  --engram ssd --embed ssd --expert-cache-mib 1024 --dflash
```

### 2. Run Meta Muse Glimmer 1.5-30B (Zero-Copy GGUF — `Ora-2.5bpw` or `UD-Q4_K_XL`)
```bash
# Recommended 16 GB+ Mac download into shared ~/.cache/huggingface/hub/ (8.88 GB Ora-2.5bpw + 1.88 GB DFlash-2)
./target/release/pewter download glimmer-fast

# Resident Ora-2.5bpw (10.20 GB Metal / 0.26 GB Phys, 58.9 pp512, 10.1–10.7 tok/s mean / 13.7 math)
./target/release/pewter chat --glimmer-fast
./target/release/pewter bench --glimmer-fast --pp-len 512 --tg-len 128

# Optional higher-bit Q4_K (16.76 GB Metal resident, 14.2–14.7 tok/s) or Low-RAM NVMe streaming (11.05 GB Metal)
./target/release/pewter serve --glimmer-low-ram --addr 127.0.0.1:8080 --tui
```

### 3. Run Inkling-2-Mini 26.4B (Apache-2.0 Native Metal + Hybrid ANE, 8.46 GB RAM)
```bash
# Download GSQ-RCO-IQ2_S (8.98 GB) into shared ~/.cache/huggingface/hub/
./target/release/pewter download inkling-fast

# Chat, benchmark, or serve with optional Hybrid GPU||ANE prefill (PEWTER_ANE_PREFILL=1)
PEWTER_ANE_PREFILL=1 ./target/release/pewter chat --inkling-fast
PEWTER_ANE_PREFILL=1 ./target/release/pewter bench --inkling-fast --pp-len 512 --tg-len 128
PEWTER_ANE_PREFILL=1 ./target/release/pewter serve --inkling-fast --addr 127.0.0.1:8080 --tui
```

### 4. Run Fermion Research Neutrino-2 (26.4B, 5.47 GB RAM)
```bash
# Auto-discovers Neutrino-2 weights & libfermion_n2.dylib (or pass path / NEUTRINO_LIB_DIR)
./target/release/pewter chat neutrino --max-seq 32768
./target/release/pewter bench neutrino --max-seq 32768 --pp-len 512 --tg-len 128
./target/release/pewter serve neutrino --max-seq 32768 --addr 127.0.0.1:8080 --tui
```

### One-Command Agent Launch (`claude`, `pi`, `opencode`) or Connect to `pewter serve`
```bash
# One-command launch: starts pewter on an ephemeral port, launches the agent, and cleans up on exit
./target/release/pewter launch claude --max-seq 8192
./target/release/pewter launch pi glimmer --max-seq 8192
./target/release/pewter launch opencode neutrino --max-seq 32768

# Dry-run: print exact environment variables and command without loading the model
./target/release/pewter launch claude --args

# Or point any Ollama / OpenAI / Anthropic client at a running `pewter serve` instance:
OLLAMA_HOST=http://127.0.0.1:8080 curl -s http://127.0.0.1:8080/api/tags
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model LoyalAI/Pack-of-Pups

# Attach the realtime TUI to any running pewter server from another terminal
./target/release/pewter monitor http://127.0.0.1:8080
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `pewter` *(no args)* | Launch the interactive Ratatui **TUI Model, Mode & Action Picker** |
| `pewter gui` | Launch the native macOS **GPUI Desktop App** (`pewter-gui`: model/preset cards, server launcher, chat, and live dashboard) |
| `pewter download <TARGET>` | Download a preset (`glimmer-fast`, `pups-low-ram`, `neutrino-fast`, etc.) or `org/repo` into the standard shared `~/.cache/huggingface/hub/` cache |
| `pewter presets` | List all 9 named presets (`--pups-low-ram`, `--glimmer-low-ram`, `--inkling-fast`, `--neutrino-fast`, etc.), local install status, and live Apple Silicon speed estimates (`--json` for scripting) |
| `pewter audit` | Run built-in Metal 4.0 / 3.1 shader compilation, `Q8`/`Q6`/`Q4`/`Q4_K` GPU numerical parity, and macOS QoS/VM/telemetry self-checks (`--json` supported) |
| `pewter pack` | One-time repack from HuggingFace `LoyalAI/Pack-of-Pups` (+ optional `DFlash2`) to `.pupbin` v2 |
| `pewter info` | Verify `.pupbin` manifest and measure zero-copy Metal `mmap` load latency |
| `pewter generate [MODEL]` | Single-shot streaming generation for Pack-of-Pups, `glimmer` (`.gguf`), or `neutrino` (`.weights`) |
| `pewter chat [MODEL]` | Interactive multi-turn streaming chat CLI with exact prefix reuse |
| `pewter serve [MODEL]` | Triple OpenAI + Anthropic + Ollama server (`/v1/chat/completions`, `/v1/messages`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/v1/models`, `/v1/metrics`, JSON-Schema grammar, `--tui`, `--stuck-detector`, `--think-leash`, Session Bank, `--result-cache`) |
| `pewter launch <claude\|pi\|opencode> [MODEL]` | Start an in-process `pewter` server on an ephemeral port and launch a coding agent harness (`--args` prints env/command without running) |
| `pewter monitor [URL]` | Attach the realtime Ratatui dashboard TUI to a running `pewter serve` instance |
| `pewter tune` | Auto-tune prefill chunking & DFlash2 profile for this Apple Silicon chip (`~/.cache/pewter/tune_<chip>.json`) |
| `pewter bench [MODEL]` | Benchmark prompt processing (`--pp-len`) and 3-domain decode (`--tg-len`) + RAM (supports `--tui`, `--kv-gpu-tokens`, `--encrypt-cache`) |
| `pewter bench-hkv` | Benchmark HorizonKV (`HKV`): bounded `O(1)` GPU KV scaling (`4K`–`1M`), Zero-Drop Moment Residuals, `WHT-4`/`WHT-3` cold codecs, and optional `--encrypt-cache` AES-256-GCM NVMe L4 |
| `pewter profile [MODEL]` | Cold-DRAM GPU component breakdown across `T=1..512` + DFlash2 diagnostics |
| `pewter parity` | Compare prefill top-5 logits & greedy tokens against a reference JSON dump |

Key flags:
- `PEWTER_ANE_PREFILL=1` — Enable Hybrid Concurrent `GPU || ANE` Prefill (`AppleNeuralEngine.framework` `_ANEInMemoryModel` + zero-copy `Metal ↔ IOSurface`) on Muse Glimmer (`+44.2%` `pp512`, `+43.1%` `pp2048`), Pack-of-Pups (`+8.1%` `pp512`), and Inkling-2-Mini (`+1.7%` with 3× middle-loop weight reuse); `+0.00 GB` post-prefill decode RAM
- `--engram <ssd|mmap|metal|auto>` / `--embed <ssd|metal|auto>` — Zero-bloat `F_NOCACHE` NVMe streaming for Pack-of-Pups Layer-2 Engram & token embeddings (`ssd` default)
- `--dflash` / `--dflash-p-min <P>` / `--no-adaptive-draft` / `--context-copy-only` — Speculative decoding controls (Pack-of-Pups & Muse Glimmer; `GLIMMER_DFLASH_TREE=0|1` toggles Unified Tree; `GLIMMER_SKIP_DRAFT_LAYER=1` enables lossless 4-layer DFlash-2 skipping `D1` for `-320 MB` Metal RAM (`10.20 → 9.88 GB`); `PEWTER_THINK_GEAR=1` enables opt-in 4-gear `</think>` burst sizing; `--context-copy-only` / `GLIMMER_CONTEXT_COPY_ONLY=1` runs zero-RAM `7→15` widening suffix speculation without loading DFlash-2, saving `-1.74 GB` Metal RAM on `Ora-2.5bpw`; `PEWTER_GLOBAL_SAM=1` enables opt-in 64K cross-request Global SAM in `pewter serve`)
- `--expert-cache-mib <MiB>` — Bounded per-layer dual-decay W-TinyLFU MoE expert cache for Pack-of-Pups (`768..4096 MiB`) with `HUSH` demand-priority NVMe yielding, `50 µs` hybrid `SpinPool` router lookahead, embedded `640 B` cold-start prior, and `40 KB` persistent warm-start profile (`~/.cache/pewter/expert_freq_*.bin`, disable with `PEWTER_EXPERT_PROFILE=0`)
- `--layer-cache-mib <MiB>` — Bounded double-buffered NVMe layer streaming for Muse Glimmer (`8192 MiB`; set `GLIMMER_KV_QUANT=tq4` for 2× smaller 4-bit FWHT-TurboQuant KV cache, default `q8`)
- `--max-seq <N>` — Pre-allocated KV cache capacity in tokens (`4096` default; `32768` recommended for Neutrino-2; supports `32k` / `128k` suffixes)
- `--kv-gpu-tokens <N>` — HorizonKV bounded `O(1)` active GPU KV token window for Pack-of-Pups QSA (e.g. `--max-seq 128k --kv-gpu-tokens 4096` keeps `128K` Metal RAM at `2.81 GB` on `--pups-ultra-low` at `21.0 tok/s` / `353 pp512`)
- `--encrypt-cache` *(or `PEWTER_ENCRYPT_CACHE=1`)* — Per-session **AES-256-GCM AEAD** encryption + volatile crypto-shredding on exit for NVMe-parked `.pupcp` session checkpoints (`PUPCP003`) and HorizonKV L4 cold KV blocks
- `--session-dir <PATH>` — Crash-safe persistent NVMe session directory for cold-restart prefix resume (`PUPGH001` 4 KiB generation headers, atomic `session_index.json` replacement, model-fingerprint isolation, and automatic `.corrupt` quarantine)
- `--tui` *(alias `--dashboard`)* — Realtime Ratatui performance, GPU, and Unified Memory dashboard
- `--stuck-detector <enforce|observe|off>` / `--think-leash` / `--thinking-answer-room <N>` / `--result-cache` / `--prefix-cache-slots <N>` — Server-side & CLI agent guardrails (`--think-leash` / `PEWTER_THINK_LEASH=1` cleanly closes runaway `<think>` spirals; `--thinking-answer-room <N>` reserves the last `N` tokens of `max_tokens` for the final answer; `POST /v1/messages/count_tokens`, `POST /v1/sessions/fork` via APFS `clonefile()`, OpenAI `frequency_penalty`/`presence_penalty`/`repetition_penalty`/`logit_bias`, client-disconnect cancellation, and rolling 24h SSD TBW / APFS free-space endurance guards are built in)

---

## Agent Skills & Community Benchmarks

`pewter` bundles three portable Agent Skills under [`.agents/skills/`](.agents/skills/) (auto-discovered by **Antigravity**, **Codex**, **Pi**, and other `SKILL.md`-compatible coding agents):

| Skill | Path | What It Does |
| :--- | :--- | :--- |
| **`pewter-upstream-radar`** | [`.agents/skills/pewter-upstream-radar/SKILL.md`](.agents/skills/pewter-upstream-radar/SKILL.md) | Scans every upstream GitHub project referenced in this README since the last run, filters out ideas already in `pewter`, and outputs a ranked optimization backlog *(great on a weekly `/schedule`)* |
| **`pewter-profile-mac`** | [`.agents/skills/pewter-profile-mac/SKILL.md`](.agents/skills/pewter-profile-mac/SKILL.md) | Profiles your exact Apple Silicon Mac (chip, GPU cores, unified RAM, macOS, installed models), runs RAM-safe benchmarks, recommends the best named presets, and builds a zero-PII community benchmark row |
| **`pewter-optimize-for-chip`** | [`.agents/skills/pewter-optimize-for-chip/SKILL.md`](.agents/skills/pewter-optimize-for-chip/SKILL.md) | Profiles chip-specific bottlenecks (M1–M5 / Base–Ultra), validates runtime-gated non-regressing optimizations with A/B + bit-exact parity checks, and prepares a clean upstream PR + benchmark entry |

- **Community Benchmarks Registry:** Compare and submit verified Apple Silicon numbers across M1/M2/M3/M4/M5 Macs in **[`docs/COMMUNITY_BENCHMARKS.md`](docs/COMMUNITY_BENCHMARKS.md)** (or via the [Benchmark Report issue template](.github/ISSUE_TEMPLATE/benchmark_report.md)).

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
| **[Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)** & **[Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft)** | Fermion Research | Fermion Community License v1.1 | 26.4B compressed looped reasoning model (`4.84 GB`), Fermion-KV, and EAGLE-3 draft head (*Powered by Neutrino, Fermion Research*) |

### Open-Source Engines, Libraries & Engineering Inspiration

| Project | License | Techniques / Inspiration Adopted (Clean-Room in Rust / Metal) |
| :--- | :--- | :--- |
| **[jundot/omlx](https://github.com/jundot/omlx)** | Apache-2.0 | Split-Pass Resident/Miss MoE overlap (`#7076`, `+11.5%` on `1024 MiB` SLRU), exact lossless sampled (`temp > 0`) Muse Glimmer draft-tree verification (`#7062`/`#7020`), `<think>...</think>` + JSON grammar reasoning support (`#7043`), `<= 32` consecutive JSON whitespace cap (`#7057`), and whole-number integer preservation in numeric tool arguments (`#7093`) |
| **[ouroborosofficial/muse-glimmer-30b-16gb-recipe](https://github.com/ouroborosofficial/muse-glimmer-30b-16gb-recipe)** & **[basalt](https://github.com/ouroborosofficial/basalt)** | MIT | 100%-target-lossless load-time **NVFP-Dual** (`NVFP3-DUAL` 3.50 bpw & `NVFP2.5-DUAL` 2.50 bpw) DFlash-2 drafter compression (`-486 MB` Metal RAM, fused `nvfp25_dual_swiglu_pair_bf16`, branchless UE4M3 micro-scales) and Q8 KV validation on Muse Glimmer 1.5 |
| **[paperniuk/splash](https://github.com/paperniuk/splash)** | Apache-2.0 | Apple7/8 M1/M2 zero-bias subnormal FP16 `Q4_K` nibble unpack (`#201`, `0x000F000Fu`/`0x00F000F0u`, `0.00e0` parity) and continuous `MTLResidencySet::requestResidency()` anti-eviction heartbeat (`#202`) |
| **[enigma-labz](https://github.com/jarojarojaro-jaro/enigma-labz/tree/main/muse-glimmer-1.5-30b)** & **[Citri](https://github.com/kazuho/citri-museglimmer15-rx7900xtx)** | MIT | Likeliest-first greedy-reach DFlash-2 draft-tree ordering, calibrated temperature / lazy depth-7+8 scoring, and active-prompt-bounded attention split insights |
| **[LocalMaxxer/LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer)** | MIT | `HUSH` demand-priority NVMe yielding for background warm-start & speculative prefetchers, `50 µs` hybrid spin-wait worker pool (`SpinPool`) for router lookahead, opt-in `--think-leash` thinking-spiral detector, embedded `640 B` cold-start hot-expert prior, and analytical chip-bandwidth / Zipfian SLRU speed estimator in `pewter presets` & TUI picker |
| **[haseebeqx/mist](https://github.com/haseebeqx/mist)** | MIT | Immediate macOS `malloc_zone_pressure_relief` post-load/reclaim arena trimming, live GCD `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` watcher with automatic Session Bank checkpoint trimming, 16 KiB compressor-aware available-RAM accounting, Apple Silicon P-core `SpinPool` sizing (`hw.perflevel0.physicalcpu`), and OpenAI `POST /v1/completions` Fill-In-The-Middle (`suffix`) endpoint |
| **[llama.cpp / ggml-metal](https://github.com/ggml-org/llama.cpp)** | MIT | GGUF v3 format, `Q4_K`/`Q6_0`/`Q8_0`/`Q4_0` block math, Apple Silicon `simdgroup_matrix` MMA tiling, GDN single-reduction fusion, MoE shared-expert/cache-fill overlap, and zero-alloc sparse Top-K sampling |
| **[Apple MLX / mlx-lm](https://github.com/ml-explore/mlx)** | MIT | Apple Silicon Metal shader conventions, balanced `BK=16` Split-K tile distribution, and zero-copy unified memory buffer patterns |
| **[KarpelesLab/oxinfer](https://github.com/KarpelesLab/oxinfer)** | MIT | Pure-Rust Muse Glimmer 1.5-30B & DFlash-2 math reference, fused `post_norm_add_prenorm`, 3-stage MoE overlap, long-context Split-K scaling, and DFlash-2 no-win probe suppression |
| **[justrach/nanoattention](https://github.com/justrach/nanoattention)** | MIT | Muse Glimmer Spine-First DFlash-2 draft-tree verification, fused post-norm+tap+pre-norm, single-barrier Top-16 shortlist, long-context DFlash-2 prefill elision, and Apple7 M1 kernel insights |
| **[cglab-public/warpgrid](https://github.com/cglab-public/warpgrid)** | Apache-2.0 | Startup GPU scratch pre-wiring, tight-cache stale-victim SLRU aging, partial-prefill rescue helper, and proxy-safe SSE headers |
| **[Kryzern/ember-engine](https://github.com/Kryzern/ember-engine)** | Open Source | Lazy GDN state commit for DFlash-2 (eliminates per-round 62.9 MB `gdn_replay_ssm`), host/SSD-mapped selector codebooks, and 1024-token prefill chunking |
| **[KyaniteLabs/SandRunes](https://github.com/KyaniteLabs/SandRunes)** | MIT | Chunk-16 WY `simdgroup_float8x8` GDN prefill (`PUPS_GDN_WY16=1`), per-token `p_min` truncation, short-`K` zero-barrier `Q8`/`Q6`/`Q4` matvecs, crash-atomic `MTLBinaryArchive`, `EpochDedupIndexer`, and opt-in `SV-10` result cache |
| **[kvmem/kvmem](https://github.com/kvmem/kvmem)** | Apache-2.0 | `two_scratch_` ephemeral prefill scratch reclamation, `128`-token DFlash-2 draft ubatch cap, and DFlash-2 split-reserve sizing |
| **[RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata)** *(AnviLLM)* | Open Source | Dual-decay (`0.95` fast / `0.999` slow EMA) MoE expert scoring, `40 KB` persistent warm-start profiles, and split sync-core / async-background pre-warming |
| **[recursive-oss/rec](https://github.com/recursive-oss/rec)** *(Flint)* | MIT | One-command coding-agent launcher ergonomics (`pewter launch pi\|opencode` with `--args` dry-run mode) |
| **[rayanht/alloy](https://github.com/rayanht/alloy)** | Open Source | Ollama-compatible `/api/chat`, `/api/generate`, `/api/tags`, `/api/version` endpoints and `pewter launch claude` integration ergonomics |
| **[Niko1221/Strata](https://github.com/Niko1221/Strata)** | MIT | 3-tier memory principle, per-layer W-TinyLFU MoE caching, router-guided lookahead prefetching, 32 GiB macOS IOGPU working-set reserve + `MADV_FREE_REUSABLE`, and NVMe `.pupcp` parking |
| **[incoai/splash](https://github.com/incoai/splash)** | Apache-2.0 | `GeneratedTurnsCache` BPE-safe multi-turn reply token cache, 1 GiB Darwin `pread` chunk cap, `pewter tune` per-chip auto-tuning, and JSON-Schema constrained decoding |
| **[youssofal/MTPLX](https://github.com/youssofal/MTPLX)** | Apache-2.0 | macOS Mach `TASK_DEFAULT_APPLICATION` + `USER_INTERACTIVE` QoS elevation, Claude Code side-request isolation, hybrid Session Bank checkpointing, dual OpenAI + Anthropic `/v1/messages`, and exact Leviathan-Chen rejection sampling |
| **[fermionresearch/collider](https://github.com/fermionresearch/collider)** | Apache-2.0 | Server-side agent stuck-loop detection, truncated tool-call `finish_reason == "length"` guard, per-request `reasoning_effort`, HTTP `400 context_length_exceeded`, and `--max-seq 32k\|128k` suffixes |
| **[ashhart/TensorFold](https://github.com/ashhart/TensorFold)** & **[mrv777/TensorFold](https://github.com/mrv777/TensorFold)** | Apache-2.0 | Super-fused 1-dispatch GDN decode (`gdn_fused_step_1`: `1.58×`, `-28.7%` 30×GDN, 100% bit-exact) + fused `gdn_step_multi_fused` (`-16.1%` T=8 GDN), **1-pass GQA decode/verify attention** (`glimmer_gqa_attn_gated_1pass`: `+10.9%` standalone / `+13.0%` speculative vs 2-pass Split-K, eliminates 52 merge dispatches/barriers per step), **0-ULP final-untapped-layer post-KV prefill skip** (layer 51 Glimmer / layer 39 Pups + SLRU prefetch skip), **prefill-chunk `MTLResidencySet` keep-warm**, **0-ULP in-CB Metal GPU grammar bitmask + argmax** (`pups_grammar_mask_argmax_f32`), `max_tokens <= 1` DFlash-2 skip, corroborated copy-only long-suffix fast-path + `2→256` exponential backoff, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` auto-export in `pewter launch claude`, OpenAI `POST /v1/responses` (JSON + SSE), and Critical memory-pressure `503 Retry-After: 5` admission & chunk-boundary guard |
| **[Neroued/ninfer](https://github.com/Neroued/ninfer)** | Apache-2.0 | Dynamic decode-time absorption of prefill bypass slots (`PEWTER_ABSORB_BYPASS=1`: `+48..+80` SLRU slots at `0` extra RAM, `+1.6–1.7 pp` SLRU hit, `--pups-low-ram` `23.59 tok/s` & `--pups-ultra-low` `+3.2%`), zero-probe `p_top1` adaptive speculative wakeup (`PEWTER_P_TOP1_WAKEUP=1`), and MoE unique-expert saturation cost model with EWMA latency calibration (`PEWTER_MOE_COST_MODEL=1`) |
| **[a2o-labs/zipsr-mlx](https://github.com/a2o-labs/zipsr-mlx)** | Apache-2.0 | Surgical `[[max_total_threads_per_threadgroup]]` Metal occupancy tuning (`q8_gemv_m23` `+9.1%`, `gdn_recurrence_prefill_4lane` `+6.1%`, `glimmer_dflash_bf16_matmul_mma` `+2.5%`), typed `threadgroup union` scratch aliasing (`-27%` TG SRAM on Glimmer GQA/DFlash attention → `2 → 3` TGs/core), runtime-gated M3+ (`arch_gen >= 15`) direct-L1 zero-K-barrier DFlash-2 MMA, and exact `16 KiB` page-aligned `plan_memory()` pre-flight RAM estimator |
| **[maderix/ANE](https://github.com/maderix/ANE)** & **[Anemll/anemll-forge](https://github.com/Anemll/anemll-forge)** | MIT | Pure-Rust `AppleNeuralEngine.framework` `_ANEInMemoryModel` FFI + textual MIL v1.3 + zero-copy `16 KiB`-aligned `Metal ↔ IOSurface` hybrid concurrent `GPU \|\| ANE` prefill (`PEWTER_ANE_PREFILL=1`: `+44.2%` Glimmer `pp512`, `+8.1%` Pack-of-Pups `pp512`, 3× middle-loop weight reuse on Inkling-2-Mini), plus 256-thread parallel closed-form 4-step Neumann WY inverse `(I+N)^-1 = (I-N)(I+N^2)(I+N^4)(I+N^8)` in `gdn_recurrence_prefill_wy16` and branchless overflow-safe GDN softplus |
| **[Kith-Precision-Services/annul](https://github.com/Kith-Precision-Services/annul)** | Apache-2.0 | Direct-L1 4-token unrolled branchless QSA decode (`qsa_tq4_attn_decode`: `0 B` TG SRAM, `+13.7%..+42.0%` @ `T=1`, `+46.3%..+64.8%` @ `T=4`), `BK=32` (4×8) branchless MMA 1-pass Glimmer GQA (`glimmer_gqa_attn_gated_1pass`: `1.15×–1.32×` faster), opt-in 4-bit FWHT-TurboQuant KV on Muse Glimmer (`GLIMMER_KV_QUANT=tq4`: `2×` smaller KV, `39.7 MB` @ 4K / `136.4 MB` @ 32K, `11.01 tok/s` spec on `Ora-2.5bpw`), and `MTLGPUFamilyApple10` (`1010`) M5 Neural Accelerator / Metal 4.1 MPP probe |
| **[1picassoai/orochi](https://github.com/1picassoai/orochi)** | Apache-2.0 | Unified adaptive 16-node DFlash-2 + CandidateSelector unary rescue + SAM merged verification tree (100% lossless greedy & sampled), dynamic growing global KV (`GLIMMER_DYNAMIC_KV`: `-70.9%` upfront KV RAM at 32K, GPU bit-exact growth across `q8` & `tq4`), 8-layer prefill command-buffer slicing (`GLIMMER_PREFILL_CB_LAYERS=8`), and opt-in coalesced split-plane SoA `S3_G128` (`GLIMMER_S3_PACK=1`, `3.25 bpw`, FWHT-128 + 3-step OLS + `.pewters3` zero-copy cache: `10.24 tok/s` standalone `+32.6%` over `Ora-2.5bpw`, `59.58 tok/s` `pp512`) + 1-bit `hi_plane` popcount/EMA MLP activation cascade (`GLIMMER_CASCADE_PCT`) |
| **[AtomicBot-ai/atomic-engine](https://github.com/AtomicBot-ai/atomic-engine)** | MIT | Grouped 8-Q-head MMA QSA decode (`qsa_tq4_attn_decode_gqa8`: `2.13×–3.81×` faster @ `T=1` 1K–8K, `1.91×–5.24×` @ `T=4`, `+7.0%` end-to-end `--pups-fast` / `+23.8%` code), shared 4-query QSA index scorer (`qsa_indexer_score_t4`: `1.40×–2.43×` @ `T>=2`), zero-alloc rolling Engram rollback, and memory-pressure-gated Session Bank saves (`PEWTER_PREFIX_PRESSURE_GUARD`) + recent-turn LRU eviction protection (`PEWTER_PROTECT_RECENT_TURNS`) |
| **[FuseSpec](https://arxiv.org/html/2612.37709v1)** *(NVIDIA + Cornell Tech)* | CC BY 4.0 | Training-free online latency-calibrated Dynamic Programming verify-width selector (`GLIMMER_DP_BUDGET=1`: `+11.3%` math / `+3.8%` 3-domain mean / `+23.5%` on code tree prompts, 100% bit-exact parity) |
| **[andginja/spark.cu](https://github.com/andginja/spark.cu)** | MIT | Two-Phase S=16 Sorted Progressive 0-ULP Cauchy-Schwarz pruned Q8 `lm_head` (`1.335×` kernel speedup / `245.1 GB/s` effective on 200 GB/s M1 Pro, `+4.0%–8.1%` standalone Pack-of-Pups, `0/64` mismatches) and opt-in bounded 64K cross-request Global SAM with sentinel isolation (`PEWTER_GLOBAL_SAM=1`) |
| **[VibeCodyH/glimmer15-16gb-mac](https://github.com/VibeCodyH/glimmer15-16gb-mac)** | MIT | Zero-RAM `ContextCopyOnly` widening `7→15` suffix speculation (`--context-copy-only` / `GLIMMER_CONTEXT_COPY_ONLY=1`, automatic fallback when DFlash-2 is absent — drops `Ora-2.5bpw` Metal RAM `10.20 → 8.46 GB` `-1.74 GB` & `603 ms` load while hitting `13.9 tok/s` / `1.90×` on code edits with 100% bit-exact greedy & exact Leviathan-Chen stochastic parity) |
| **[koshibatRL/dram-per-token](https://github.com/koshibatRL/dram-per-token)** | MIT | Awake-CPU Metal command-buffer wait (`PEWTER_WAIT_AWAKE`: bounded `400 µs` spin/yield avoiding macOS kernel sleep/wakeup jitter — `+5.8%` bit-exact on `--pups-fast` `61.75 → 65.35 tok/s`, auto-gated to Resident mode) and Apple Silicon DRAM-per-token roofline analysis |
| **[magnitudedev/magnitude](https://github.com/magnitudedev/magnitude)** | Apache-2.0 | Elastic Idle KV Trim (`MADV_FREE_REUSABLE` reclamation of unused pre-allocated KV tail pages between idle sessions without dropping cached prefixes) |
| **[NakliTechie/mlx-nvme](https://github.com/NakliTechie/mlx-nvme)** | Apache-2.0 | Training-free **Quest Level-2 Super-Box** + staggered refresh (`ri=16`) + 32-thread SIMD-group Metal Quest kernel (`quest_score_boxes_f16`: `40.6×` faster @ 256K, `99.61%` L1 skip, `1.48 µs/tok` amortized, `0.0%` admissibility violations), crash-safe `--session-dir` cold-restart NVMe resume (`PUPGH001` 4 KiB generation headers + atomic index + `.corrupt` quarantine), Unified Priority NVMe Scheduler (`HighPrioIoGuard`), and Online `L→L+1` Expert Co-Activation Table (`+4.5%` Ultra-Low / `+1.7%` Low-RAM) |
| **[ashhart/HKV](https://github.com/ashhart/HKV)** *(HorizonKV v0.7.0)* | MIT | Bounded `O(1)` active GPU KV (`--kv-gpu-tokens`, `21.2 MiB` @ `128K–1M` on Pack-of-Pups QSA), Zero-Drop Cold-Tail Value Moment Residuals (`qsa_tq4_attn_decode_p2_hkv`, `79×` lower L2 / `0.0%` Theorem 1 & 2b violations), mean-centered `WHT-4` (`3.71×`) & `WHT-3` (`4.83×`) cold-KV codecs, 4 KiB-aligned `F_NOCACHE` NVMe L4 with 1-step-ahead async prefetch (`69.0 µs/blk` encrypted), and per-session AES-256-GCM AEAD encryption + crypto-shredding (`--encrypt-cache`, `PUPCP003`) |
| **[zach0028/oxil](https://github.com/zach0028/oxil)** | Apache-2.0 | Apple7 FP16 MMA `1024×` FTZ prescale, bitwise `-ffast-math`-safe QSA NaN/Inf guard, quarter-SG `M=2..3` QMV, `O(1)` incremental SAM prompt-lookup drafter, streamed `.pupcp` SSD hydration, `v0.3.8/v0.3.9` `ggml_fast16` + zero-spill `XT_h16` `B=2..4` `IQ*` kernels (`+40–179%` @ `T=4`, lifting `Ora-2.5bpw` `9.16 → 12.45 tok/s` `+35.9%` spec / `8.66 tok/s` solo), and dedicated Q8 `M=1..16` kernels + Apple9 FP16-pipe Q8 unpack (`1.10×–3.36×` @ `T=2..4`, `1.20×` LM head `B=2..4`, lifting `--pups-fast` `64.28 → 66.52 tok/s`) |
| **[macmon](https://github.com/vladkens/macmon)**, **[llm-visuals](https://github.com/DingoOz/llm-visuals)**, **[llamamon](https://llamamon.com)** | MIT / MIT / Apache-2.0 | Zero-`sudo` Apple Silicon GPU/CPU/ANE power telemetry (`IOKit` + `libIOReport.dylib`), live `proc_pid_rusage` NVMe MB/s, single-key `IOAccelerator` reads, `Weights / KV` breakdown, and Ratatui dashboard layout |
| **[pratikgx/local-ai-field-notes](https://github.com/pratikgx/local-ai-field-notes)** | Community Notes | Apple Silicon GPU vs. ANE analysis and `F_NOCACHE` NVMe streaming hygiene for cold tables |
| **[longbridge/gpui-kit](https://github.com/longbridge/gpui-kit)** & **[labcoder/gpui-ai](https://github.com/labcoder/gpui-ai)** | Apache-2.0 / MIT | Native macOS desktop UI component library (`gpui-kit`: `TextView::markdown` with `syntect` highlighting, tail-following `MessageScroller`, `Bubble`, `Textarea`, `Collapsible`, `ShimmerText`, `Clipboard`, `TabBar`, `Progress`, `Switch`, Lucide icons) and AI chat UX patterns (collapsible reasoning trace, streaming shimmer, quick prompt cards) |
| **[pi-mono](https://github.com/badlogic/pi-mono)** | MIT | End-to-end agentic coding evaluation harness |

### Core Algorithms & Rust Crates

- **Research Foundations:** **QuIP#** (Tseng et al.) & **SpinQuant** (Liu et al.) for Hadamard-rotated 4-bit quantization; **TurboQuant (TQ4)** for Hadamard-rotated 4-bit KV compression; **Leviathan et al. / Chen et al.** for lossless speculative rejection sampling; **DFlash / DFlash-2** (z-lab / RadixArk) for block-diffusion speculative decoding; **EAGLE-3** (Li et al.) for tree speculative decoding; **W-TinyLFU** (Einziger et al.) for frequency-admitted expert caching; **Gated DeltaNet** (Yang et al.) for linear-time recurrent layers.
- **Rust Ecosystem:** [`objc2-metal`](https://crates.io/crates/objc2-metal), [`gpui`](https://gpui.rs) (Apache-2.0), [`ratatui`](https://crates.io/crates/ratatui), [`crossterm`](https://crates.io/crates/crossterm), [`rayon`](https://crates.io/crates/rayon), [`memmap2`](https://crates.io/crates/memmap2), [`safetensors`](https://crates.io/crates/safetensors), [`tokenizers`](https://crates.io/crates/tokenizers), [`minijinja`](https://crates.io/crates/minijinja), [`axum`](https://crates.io/crates/axum), [`tokio`](https://crates.io/crates/tokio), [`half`](https://crates.io/crates/half), [`bytemuck`](https://crates.io/crates/bytemuck), and [`aes-gcm`](https://crates.io/crates/aes-gcm).

---

## License

MIT License — see [LICENSE](LICENSE). *(Individual model weights and external runtime libraries remain subject to their respective upstream licenses listed above.)*
