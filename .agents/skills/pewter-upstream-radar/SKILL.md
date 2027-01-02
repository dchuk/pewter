---
name: pewter-upstream-radar
description: >-
  Scan every upstream open-source inference project referenced by pewter for new
  commits, kernels, quantization tricks, speculative decoding advances, low-RAM
  streaming improvements, and agent-serving ideas since the last run, then extract
  a prioritized backlog of high-ROI optimizations to test in pewter. Ideal for
  weekly recurring runs (e.g. via /schedule).
---

# Pewter Upstream Radar

Monitor all upstream Apple Silicon / Metal / local-LLM projects referenced in
`pewter`'s `README.md` and distill concrete, unimplemented ideas worth testing
in `pewter`.

## When to Use

- Weekly or periodic check-ins ("run the pewter upstream radar", "check what's
  new in upstream repos for pewter").
- Before starting a new optimization sprint on Pack-of-Pups, Muse Glimmer, or
  Neutrino-2.
- Pairs cleanly with `/schedule` (e.g. every Monday morning) for hands-off
  weekly digests.

## Procedure

### 1. Locate `pewter` and Load Last-Scan Cursor

1. Locate the `pewter` repository root (current working directory if it contains
   `Cargo.toml` with `name = "pewter"`, otherwise ask the user or inspect
   sibling directories).
2. Read `~/.cache/pewter/upstream_radar_state.json` if it exists:
   ```json
   {
     "last_checked_utc": "2026-12-20T00:00:00Z",
     "seen_ideas": []
   }
   ```
   If absent, default `since` to **7 days ago** in ISO-8601 UTC format (or a
   user-specified window such as `--days 14`).

### 2. Discover Referenced Upstream Repositories Dynamically

Parse every `https://github.com/<owner>/<repo>` URL from `README.md` under
**Acknowledgments & Attribution** so the watch list stays automatically synced
as `pewter` adds new inspirations. Typical tracked repositories include:

- Core Metal / GGUF / MLX engines: `ggml-org/llama.cpp`, `ml-explore/mlx`,
  `ashhart/TensorFold` & `mrv777/TensorFold` (`Apache-2.0`, native Zig +
  Metal/CUDA/HIP engine for Qwen4/GDN/QSA/Engram, Muse Glimmer 1.5-30B,
  Inkling-2, DFlash-2 — super-fused 1-dispatch GDN decode, 1-pass GQA verify
  attention, skip final untapped layer post-KV on non-final prefill chunks,
  in-CB GPU grammar mask + argmax, prefill-chunk `MTLResidencySet` keep-warm,
  indexed verbatim copy-only suffix drafts + exponential backoff, Claude Code
  prefix-cache & `CLAUDE_CODE_MAX_CONTEXT_TOKENS` hygiene, OpenAI `/v1/responses`,
  `mcp` mode, chunk-boundary memory-pressure governor, lossless exponent-plane
  KV snapshots, and in-register entropy-coded weight decode research),
  `Kith-Precision-Services/annul` (`Apache-2.0`, clean-room direct-`Metal.framework`
  Catalyst-Metal + AMD AQL + CUDA engine for Muse Glimmer 1.5-30B + DFlash-2 /
  SoloSpec, Inkling-2, and Mistral 5 — 4-token unrolled branchless decode
  FlashAttention, 4-bit FWHT-TurboQuant `TQ4` KV on Muse Glimmer, Apple10 / M5
  `MTLGPUFamilyApple10 = 1010` Metal 4.1 MPP Neural Accelerator support, and
  demand-backed elastic global KV),
  `1picassoai/orochi` (`Apache-2.0`, Pure C++17 + Vulkan 1.2 + native Apple
  Silicon Metal 4.0 engine for Muse Glimmer 1.5-30B + DFlash-2 & Qwen3.5 MoE —
  coalesced split-plane SoA `S3_G128` 3.25-bpw FWHT-128 + 3-step OLS packer,
  unified adaptive 16-node DFlash-2 + unary rescue + SAM verification tree,
  dynamic growing KV cache, 8-layer prefill CB slicing, and opt-in 1-bit
  `hi_plane` popcount + Moving Markov EMA MLP activation cascade),
  `AtomicBot-ai/atomic-engine` (`MIT`, C++ + Apple Metal PolyStrata fork for
  Qwen4-35B-A3B MoE — grouped 8-Q-head-per-KV-tile sparse QSA attention + fused
  gate, shared 4-query QSA index scorer, GPU rollback-boundary Engram scratch,
  and memory-pressure-aware Session Bank / recent-turn LRU safeguards),
  `andginja/spark.cu` (`MIT`, bare-metal C++17 / CUDA 13 engine for DGX Spark
  GB10 — exact 0-ULP segmented Cauchy-Schwarz pruned `lm_head`, cross-request
  bounded Global SAM with sentinel separators, and adaptive DFlash/EAGLE
  speculative scheduling),
  `VibeCodyH/glimmer15-16gb-mac` (`MIT`, Muse Glimmer 1.5-30B on base 16 GB
  Mac — zero-RAM `ContextCopyOnly` widening `7→15` suffix speculation, zero-2-bit
  Hadamard `oQh` quantization, and disk-mmapped `embed_tokens`),
  **FuseSpec** (`arXiv:2612.37709v1`, NVIDIA + Cornell Tech — unified
  row-gated LoRA self-speculative decoding + micro-verifier + online
  latency-calibrated DP verify budget; check HuggingFace for checkpoint release
  of `nvidia/FuseSpec-Qwen3-8B`, `nvidia/FuseSpec-Qwen3-14B`,
  `nvidia/FuseSpec-Qwen3.8-27B`, and `nvidia/FuseSpec-Gemma4-26B-A4B`),
  `Neroued/ninfer` (`Apache-2.0`, C++/CUDA engine for Qwen4-35B-A3B + DFlash-2 +
  PLE and Inkling-2 — zero-probe `p_top1` speculative wakeup, pre-verify
  same-round confidence narrowing + MoE unique-expert saturation cost model,
  dynamic decode-time absorption of prefill expert windows, 4 KiB page-aligned
  AoS NVMe table rows `row_paged_4k_v1`),
  `a2o-labs/zipsr-mlx` (`Apache-2.0`, Apple Silicon Metal 3.1 kernels & MLX —
  `[[max_total_threads_per_threadgroup]]` occupancy tuning, `union` threadgroup
  scratch aliasing, M3+ Dynamic Caching `direct_l1` zero-barrier MMA, exact
  `16 KiB` page-aligned `plan_memory()`, and static Metal shader hygiene checks),
  `Anemll/anemll-forge` (`MIT`, Apple Silicon ANE/CoreAI + hybrid GPU research
  for Qwen3.8/GDN & DFlash-2 — exact closed-form Neumann WY inverse
  `(I+N)^-1 = (I-N)(I+N^2)(I+N^4)(I+N^8)`, branchless overflow-safe softplus
  `relu(x) + log(1 + exp(-|x|))`, growing context-ladder KV allocation, and
  M5/M6 ANE+GPU / Thunderbolt RDMA research),
  `magnitudedev/magnitude` (`Apache-2.0`, Rust + Metal/CUDA/Vulkan engine with
  `qwen4exp`, `muse_glimmer` + `dflash`, `inkling2`, full GGML `IQ1_M..IQ4_XS`
  & `Q5_K` tables/kernels, flexing/elastic KV memory, cost-model tiering solver,
  and `mrig ab` thermal-gated A/B harness),
  `koshibatRL/dram-per-token` (`MIT`, Apple Silicon Metal decode optimization —
  `GGML_METAL_WAIT_AWAKE` keeping a P-core awake for +4-6% bit-exact GPU speed,
  stage/barrier merging, shortlist LM-head verification, and small-batch Q4_K/Q6_K
  expert kernels),
  `DeeStiz/quench` (`Apache-2.0`, C + Apple Metal engine for Qwen4-35B-A3B,
  Muse Glimmer 1.5-30B, Inkling-2 GGUF, Gemma 4, NemoChonk, with rigorous
  `docs/experiments.md` & `docs/speedup-candidates.md` A/B logs),
  `KarpelesLab/oxinfer`, `justrach/nanoattention`, `cglab-public/warpgrid`,
  `Kryzern/ember-engine`, `KyaniteLabs/SandRunes`, `haseebeqx/mist`,
  `trymirai/uzu` (`MIT`, Rust + `objc2` Metal 3/4 engine for Qwen4-35B-A3B,
  Muse Glimmer 1.5-30B, Inkling-2-Mini — Apple GPU cache-control intrinsics,
  Metal 4 placement sparse KV `MTLHeap` buffers, pre-M5 `packed_simd8` +
  `0x54005400u` high-nibble half unpack, Tree-Attention confidence head,
  greedy draft-tree zero-noise RNG fix, register `simd_shuffle` tree-conv),
  `antirez/ds4` (`MIT`, C + Metal engine with native Qwen4-35B-A3B — contiguous
  `98,304` vocab-prefix draft truncation + 2-of-32 OOV fallback, bit-exact
  progressive SSD MoE overlap, Q4_K header/nibble register reuse, grouped
  short-prefill `T=9..64` expert kernels, hybrid per-block `TQ2` trellis,
  cross-tool-round loop detector),
  `OraLLMCompress/ora-vllm` (`Apache-2.0`, Ora Computing exact-wire GGUF 16-fmt
  & EXL3 11-rate procedural trellis kernels — zero-SMEM warp-shuffle IQ*
  transpose, `0x6400` FP16-magic IQ* MMA, register `IQ4_XS` LUT, unified
  16-format INT8 prefill traits, per-shape ABBA quick autotuner),
  `gufo-org/gufo` (`MIT`, unified-memory APU engine for Qwen4-35B-A3B +
  Inkling-2-Mini — pressure-driven idle-tail cache trim & live-frontier
  preservation, slow-Engram telemetry), `jacksonjp0311-gif/phase-attn` (`MIT`,
  PhaseGlimmer-30B zero-retraining Pure-NoPE `PHMLA200` unified `[K|V]` MLA,
  2nd-order bilinear cumulant multipole sparse attention, and `PhaseWeight
  H64+Stein` block-64 Hadamard quantization), `Tencent/DSpine` (`Apache-2.0`,
  `DSpine2` zero-draft-KV hybrid linear-sparse parallel speculative drafter for
  Qwen4-35B-A3B)
- Low-RAM / MoE / KV / Cache engines: `kvmem/kvmem`, `Niko1221/Strata`,
  `RustingStudio/RustingStrata`, `LocalMaxxer/LocalMaxxer`, `ashhart/HKV`,
  `NakliTechie/mlx-nvme` (`Apache-2.0`, 3-surface Apple Silicon NVMe streaming —
  Quest L2 Super-Box + staggered `ri=16` KV paging, 32-thread SIMD-group Metal
  Quest kernel, crash-safe `--session-dir` cold-restart resume, unified priority
  NVMe I/O scheduler, online `L→L+1` MoE co-activation lookahead),
  `zach0028/oxil`, `ouroborosofficial/muse-glimmer-30b-16gb-recipe` /
  `ouroborosofficial/basalt` (`MIT`, NVFP-Dual lossless DFlash-2 drafter
  compression, Muse Glimmer memory/scratch optimization)
- Speculative / Serving / CLI / Telemetry: `jundot/omlx` (`Apache-2.0`, Apple
  Silicon MLX inference server — Qwen4, Muse Glimmer, SSD MoE offload, draft
  trees, structured output/tool parsing), `recursive-oss/rec`, `rayanht/alloy`,
  `incoai/splash`, `paperniuk/splash` (`Apache-2.0`, M1/M2 Apple7/8 Metal
  kernel fork — subnormal FP16 `Q4_K` & `MTLResidencySet` heartbeat),
  `youssofal/MTPLX`, `fermionresearch/collider`,
  `vladkens/macmon`, `pratikgx/local-ai-field-notes`

### 3. Fan Out Parallel Subagents to Inspect Commits, Releases & Diffs

**Always parallelize repository analysis** instead of checking repos sequentially:

1. Partition the discovered GitHub repositories into **3–5 balanced domain
   batches** (~4–6 repos per subagent), e.g.:
   - *Batch A (Core Metal & GGUF/MLX):* `llama.cpp`, `mlx`, `mlx-lm`, `ashhart/TensorFold`, `mrv777/TensorFold`, `Kith-Precision-Services/annul`, `1picassoai/orochi`, `AtomicBot-ai/atomic-engine`, `Neroued/ninfer`, `a2o-labs/zipsr-mlx`, `Anemll/anemll-forge`, `magnitudedev/magnitude`, `koshibatRL/dram-per-token`, `DeeStiz/quench`, `oy-ai/konyok`, `beamivalice/sushi`, `AmaLS367/AmaFloat`, `trymirai/uzu`, `antirez/ds4`, `OraLLMCompress/ora-vllm`, `oxinfer`, `nanoattention`, `mist`
   - *Batch B (Apple Silicon Kernels & Speculative):* `warpgrid`, `ember-engine`, `SandRunes`, `incoai/splash`, `paperniuk/splash`, `MTPLX`, `andginja/spark.cu`, `VibeCodyH/glimmer15-16gb-mac`, `ouroborosofficial/muse-glimmer-30b-16gb-recipe`, `ouroborosofficial/basalt`, `b-ostrov/PreCog-kv`, `jacksonjp0311-gif/phase-attn`, `Tencent/DSpine`, plus HuggingFace availability check for `nvidia/FuseSpec-*` checkpoints (`arXiv:2612.37709v1`)
   - *Batch C (Low-RAM, MoE & KV Streaming):* `kvmem`, `Strata`, `RustingStrata`, `LocalMaxxer`, `HKV`, `NakliTechie/mlx-nvme`, `oxil`, `Zefan-Cai/LastKV`, `gufo-org/gufo`
   - *Batch D (Serving, Launchers & Telemetry):* `jundot/omlx`, `rec`, `alloy`, `collider`, `macmon`, `llm-visuals`, `local-ai-field-notes`
2. Spawn one subagent per batch **in parallel** (using `invoke_subagent` with a
   network-capable agent type such as `self`, or `run_workflow` for large repo
   lists). Pass each subagent:
   - Its repo batch and the `since` UTC timestamp,
   - The `pewter` repo path so it can cross-check `src/`, `shaders/`, and `README.md`,
   - The hygiene rule: **never write files to `/tmp` or `/private/tmp`** (use `target/scratch/` if needed and clean up).
3. Inside each subagent, for every repo in its batch:
   - Prefer `gh api` (authenticated GitHub CLI; always double-quote URLs containing `?` in zsh):
     - Recent commits since `since`:
       `gh api "repos/<owner>/<repo>/commits?since=<since>&per_page=25" --jq '.[] | {sha: .sha[0:7], date: .commit.author.date, msg: (.commit.message | split("\n")[0])}'`
     - Recent releases:
       `gh api "repos/<owner>/<repo>/releases?per_page=3" --jq '.[] | {tag: .tag_name, date: .published_at, name: .name}'`
   - If `gh` is unavailable or unauthenticated, fall back to web search for recent commits/releases.
   - For any promising commit (touching `metal`, `shader`, `q4`, `q6`, `q8`, `moe`, `slru`, `tinylfu`, `dflash`, `eagle`, `spec`, `tree`, `kv`, `gdn`, `engram`, `mmap`, `nocache`, `prefetch`, `serve`, `ollama`, `mcp`, `claude`, `pi`), fetch its diff/file summary via:
     `gh api "repos/<owner>/<repo>/commits/<sha>" --jq '{message: .commit.message, files: [.files[].filename]}'`
   - Cross-check candidate techniques directly against `pewter`'s codebase and return only **net-new, unimplemented** ideas plus a 1-line summary of quiet repos.
4. Wait for all subagents to report back, deduplicate overlapping findings across batches, and synthesize the unified ranked report.

### 4. Filter Out Already-Adopted Ideas

Cross-check candidate techniques against `pewter`'s current codebase (`src/`,
`shaders/`, and `README.md`) so you never re-suggest something already shipped:

- Check `shaders/*.metal` for existing Metal 4.0 / 3.1 kernels (`q4k_gemv.metal`,
  `glimmer.metal`, `pups.metal`, etc.).
- Check `src/expert_cache.rs` (dual-decay SLRU, 40 KB warm-start profile,
  640 B embedded cold-start prior, HUSH demand-priority NVMe yielding, 50 µs
  SpinPool router lookahead, stale-victim admission, QD=4 lookahead prefetch,
  ping-pong bypass bank).
- Check `src/glimmer.rs` (Spine-First DFlash-2 draft tree, Q4_K T=2..4 & B<=8
  kernels, NVMe double-buffered layer streaming, long-context prefill elision).
- Check `src/neutrino.rs` (Fermion-KV `k4v2`/`k3v2`, EAGLE-3 Tree16, live chip
  calibration, strict suffix lookup).
- Check `src/server.rs`, `src/think_leash.rs`, & `src/main.rs` (OpenAI +
  Anthropic + Ollama endpoints, `pewter launch`, presets + analytical chip
  speed estimator, TUI picker, stuck-loop detector, `--think-leash`, SV-10
  result cache).

### 5. Produce a Prioritized Action Report

Present a concise, actionable report grouped into three tiers:

1. **High ROI (Recommend Implementing Next):** Concrete speed (`tok/s` or
   prefill), RAM reduction, or UX win applicable to `pewter`, with:
   - Source repo + commit/PR link
   - Target `pewter` file(s) & model(s) affected
   - Exact mechanism (1–2 sentences)
   - Estimated impact & implementation effort (`Small` / `Medium` / `Large`)
   - Risk / parity notes (e.g. Apple7 M1 vs Apple9 M3/M4 compatibility)
2. **Medium ROI / Worth Prototyping:** Ideas that need an A/B microbenchmark on
   real hardware before committing.
3. **Quiet / No Actionable Changes:** Compact 1-line list of checked repos with
   zero relevant updates since `last_checked_utc`.

### 6. Update the Catalog, Cursor & Respect Hygiene

- Persist every newly surfaced high/medium-ROI idea (and any verified upstream
  negative evidence) in `benchmarks/techniques.json` with a stable kebab-case
  `id`, `status` (`discovered`, `queued`, or `rejected`), `chip_scope`,
  `synergies`, `conflicts`, and `revisit_when` trigger, then regenerate
  `docs/TECHNIQUES.md` via `./scripts/render-techniques.py`.
- Update `~/.cache/pewter/upstream_radar_state.json` with the new UTC timestamp
  and short slugs of newly surfaced ideas.
- Whenever surfaced ideas are later implemented in `pewter`, update `README.md`
  in the **two-layer plain-English + `*Under the hood:*` format** (never dense
  jargon walls — see `.agents/rules/docs-freshness.md`), keep *Acknowledgments &
  Attribution* synced with every upstream repo URL, and run
  `./scripts/check-readme-hygiene.sh` before committing.
- Never write scratch files to `/tmp` or `/private/tmp`; keep any temporary
  files inside `target/scratch/` and delete them before finishing.
- Never commit personal paths, tokens, or usernames.
