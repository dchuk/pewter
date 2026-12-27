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
  `KarpelesLab/oxinfer`, `justrach/nanoattention`, `cglab-public/warpgrid`,
  `Kryzern/ember-engine`, `KyaniteLabs/SandRunes`
- Low-RAM / MoE / KV / Cache engines: `kvmem/kvmem`, `Niko1221/Strata`,
  `RustingStudio/RustingStrata`, `ashhart/HKV`, `zach0028/oxil`
- Speculative / Serving / CLI / Telemetry: `recursive-oss/rec`, `rayanht/alloy`,
  `incoai/splash`, `youssofal/MTPLX`, `fermionresearch/collider`,
  `vladkens/macmon`, `pratikgx/local-ai-field-notes`

### 3. Inspect New Commits, Releases, and Notes Since `last_checked_utc`

For each repository (batched cleanly, respecting rate limits):

1. Prefer `gh api` (authenticated GitHub CLI, fast and structured):
   - Latest commits since `since`:
     `gh api "repos/<owner>/<repo>/commits?since=<since>&per_page=20" --jq '.[] | {sha: .sha[0:7], date: .commit.author.date, msg: (.commit.message | split("\n")[0])}'`
   - Latest releases (if any):
     `gh api "repos/<owner>/<repo>/releases?per_page=3" --jq '.[] | {tag: .tag_name, date: .published_at, name: .name}'`
   - Note: Always double-quote URLs containing `?` in zsh.
2. If `gh` is unavailable or unauthenticated, fall back to web search queries
   for recent commits/releases of the most active repos.
3. For any promising commit (especially touching `metal`, `shader`, `q4`, `q6`,
   `q8`, `moe`, `slru`, `tinylfu`, `dflash`, `eagle`, `spec`, `tree`, `kv`,
   `gdn`, `engram`, `mmap`, `nocache`, `prefetch`, `serve`, `ollama`, `mcp`,
   `claude`, `pi`), fetch its diff summary or commit details via:
   `gh api "repos/<owner>/<repo>/commits/<sha>" --jq '{message: .commit.message, files: [.files[].filename]}'`

### 4. Filter Out Already-Adopted Ideas

Cross-check candidate techniques against `pewter`'s current codebase (`src/`,
`shaders/`, and `README.md`) so you never re-suggest something already shipped:

- Check `shaders/*.metal` for existing Metal 3.1 kernels (`q4k_gemv.metal`,
  `glimmer.metal`, `pups.metal`, etc.).
- Check `src/expert_cache.rs` (dual-decay SLRU, 40 KB warm-start profile,
  stale-victim admission, QD=4 lookahead prefetch, ping-pong bypass bank).
- Check `src/glimmer.rs` (Spine-First DFlash-2 draft tree, Q4_K T=2..4 & B<=8
  kernels, NVMe double-buffered layer streaming, long-context prefill elision).
- Check `src/neutrino.rs` (Fermion-KV `k4v2`/`k3v2`, EAGLE-3 Tree16, live chip
  calibration, strict suffix lookup).
- Check `src/server.rs` & `src/main.rs` (OpenAI + Anthropic + Ollama endpoints,
  `pewter launch`, presets, TUI picker, stuck-loop detector, SV-10 result cache).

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

### 6. Update the Cursor & Respect Hygiene

- Update `~/.cache/pewter/upstream_radar_state.json` with the new UTC timestamp
  and short slugs of newly surfaced ideas.
- Never write scratch files to `/tmp` or `/private/tmp`; keep any temporary
  files inside `target/scratch/` and delete them before finishing.
- Never commit personal paths, tokens, or usernames.
