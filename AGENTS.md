# Agent Guidelines

## Scratch & Temporary Files
- **Never write files to `/tmp` or `/private/tmp`** (writing outside the workspace triggers macOS approval prompts).
- Put all temporary scripts, eval fixtures, scratch outputs, and test artifacts inside a gitignored directory within this project (e.g. `target/scratch/`) and delete them when finished.
- Always pass this rule explicitly to any spawned subagents.

## Model Downloads & Shared Cache
- Always download HuggingFace models into the standard shared HuggingFace Hub cache (`HF_HUB_CACHE` → `$HF_HOME/hub` → `~/.cache/huggingface/hub/`), using `hf download <repo> ...` without `--local-dir`, so models are shared across `pewter`, `mlx-lm`, `omlx`, `llama.cpp`, and other local engines without duplicate downloads.

## Benchmarking & Experiment Tracking
- Validate performance optimizations with `./scripts/bench-ab.py` using **paired alternating fresh-process runs** (`A,B` on odd rounds, `B,A` on even rounds, `--rounds 3` minimum, `--cooldown 2.0`), passing `--technique-id <id>` (or repeatable `--combo-arm "NAME|TECH_IDS|FLAGS"` for multi-technique stacking/synergy sweeps), and verifying **100% SHA-256 greedy parity** and clean macOS thermal/swap telemetry.
- Log structured run data to `benchmarks/experiments.csv` (automatic via `scripts/bench-ab.py`), record **both accepted wins and rejected/opt-in trials** in `docs/EXPERIMENTS.md`, and keep the permanent Optimization Catalog (`benchmarks/techniques.json` → `docs/TECHNIQUES.md` via `./scripts/render-techniques.py`) updated with every discovered radar technique, status change, synergy/conflict, combination result, and "Revisit When" trigger.
- Gate Apple9+ / Apple10+ kernel paths cleanly on `MTLDevice` GPU family (`arch_gen >= 15` / `MTLGPUFamilyApple10`) so Apple7 (M1) and Apple8 (M2) never regress.

## Documentation & README Freshness
- Whenever you add or change a supported model, named preset, CLI command/flag, environment toggle, HTTP endpoint, GUI feature, or verified benchmark number, update `README.md` (and `src/presets.rs` if preset RAM/speed changed) before committing.
- **Two-Layer Writing Standard (No Jargon Walls):** Write every feature or optimization in `README.md` so both non-technical Mac users and LLM/Metal engineers get value immediately:
  1. **Bold plain-English headline + concrete benefit** (e.g., `+44% prompt speed`, `-320 MB RAM`).
  2. **1–2 short plain-English sentences** explaining *what* it does and *why* it matters.
  3. Compact **`*Under the hood:*` sub-bullet** with the exact Metal kernel names, algorithms, and env flags.
- **Layout Discipline:** Keep paragraphs short (2–3 lines max), never bolt multiple optimizations into a single comma-separated run-on bullet, tuck long reference lists into `<details>` blocks, keep numbers consistent across *Supported Models*, *Named Presets*, and *Benchmarks*, and never drop any upstream GitHub repo URL under *Acknowledgments & Attribution* or the mandatory `"Powered by Neutrino, Fermion Research."` notice.
- Run `./scripts/check-readme-hygiene.sh` before committing doc or feature changes.

## Privacy & Hygiene
- Never commit personal file paths, usernames, emails, tokens, or secrets into source files, tests, docs, or screenshots.
- Always clean up background servers or helper processes before finishing (`trap 'kill ...' EXIT`).
