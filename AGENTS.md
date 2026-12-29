# Agent Guidelines

## Scratch & Temporary Files
- **Never write files to `/tmp` or `/private/tmp`** (writing outside the workspace triggers macOS approval prompts).
- Put all temporary scripts, eval fixtures, scratch outputs, and test artifacts inside a gitignored directory within this project (e.g. `target/scratch/`) and delete them when finished.
- Always pass this rule explicitly to any spawned subagents.

## Model Downloads & Shared Cache
- Always download HuggingFace models into the standard shared HuggingFace Hub cache (`HF_HUB_CACHE` → `$HF_HOME/hub` → `~/.cache/huggingface/hub/`), using `hf download <repo> ...` without `--local-dir`, so models are shared across `pewter`, `mlx-lm`, `omlx`, `llama.cpp`, and other local engines without duplicate downloads.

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
