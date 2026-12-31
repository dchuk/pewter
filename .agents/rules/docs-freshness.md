---
trigger: always_on
---

# Documentation & README Freshness Standard

Keep `README.md` accurate, synced with the codebase, and easy to read for **both** non-technical Mac users and LLM/Metal engineers after every meaningful change.

## When to Update `README.md`
Update `README.md` in the same change (or before pushing) whenever you add or modify:
- A supported model family, quantization format, or named preset (sync `src/presets.rs` + *Supported Models* + *Named Presets* + *Benchmarks*).
- A Metal/ANE kernel optimization, speculative decoding improvement, or low-RAM streaming feature.
- A CLI command, flag, environment variable, HTTP API endpoint, or `Pewter.app` GUI capability.
- A release version bump (`Cargo.toml` ↔ `Pewter-vX.Y.Z` download line in `README.md`).
- An upstream repo inspiration (add or update its row under *Acknowledgments & Attribution* with its `https://github.com/<owner>/<repo>` URL so `pewter-upstream-radar` tracks it automatically).

## Two-Layer Style Standard (No Jargon Walls)
Every item under **How Pewter Works** must follow this exact structure:
1. **Bold plain-English headline + measured impact** (e.g., `Putting the Apple Neural Engine to work alongside the GPU (+44% Glimmer, +8% Pack-of-Pups)`).
2. **1–2 short sentences in plain English** explaining *what* the optimization does and *why* a user benefits (speed, RAM, responsiveness, battery/SSD health, or reliability).
3. **One compact `*Under the hood:*` sub-bullet** containing the real technical specifics (Metal kernel names, memory layouts, math/algorithms, and env toggles) for LLM and GPU engineers.

Layout rules:
- **Never** dump multiple optimizations into a single giant comma-separated bullet or 10+ line paragraph.
- Keep long CLI flag lists, build instructions, and per-model kernel inventories tucked inside collapsible `<details>` blocks.
- Keep every benchmark number consistent across *Supported Models*, *Named Presets*, and *Benchmarks*.
- Preserve the mandatory `"Powered by Neutrino, Fermion Research."` attribution and every existing GitHub URL under *Acknowledgments & Attribution*.

## Optimization Catalog & Experiment Ledger
Keep the permanent optimization knowledge base synced alongside `README.md`:
- Whenever a radar sweep discovers a concrete technique, or an optimization is implemented, paired-A/B tested, combined (`--combo-arm`), made opt-in, or rejected, update `benchmarks/techniques.json` (including `status`, `measured`, `synergies`, `conflicts`, `revisit_when`, and `combinations`) and regenerate `docs/TECHNIQUES.md` via `./scripts/render-techniques.py`.
- Log paired A/B verdicts in `docs/EXPERIMENTS.md` and pass `--technique-id` (or `--combo-arm`) to `./scripts/bench-ab.py` so `benchmarks/experiments.csv` captures exact technique IDs and active flags.

## Mandatory Verification Before Commit
Run `./scripts/check-readme-hygiene.sh` (which also validates `benchmarks/techniques.json` ↔ `docs/TECHNIQUES.md` sync and zero PII) and fix any reported issues before committing.
