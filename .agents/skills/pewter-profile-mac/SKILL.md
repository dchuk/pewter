---
name: pewter-profile-mac
description: >-
  Profile the user's Apple Silicon Mac (chip, GPU cores, unified memory, macOS,
  SSD headroom, and installed models), run safe hardware-bounded pewter
  benchmarks, recommend the best named pewter presets for their exact machine,
  and generate a zero-PII community benchmark submission for docs/COMMUNITY_BENCHMARKS.md.
---

# Pewter Mac Hardware Profiler & Config Recommender

Analyze a user's Apple Silicon Mac and recommend the exact `pewter` named
presets (`--pups-low-ram`, `--glimmer-fast`, `--neutrino-fast`, etc.) and flags
that deliver the best speed-vs-RAM balance on their hardware — plus produce a
privacy-clean community benchmark row they can share with other Apple Silicon
users.

## Safety & Privacy Rules

1. **Never write to `/tmp` or `/private/tmp`** — use `target/scratch/` inside
   the repo if temporary files are needed, and delete them afterward.
2. **Never OOM the user's Mac** — always check unified RAM (`hw.memsize`)
   BEFORE loading any resident model. Never launch a `16.8 GB` resident model on
   an 8 GB or 16 GB machine without `--layer-cache-mib`!
3. **Strict zero-PII output** — community benchmark reports MUST NOT include
   usernames, hostnames, serial numbers, UUIDs, IP addresses, or `/Users/...`
   paths.

## Procedure

### 1. Gather Hardware Profile (Zero-PII)

Run read-only macOS hardware inspection commands:
```bash
echo "Chip: $(sysctl -n machdep.cpu.brand_string)"
echo "RAM_GB: $(( $(sysctl -n hw.memsize) / 1073741824 ))"
echo "CPU_Cores: $(sysctl -n hw.ncpu) (P=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo ?), E=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo ?))"
echo "GPU_Cores: $(ioreg -rc AGXAccelerator 2>/dev/null | grep -m1 '"gpu-core-count"' | awk '{print $NF}')"
echo "macOS: $(sw_vers -productVersion) ($(uname -m))"
echo "Power: $(pmset -g batt | head -n1)"
echo "Disk_Free_GB: $(df -g ~ | awk 'NR==2 {print $4}')"
```
Note if the Mac is on **battery power** — warn the user that macOS Low Power
Mode or battery throttling can reduce GPU clocks by 10–30%, and recommend AC
power for reproducible numbers.

### 2. Inspect Installed Models & Build `pewter`

1. Build release binary if needed: `cargo build --release`
2. Check locally installed models and presets:
   `./target/release/pewter presets`
3. Record which of the 3 model families are already downloaded (`[READY]` vs
   `[MISSING]`): Pack-of-Pups (`.pupbin`), Muse Glimmer 1.5-30B (`.gguf`), and
   Neutrino-2 (`.weights`).

### 3. Map Machine Tier to Safe Candidate Presets

Use the user's Unified RAM tier to select safe benchmark candidates (never
exceed ~70% of total Unified RAM for active Metal working set):

| Unified RAM | Pack-of-Pups Candidates | Muse Glimmer 1.5-30B Candidates | Neutrino-2 Candidates |
| :--- | :--- | :--- | :--- |
| **8 GB** | `--pups-ultra-low` (`2.7 GB`), `--pups-low-ram` (`3.3 GB`) | Not recommended (`11 GB` min) | `--neutrino-compact` (`5.4 GB`) |
| **16 GB** | `--pups-low-ram` (`3.3 GB`), `--pups-balanced` (`6.0 GB`) | `--glimmer-low-ram` (`11.1 GB`) | `--neutrino-fast` (`5.5 GB`) |
| **24 GB** | `--pups-fast` (`12.0 GB`), `--pups-balanced` (`6.0 GB`) | `--glimmer-low-ram` (`11.1 GB`), `--glimmer-fast` (`16.8 GB`) | `--neutrino-fast` (`5.5 GB`) |
| **32+ GB** | `--pups-fast` (`12.0 GB`) + `--pups-low-ram` (multitasking) | `--glimmer-fast` (`16.8 GB`) | `--neutrino-fast` (`5.5 GB`) |

### 4. Run Auto-Tuner & Safe Benchmarks

For each installed model within the user's safe RAM envelope:

1. If Pack-of-Pups is installed and RAM >= 24 GB, run `./target/release/pewter tune`
   once to generate `~/.cache/pewter/tune_<chip>.json` (optimal prefill chunk
   size & adaptive DFlash-2 setting for their exact chip).
2. Run `./target/release/pewter bench <preset-flag> --pp-len 512 --tg-len 128`
   for each safe candidate preset (if testing a Low-RAM Pack-of-Pups SLRU preset,
   note whether the `40 KB` warm-start profile loaded).
3. Record exact measured numbers:
   - Cold load time (`ms`)
   - Prompt processing (`pp512` tok/s)
   - Decode `tg128` (Code / Math / Prose → 3-Domain Mean tok/s)
   - Active Metal RAM & Dirty Physical RAM (`GB`)

### 5. Deliver Personalized Recommendations

Present a clear recommendation card tailored to the user's Mac:

- **Daily Coding Agent (Claude Code / Pi / OpenCode):** exact one-line
  `pewter launch claude <preset>` command + why it fits their RAM/speed budget.
- **Background / Multitasking Mode:** lowest-RAM preset that keeps macOS memory
  pressure green alongside browsers/IDEs.
- **Max Quality / Reasoning Mode:** best quality model that fits comfortably on
  their chip (plus download commands for any `[MISSING]` model worth trying).
- **Interactive Picker Tip:** remind them they can simply run `./target/release/pewter`
  with no arguments anytime to choose interactively.

### 6. Generate Optional Zero-PII Community Benchmark Submission

Format a ready-to-paste Markdown table row matching `docs/COMMUNITY_BENCHMARKS.md`:

```markdown
| <Chip (GPU cores, RAM GB)> | macOS <ver> | <Model & Preset Flag> | <Metal GB / Phys GB> | <pp512 tok/s> | <Mean tg128 tok/s> (<code/math/prose>) | <Notes, e.g. AC power, warm SLRU> |
```

Audit the snippet to ensure **zero personal paths, usernames, or hostnames**,
then offer the user two easy ways to share it with the community:
- Append to `docs/COMMUNITY_BENCHMARKS.md` and open a Pull Request to `dchuk/pewter`, OR
- Open a pre-filled Benchmark Report issue on `https://github.com/dchuk/pewter/issues/new?template=benchmark_report.md` (or via `gh issue create`).
