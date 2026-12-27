# pewter Community Benchmarks

A community-maintained reference table of verified **`pewter`** performance and memory footprints across Apple Silicon Macs (**M1 / M2 / M3 / M4 / M5**, Base / Pro / Max / Ultra, 8 GB – 512 GB Unified RAM).

Want to add your Mac? Run the [`pewter-profile-mac`](../.agents/skills/pewter-profile-mac/SKILL.md) skill (or `./target/release/pewter bench <preset-flag> --pp-len 512 --tg-len 128` on AC power) and either:
- Open a Pull Request adding your row below, or
- Submit a [Benchmark Report Issue](https://github.com/dchuk/pewter/issues/new?template=benchmark_report.md).

> **Privacy Rule:** Please do **not** include usernames, hostnames, serial numbers, or personal file paths (`/Users/...`) in submissions.

---

## 1. Pack-of-Pups (Qwen4-35B-A3B Ternary MoE)

| Chip (GPU Cores, Unified RAM) | macOS | Preset / Config | Active Metal / Phys RAM | Prefill (`pp512` / `pp1024`) | Decode `tg128` *(Mean · Code / Math / Prose)* | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--pups-fast` (`Q8+DF4`, `kv=tq4`) | 11.97 / 0.43 GB | **406.5 tok/s** | **67.0 tok/s** *(58.8 / 97.1 / 45.0; 107.9 peak)* | AC power, 0.25 s load |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `Q6_0` dense + `Q6` LM + `Q4` DFlash2 | 11.41 / 0.43 GB | **392.9 tok/s** | **60.3 tok/s** *(59.4 / 74.3 / 47.1)* | AC power, 0.27 s load |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `Hadamard-Q4` dense + `Q6` LM + `Q4` DFlash2 | 10.96 / 0.43 GB | **404.3 tok/s** | **53.4 tok/s** *(58.5 / 53.6 / 48.0)* | AC power, 45.9 std |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--pups-balanced` (`Q4H`, `4096 MiB` SLRU) | 5.95 / 4.72 GB | **380.9 tok/s** | **36.6 tok/s** cold / **45.2** warm *(30.1 / 48.9 / 30.7)* | AC power, 72.6% cold hit |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--pups-low-ram` (`Q4H`, `1536 MiB` SLRU) | 3.26 / 2.04 GB | **377.6 tok/s** | **30.2 tok/s** *(25.4 / 41.0 / 24.3)* | AC power, 3.4 GB tier |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--pups-ultra-low` (`Q4H`, `1024 MiB` SLRU) | 2.72 / 1.42 GB | **396.3** *(404.2 `pp1024`)* | **26.9 tok/s** *(22.3 / 35.9 / 22.6)* | AC power; 173 ms 40 KB warm-start |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `Q4H`, `768 MiB` SLRU | 2.46 / 1.15 GB | **387.2 tok/s** | **25.8 tok/s** *(22.6 / 33.5 / 21.3)* | AC power, extreme low RAM |

---

## 2. Meta Muse Glimmer 1.5-30B (`UD-Q4_K_XL` GGUF + DFlash-2)

| Chip (GPU Cores, Unified RAM) | macOS | Preset / Config | Active Metal / Phys RAM | Prefill (`pp512` / `pp256`) | Decode `tg128` *(Mean · Code / Math / Prose)* | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--glimmer-fast` (Resident + Spine-First Tree) | 16.76 / 0.35 GB | **63.3 tok/s** *(pp512)* | **14.72 tok/s** *(13.21 / 19.64 / 11.51)* | AC power, 1.44× vs 10.20 std |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--glimmer-low-ram` (`8192 MiB`, `29/52` pinned) | 11.05 / 0.89 GB | **59.0 tok/s** *(pp256)* | **10.31 tok/s** | AC power, 3.75× vs 2.75 std |

---

## 3. Fermion Research Neutrino-2 (26.4B, 32K Context)

> *Powered by Neutrino, Fermion Research.*

| Chip (GPU Cores, Unified RAM) | macOS | Preset / Config | Resident / Phys RAM | Prefill (`pp512`) | Decode `tg128` *(Mean · Code / Math / Prose)* | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Apple M1 Pro (14-core GPU, 32 GB) | 26.5 | `--neutrino-fast` (`k4v2`, EAGLE-3 Tree16, 32K) | 5.47 / 5.52 GB | **201.4 tok/s** | **30.01 tok/s** *(33.26 / 30.51 / 26.28)* | AC power, 0.08 s load, 1.17× vs 25.61 std |

---

## How to Run Reproducible Benchmarks

```bash
# 1. Ensure AC power and close heavy GPU apps
# 2. Build release binary
cargo build --release

# 3. Run benchmark with any named preset
./target/release/pewter bench --pups-low-ram --pp-len 512 --tg-len 128
./target/release/pewter bench --glimmer-low-ram --pp-len 512 --tg-len 128
./target/release/pewter bench --neutrino-fast --pp-len 512 --tg-len 128
```
