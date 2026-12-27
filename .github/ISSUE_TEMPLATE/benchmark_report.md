---
name: Community Benchmark Report
about: Share verified pewter benchmark results for your Apple Silicon Mac
title: "[Benchmark] <Apple Silicon Chip> (<RAM> GB) — <Model / Preset>"
labels: benchmark
---

### Hardware (Zero PII — no usernames, hostnames, or personal paths)
- **Chip:** e.g. Apple M4 Pro (20-core GPU)
- **Unified RAM:** e.g. 48 GB
- **macOS:** e.g. 26.5 (arm64)
- **Power:** AC Power / Battery
- **pewter commit:** `git rev-parse --short HEAD`

### Command Run
```bash
./target/release/pewter bench --pups-fast --pp-len 512 --tg-len 128
```

### Markdown Row for `docs/COMMUNITY_BENCHMARKS.md`
```markdown
| Apple M? ... (? GPU cores, ? GB) | ? | `--preset` | ? / ? GB | ? tok/s | ? tok/s (? / ? / ?) | AC power |
```

### Raw Benchmark Output (Paths Scrubbed)
```text
(paste pewter bench output here)
```
