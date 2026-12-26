# pups-metal

A standalone, zero-Python, zero-MLX **Rust + direct Apple Metal 3.1** inference engine purpose-built for **[LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups)** (40-layer Qwen4-35B-A3B ternary MoE + Q8 dense + ternary Engram) with native **[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative decoding and an OpenAI-compatible HTTP/SSE server.

Designed to maximize **decode throughput**, **prompt processing speed**, and **cold-start latency** while minimizing **Apple Silicon unified memory usage** (runs a 35B MoE model at **~48 tok/s** in **12.9 GB** Metal RAM, or **~36.6 tok/s** in **7.9 GB** Metal RAM).

---

## Benchmarks (Apple M1 Pro, 16-Core GPU, 32 GiB Unified RAM, `kv=tq4`)

| Mode | Active Metal RAM | Dirty Phys RAM | Cold Load | `pp512` | Standalone `tg128` | DFlash2 `tg128` (Code / Math / Prose → Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--engram ssd`** *(Recommended Default)* | **12.92 GB** | **0.45 GB** | **0.33 s** | 300–324 tok/s | **35.79 tok/s** | 45.6–47.1 / 60.1–63.2 / 33.2–35.3 → **46.3–48.5 tok/s** |
| **`--engram metal`** *(All-Resident)* | 17.34 GB | 4.87 GB | **1.04 s** | 324–341 tok/s | **35.95 tok/s** | 47.3 / 62.5 / 33.4 → **47.73 tok/s** |
| **`--engram mmap`** *(OS Page-Cached)* | **12.92 GB** | **0.45 GB** | **0.32 s** | 305 tok/s | **34.52 tok/s** | 45.4 / 60.7 / 34.2 → **46.75 tok/s** |
| **`--engram ssd --expert-cache-mib 4096`** *(Ultra-Low RAM)* | **7.91 GB** | 4.74 GB | **0.31 s** | 249–256 tok/s | **21.49 tok/s** (`85%` hit) | 35.7 / 47.5 / 26.8 → **36.64 tok/s** (`84%` hit) |

- **Exact parity:** 16/16 greedy token match against the reference runtime on both standalone and DFlash2 decode (top-1 logit diff `< 0.05` on `17.125`), and exact byte-for-byte `chat_template.jinja` rendering.
- **Peak single-token LM head bandwidth:** `171.4 GB/s` (86% of M1 Pro's 200 GB/s theoretical bus).

---

## Key Architecture & Optimizations

1. **Zero-Copy `.pupbin` Container (`< 0.35 s` Cold Start)**
   - One-time `pups pack` converts the HuggingFace safetensors shards into a single 4 KB-aligned binary file (`~/.cache/pups-metal/pack-of-pups.pupbin`, ~12.6 GB) mapped straight into GPU memory via `mmap` + `MTLDevice::newBufferWithBytesNoCopy` — zero weight copies, zero startup repacking.
   - Pre-fuses vertically aligned projections (`in_proj_qkvz`, `in_proj_qkv`, `in_proj_ab`, `ple.kv_proj`, `shared_gate_up`), permutes HyperConnection `up_proj` weights `[4, 2048, 256] → [2048, 4, 256]`, and pre-adds `+1.0` to all zero-centered RMSNorm weights in FP32.
   - Stores Q8 weights as raw `uint8` + single pre-clamped `fp16` scale per 128 elements (`(int(q) - 127) * s`), dropping duplicate `bf16` scales and bias buffers.

2. **Contiguous 9-Bit LUT SoA Ternary Experts (`2.3125 bpw`, `9.31 GB` for 32.2B Params)**
   - Each 4-weight ternary micro-group (`{-1, 0, +1}^4`, 81 states) + 2-bit adaptive step code (4 states) packs into a 9-bit index (`lo_u4` + `hi_u4` + `sc_f16`) into a **2.62 KB Threadgroup SRAM `half4` LUT**, eliminating base-3 division, popcount, `sqrt`, and clamping from all inner loops.
   - **Activation-side WHT-512 + signs:** Applies `H_512 * signs` once per token in-register instead of rotating weights.
   - **Expert-major page-aligned layout (`909,312 B = 222 × 4 KB` per expert):** Both `gate_up` and `down` of expert `e` live contiguously in one 888 KB record. All MoE kernels index `experts_buf + slot_id * 909312`, so the exact same Metal shaders run unmodified in both all-resident mode (`slot_id = exp_id`) and bounded SLRU cache mode (`slot_id = slot_map[exp_id]`).

3. **Direct Metal 3.1 Compute Engine (`68` Custom Shaders, `MTLBinaryArchive` Cached)**
   - **Single-command-buffer 40-layer decode** using `MTLDispatchType::Concurrent` with fine-grained `memoryBarrierWithResources` to overlap independent work (`GDN in_proj_qkvz || in_proj_ab`, `QSA in_proj_qkv || index_qk`, and `MoE 8 routed experts || Q8 shared expert`).
   - **Hardware `simdgroup_half8x8` MMA** across prefill (`q8_gemm_prefill`, `bf16_gemm_prefill`, zero-expansion `pup_moe_prefill_mma_gu/dn`) AND small-batch DFlash2 verify (`q8_gemv_smallb`, `q8_lm_head_batch`, `q8_lm_head_shortlist`, `hc_down_silu_q8_smallb`, `hc_up_mix_q8`) using row-major `half4` TG SRAM staging (`sW[64 * 36]`) with hardware-transposed loads.
   - **Multi-TG parallel B=1 router** (`33` TGs across all GPU cores) + TG-SRAM cached activations in `pup_moe_gu_t1`/`dn2d_t1` + fused `reduce + shared_combine + 4-stream HC residual inject`.
   - **TQ4 Block-H64 Hadamard-Domain KV Cache (`4.25 bits/dim`):** 16-level Lloyd-Max centroids with deterministic Rademacher signs and orthonormal FWHT-64; attention executes directly in Hadamard space (only 44.5 MB for all 10 QSA layers at 8K context), paired with Qwen4's native QSA sparse indexer.
   - **Static Pre-Allocated Arena:** All GDN recurrent states, TQ4 KV caches, PLE conv states, and scratch buffers are allocated once at startup — zero per-token allocations.

4. **Flexible Low-RAM Modes**
   - **Async-Overlapped Parallel `F_NOCACHE` Engram (`--engram ssd`, default):** Streams the `4.42 GB` Layer-2 ternary Engram table (`lookup/000..127.tern`) on 8 parallel NVMe `pread` threads with `F_NOCACHE` + `F_RDAHEAD=0` overlapped behind Layer 0 GPU execution — saving `4.42 GB` RAM with near-zero decode penalty and zero OS page-cache bloat.
   - **Bounded 2-Segment SLRU Expert Slab Pool (`--expert-cache-mib N`):** Keeps hot experts in a fixed-size `StorageModeShared` Metal slab pool and streams cold 888 KB expert records on demand via parallel `F_NOCACHE` `pread`, enabling `< 8 GB` active Metal RAM with zero swap.

5. **Native DFlash2 Speculative Decoding (`--dflash`)**
   - Runs all 5 DFlash2 layers (`Q8` projections + grouped causal dynamic convolutions + circular-ring GQA attention + zero-copy 16-row tile shortlist LM head + single-TG Q8 bilinear lattice walk) in one `MTLCommandBuffer`, with zero-copy GDN SSM replay (`write_state=0` during verify), QSA TQ4 offset trim, and PLE conv/n-gram rollback.

---

## Quick Start

### Prerequisites
- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5)
- Rust toolchain (`rustup` / `cargo` 1.85+)
- HuggingFace CLI (`hf` / `huggingface-cli`) to download the model weights

### 1. Download Weights
```bash
huggingface-cli download LoyalAI/Pack-of-Pups
# Optional (recommended for 1.4-2x faster decode):
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2
```

### 2. Build & Pack Once
```bash
cargo build --release

# Auto-discovers both HF snapshots from ~/.cache/huggingface/hub and writes
# ~/.cache/pups-metal/pack-of-pups.pupbin (~12.6 GB, takes ~25-30s once):
./target/release/pups pack

# Or specify paths explicitly:
./target/release/pups pack \
  --hf-dir /path/to/LoyalAI--Pack-of-Pups \
  --dflash-dir /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --out ~/.cache/pups-metal/pack-of-pups.pupbin
```

### 3. Run Chat, Generate, Benchmark, or OpenAI Server
```bash
# Interactive streaming chat (recommended: 12.9 GB Metal RAM, ~47-48 tok/s DFlash2)
./target/release/pups chat --engram ssd --dflash

# Single prompt generation (add --thinking for reasoning mode)
./target/release/pups generate --engram ssd --dflash -p "Write a Python LRU cache."

# Ultra-low RAM mode (< 8 GB active Metal RAM, great for 16 GB Macs or heavy multitasking)
./target/release/pups chat --engram ssd --expert-cache-mib 4096 --dflash

# Benchmark pp512 + 3-domain tg128 + RAM footprint
./target/release/pups bench --engram ssd --dflash

# Cold-DRAM per-component GPU profiler (T=1, T=8, T=512)
./target/release/pups profile

# OpenAI-compatible HTTP + SSE streaming server
./target/release/pups serve --engram ssd --dflash --addr 127.0.0.1:8080
```

#### Example OpenAI API Request
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LoyalAI/Pack-of-Pups",
    "messages": [{"role": "user", "content": "Explain Walsh-Hadamard transforms concisely."}],
    "max_tokens": 256,
    "stream": true
  }'
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `pups pack` | One-time repack from HuggingFace `LoyalAI/Pack-of-Pups` (+ optional `DFlash2`) to `.pupbin` |
| `pups info` | Verify `.pupbin` manifest and measure zero-copy Metal `mmap` load latency |
| `pups generate` | Single-shot streaming generation (`--prompt`, `--max-tokens`, `--thinking`, `--raw`) |
| `pups chat` | Interactive multi-turn streaming chat CLI |
| `pups serve` | OpenAI-compatible server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`) |
| `pups bench` | Benchmark prompt processing (`--pp-len`) and 3-domain decode (`--tg-len`) + RAM |
| `pups profile` | Cold-DRAM GPU component breakdown across `T=1`, `T=8`, `T=512` + DFlash2 diagnostics |
| `pups parity` | Compare prefill top-5 logits & greedy tokens against a reference JSON dump |

Common flags across inference commands:
- `--engram <ssd|mmap|metal|auto>` — Engram backing mode (`ssd` = default, parallel `F_NOCACHE` `pread` overlapped with Layer 0; `metal` = 4.42 GB GPU-resident zero-sync gather; `mmap` = OS-paged mmap)
- `--dflash` — Enable DFlash2 (`L=8`) lossless greedy speculative decoding
- `--expert-cache-mib <MiB>` — Cap routed expert memory using the 2-segment SLRU slab cache (e.g., `4096`)

---

## License

MIT License — see [LICENSE](LICENSE).
